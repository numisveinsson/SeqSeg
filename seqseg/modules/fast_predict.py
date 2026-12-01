"""Prediction speed options for the nnU-Net predictor SeqSeg uses.

All are off by default; :func:`configure_predictor` with no options leaves the
predictor exactly as nnU-Net builds it.

``tta``
    Which mirror flips nnU-Net averages (test-time augmentation). ``all`` (the
    default, 8 forward passes per tile in 3D), ``xy`` (flips of the last two
    array axes only, 4 passes) or ``none`` (1 pass). Changes the result.

``tile_step_size``
    Overlap of the sliding-window tiles as a fraction of the patch (nnU-Net
    default 0.5). Larger means fewer tiles; only crops larger than one patch
    are affected. Changes the result.

``batched``
    Runs all tiles of a crop and all their mirror flips through the network in
    batches, instead of one forward pass per tile and flip. Keeps the weights
    loaded (single fold), the gaussian cached and the accumulators on the
    device. Same tiles, weights and averaging as nnU-Net, so the result equals
    nnU-Net's to float rounding (nnU-Net accumulates in fp16).

``batch_voxels``
    Network input voxels per batch in batched mode (default 2**19: one 80³
    tile per pass, ~190 tiles of 14³). Large patches gain nothing from
    batching on MPS; small ones gain a lot.
"""
from __future__ import annotations

import itertools
import time
import types
from typing import Any, Mapping, Optional

TTA_CHOICES = ("all", "xy", "none")
DEFAULT_BATCH_VOXELS = 2 ** 19
_MAX_BATCH = 512
# on MPS, results stay on the device for crops up to this size (a whole-scan
# sweep keeps them on the CPU, as nnU-Net does)
_MPS_RESULTS_MAX_VOXELS = 64_000_000


def predict_options_from_config(global_config: Optional[Mapping[str, Any]]) -> dict:
    """The prediction options set in a run config (keys TTA, TILE_STEP_SIZE,
    BATCHED_PREDICT, PREDICT_BATCH_VOXELS); unset keys are left out."""
    if not global_config:
        return {}
    keys = {"TTA": "tta", "TILE_STEP_SIZE": "tile_step_size",
            "BATCHED_PREDICT": "batched", "PREDICT_BATCH_VOXELS": "batch_voxels"}
    out = {}
    for k, name in keys.items():
        v = global_config.get(k) if hasattr(global_config, "get") else None
        if v is not None:
            out[name] = v
    return out


def mirror_axes_for(tta: str, allowed):
    """Mirror axes nnU-Net should use for ``tta`` given the checkpoint's
    ``allowed`` axes (array axes of the image, 0 = first). ``None`` = no
    mirroring."""
    if tta not in TTA_CHOICES:
        raise ValueError(f"tta must be one of {TTA_CHOICES}, got {tta!r}")
    if tta == "none" or not allowed:
        return None
    if tta == "all":
        return tuple(allowed)
    n = max(allowed) + 1
    keep = tuple(a for a in allowed if a >= n - 2)   # the last two axes
    return keep or None


def configure_predictor(predictor, tta: Optional[str] = None,
                        tile_step_size: Optional[float] = None,
                        batched: bool = False,
                        batch_voxels: Optional[int] = None):
    """Apply the speed options to an initialized ``nnUNetPredictor``.

    Always records the network time of the last prediction in
    ``predictor.seqseg_last_network_s`` (no change in behaviour).
    """
    if tta is not None and tta != "all":
        axes = mirror_axes_for(tta, predictor.allowed_mirroring_axes)
        if axes is None:
            predictor.use_mirroring = False
        else:
            predictor.allowed_mirroring_axes = axes
    if tile_step_size is not None:
        step = float(tile_step_size)
        if not 0 < step <= 1:
            raise ValueError(f"tile_step_size must be in (0, 1], got {step}")
        predictor.tile_step_size = step
    predictor.seqseg_last_network_s = 0.0
    predictor.seqseg_batched = bool(batched)
    predictor.seqseg_batch_voxels = int(batch_voxels or DEFAULT_BATCH_VOXELS)
    predictor.seqseg_weights_loaded = False
    predictor.seqseg_gaussian = None
    predictor.predict_logits_from_preprocessed_data = types.MethodType(
        _predict_logits_timed, predictor)
    if batched:
        predictor._internal_predict_sliding_window_return_logits = types.MethodType(
            _batched_sliding_window, predictor)
        predictor.predict_sliding_window_return_logits = types.MethodType(
            _sliding_window_logits, predictor)
    return predictor


def describe(predictor) -> str:
    mirror = predictor.allowed_mirroring_axes if predictor.use_mirroring else None
    return (f"mirror axes {mirror}, tile step {predictor.tile_step_size}, "
            f"batched {getattr(predictor, 'seqseg_batched', False)}")


# --------------------------------------------------------------- internals
def _predict_logits_timed(self, data):
    """nnU-Net's ``predict_logits_from_preprocessed_data``, timed; with one
    fold in batched mode the weights are loaded once instead of every call."""
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    t0 = time.perf_counter()
    if not (self.seqseg_batched and len(self.list_of_parameters) == 1):
        out = nnUNetPredictor.predict_logits_from_preprocessed_data(self, data)
    else:
        from nnunetv2.configuration import default_num_processes
        n_threads = torch.get_num_threads()
        torch.set_num_threads(min(default_num_processes, n_threads))
        try:
            if not self.seqseg_weights_loaded:
                net = getattr(self.network, "_orig_mod", self.network)
                net.load_state_dict(self.list_of_parameters[0])
                self.seqseg_weights_loaded = True
            out = self.predict_sliding_window_return_logits(data).to("cpu")
        finally:
            torch.set_num_threads(n_threads)
    self.seqseg_last_network_s = time.perf_counter() - t0
    return out


def _sliding_window_logits(self, input_image):
    """nnU-Net's ``predict_sliding_window_return_logits`` without the two
    device cache flushes per call (~20 ms each on MPS)."""
    import torch
    from acvl_utils.cropping_and_padding.padding import pad_nd_image
    from nnunetv2.utilities.helpers import dummy_context, empty_cache

    assert isinstance(input_image, torch.Tensor) and input_image.ndim == 4
    self.network = self.network.to(self.device)
    self.network.eval()
    with torch.inference_mode(), (torch.autocast(self.device.type, enabled=True)
                                  if self.device.type == "cuda" else dummy_context()):
        data, revert = pad_nd_image(input_image, self.configuration_manager.patch_size,
                                    "constant", {"value": 0}, True, None)
        slicers = self._internal_get_sliding_window_slicers(data.shape[1:])
        try:
            logits = self._internal_predict_sliding_window_return_logits(
                data, slicers, self.perform_everything_on_device)
        except RuntimeError:
            if self.device.type == "cpu":
                raise
            # as nnU-Net: out of device memory, so accumulate on the CPU
            print("Prediction on device was unsuccessful, probably due to a lack of memory. "
                  "Moving results arrays to CPU")
            empty_cache(self.device)
            self.seqseg_results_on_cpu = True
            try:
                logits = self._internal_predict_sliding_window_return_logits(data, slicers, False)
            finally:
                self.seqseg_results_on_cpu = False
        return logits[(slice(None), *revert[1:])]


def _mirror_combinations(self):
    axes = self.allowed_mirroring_axes if self.use_mirroring else None
    combos = [()]
    if axes is not None:
        ax = [a + 2 for a in axes]          # batch and channel dims first
        combos += [c for i in range(len(ax)) for c in itertools.combinations(ax, i + 1)]
    return combos


def _batched_sliding_window(self, data, slicers, do_on_device: bool = True):
    """Drop-in for ``nnUNetPredictor._internal_predict_sliding_window_return_logits``.

    Same tiles (``slicers``), same mirror averaging, same gaussian weights and
    fp16 accumulation, in the same order; only the forward passes are batched.
    """
    import numpy as np
    import torch
    from nnunetv2.inference.sliding_window_prediction import compute_gaussian
    from nnunetv2.utilities.helpers import empty_cache

    device = self.device
    # nnU-Net keeps results on the CPU unless CUDA; SeqSeg's crops are small,
    # so on MPS they stay on the device.
    on_device = (do_on_device or (device.type == "mps"
                                  and data[0].numel() <= _MPS_RESULTS_MAX_VOXELS))
    on_device = on_device and not getattr(self, "seqseg_results_on_cpu", False)
    results_device = device if on_device else torch.device("cpu")
    patch = tuple(self.configuration_manager.patch_size)
    combos = _mirror_combinations(self)
    n_m = len(combos)
    per_batch = max(1, min(_MAX_BATCH, self.seqseg_batch_voxels // int(np.prod(patch))))

    with torch.inference_mode():
        try:
            data = data.to(results_device)
            predicted_logits = torch.zeros((self.label_manager.num_segmentation_heads, *data.shape[1:]),
                                           dtype=torch.half, device=results_device)
            n_predictions = torch.zeros(data.shape[1:], dtype=torch.half, device=results_device)
            if self.use_gaussian:
                g = self.seqseg_gaussian
                if g is None or g.device != results_device or tuple(g.shape) != patch:
                    g = compute_gaussian(patch, sigma_scale=1. / 8, value_scaling_factor=10,
                                         device=results_device)
                    self.seqseg_gaussian = g
                gaussian = g
            else:
                gaussian = 1

            def add_tile(t, prediction):
                prediction = prediction.to(results_device)
                if self.use_gaussian:
                    prediction *= gaussian
                sl = slicers[t]
                predicted_logits[sl] += prediction
                n_predictions[sl[1:]] += gaussian

            if per_batch >= n_m:
                # whole tiles per batch: each flip is applied to the stack of tiles
                tiles_per_batch = per_batch // n_m
                for t0 in range(0, len(slicers), tiles_per_batch):
                    ts = range(t0, min(t0 + tiles_per_batch, len(slicers)))
                    x = torch.cat([data[slicers[t]][None] for t in ts], 0).to(device)
                    x = torch.cat([torch.flip(x, c) if c else x for c in combos], 0)
                    out = self.network(x).unflatten(0, (n_m, len(ts)))
                    acc = out[0].clone() if n_m > 1 else out[0]
                    for j in range(1, n_m):            # nnU-Net's summation order
                        acc += torch.flip(out[j], combos[j])
                    if n_m > 1:
                        acc /= n_m
                    for k, t in enumerate(ts):
                        add_tile(t, acc[k])
            else:
                # fewer passes per batch than flips (large patches): one job per
                # (tile, flip) in nnU-Net's order, a tile's sum kept until its last flip
                jobs = [(t, j) for t in range(len(slicers)) for j in range(n_m)]
                acc = None
                for b0 in range(0, len(jobs), per_batch):
                    chunk = jobs[b0:b0 + per_batch]
                    xs = [data[slicers[t]][None].to(device) for t, _ in chunk]
                    xs = [torch.flip(x, combos[j]) if combos[j] else x for x, (_, j) in zip(xs, chunk)]
                    out = self.network(xs[0] if len(xs) == 1 else torch.cat(xs, 0))
                    for q, (t, j) in enumerate(chunk):
                        o = out[q:q + 1]
                        if j == 0:
                            acc = o.clone() if len(chunk) > 1 else o
                        else:
                            acc += torch.flip(o, combos[j])
                        if j == n_m - 1:
                            if n_m > 1:
                                acc /= n_m
                            add_tile(t, acc[0])
                            acc = None

            torch.div(predicted_logits, n_predictions, out=predicted_logits)
            if torch.any(torch.isinf(predicted_logits)):
                raise RuntimeError("Encountered inf in predicted array (batched prediction).")
            return predicted_logits
        except Exception:
            empty_cache(device)
            raise
