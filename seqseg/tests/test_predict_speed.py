"""Prediction speed options (batched tiles, TTA, tile step) and the trace timing log."""
import json
import os

import numpy as np
import pytest
import SimpleITK as sitk

torch = pytest.importorskip("torch")
pytest.importorskip("nnunetv2")

from seqseg.modules.fast_predict import (  # noqa: E402
    configure_predictor, mirror_axes_for, predict_options_from_config)
from seqseg.modules.timing_log import StepTimer, trace_timer  # noqa: E402

PATCH = [8, 12, 10]


def _plans():
    arch = {
        "network_class_name": "dynamic_network_architectures.architectures.unet.PlainConvUNet",
        "arch_kwargs": {
            "n_stages": 2, "features_per_stage": [4, 8],
            "conv_op": "torch.nn.modules.conv.Conv3d",
            "kernel_sizes": [[3, 3, 3], [3, 3, 3]], "strides": [[1, 1, 1], [2, 2, 2]],
            "n_conv_per_stage": [2, 2], "n_conv_per_stage_decoder": [2], "conv_bias": True,
            "norm_op": "torch.nn.modules.instancenorm.InstanceNorm3d",
            "norm_op_kwargs": {"eps": 1e-5, "affine": True},
            "dropout_op": None, "dropout_op_kwargs": None,
            "nonlin": "torch.nn.LeakyReLU", "nonlin_kwargs": {"inplace": True}},
        "_kw_requires_import": ["conv_op", "norm_op", "dropout_op", "nonlin"],
    }
    resample = {"is_seg": False, "order": 1, "order_z": 0, "force_separate_z": None}
    cfg = {
        "data_identifier": "t", "preprocessor_name": "DefaultPreprocessor", "batch_size": 2,
        "patch_size": PATCH, "median_image_size_in_voxels": PATCH, "spacing": [1.0, 1.0, 1.0],
        "normalization_schemes": ["CTNormalization"], "use_mask_for_norm": [False],
        "resampling_fn_data": "resample_data_or_seg_to_shape",
        "resampling_fn_seg": "resample_data_or_seg_to_shape",
        "resampling_fn_data_kwargs": resample,
        "resampling_fn_seg_kwargs": {**resample, "is_seg": True},
        "resampling_fn_probabilities": "resample_data_or_seg_to_shape",
        "resampling_fn_probabilities_kwargs": resample,
        "architecture": arch, "batch_dice": False,
    }
    return {
        "dataset_name": "Dataset999_T", "plans_name": "nnUNetPlans",
        "original_median_spacing_after_transp": [1.0, 1.0, 1.0],
        "original_median_shape_after_transp": PATCH,
        "image_reader_writer": "SimpleITKIO",
        "transpose_forward": [0, 1, 2], "transpose_backward": [0, 1, 2],
        "configurations": {"3d_fullres": cfg},
        "experiment_planner_used": "ExperimentPlanner", "label_manager": "LabelManager",
        "foreground_intensity_properties_per_channel": {"0": {
            "max": 1000.0, "mean": 100.0, "median": 100.0, "min": -1000.0,
            "percentile_00_5": -500.0, "percentile_99_5": 800.0, "std": 200.0}},
    }


def _predictor(configure=True, **options):
    """A CPU nnU-Net predictor with a tiny random network (fixed seed);
    ``configure=False``: untouched, as nnU-Net builds it."""
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    from nnunetv2.utilities.get_network_from_plans import get_network_from_plans
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

    pm = PlansManager(_plans())
    cm = pm.get_configuration("3d_fullres")
    torch.manual_seed(0)
    net = get_network_from_plans(cm.network_arch_class_name, cm.network_arch_init_kwargs,
                                 cm.network_arch_init_kwargs_req_import, 1, 2,
                                 allow_init=True, deep_supervision=False)
    with torch.no_grad():
        for p in net.parameters():          # bigger weights: non-trivial probabilities
            p.mul_(3.0)
    pr = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=True,
                         device=torch.device("cpu"), verbose=False, allow_tqdm=False)
    dataset_json = {"channel_names": {"0": "CT"}, "labels": {"background": 0, "vessel": 1},
                    "numTraining": 1, "file_ending": ".nii.gz"}
    pr.manual_initialization(net, pm, cm, [net.state_dict()], dataset_json,
                             "nnUNetTrainer", (0, 1, 2))
    return configure_predictor(pr, **options) if configure else pr


def _img(shape, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(100, 300, (1, *shape)).astype("float32")


def _predict(pr, img):
    return pr.predict_single_npy_array(img, {"spacing": [1.0, 1.0, 1.0]}, None, None, True)


@pytest.mark.parametrize("shape", [(6, 9, 7), tuple(PATCH), (21, 30, 17)])
@pytest.mark.parametrize("mirror", [True, False])
@pytest.mark.parametrize("batch_voxels", [None, 3 * 8 * 12 * 10])   # tile groups / split flips
def test_batched_equals_nnunet(shape, mirror, batch_voxels):
    base = _predictor()
    fast = _predictor(batched=True, batch_voxels=batch_voxels)
    if not mirror:
        base.use_mirroring = fast.use_mirroring = False
    img = _img(shape)
    seg0, (prob0) = _predict(base, img)
    seg1, (prob1) = _predict(fast, img)
    assert prob0.shape == prob1.shape == (2, *shape)
    # Both paths sum tiles into nnU-Net's float16 buffer. Batched convolutions can
    # differ from single-tile ones in the last float32 bits (x86 Linux does, macOS
    # arm64 does not), and float16 rounds logits of 16-32 to steps of ~0.016, which
    # moves a probability by up to ~0.004. A misplaced tile or flip is far bigger.
    tol = 5e-3
    assert np.abs(prob0 - prob1).max() < tol
    away = np.abs(prob0[1] - 0.5) > tol
    np.testing.assert_array_equal(seg0[away], seg1[away])
    assert 0.02 < prob0[1].mean() < 0.98                      # not a trivial output
    # a second call (weights loaded once, gaussian cached) gives the same
    np.testing.assert_allclose(_predict(fast, img)[1], prob1, atol=1e-6)


def test_defaults_leave_the_predictor_alone():
    pr = _predictor()
    assert pr.use_mirroring and pr.allowed_mirroring_axes == (0, 1, 2)
    assert pr.tile_step_size == 0.5 and not pr.seqseg_batched
    assert "_internal_predict_sliding_window_return_logits" not in vars(pr)
    _predict(pr, _img((6, 9, 7)))
    assert pr.seqseg_last_network_s > 0


@pytest.mark.parametrize("shape", [(6, 9, 7), (21, 30, 17)])
def test_default_output_is_bit_identical_to_nnunet(shape):
    raw = _predictor(configure=False)
    default = _predictor()                                   # what SeqSeg now loads
    from seqseg.modules.fast_predict import predict_options_from_config
    assert predict_options_from_config({"SEGMENTATION": True, "TIME_ANALYSIS": False}) == {}
    img = _img(shape, seed=3)
    seg0, prob0 = _predict(raw, img)
    seg1, prob1 = _predict(default, img)
    np.testing.assert_array_equal(prob0, prob1)
    np.testing.assert_array_equal(seg0, seg1)


def test_tta_and_tile_step():
    assert mirror_axes_for("all", (0, 1, 2)) == (0, 1, 2)
    assert mirror_axes_for("xy", (0, 1, 2)) == (1, 2)
    assert mirror_axes_for("xy", (0, 1)) == (0, 1)                  # 2D: both axes
    assert mirror_axes_for("none", (0, 1, 2)) is None
    with pytest.raises(ValueError):
        mirror_axes_for("flip", (0, 1, 2))
    pr = _predictor(tta="none", tile_step_size=0.75)
    assert not pr.use_mirroring and pr.tile_step_size == 0.75
    pr = _predictor(tta="xy")
    assert pr.use_mirroring and pr.allowed_mirroring_axes == (1, 2)
    with pytest.raises(ValueError):
        _predictor(tile_step_size=0)
    # fewer passes: faster, a different (but close) result
    img = _img((21, 30, 17))
    p_all = _predict(_predictor(), img)[1]
    p_none = _predict(_predictor(tta="none", batched=True), img)[1]
    assert 0 < np.abs(p_all - p_none).max() < 1


def test_options_from_config():
    assert predict_options_from_config(None) == {}
    assert predict_options_from_config({"SEGMENTATION": True}) == {}
    cfg = {"TTA": "none", "TILE_STEP_SIZE": 0.75, "BATCHED_PREDICT": True,
           "PREDICT_BATCH_VOXELS": 1000}
    assert predict_options_from_config(cfg) == {
        "tta": "none", "tile_step_size": 0.75, "batched": True, "batch_voxels": 1000}


def test_step_timer(tmp_path):
    t = StepTimer(str(tmp_path / "timing.json"))
    t.lap("a")
    big = np.ones(2_000_000).sum()  # noqa: F841
    t.lap("b")
    t.lap("b")
    t.split("b", "b_part", 1e9)                     # capped at what "b" has
    rep = t.write(n=3)
    st = rep["stages"]
    assert st["b"]["s"] == 0 and st["b_part"]["s"] >= 0 and st["b"]["n"] == 2
    assert abs(sum(v["s"] for v in st.values()) - rep["wall_s"]) < 0.01
    assert json.load(open(tmp_path / "timing.json"))["n"] == 3
    off = trace_timer(str(tmp_path / "x"), {})
    off.lap("a")
    assert off.write() is None and not os.path.exists(tmp_path / "x" / "timing.json")


def test_trace_writes_timing(tmp_path):
    from seqseg.config_models import AlgorithmConfig
    from seqseg.modules.assembly import create_step_dict
    from seqseg.modules.tracing import TracingContext, trace_centerline_from_context
    from seqseg.pipeline.directories import create_case_directories

    out = str(tmp_path / "case") + "/"
    create_case_directories(out, False)
    z, y, x = np.mgrid[:80, :40, :40]
    img = sitk.GetImageFromArray((((x - 20) ** 2 + (y - 20) ** 2) <= 16).astype(np.uint8))
    cfg = AlgorithmConfig.from_name("global_aorta").as_dict()
    cfg.update(SEGMENTATION=True, PREVENT_RETRACE=False, DEBUG=False, ANIMATION=False,
               TIME_LOG=True)
    s0 = create_step_dict(np.array([20., 20., 10.]), 4.0, np.array([20., 20., 14.]), 4.0, 0)
    s0["connection"] = [0, 0]
    ctx = TracingContext(output_folder=out, image_file=img, case="c", model_folder="/unused",
                         fold="all", potential_branches=[s0], max_step_size=20,
                         max_n_branches=2, max_n_steps_per_branch=20, global_config=cfg,
                         unit="mm", seg_file=img)
    tr = trace_centerline_from_context(ctx)
    rep = json.load(open(out + "timing.json"))
    st = rep["stages"]
    assert rep["steps_taken"] == tr.n_steps_taken > 3
    for k in ("crop", "components", "surface", "centerline", "assembly", "between_steps"):
        assert st[k]["n"] >= 1, k
    assert "predict" not in st                                  # presegmented: no network
    assert abs(sum(v["s"] for v in st.values()) - rep["wall_s"]) < 0.05 * rep["wall_s"] + 0.05


def test_cli_speed_flags():
    from seqseg.cli import _apply_speed_args, _build_parser
    p = _build_parser()
    cfg = {}
    _apply_speed_args(p.parse_args(["run", "batch", "--batched_predict", "--tta", "none",
                                    "--tile_step_size", "0.75", "--time_log"]), cfg)
    assert cfg == {"BATCHED_PREDICT": True, "TTA": "none", "TILE_STEP_SIZE": 0.75,
                   "TIME_LOG": True}
    cfg = {"TTA": "xy"}
    _apply_speed_args(p.parse_args(["run", "plus", "batch"]), cfg)
    assert cfg == {"TTA": "xy"}                                  # unset flags keep the config
    ns = p.parse_args(["run", "single", "--image", "i", "--outdir", "o", "--model-folder", "m",
                       "--batched-predict", "--time-log"])
    assert _apply_speed_args(ns, {}) == {"BATCHED_PREDICT": True, "TIME_LOG": True}
    ns = p.parse_args(["run", "continue", "--case-dir", "c", "--extra-steps", "5", "--tta", "xy"])
    assert _apply_speed_args(ns, {}) == {"TTA": "xy"}
