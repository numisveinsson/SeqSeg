"""Time nnU-Net crop prediction with and without SeqSeg's speed options.

Predicts synthetic crops (a bright tube in noise) of the given sides, the way
a tracing step does (``predict_single_npy_array``), with nnU-Net as is and
with each option set. Prints the time per crop, the network share, the speed-up,
the largest probability difference and the segmentation Dice against plain
nU-Net (on synthetic crops: a rough check, not an accuracy result). No
tracing, no files.

    python -m seqseg.scripts.bench_predict \\
        --model-folder .../Dataset004_.../nnUNetTrainer__nnUNetPlans__3d_fullres \\
        --spacing 0.3 --sides 20 33 --fold 0

Option sets (``--sets``): ``batched``, ``tta_none``, ``tta_xy``, ``step75``,
``batched_tta_none``, ``all`` (the default runs ``batched tta_none step75``).
"""
from __future__ import annotations

import argparse
import time

import numpy as np

SETS = {
    "batched": {"batched": True},
    "tta_none": {"tta": "none"},
    "tta_xy": {"tta": "xy"},
    "step75": {"tile_step_size": 0.75},
    "batched_tta_none": {"batched": True, "tta": "none"},
}


def _crop(side: int, rng) -> np.ndarray:
    z, y, x = np.mgrid[:side, :side, :side]
    tube = ((x - side / 2) ** 2 + (y - side / 2) ** 2) < (side / 5) ** 2
    return (300.0 * tube + rng.normal(0, 40, (side,) * 3)).astype("float32")[None]


def _dice(a, b) -> float:
    a, b = np.asarray(a) > 0, np.asarray(b) > 0
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else float(2 * (a & b).sum() / s)


def _time(pr, img, props, repeats):
    pr.predict_single_npy_array(img, props, None, None, True)          # warm-up
    ts, nets, out = [], [], None
    for _ in range(repeats):
        t = time.perf_counter()
        out = pr.predict_single_npy_array(img, props, None, None, True)
        ts.append(time.perf_counter() - t)
        nets.append(getattr(pr, "seqseg_last_network_s", 0.0))
    return float(np.median(ts)), float(np.median(nets)), out


def main(argv=None):
    from seqseg.modules.nnunet import initialize_predictor

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model-folder", required=True)
    ap.add_argument("--fold", default="0")
    ap.add_argument("--spacing", type=float, required=True,
                    help="crop spacing given to nnU-Net (image units, isotropic)")
    ap.add_argument("--sides", type=int, nargs="+", default=[24, 48])
    ap.add_argument("--sets", nargs="+", default=["batched", "tta_none", "step75"],
                    choices=list(SETS) + ["all"])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args(argv)
    sets = list(SETS) if "all" in a.sets else a.sets

    rng = np.random.default_rng(0)
    base = initialize_predictor(a.model_folder, a.fold, force_cpu=a.cpu)
    preds = {name: initialize_predictor(a.model_folder, a.fold, force_cpu=a.cpu,
                                        options=SETS[name]) for name in sets}
    for pr in [base, *preds.values()]:
        pr.allow_tqdm = False
    props = {"spacing": [a.spacing] * 3}
    print(f"\n{'side':>5} {'option':>17} {'time s':>8} {'network':>8} {'speed-up':>9} "
          f"{'max |dp|':>9} {'Dice':>6}")
    for side in a.sides:
        img = _crop(side, rng)
        reps = a.repeats if side < 120 else 1
        t0, n0, r0 = _time(base, img, props, reps)
        print(f"{side:5d} {'nnU-Net':>17} {t0:8.3f} {n0 / t0:8.0%} {1:9.1f} {0:9.1e} {1:6.3f}")
        for name, pr in preds.items():
            t, n, r = _time(pr, img, props, reps)
            dp = float(np.abs(r[1][1] - r0[1][1]).max())
            print(f"{side:5d} {name:>17} {t:8.3f} {n / t:8.0%} {t0 / t:9.1f} {dp:9.1e} "
                  f"{_dice(r[0], r0[0]):6.3f}")


if __name__ == "__main__":
    main()
