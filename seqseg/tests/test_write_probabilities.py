"""WRITE_PROBABILITIES: each step's probability is written, and the assembly can be rebuilt from the files.

A pre-segmented trace (no nnU-Net) along a straight tube.
"""
import os

import numpy as np
import SimpleITK as sitk

from seqseg.config_models import AlgorithmConfig
from seqseg.modules.assembly import Segmentation, create_step_dict
from seqseg.modules.checkpoint import load_checkpoint, save_checkpoint
from seqseg.modules.tracing import TracingResult, trace_centerline
from seqseg.pipeline.directories import create_case_directories


def _tube():
    z, y, x = np.mgrid[:80, :40, :40]
    img = sitk.GetImageFromArray((((x - 20) ** 2 + (y - 20) ** 2) <= 16).astype(np.uint8))
    img.SetSpacing((1.0, 1.0, 1.0))
    return img


def _trace(tmp_path, write):
    out = str(tmp_path) + "/case/"
    create_case_directories(out, False)
    img = _tube()
    cfg = AlgorithmConfig.from_name("global_aorta").as_dict()
    cfg.update(SEGMENTATION=True, PREVENT_RETRACE=False, USE_BUFFER=True, BUFFER_N=2, ASSEMBLY_EVERY_N=2,
               DEBUG=False, ANIMATION=False, WRITE_PROBABILITIES=write)
    s0 = create_step_dict(np.array([20., 20., 10.]), 4.0, np.array([20., 20., 14.]), 4.0, 0)
    s0["connection"] = [0, 0]
    tup = trace_centerline(output_folder=out, image_file=img, case="c", model_folder="/unused", fold="all",
                           potential_branches=[s0], max_step_size=30, max_n_branches=3,
                           max_n_steps_per_branch=30, global_config=cfg, unit="mm", seg_file=img,
                           write_samples=False, disk_io=True)
    return out, img, cfg, tup[4], tup[5], tup


def test_probabilities_written_and_assembly_rebuilt(tmp_path):
    out, img, cfg, assembly, tree, tup = _trace(tmp_path, True)
    predicted = [s for s in tree.steps if s.get("img_index") is not None]
    assert len(predicted) > 5
    assert all(os.path.isfile(s["prob_file"]) for s in predicted)
    used = [s for s in tree.steps if s.get("assembled")]
    assert 0 < len(used) <= len(predicted)
    seg = Segmentation("c", None, cfg["WEIGHTED_ASSEMBLY"], weight_type=cfg["WEIGHT_TYPE"], image=img)
    for s in used:                                 # the (1 / r) ** 2 SeqSeg passes is used only with WEIGHT_TYPE radius
        p = sitk.ReadImage(s["prob_file"])
        assert list(p.GetSize()) == [int(v) for v in s["img_size"]]
        seg.add_segmentation(p, s["img_index"], s["img_size"], (1 / s["radius"]) ** 2)
    a, b = sitk.GetArrayFromImage(seg.assembly), sitk.GetArrayFromImage(assembly.assembly)
    assert np.allclose(a, b, atol=1e-6)


def test_nothing_written_without_the_option(tmp_path):
    out, *_ = _trace(tmp_path, False)
    assert not os.path.exists(os.path.join(out, "predictions")) or not os.listdir(os.path.join(out, "predictions"))


def test_checkpoint_keeps_the_files_and_flags(tmp_path):
    out, img, cfg, assembly, tree, tup = _trace(tmp_path, True)
    save_checkpoint(out, TracingResult(*tup), {"pipeline": "classic", "case": "c"}, cfg, None)
    steps = load_checkpoint(out).state.vessel_tree.steps
    assert [s.get("prob_file") for s in steps] == [s.get("prob_file") for s in tree.steps]
    assert [bool(s.get("assembled")) for s in steps] == [bool(s.get("assembled")) for s in tree.steps]
