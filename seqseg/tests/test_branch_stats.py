"""Branch counts of a vessel tree. No image and no network."""

import json
import time

import numpy as np

from seqseg.modules.assembly import VesselTree, create_step_dict
from seqseg.modules.branch_stats import (format_branch_summary,
                                         summarize_branches)
from seqseg.modules.tracing import _progress_state
from seqseg.scripts import branch_stats as script


def _step(point, tangent=(1, 0, 0), radius=1.0, init_seed=False):
    point = np.asarray(point, dtype=float)
    tangent = np.asarray(tangent, dtype=float)
    tangent = tangent / np.linalg.norm(tangent)
    step = create_step_dict(point - tangent, radius, point, radius, None)
    if init_seed:
        step["init_seed"] = True
    return step


def _tree(steps, branches):
    tree = VesselTree("case", "image", steps[0], [steps[0]])
    tree.steps = list(steps)
    tree.branches = [list(ids) for ids in branches]
    tree.potential_branches = []
    return tree


def test_summary_counts_kept_stub_empty_and_untraced():
    # 0-1-2-3 root; [2, 4] one step; [3, 5, 6, 7] three steps;
    # [1] only a connector; [7, 8] holds only the queued step 8.
    branches = [[0, 1, 2, 3], [2, 4], [3, 5, 6, 7], [1], [7, 8]]
    s = summarize_branches(branches, pending_step=8, branches_started=7)
    assert s["branches_in_tree"] == 5
    assert s["branches_kept"] == 3
    assert s["stub_branches"] == 1
    assert s["empty_branches"] == 1
    assert s["untraced_branches"] == 1
    assert s["restarted_branches"] == 2
    assert s["steps_per_branch"] == [4, 1, 3, 0, 0]
    line = format_branch_summary(s)
    assert line.startswith("3 branches kept (1 with < 3 steps)")
    assert "7 started" in line and "2 restarted" in line
    assert "1 not traced yet" in line and "1 empty" in line


def test_summary_without_pending_counts_last_step():
    s = summarize_branches([[0, 1], [1, 2]])
    assert s["branches_kept"] == 2
    assert s["untraced_branches"] == 0
    assert s["branches_started"] is None
    assert s["restarted_branches"] is None


def test_summary_counts_seed_branches():
    steps = [_step([0, 0, 0], init_seed=True), _step([1, 0, 0]),
             _step([0, 5, 0], init_seed=True), _step([0, 6, 0]),
             _step([1, 1, 0])]
    tree = _tree(steps, [[0, 1], [0, 2, 3], [1, 4]])
    s = tree.branch_summary()
    assert s["seed_branches"] == 2
    assert s["branches_kept"] == 3


def test_progress_line_reports_kept_and_started():
    steps = [_step([i, 0, 0]) for i in range(4)]
    tree = _tree(steps, [[0, 1, 2], [2, 3]])
    line = _progress_state(tree, 3, 10, 5, time.time(), 0, pending_step=3)
    assert "1 branches (5 started)" in line


def test_branch_id_keeps_parent_label_on_connector(tmp_path):
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy

    steps = [_step([i, 0, 0]) for i in range(4)] + [
        _step([2, 1, 0], tangent=(0, 1, 0)),
        _step([2, 2, 0], tangent=(0, 1, 0))]
    tree = _tree(steps, [[0, 1, 2, 3], [2, 4, 5]])
    tree.bifurcations = [0, 2]
    tree.create_tree_polydata_v2(str(tmp_path))

    reader = vtk.vtkXMLPolyDataReader()
    reader.SetFileName(str(tmp_path / "tree_polydata_v2.vtp"))
    reader.Update()
    ids = vtk_to_numpy(reader.GetOutput().GetPointData().GetArray("BranchID"))
    assert ids.tolist() == [0, 0, 0, 0, 1, 1]


def _encode(value):
    if isinstance(value, np.ndarray):
        return {"__ndarray__": value.tolist(), "dtype": str(value.dtype)}
    if isinstance(value, dict):
        return {k: _encode(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_encode(v) for v in value]
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    return None


def _write_checkpoint(case_dir, steps, branches, manifest):
    ckpt = case_dir / "checkpoint"
    ckpt.mkdir(parents=True)
    tree = {"objects": [_encode(s) for s in steps],
            "steps": list(range(len(steps))),
            "potential_branches": [],
            "branches": branches,
            "bifurcations": [0],
            "caps": []}
    (ckpt / "tree.json").write_text(json.dumps(tree))
    (ckpt / "manifest.json").write_text(json.dumps(manifest))


def test_script_counts_duplicates_restarts_and_log(tmp_path, capsys):
    # Root along x. Branch 1 leaves along y at step 2. Branch 2 leaves one
    # step later into the same side vessel (a duplicate potential).
    # Branch 3 holds only the step queued at the cap.
    steps = [_step([i, 0, 0], init_seed=True if i == 0 else False)
             for i in range(6)]
    steps += [_step([2, 1 + k, 0], tangent=(0, 1, 0)) for k in range(3)]
    steps += [_step([2.1, 1.2 + k, 0], tangent=(0, 1, 0)) for k in range(3)]
    steps += [_step([4, 3, 0], tangent=(0, 1, 0))]
    branches = [[0, 1, 2, 3, 4, 5], [2, 6, 7, 8], [3, 9, 10, 11], [8, 12]]
    case_dir = tmp_path / "3d_fullres_case"
    _write_checkpoint(case_dir, steps, branches, {
        "stop_reason": "max_branches", "resume_mode": "pending_step",
        "i": 12, "branches_started": 6, "n_steps_taken": 12,
        "max_n_branches": 5})
    (case_dir / "out.txt").write_text(
        "Branch length is 1 or 0, so restarting\n"
        "Branch length is 1 or 0, so restarting\n"
        "Retrace on first step, discarding branch\n"
        "\n BIFURCATION - 2 BRANCHES \n")

    stats = script.case_stats(str(case_dir))
    assert stats["branches_kept"] == 3
    assert stats["untraced_branches"] == 1
    assert stats["restarted_branches"] == 2
    assert stats["following_branches"] == 1
    assert stats["following_detail"][0]["branch"] == 2
    assert stats["following_detail"][0]["earlier_branch"] == 1
    assert stats["log"]["restarted_first_step_failed"] == 2
    assert stats["log"]["discarded_empty_retrace"] == 1
    assert stats["log"]["bifurcations"] == 1

    out_json = tmp_path / "branches.json"
    assert script.main([str(case_dir), "--json", str(out_json)]) == 0
    assert "3d_fullres_case" in capsys.readouterr().out
    assert json.loads(out_json.read_text())[0]["branches_kept"] == 3
