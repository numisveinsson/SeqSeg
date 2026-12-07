"""case.json, summary.csv and runs/ records of a trace run."""

import csv
import json
import os
from types import SimpleNamespace

import numpy as np

from seqseg.pipeline.records import (
    CaseOutputs,
    finish_case_record,
    jsonable,
    read_case_json,
    rebuild_summary,
    record_case_inputs,
    record_trace_logs,
    write_run_record,
)


def _tr(n_steps=120, stop_reason="max_steps"):
    summary = {"branches_kept": 7, "branches_started": 9, "stub_branches": 1}
    return SimpleNamespace(
        n_steps_taken=n_steps,
        stop_reason=stop_reason,
        loop_state={"branch_summary": summary},
    )


def _case(tmp_path, name="S-008"):
    outdir = tmp_path / "out"
    case_dir = outdir / f"3d_fullres_{name}"
    case_dir.mkdir(parents=True)
    return outdir, case_dir


def test_running_record_is_replaced_by_done(tmp_path):
    outdir, case_dir = _case(tmp_path)
    out = CaseOutputs(case_dir, outdir, "S-008", "classic", "runs/r.json")
    out.start()
    assert read_case_json(case_dir)["status"] == "running"

    seg = outdir / "S-008_segmentation_120_steps.mha"
    seg.write_bytes(b"x" * 10)
    out.record("segmentation", str(seg))
    data = out.write(status="done", tr=_tr(), params={"unit": "mm"})

    on_disk = read_case_json(case_dir)
    assert on_disk == json.loads(json.dumps(data))
    assert on_disk["status"] == "done"
    assert "previous" not in on_disk
    assert on_disk["run_record"] == "runs/r.json"
    assert on_disk["case_dir"] == "3d_fullres_S-008"
    assert on_disk["files"]["segmentation"] == {
        "path": "S-008_segmentation_120_steps.mha", "bytes": 10}
    assert on_disk["tracing"] == {
        "n_steps": 120,
        "stop_reason": "max_steps",
        "branches": {"branches_kept": 7, "branches_started": 9,
                     "stub_branches": 1},
    }
    assert on_disk["params"] == {"unit": "mm"}


def test_crashed_case_keeps_running_status(tmp_path):
    outdir, case_dir = _case(tmp_path)
    CaseOutputs(case_dir, outdir, "S-008", "plus").start()
    # No write() follows: the process died.
    assert read_case_json(case_dir)["status"] == "running"


def test_earlier_record_is_kept_under_previous(tmp_path):
    outdir, case_dir = _case(tmp_path)
    first = CaseOutputs(case_dir, outdir, "S-008", "classic")
    first.start()
    first.write(status="done", tr=_tr(100))

    second = CaseOutputs(case_dir, outdir, "S-008", "classic")
    second.note(continued_from_step=100)
    second.start()
    running = read_case_json(case_dir)
    assert [p["status"] for p in running["previous"]] == ["done"]

    second.write(status="done", tr=_tr(200))
    final = read_case_json(case_dir)
    assert final["tracing"]["n_steps"] == 200
    assert final["continued_from_step"] == 100
    assert [p["tracing"]["n_steps"] for p in final["previous"]] == [100]
    assert "previous" not in final["previous"][0]


def test_disk_lists_subfolders_and_unrecorded_files(tmp_path):
    outdir, case_dir = _case(tmp_path)
    (case_dir / "checkpoint").mkdir()
    (case_dir / "checkpoint" / "assembly.mha").write_bytes(b"a" * 100)
    (case_dir / "volumes").mkdir()
    (case_dir / "out.txt").write_bytes(b"l" * 5)
    (case_dir / "potentials_S-008_40_points.vtp").write_bytes(b"p" * 7)

    out = CaseOutputs(case_dir, outdir, "S-008", "classic")
    out.record("log", str(case_dir / "out.txt"))
    out.record("checkpoint", str(case_dir / "checkpoint"))
    data = out.write(status="done")

    assert data["files"]["checkpoint"] == {
        "path": os.path.join("3d_fullres_S-008", "checkpoint"), "bytes": 100}
    assert data["disk"] == {
        "case_dir_bytes": 112,
        "subfolders": {"checkpoint": 100, "volumes": 0},
        "unlisted_files": [
            {"path": "potentials_S-008_40_points.vtp", "bytes": 7}],
    }


def test_missing_product_has_no_size(tmp_path):
    outdir, case_dir = _case(tmp_path)
    out = CaseOutputs(case_dir, outdir, "S-008", "classic")
    out.record("centerline", str(outdir / "never_written.vtp"))
    assert out.write()["files"]["centerline"]["bytes"] is None


def test_resampled_inputs_and_trace_logs_are_recorded(tmp_path):
    outdir, case_dir = _case(tmp_path)
    (case_dir / "timing.json").write_text("{}")
    out = CaseOutputs(case_dir, outdir, "S-008", "classic")
    record_case_inputs(out, str(case_dir),
                       str(case_dir / "S-008_resampled.mha"),
                       "/data/truths/S-008.mha")
    record_trace_logs(out, str(case_dir))
    assert set(out.files) == {"resampled_image", "timing"}

    # Inputs read from the dataset folder are not products of the run.
    out2 = CaseOutputs(case_dir, outdir, "S-008", "classic")
    record_case_inputs(out2, str(case_dir), "/data/images/S-008.mha", None)
    assert out2.files == {}


def test_summary_has_one_row_per_case(tmp_path):
    outdir = tmp_path / "out"
    for name, steps in (("A", 10), ("B", 20)):
        case_dir = outdir / f"3d_fullres_{name}"
        case_dir.mkdir(parents=True)
        out = CaseOutputs(case_dir, outdir, name, "plus")
        out.record("segmentation", str(outdir / f"{name}_seg.mha"))
        out.write(status="done", tr=_tr(steps))
    CaseOutputs(outdir / "3d_fullres_C", outdir, "C", "plus").start()

    path = rebuild_summary(str(outdir))
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [(r["case"], r["status"], r["n_steps"]) for r in rows] == [
        ("A", "done", "10"), ("B", "done", "20"), ("C", "running", "")]
    assert rows[0]["segmentation"] == "A_seg.mha"
    assert rows[0]["branches_kept"] == "7"
    assert rows[0]["centerline"] == ""


def test_summary_without_cases_writes_nothing(tmp_path):
    assert rebuild_summary(str(tmp_path)) is None
    assert not (tmp_path / "summary.csv").exists()


def test_finish_case_record_does_not_raise(tmp_path, capsys):
    outdir, case_dir = _case(tmp_path)
    out = CaseOutputs(case_dir, outdir, "S-008", "classic")
    (case_dir / "case.json").mkdir()  # cannot be replaced by a file
    finish_case_record(out, "done")
    assert "Could not write case.json for S-008" in capsys.readouterr().out
    finish_case_record(None, "done")


def test_run_record(tmp_path):
    rel = write_run_record(str(tmp_path), "classic",
                           {"max_step_size": 500, "outdir": tmp_path},
                           {"DEBUG": False, "SPACING": np.float64(0.5)})
    assert rel.startswith("runs" + os.sep) and rel.endswith(f"_{os.getpid()}.json")
    with open(tmp_path / rel, encoding="utf-8") as f:
        record = json.load(f)
    assert record["pipeline"] == "classic"
    assert record["params"] == {"max_step_size": 500, "outdir": str(tmp_path)}
    assert record["config"] == {"DEBUG": False, "SPACING": 0.5}
    assert isinstance(record["argv"], list)


def test_jsonable():
    assert jsonable({"a": np.arange(3), 2: (np.int64(4), None)}) == {
        "a": [0, 1, 2], "2": [4, None]}
    assert jsonable(object()).startswith("<object")


def test_continue_updates_case_record(tmp_path, monkeypatch):
    from seqseg.pipeline import continue_run

    outdir, case_dir = _case(tmp_path)
    first = CaseOutputs(case_dir, outdir, "S-008", "classic")
    first.write(status="done", tr=_tr(100))

    manifest = {
        "pipeline": "classic", "case": "S-008", "idx": 0,
        "test_name": "3d_fullres", "i": 100, "stop_reason": "max_steps",
        "image_file": "/data/S-008.mha", "seg_file": None,
        "model_folder": "/models/m", "fold": "all", "unit": "mm",
        "scale": 1.0, "write_samples": False, "simvascular": False,
        "force_cpu": True, "calc_global_centerline": False,
        "cap_surface_cent": False, "assembly_threshold": 0.5,
        "max_n_steps": 100, "max_n_branches": 10,
        "max_n_steps_per_branch": 50, "initial_seeds": [],
    }
    ckpt = SimpleNamespace(
        manifest=manifest, config={"DEBUG": True}, start_seg=None,
        state=SimpleNamespace(
            vessel_tree=SimpleNamespace(potential_branches=[])),
    )
    monkeypatch.setattr(continue_run, "load_checkpoint", lambda d: ckpt)
    monkeypatch.setattr(continue_run, "trace_centerline_from_context",
                        lambda ctx: _tr(150))
    monkeypatch.setattr(continue_run, "try_save_checkpoint",
                        lambda *a, **k: None)

    def finish(tr, **kwargs):
        path = os.path.join(kwargs["dir_output0"], "S-008_seg_150.mha")
        with open(kwargs["outputs"].record("segmentation", path), "wb") as f:
            f.write(b"seg")

    monkeypatch.setattr(continue_run, "finish_classic_case", finish)
    continue_run.run_continue(str(case_dir), 50)

    data = read_case_json(case_dir)
    assert data["status"] == "done"
    assert data["continued_from_step"] == 100
    assert data["tracing"]["n_steps"] == 150
    assert data["files"]["segmentation"]["path"] == "S-008_seg_150.mha"
    assert data["params"]["max_n_steps"] == 150
    assert [p["tracing"]["n_steps"] for p in data["previous"]] == [100]
    with open(outdir / data["run_record"], encoding="utf-8") as f:
        run = json.load(f)
    assert run["pipeline"] == "continue"
    assert run["params"]["extra_steps"] == 50
    assert (outdir / "summary.csv").is_file()
