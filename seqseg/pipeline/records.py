"""Records of what a trace run wrote: ``case.json``, ``summary.csv`` and ``runs/``.

Nothing here changes where the pipelines write their images and meshes. The
pipelines call :meth:`CaseOutputs.record` next to each write. When a case
starts, :meth:`CaseOutputs.start` saves ``{case_dir}/case.json`` with status
``running``; at the end :meth:`CaseOutputs.write` replaces it with status
``done`` and:

* the run parameters (the checkpoint manifest), how many steps were taken,
  why tracing stopped and the branch counts,
* every product written, with its size, as a path relative to ``-outdir``,
* how much disk the case folder takes, by subfolder, and the files in it
  that no product entry names.

A case that crashed or was killed (out of memory, wall time) keeps status
``running``.

:func:`rebuild_summary` then rewrites ``{outdir}/summary.csv`` from every
``case.json`` under ``-outdir``: one row per case. A batch also saves
``{outdir}/runs/{time}_{pid}.json`` with the command line, the SeqSeg version
and commit, and the config. Jobs that share ``-outdir`` each get their own
run file.

All files are written to a temporary name first and then moved into place.
"""

from __future__ import annotations

import csv
import datetime as _dt
import glob
import json
import os
import platform
import subprocess
import sys
from typing import Any, Dict, List, Mapping, Optional

CASE_JSON = "case.json"
SUMMARY_CSV = "summary.csv"
RUNS_DIRNAME = "runs"
SCHEMA_VERSION = 1

SUMMARY_COLUMNS = [
    "case",
    "pipeline",
    "status",
    "n_steps",
    "stop_reason",
    "branches_kept",
    "branches_started",
    "seconds",
    "case_dir_mb",
    "segmentation",
    "surface",
    "centerline",
    "finished_at",
    "case_dir",
]


def _now() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def jsonable(value: Any) -> Any:
    """JSON-safe copy: numpy values become Python values, others ``str``."""
    try:
        import numpy as np
    except ImportError:  # pragma: no cover - numpy is a dependency
        np = None
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if np is not None:
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
    if isinstance(value, Mapping):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [jsonable(v) for v in value]
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    return str(value)


def _write_json_atomic(path: str, data: Any) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(jsonable(data), f, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def path_bytes(path: str) -> Optional[int]:
    """Size of a file, or of everything under a folder; ``None`` if missing."""
    if os.path.isfile(path):
        return os.path.getsize(path)
    if os.path.isdir(path):
        total = 0
        for root, _dirs, files in os.walk(path):
            for name in files:
                try:
                    total += os.path.getsize(os.path.join(root, name))
                except OSError:
                    pass
        return total
    return None


def seqseg_version() -> Optional[str]:
    try:
        from importlib.metadata import version

        return version("seqseg")
    except Exception:  # noqa: BLE001 - not installed as a distribution
        return None


def git_commit() -> Optional[Dict[str, Any]]:
    """Commit of the SeqSeg checkout this code runs from, if it is one."""
    pkg = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        sha = subprocess.run(
            ["git", "-C", pkg, "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", pkg, "status", "--porcelain", "--untracked-files=no"],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout.strip()
    except Exception:  # noqa: BLE001 - no git, or not a checkout
        return None
    return {"commit": sha, "dirty": bool(dirty)} if sha else None


def write_run_record(
    outdir: str,
    pipeline: str,
    params: Mapping[str, Any],
    config: Optional[Mapping[str, Any]] = None,
) -> str:
    """Save ``{outdir}/runs/{time}_{pid}.json``; return its path relative to ``outdir``."""
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    rel = os.path.join(RUNS_DIRNAME, f"{stamp}_{os.getpid()}.json")
    record = {
        "schema_version": SCHEMA_VERSION,
        "pipeline": pipeline,
        "started_at": _now(),
        "seqseg_version": seqseg_version(),
        "git": git_commit(),
        "argv": list(sys.argv),
        "cwd": os.getcwd(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "host": platform.node(),
        "params": dict(params),
        "config": dict(config) if config is not None else None,
    }
    _write_json_atomic(os.path.join(os.fspath(outdir), rel), record)
    return rel


class CaseOutputs:
    """What one case wrote, saved as ``{case_dir}/case.json``.

    ``case_dir`` is the case folder and ``outdir`` the batch ``-outdir``;
    product paths are stored relative to ``outdir``.
    """

    def __init__(
        self,
        case_dir: str,
        outdir: str,
        case: str,
        pipeline: str,
        run_record: Optional[str] = None,
    ) -> None:
        self.case_dir = os.path.abspath(os.fspath(case_dir))
        self.outdir = os.path.abspath(os.fspath(outdir))
        self.case = case
        self.pipeline = pipeline
        self.run_record = run_record
        self.started_at = _now()
        self._t0 = _dt.datetime.now().timestamp()
        self.files: Dict[str, str] = {}
        self.extra: Dict[str, Any] = {}
        self._wrote_running = False

    @property
    def path(self) -> str:
        return os.path.join(self.case_dir, CASE_JSON)

    def record(self, kind: str, path: str) -> str:
        """Note that product ``kind`` is (or will be) at ``path``; return ``path``.

        Call it in the write call, ``WriteImage(img, out.record("x", p))``.
        A later record of the same kind replaces the earlier one.
        """
        self.files[kind] = os.path.abspath(os.fspath(path))
        return path

    def note(self, **fields: Any) -> None:
        """Add top-level fields to ``case.json``."""
        self.extra.update(fields)

    def _rel(self, path: str) -> str:
        try:
            return os.path.relpath(path, self.outdir)
        except ValueError:  # another drive on Windows
            return path

    def _disk(self, listed: set) -> Dict[str, Any]:
        subfolders: Dict[str, int] = {}
        unlisted: List[Dict[str, Any]] = []
        total = 0
        if os.path.isdir(self.case_dir):
            for entry in sorted(os.scandir(self.case_dir), key=lambda e: e.name):
                if entry.name == CASE_JSON or entry.name.endswith(".tmp"):
                    continue
                size = path_bytes(entry.path) or 0
                total += size
                if entry.is_dir():
                    subfolders[entry.name] = size
                elif os.path.abspath(entry.path) not in listed:
                    unlisted.append({"path": entry.name, "bytes": size})
        return {
            "case_dir_bytes": total,
            "subfolders": subfolders,
            "unlisted_files": unlisted,
        }

    def to_dict(
        self,
        status: str,
        tr: Any = None,
        params: Optional[Mapping[str, Any]] = None,
        error: Optional[str] = None,
    ) -> Dict[str, Any]:
        files = {}
        for kind, path in self.files.items():
            files[kind] = {"path": self._rel(path), "bytes": path_bytes(path)}
        listed = set(self.files.values())
        data: Dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "case": self.case,
            "pipeline": self.pipeline,
            "status": status,
            "case_dir": self._rel(self.case_dir),
            "run_record": self.run_record,
            "seqseg_version": seqseg_version(),
            "started_at": self.started_at,
            "finished_at": _now(),
            "seconds": round(_dt.datetime.now().timestamp() - self._t0, 3),
        }
        if error is not None:
            data["error"] = error
        if tr is not None:
            loop_state = getattr(tr, "loop_state", None) or {}
            summary = (loop_state.get("branch_summary")
                       if isinstance(loop_state, Mapping) else None)
            data["tracing"] = {
                "n_steps": getattr(tr, "n_steps_taken", None),
                "stop_reason": getattr(tr, "stop_reason", None),
                "branches": summary,
            }
        if params is not None:
            data["params"] = dict(params)
        data.update(self.extra)
        data["files"] = files
        data["disk"] = self._disk(listed)
        return data

    def start(self) -> None:
        """Save ``case.json`` with status ``running``; never raise."""
        try:
            self.write(status="running")
        except Exception as e:  # noqa: BLE001 - bookkeeping must not fail a case
            print(f"Could not write {CASE_JSON} for {self.case}: {e}")

    def write(
        self,
        status: str = "done",
        tr: Any = None,
        params: Optional[Mapping[str, Any]] = None,
        error: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Save ``case.json``.

        A ``case.json`` left by an earlier run, or by the run a continue
        starts from, is kept under ``previous``, newest last. The ``running``
        record this object wrote itself is replaced, not kept.
        """
        data = self.to_dict(status, tr=tr, params=params, error=error)
        old = read_case_json(self.case_dir)
        if old is not None:
            previous = list(old.pop("previous", []) or [])
            own = (self._wrote_running
                   and old.get("status") == "running"
                   and old.get("started_at") == self.started_at)
            if not own:
                previous.append(old)
            if previous:
                data["previous"] = previous
        _write_json_atomic(self.path, data)
        if status == "running":
            self._wrote_running = True
        return data


def read_case_json(case_dir: str) -> Optional[Dict[str, Any]]:
    path = os.path.join(os.fspath(case_dir), CASE_JSON)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def summary_row(data: Mapping[str, Any]) -> Dict[str, Any]:
    tracing = data.get("tracing") or {}
    branches = tracing.get("branches") or {}
    files = data.get("files") or {}
    disk = data.get("disk") or {}

    def product(kind: str) -> str:
        entry = files.get(kind) or {}
        return entry.get("path") or ""

    size = disk.get("case_dir_bytes")
    return {
        "case": data.get("case", ""),
        "pipeline": data.get("pipeline", ""),
        "status": data.get("status", ""),
        "n_steps": tracing.get("n_steps", ""),
        "stop_reason": tracing.get("stop_reason", ""),
        "branches_kept": branches.get("branches_kept", ""),
        "branches_started": branches.get("branches_started", ""),
        "seconds": data.get("seconds", ""),
        "case_dir_mb": "" if size is None else f"{size / 1e6:.1f}",
        "segmentation": product("segmentation"),
        "surface": product("surface"),
        "centerline": product("centerline"),
        "finished_at": data.get("finished_at", ""),
        "case_dir": data.get("case_dir", ""),
    }


def rebuild_summary(outdir: str) -> Optional[str]:
    """Rewrite ``{outdir}/summary.csv`` from every ``{outdir}/*/case.json``.

    Returns the path, or ``None`` when there is no ``case.json`` yet.
    """
    outdir = os.fspath(outdir)
    rows = []
    for path in sorted(glob.glob(os.path.join(outdir, "*", CASE_JSON))):
        try:
            with open(path, encoding="utf-8") as f:
                rows.append(summary_row(json.load(f)))
        except (OSError, ValueError):
            continue
    if not rows:
        return None
    out = os.path.join(outdir, SUMMARY_CSV)
    tmp = f"{out}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, out)
    return out


def record_case_inputs(
    outputs: Optional[CaseOutputs],
    case_dir: str,
    image_file: Optional[str],
    seg_file: Optional[str] = None,
) -> None:
    """Record the resampled scan (and truth) when they were written to ``case_dir``."""
    if outputs is None:
        return
    root = os.path.abspath(os.fspath(case_dir)) + os.sep
    for kind, path in (("resampled_image", image_file),
                       ("resampled_truth", seg_file)):
        if isinstance(path, (str, os.PathLike)) and os.path.abspath(
                os.fspath(path)).startswith(root):
            outputs.record(kind, path)


def record_trace_logs(outputs: Optional[CaseOutputs], case_dir: str) -> None:
    """Record ``timing.json`` and ``memory_trace.json`` when the trace wrote them."""
    if outputs is None:
        return
    for kind, name in (("timing", "timing.json"),
                       ("memory", "memory_trace.json")):
        path = os.path.join(os.fspath(case_dir), name)
        if os.path.isfile(path):
            outputs.record(kind, path)


def finish_case_record(
    outputs: Optional[CaseOutputs],
    status: str,
    tr: Any = None,
    params: Optional[Mapping[str, Any]] = None,
    error: Optional[str] = None,
) -> None:
    """Save ``case.json`` and refresh ``summary.csv``; never raise.

    A failure here is printed and the trace result is left as it is.
    """
    if outputs is None:
        return
    try:
        outputs.write(status=status, tr=tr, params=params, error=error)
        rebuild_summary(outputs.outdir)
    except Exception as e:  # noqa: BLE001 - bookkeeping must not fail a case
        print(f"Could not write {CASE_JSON} for {outputs.case}: {e}")
