"""Count the branches of finished or stopped SeqSeg traces.

Reads ``checkpoint/manifest.json`` and ``checkpoint/tree.json`` from each
case folder, and ``out.txt`` if it is there. Needs only numpy.

Counts per case:

- branches kept (at least one traced step), stubs (fewer than 3 steps),
  and branches holding only the step queued when tracing stopped
- branch starts, and how many were restarted after their first step failed
- branches that follow an earlier branch (likely duplicates): at least half
  of their traced steps lie on an earlier branch's centerline, using the
  retrace rule (closer than 0.75 of that step's radius, tangent within 35
  degrees of it or its opposite)
- from ``out.txt``: restarts, empty retraces that were discarded,
  bifurcations skipped as retraces, loop and retrace stops

Example:
    python -m seqseg.scripts.branch_stats out/3d_fullres_S-006 out/3d_fullres_S-008
    python -m seqseg.scripts.branch_stats out/3d_fullres_* --json branches.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Optional

import numpy as np

from seqseg.modules.branch_stats import (STUB_STEPS, summarize_branches,
                                         tracing_step_ids)

# Lines that tracing.py prints to out.txt.
LOG_EVENTS = {
    "restarted_first_step_failed": "Branch length is 1 or 0, so restarting",
    "discarded_empty_retrace": "Retrace on first step, discarding branch",
    "skipped_retrace_bifurcations": "Skipping bifurcation that retraces",
    "retrace_stops": "Retracing a committed centerline, stop here",
    "loop_stops": "Closing a loop, keeping this branch",
    "bifurcations": "BIFURCATION",
}


def _decode(value):
    if isinstance(value, dict):
        if "__ndarray__" in value:
            return np.asarray(value["__ndarray__"], dtype=float)
        return {k: _decode(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_decode(v) for v in value]
    return value


def _checkpoint_dir(path: str) -> str:
    if os.path.isfile(os.path.join(path, "manifest.json")):
        return path
    return os.path.join(path, "checkpoint")


def load_tree(path: str):
    """``(manifest, branches, steps)`` from a case or checkpoint folder."""
    ckpt = _checkpoint_dir(path)
    with open(os.path.join(ckpt, "manifest.json"), encoding="utf-8") as f:
        manifest = json.load(f)
    with open(os.path.join(ckpt, "tree.json"), encoding="utf-8") as f:
        tree = json.load(f)
    keep = ("point", "tangent", "radius", "init_seed")
    objects = [{k: _decode(o.get(k)) for k in keep} for o in tree["objects"]]
    steps = [objects[k] for k in tree["steps"]]
    return manifest, tree["branches"], steps


def pending_step_of(manifest: dict) -> Optional[int]:
    """The queued step id when tracing stopped on a cap, else ``None``."""
    if manifest.get("resume_mode") == "pending_step":
        return int(manifest["i"])
    return None


def _unit(v):
    v = np.asarray(v, dtype=float).ravel()
    n = np.linalg.norm(v)
    return v / n if n > 0 else None


def following_branches(branches, steps, pending_step=None,
                       radius_factor=0.75, align_deg=35.0,
                       birth_ignore_factor=1.0, min_fraction=0.5):
    """Branches whose traced steps mostly lie on an earlier branch.

    Returns a list of ``(branch, earlier_branch, fraction)``. Each step is
    compared with the traced steps of every earlier branch. As in the
    tracing's retrace check, parent steps within ``birth_ignore_factor``
    connector radii of the connector are skipped, so a branch that leaves
    the parent at a small angle is not flagged.
    """
    cos_limit = float(np.cos(np.deg2rad(align_deg)))

    def geometry(s):
        step = steps[s]
        tan = step.get("tangent")
        tan = _unit(tan) if tan is not None else None
        if step.get("point") is None or tan is None or not step.get("radius"):
            return None
        return (np.asarray(step["point"], dtype=float).ravel(), tan,
                float(step["radius"]))

    data = []
    for b_idx in range(len(branches)):
        rows = {}
        for s in tracing_step_ids(branches, b_idx):
            if s == pending_step or not 0 <= s < len(steps):
                continue
            g = geometry(s)
            if g is not None:
                rows[s] = g
        data.append(rows)

    found = []
    for b_idx in range(1, len(branches)):
        if not data[b_idx]:
            continue
        pts = np.array([g[0] for g in data[b_idx].values()])
        tans = np.array([g[1] for g in data[b_idx].values()])

        connector = branches[b_idx][0]
        parent = next((o for o, ids in enumerate(branches)
                       if o != b_idx and connector in ids), None)
        birth = geometry(connector) if 0 <= connector < len(steps) else None

        best = (None, 0.0)
        for other in range(b_idx):
            rows = data[other]
            if other == parent and birth is not None:
                limit = birth_ignore_factor * birth[2]
                rows = {s: g for s, g in rows.items()
                        if np.linalg.norm(g[0] - birth[0]) > limit}
            if not rows:
                continue
            o_pts = np.array([g[0] for g in rows.values()])
            o_tans = np.array([g[1] for g in rows.values()])
            o_rads = np.array([g[2] for g in rows.values()])
            dist = np.linalg.norm(pts[:, None, :] - o_pts[None, :, :], axis=2)
            close = dist < radius_factor * o_rads[None, :]
            aligned = np.abs(tans @ o_tans.T) >= cos_limit
            fraction = float(np.mean(np.any(close & aligned, axis=1)))
            if fraction > best[1]:
                best = (other, fraction)
        if best[0] is not None and best[1] >= min_fraction:
            found.append((b_idx, best[0], round(best[1], 3)))
    return found


def log_counts(case_dir: str) -> Optional[dict]:
    out = os.path.join(case_dir, "out.txt")
    if not os.path.isfile(out):
        return None
    counts = {k: 0 for k in LOG_EVENTS}
    with open(out, encoding="utf-8", errors="replace") as f:
        for line in f:
            for key, text in LOG_EVENTS.items():
                if text in line:
                    counts[key] += 1
    return counts


def case_stats(path: str, stub_steps: int = STUB_STEPS) -> dict:
    manifest, branches, steps = load_tree(path)
    pending = pending_step_of(manifest)
    summary = summarize_branches(
        branches, steps, pending_step=pending,
        branches_started=manifest.get("branches_started"),
        stub_steps=stub_steps)
    follow = following_branches(branches, steps, pending_step=pending)
    case_dir = os.path.dirname(_checkpoint_dir(path).rstrip(os.sep))
    return {
        "case_dir": os.path.abspath(case_dir),
        "stop_reason": manifest.get("stop_reason"),
        "n_steps_taken": manifest.get("n_steps_taken"),
        "max_n_branches": manifest.get("max_n_branches"),
        **summary,
        "following_branches": len(follow),
        "following_detail": [
            {"branch": b, "earlier_branch": o, "fraction": f}
            for b, o, f in follow],
        "log": log_counts(case_dir),
    }


def _row(stats: dict) -> str:
    started = stats["branches_started"]
    return (f"{os.path.basename(stats['case_dir']):<28} "
            f"{str(stats['stop_reason']):<13} "
            f"{stats['branches_kept']:>5} {stats['stub_branches']:>5} "
            f"{stats['following_branches']:>6} "
            f"{'-' if started is None else started:>7} "
            f"{'-' if started is None else stats['restarted_branches']:>9} "
            f"{stats['untraced_branches']:>8} "
            f"{str(stats['max_n_branches']):>5}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Count kept, stub, duplicate and restarted branches "
                    "from SeqSeg checkpoints.")
    parser.add_argument("cases", nargs="+",
                        help="case output folders (with checkpoint/) "
                             "or checkpoint folders")
    parser.add_argument("--stub-steps", type=int, default=STUB_STEPS,
                        help="kept branches with fewer steps are stubs "
                             f"(default {STUB_STEPS})")
    parser.add_argument("--json", help="write all counts to this file")
    args = parser.parse_args(argv)

    rows, failed = [], 0
    print(f"{'case':<28} {'stop':<13} {'kept':>5} {'stubs':>5} "
          f"{'follow':>6} {'started':>7} {'restarted':>9} {'untraced':>8} "
          f"{'cap':>5}")
    for path in args.cases:
        try:
            stats = case_stats(path, stub_steps=args.stub_steps)
        except (OSError, KeyError, ValueError) as e:
            print(f"{path}: no readable checkpoint ({e})", file=sys.stderr)
            failed += 1
            continue
        rows.append(stats)
        print(_row(stats))
        if stats["log"]:
            print("    out.txt: " + ", ".join(
                f"{k} {v}" for k, v in stats["log"].items()))

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2)
        print(f"Wrote {args.json}")
    return 1 if failed and not rows else 0


if __name__ == "__main__":
    sys.exit(main())
