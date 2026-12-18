"""Count the branches in a vessel tree.

The tracing loop's ``branches_started`` counts every branch start. A branch
whose first step fails is restarted: it leaves the tree but stays in that
count. These helpers count what is left in the tree.

Only plain lists and dicts are used, so a checkpoint's ``tree.json`` can be
summarized without SimpleITK or VTK.
"""

from __future__ import annotations

from typing import Optional, Sequence

# SimVascular .pth/.ctgr files are written only for branches with at least
# this many tracing steps.
STUB_STEPS = 3


def tracing_step_ids(branches: Sequence[Sequence[int]], b_idx: int) -> list:
    """Step ids traced on branch ``b_idx``.

    Branch 0 starts at the root step. Every other branch starts with its
    connector, a step that belongs to the parent branch.
    """
    ids = list(branches[b_idx])
    return ids if b_idx == 0 else ids[1:]


def summarize_branches(branches: Sequence[Sequence[int]],
                       steps: Optional[Sequence[dict]] = None,
                       pending_step: Optional[int] = None,
                       branches_started: Optional[int] = None,
                       stub_steps: int = STUB_STEPS) -> dict:
    """Count branches by how many steps were traced on them.

    Args:
        branches: ``VesselTree.branches``.
        steps: ``VesselTree.steps``. Used to count branches started from an
            initialization seed.
        pending_step: step id that is queued but not traced yet (the loop's
            ``i``). When tracing stops on a cap, the last branch can hold only
            this step.
        branches_started: the loop's counter. The difference to the number
            of branches in the tree is the number of restarted branches.
        stub_steps: kept branches with fewer traced steps than this are
            counted as stubs.

    Returns a dict that is safe to write to JSON.
    """
    lengths = []
    kept = stubs = empty = untraced = seeds = 0
    for b_idx in range(len(branches)):
        ids = tracing_step_ids(branches, b_idx)
        traced = [s for s in ids if s != pending_step]
        n = len(traced)
        lengths.append(n)
        if n == 0:
            if ids:
                untraced += 1
            else:
                empty += 1
            continue
        kept += 1
        if n < stub_steps:
            stubs += 1
        if b_idx == 0:
            seeds += 1
        elif steps is not None and 0 <= ids[0] < len(steps):
            if steps[ids[0]].get("init_seed"):
                seeds += 1

    summary = {
        "branches_in_tree": len(branches),
        "branches_kept": kept,
        "stub_branches": stubs,
        "stub_steps": int(stub_steps),
        "empty_branches": empty,
        "untraced_branches": untraced,
        "seed_branches": seeds,
        "branches_started": None,
        "restarted_branches": None,
        "steps_per_branch": lengths,
    }
    if branches_started is not None:
        summary["branches_started"] = int(branches_started)
        summary["restarted_branches"] = max(
            0, int(branches_started) - len(branches))
    return summary


def format_branch_summary(summary: dict) -> str:
    """One line for logs, e.g. ``40 branches kept (6 with < 3 steps), ...``."""
    parts = [f"{summary['branches_kept']} branches kept "
             f"({summary['stub_branches']} with < {summary['stub_steps']} steps)"]
    if summary.get("branches_started") is not None:
        parts.append(f"{summary['branches_started']} started")
        parts.append(f"{summary['restarted_branches']} restarted")
    if summary.get("untraced_branches"):
        parts.append(f"{summary['untraced_branches']} not traced yet")
    if summary.get("empty_branches"):
        parts.append(f"{summary['empty_branches']} empty")
    return ", ".join(parts)
