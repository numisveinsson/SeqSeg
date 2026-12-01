"""Wall time per stage of a trace (``--time_log``, config ``TIME_LOG``).

:class:`StepTimer` splits the trace wall time into stages with laps: each
``lap(stage)`` adds the time since the previous lap to ``stage``. The laps sit
at the stage boundaries of a step in ``tracing.py``, and one at the top of the
loop collects everything between steps (failed-step handling, branch ends,
assembly flushes). The stages add up to the trace wall time.

``timing.json`` (in the case folder) gives seconds and lap counts per stage,
the wall time and the number of steps. Disabled, every call is a no-op.
"""
from __future__ import annotations

import json
import os
import time
from typing import Optional


class StepTimer:
    def __init__(self, path: Optional[str] = None, enabled: bool = True):
        self.path = path
        self.enabled = bool(enabled)
        self.seconds: dict = {}
        self.counts: dict = {}
        self.t_start = self._last = time.perf_counter()

    def lap(self, stage: str) -> float:
        """Add the time since the last lap to ``stage``; returns it."""
        if not self.enabled:
            return 0.0
        now = time.perf_counter()
        dt = now - self._last
        self._last = now
        self.seconds[stage] = self.seconds.get(stage, 0.0) + dt
        self.counts[stage] = self.counts.get(stage, 0) + 1
        return dt

    def split(self, stage: str, part: str, seconds: float) -> None:
        """Move ``seconds`` of ``stage`` into ``part`` (e.g. the network time
        inside a prediction)."""
        if not self.enabled or seconds <= 0:
            return
        seconds = min(seconds, self.seconds.get(stage, 0.0))
        self.seconds[stage] = self.seconds.get(stage, 0.0) - seconds
        self.seconds[part] = self.seconds.get(part, 0.0) + seconds
        self.counts[part] = self.counts.get(part, 0) + 1

    def report(self, **extra) -> dict:
        wall = time.perf_counter() - self.t_start
        stages = {k: {"s": round(v, 3), "n": self.counts.get(k, 0),
                      "pct": round(100 * v / wall, 1) if wall > 0 else 0.0}
                  for k, v in sorted(self.seconds.items(), key=lambda kv: -kv[1])}
        return {"wall_s": round(wall, 3), "stages": stages, **extra}

    def write(self, **extra) -> Optional[dict]:
        if not self.enabled or not self.path:
            return None
        rep = self.report(**extra)
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path, "w") as f:
            json.dump(rep, f, indent=2)
        return rep


def trace_timer(output_folder: str, global_config) -> StepTimer:
    """The timer of a trace: writes ``{output_folder}/timing.json`` when the
    config sets ``TIME_LOG``."""
    enabled = bool(global_config.get("TIME_LOG", False)) if hasattr(global_config, "get") else False
    return StepTimer(os.path.join(output_folder, "timing.json"), enabled=enabled)
