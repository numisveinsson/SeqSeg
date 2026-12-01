"""Peak memory of one block of code (the tracing loop: prediction and assembly), not of the whole process.

The process high-water mark (VmHWM on Linux, ru_maxrss on macOS) also counts what ran before the block, such as the
sweep centerline. So the meter reads the high-water mark at the start and the end of the block, and samples the
current resident size in a thread meanwhile:

* the high-water mark rose inside the block: the block's peak is the new high-water mark, exactly;
* it did not: the block stayed below the earlier peak, and its peak is the largest sample (``exact`` False).

GPU memory (CUDA only) is torch's own peak, reset at the start of the block. Nothing else in the process is changed.
"""
import json
import os
import resource
import subprocess
import sys
import threading
import time

LINUX = sys.platform.startswith("linux")


def _status_kb(key):
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(key + ":"):
                return int(line.split()[1])
    return 0


def rss_bytes():
    """Current resident size."""
    if LINUX:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True, text=True).stdout
    return int(out.strip() or 0) * 1024


def high_water_bytes():
    """Largest resident size of the process so far."""
    if LINUX:
        return _status_kb("VmHWM") * 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss          # bytes on macOS


def _cuda():
    try:
        import torch
        return torch if torch.cuda.is_available() else None
    except Exception:
        return None


class PeakMemory:
    """``with PeakMemory() as m: ...``; then ``m.result`` (a dict, sizes in GB)."""

    def __init__(self, interval=None):
        self.interval = interval or (0.05 if LINUX else 0.5)
        self.result = None

    def _sample(self):
        while not self._stop.wait(self.interval):
            try:
                self._max = max(self._max, rss_bytes())
            except Exception:
                pass

    def __enter__(self):
        self._t = time.time()
        self._hwm0 = high_water_bytes()
        self._rss0 = self._max = rss_bytes()
        self._torch = _cuda()
        if self._torch:
            self._torch.cuda.reset_peak_memory_stats()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        rss1, hwm1 = rss_bytes(), high_water_bytes()
        self._max = max(self._max, rss1)
        exact = hwm1 > self._hwm0
        peak = hwm1 if exact else self._max
        g = 1e9
        self.result = {"rss_start_gb": self._rss0 / g, "rss_end_gb": rss1 / g, "peak_gb": peak / g,
                       "peak_above_start_gb": (peak - self._rss0) / g, "exact": bool(exact),
                       "process_peak_before_gb": self._hwm0 / g, "wall_min": (time.time() - self._t) / 60}
        if self._torch:
            t = self._torch.cuda
            self.result.update(gpu_peak_allocated_gb=t.max_memory_allocated() / g,
                               gpu_peak_reserved_gb=t.max_memory_reserved() / g)
        return False


def append_record(path, record):
    """Add one record (one tracing call, e.g. one chunk) to a JSON list."""
    rows = []
    if os.path.exists(path):
        with open(path) as f:
            rows = json.load(f)
    rows.append(record)
    with open(path, "w") as f:
        json.dump(rows, f, indent=1)
