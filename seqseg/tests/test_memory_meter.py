"""MEASURE_MEMORY: the peak memory of the tracing loop alone, not of what ran before it."""
import json
import os
import time

import numpy as np

from seqseg.config_models import AlgorithmConfig
from seqseg.modules.assembly import create_step_dict
from seqseg.modules.memory_meter import PeakMemory
from seqseg.modules.tracing import TracingContext, trace_centerline_from_context
from seqseg.pipeline.directories import create_case_directories
from seqseg.tests.test_write_probabilities import _tube


def _hold(n_bytes, seconds):
    a = np.ones(n_bytes // 8)                    # touched, so resident
    time.sleep(seconds)
    return float(a[0])


def test_peak_inside_the_block():
    with PeakMemory() as m:
        _hold(400_000_000, 1.2)
    assert m.result["peak_above_start_gb"] > 0.3


def test_earlier_peak_is_not_counted():
    _hold(800_000_000, 0.1)                      # like the sweep centerline: large, before the block, then freed
    with PeakMemory() as m:
        _hold(100_000_000, 1.2)
    r = m.result
    assert not r["exact"]
    assert r["peak_gb"] < r["process_peak_before_gb"]
    assert r["peak_above_start_gb"] < 0.4


def test_trace_writes_memory_record(tmp_path):
    out = str(tmp_path) + "/case/"
    create_case_directories(out, False)
    img = _tube()
    cfg = AlgorithmConfig.from_name("global_aorta").as_dict()
    cfg.update(SEGMENTATION=True, PREVENT_RETRACE=False, DEBUG=False, ANIMATION=False, MEASURE_MEMORY=True)
    s0 = create_step_dict(np.array([20., 20., 10.]), 4.0, np.array([20., 20., 14.]), 4.0, 0)
    s0["connection"] = [0, 0]
    ctx = TracingContext(output_folder=out, image_file=img, case="c", model_folder="/unused", fold="all",
                         potential_branches=[s0], max_step_size=10, max_n_branches=3, max_n_steps_per_branch=10,
                         global_config=cfg, unit="mm", seg_file=img, write_samples=False)
    trace_centerline_from_context(ctx)
    rows = json.load(open(os.path.join(out, "memory_trace.json")))
    assert len(rows) == 1 and rows[0]["peak_gb"] > 0 and rows[0]["n_steps_predicted"] > 0
    assert rows[0]["resumed"] is False
