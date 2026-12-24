"""BM-05 reports coverage and the customer-ops speed-up; both floors are judged by ``compare``;
the program it measures is rewritten into an overlapping loop and gives identical results."""
import json

from tests.benchmarks.runtime import bm05_inference as bm05
from tests.benchmarks.runtime import compare
from motif_ai.runtime.transform import transform_source


def test_quick_run_reports_both_parts_and_gates_the_floors():
    result = bm05.run(reps=2, quick=True)
    assert result["benchmark"] == "BM-05"
    summary = result["summary"]
    gated = {n: e for n, e in summary.items() if e["gate"] == "min"}
    assert set(gated) == {"BM-05 coverage examples % overlapped",
                          "BM-05 customer-ops cases=4 speed-up"}
    assert gated["BM-05 customer-ops cases=4 speed-up"]["limit"] == bm05.SPEEDUP_FLOOR
    assert gated["BM-05 coverage examples % overlapped"]["limit"] == bm05.COVERAGE_FLOOR_PERCENT
    assert summary["BM-05 customer-ops cases=4 identical results"]["value"] == 1.0
    assert summary["BM-05 customer-ops cases=4 speed-up"]["value"] > 1.2
    assert summary["BM-05 coverage examples % overlapped"]["value"] >= bm05.COVERAGE_FLOOR_PERCENT


def test_the_measured_program_becomes_one_overlapping_loop():
    result = transform_source(bm05.PROGRAM, "bm05.py")
    assert result.loops == 1 and not result.loop_errors


def test_a_floor_is_a_regression_when_the_value_is_below_it():
    entry = {"value": 1.2, "unit": "x", "gate": "min", "limit": 1.5}
    new = {"summary": {"BM-05 speed-up": entry}}
    regressions, notes = compare.judge({}, new, 10, 20)
    assert regressions and not notes
    entry["value"] = 1.9
    regressions, notes = compare.judge({}, new, 10, 20)
    assert notes and not regressions
