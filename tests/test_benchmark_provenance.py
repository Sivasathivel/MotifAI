"""BM-06 runs, reports every metric, and its absolute gate is judged by ``compare``."""
from tests.benchmarks.runtime import bm06_provenance as bm06
from tests.benchmarks.runtime.compare import judge
from motif_ai.core import provenance_sink


def test_quick_run_reports_every_cost_and_leaves_no_recorder_installed():
    result = bm06.run(reps=2, quick=True)
    assert result["benchmark"] == "BM-06"
    summary = result["summary"]
    for op in bm06.OPERATIONS:
        for capture in ("refs", "full"):
            assert f"BM-06 {op} short {capture} cost p50" in summary
        assert f"BM-06 {op} short full warm p50" in summary
    gate = summary["BM-06 send_50ms short full cost p50"]
    assert gate["gate"] == "max" and gate["limit"] == 0.5 and gate["unit"] == "ms"
    gated = [n for n, e in summary.items() if e["gate"] == "max"]
    assert gated == ["BM-06 send_50ms short full cost p50"]       # the instant-model row is only reported
    for name, variant in result["variants"].items():
        if name != "cost_per_rep":
            assert variant["recorder"]["dropped"] == 0 and variant["recorder"]["failed_records"] == 0
            assert len(variant["warm_p50_ms_per_rep"]) == 2
    assert provenance_sink.current_sink() is None


def test_compare_judges_an_absolute_limit_whatever_the_baseline_holds():
    entry = {"value": 0.7, "unit": "ms", "gate": "max", "limit": 0.5}
    regressions, notes = judge({"summary": {}}, {"summary": {"m": entry}}, 10, 20)
    assert regressions and "limit 0.500" in regressions[0] and not notes
    regressions, notes = judge({"summary": {}}, {"summary": {"m": dict(entry, value=0.2)}}, 10, 20)
    assert not regressions and notes
