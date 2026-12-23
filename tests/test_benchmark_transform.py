"""BM-07 runs and reports every stage; its absolute gate is judged by ``compare``; the generated
modules are real code the transformer rewrites; a module with nothing to start early is not
parsed."""
import ast

from tests.benchmarks.runtime import bm07_transform as bm07
from motif_ai.runtime.analysis import analyse_source
from motif_ai.runtime.transform import transform_source


def test_quick_run_reports_every_stage_and_gates_the_2000_line_module():
    result = bm07.run(reps=2, quick=True)
    assert result["benchmark"] == "BM-07"
    summary = result["summary"]
    for size in bm07.SIZES:
        for stage in ("compile", "analyse", "transform", "transform+compile", "cache load"):
            assert f"BM-07 {stage} {size} lines p50" in summary
    gated = {n: e for n, e in summary.items() if e["gate"] == "max"}
    assert list(gated) == ["BM-07 transform+compile 2000 lines p50"]
    assert gated["BM-07 transform+compile 2000 lines p50"]["limit"] == 50.0
    assert summary["BM-07 cache load 2000 lines p50"]["value"] < summary[
        "BM-07 transform+compile 2000 lines p50"]["value"]


def test_generated_modules_are_the_size_asked_for_and_are_rewritten():
    for size in bm07.SIZES:
        source = bm07.make_module(size)
        assert abs(source.count("\n") - size) < 40
        ast.parse(source)
    result = transform_source(bm07.make_module(200), "m.py")
    assert result.changed and result.issued > 5
    result.compile()


def test_a_module_with_no_call_that_could_start_early_is_not_parsed():
    result = transform_source("def f(:\n    pass\n", "m.py")        # would not parse
    assert not result.changed and result.tree is None and result.error == ""
    assert transform_source("x = 1\n", "m.py").tree is None


def test_analysing_twice_gives_the_same_report():
    source = bm07.make_module(200)
    first, second = analyse_source(source), analyse_source(source)
    assert first.totals() == second.totals()
    assert [s.to_dict() for s in first.sites()] == [s.to_dict() for s in second.sites()]
