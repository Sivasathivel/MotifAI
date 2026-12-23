"""BM-08 runs, reports every metric, and checks that concurrent rounds equal sequential ones."""

from tests.benchmarks.runtime import bm08_episode_rounds as bm08
from motif_ai.core.episode import episode_concurrency


def test_quick_run_reports_identical_results_and_leaves_the_setting_off():
    result = bm08.run(reps=1, quick=True)
    assert result["benchmark"] == "BM-08"
    names = result["summary"]
    for layout in ("separate", "shared"):
        for n in (3, 8):
            assert names[f"BM-08 {layout} N={n} identical results"]["value"] == 1.0
            assert f"BM-08 {layout} N={n} speed-up" in names
    assert names["BM-08 separate N=8 speed-up"]["value"] > 1.5
    assert episode_concurrency()["enabled"] is False
