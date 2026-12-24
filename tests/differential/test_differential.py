"""T-INF-DIFF (FR-INF-02/03, FR-INF-06): for generated programs, the runtime run equals the
sequential run: returned values, each agent's calls in order, memory histories, effect order,
and the op sequence by ``issue_seq``.  After an injected failure: the same exception, the same
calls and effects up to it, and nothing the program would not have reached except what was
already running (spec 9.5).

``MOTIF_DIFF_EXAMPLES`` sets how many programs (default 60; CI uses 500).
``MOTIF_DIFF_DERANDOMIZE=1`` makes the run reproducible; ``MOTIF_DIFF_NO_SHRINK=1`` skips
shrinking a failure (used to check that the suite catches a deliberately broken runtime)."""
import os

import pytest
from hypothesis import HealthCheck, Phase, given, settings

from .diff_harness import differences
from .diff_programs import loop_programs, programs

pytestmark = pytest.mark.differential

EXAMPLES = int(os.environ.get("MOTIF_DIFF_EXAMPLES", "60"))
SETTINGS = settings(max_examples=EXAMPLES, deadline=None, database=None,
                    derandomize=os.environ.get("MOTIF_DIFF_DERANDOMIZE") == "1",
                    phases=([Phase.generate] if os.environ.get("MOTIF_DIFF_NO_SHRINK") == "1"
                            else list(Phase)),
                    suppress_health_check=list(HealthCheck))


@SETTINGS
@given(programs(fail=False))
def test_runtime_equals_sequential(program):
    found = differences(program)
    assert not found, "\n".join(found) + "\n--- program ---\n" + program.source


@SETTINGS
@given(programs(fail=True))
def test_failures_follow_the_fail_fast_rules(program):
    found = differences(program)
    assert not found, "\n".join(found) + "\n--- program ---\n" + program.source


@SETTINGS
@given(loop_programs(fail=False))
def test_loops_equal_sequential(program):
    found = differences(program)
    assert not found, "\n".join(found) + "\n--- program ---\n" + program.source


@SETTINGS
@given(loop_programs(fail=True))
def test_a_failing_iteration_follows_the_fail_fast_rules(program):
    found = differences(program)
    assert not found, "\n".join(found) + "\n--- program ---\n" + program.source
