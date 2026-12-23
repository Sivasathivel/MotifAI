"""The differential harness itself (plain against plain until the runtime exists, M3)."""
import os

import pytest

from .harness import assert_equivalent, compare, run_program

PROGRAM = os.path.join(os.path.dirname(__file__), "programs", "two_agents.py")


def test_a_program_is_equivalent_to_itself():
    assert_equivalent(PROGRAM, modes=("plain", "plain"))


def test_the_run_records_per_agent_calls_and_the_printed_result():
    run = run_program(PROGRAM, "plain")
    assert run.returncode == 0
    prompts = [c["prompt"] for c in run.calls["Analyst"]]
    assert len(prompts) == 2
    assert prompts[0].endswith("first question")
    assert prompts[1].startswith(prompts[0])          # the second call carries the first
    assert prompts[1].endswith("-> follow up")
    assert len(run.calls["Writer"]) == 1
    assert set(run.result) == {"first", "second", "third"}


def test_a_difference_in_calls_or_result_is_reported():
    a = run_program(PROGRAM, "plain")
    b = run_program(PROGRAM, "plain")
    b.calls["Writer"].append({"prompt": "extra", "reply": "x"})
    b.result = {"first": "changed"}
    problems = compare(a, b)
    assert any("printed result differs" in p for p in problems)
    assert any("Writer" in p for p in problems)


def test_unknown_mode_is_refused():
    with pytest.raises(ValueError):
        run_program(PROGRAM, "turbo")


def test_the_cli_launch_matches_plain_python():
    """Until the runtime overlaps anything, running through motif-ai must not change a thing."""
    assert_equivalent(PROGRAM, modes=("plain", "runtime"))


def test_the_runtime_gives_the_same_calls_and_result_as_plain_python():     # M4b
    assert_equivalent(PROGRAM, modes=("plain", "runtime"))
