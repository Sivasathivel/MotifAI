"""TD-2: tracemalloc is shared by the whole process, so profiling workflows count their use of it."""
import gc
import threading
import tracemalloc

import pytest

from motif_ai.core import workflow as wfmod
from motif_ai.core.llm import CustomLLM
from motif_ai.core.nodes import AgentNode
from motif_ai.core.workflow import Workflow


@pytest.fixture(autouse=True)
def _clean():
    def reset():
        gc.collect()                                  # let workflows of earlier tests release
        wfmod._tracing_users = 0
        wfmod._tracing_started_here = False
        if tracemalloc.is_tracing():
            tracemalloc.stop()
    reset()
    yield
    reset()


def _wf(profiling=True, name="t"):
    wf = Workflow(name, enable_profiling=profiling, memory=None)
    AgentNode(wf, "A", role="r", llm=CustomLLM(lambda p, **kw: "ok"))
    return wf


def test_a_profiling_workflow_starts_tracing_and_stops_it_on_close():
    wf = _wf()
    assert tracemalloc.is_tracing()
    wf.close_sync()
    assert not tracemalloc.is_tracing()


def test_tracing_stays_on_until_the_last_profiling_workflow_closes():
    one, two = _wf(name="one"), _wf(name="two")
    one.close_sync()
    assert tracemalloc.is_tracing()
    one.close_sync()                                  # closing twice must not count twice
    assert tracemalloc.is_tracing()
    assert two.enable_profiling and tracemalloc.is_tracing()   # the other one is unaffected
    two.close_sync()
    assert not tracemalloc.is_tracing()


def test_tracing_the_application_started_is_never_stopped():
    tracemalloc.start()
    wf = _wf()
    wf.close_sync()
    assert tracemalloc.is_tracing()


def test_a_workflow_without_profiling_does_not_touch_tracing():
    tracemalloc.start()
    _wf(profiling=False).close_sync()
    assert tracemalloc.is_tracing()
    tracemalloc.stop()
    _wf(profiling=False).close_sync()
    assert not tracemalloc.is_tracing()


def test_a_workflow_dropped_without_close_releases_its_hold():
    wf = _wf()
    assert wfmod._tracing_users == 1
    del wf
    gc.collect()
    assert wfmod._tracing_users == 0 and not tracemalloc.is_tracing()


def test_a_finalizer_that_finds_the_lock_taken_does_not_wait_for_it():
    """A collection can start inside the lock, on the thread holding it: the release is queued
    and carried out by the holder, never waited for (that would deadlock)."""
    hold = wfmod._TracingHold()
    state = hold._state
    done = threading.Event()

    def finalizer():
        wfmod._release_tracing(state)
        done.set()

    with wfmod._tracing_lock:                    # this thread holds the lock, as a collection would find it
        worker = threading.Thread(target=finalizer, daemon=True)
        worker.start()
        assert done.wait(2), "the release waited for the lock"
        assert wfmod._tracing_users == 1         # not yet applied
    wfmod._settle_deferred()
    assert wfmod._tracing_users == 0 and not tracemalloc.is_tracing()
