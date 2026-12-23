"""FR-SCH-03/04, FR-RES-04: CPU permits for the CPU part of a turn (core/cpu_permits.py)."""
from __future__ import annotations

import threading
import time

import pytest

from motif_ai.core.agent_memory import AgentMemory
from motif_ai.core.cpu_permits import configure_cpu_permits, cpu_permit, cpu_permit_settings
from motif_ai.core.llm import CustomLLM
from motif_ai.core.nodes import AgentNode
from motif_ai.core.workflow import MemoryConfig, Workflow
from motif_ai.core.agent_memory import MaintenanceConfig


@pytest.fixture(autouse=True)
def _off():
    configure_cpu_permits(None)
    yield
    configure_cpu_permits(None)


def _threads(fn, count):
    barrier = threading.Barrier(count)
    errors = []

    def body(i):
        barrier.wait()
        try:
            fn(i)
        except Exception as exc:                        # noqa: BLE001
            errors.append(exc)
    ts = [threading.Thread(target=body, args=(i,)) for i in range(count)]
    [t.start() for t in ts]
    [t.join(60) for t in ts]
    assert not errors, errors


def test_unlimited_by_default_and_a_limit_caps_concurrent_holders():
    now, peak, lock = [0], [0], threading.Lock()

    def work(_):
        with cpu_permit():
            with lock:
                now[0] += 1
                peak[0] = max(peak[0], now[0])
            time.sleep(0.02)
            with lock:
                now[0] -= 1
    _threads(work, 12)
    assert peak[0] == 12
    configure_cpu_permits(3)
    peak[0] = 0
    _threads(work, 12)
    assert peak[0] == 3 and cpu_permit_settings() == {"count": 3, "in_use": 0, "peak": 3}


def test_permits_balance_after_failures_with_64_threads():
    """T-SCH-03: a counter audit after exceptions inside the permit."""
    configure_cpu_permits(4)

    def work(i):
        try:
            with cpu_permit():
                if i % 3 == 0:
                    raise RuntimeError("boom")
                time.sleep(0.001)
        except RuntimeError:
            pass
    _threads(work, 64)
    assert cpu_permit_settings()["in_use"] == 0 and cpu_permit_settings()["peak"] <= 4


def test_a_holder_starting_more_work_does_not_wait_for_a_second_permit():
    """With one permit, nested work inside a holder must not deadlock (FR-SCH-04)."""
    configure_cpu_permits(1)
    done = []

    def work():
        with cpu_permit():
            with cpu_permit():                          # same thread of control: no second permit
                done.append(1)
    t = threading.Thread(target=work)
    t.start()
    t.join(5)
    assert done == [1] and not t.is_alive()
    assert cpu_permit_settings()["in_use"] == 0


def test_waiters_are_served_first_come_first_served():
    configure_cpu_permits(1)
    order, gate = [], threading.Event()
    holder_in = threading.Event()

    def holder():
        with cpu_permit():
            holder_in.set()
            gate.wait(10)

    def waiter(i):
        with cpu_permit():
            order.append(i)
    h = threading.Thread(target=holder)
    h.start()
    holder_in.wait(10)
    ts = []
    for i in range(5):
        t = threading.Thread(target=waiter, args=(i,))
        t.start()
        ts.append(t)
        pool = __import__("motif_ai.core.cpu_permits", fromlist=["_permits"])._permits
        end = time.monotonic() + 5
        while len(pool._waiters) < i + 1 and time.monotonic() < end:
            time.sleep(0.001)
    gate.set()
    [t.join(10) for t in ts + [h]]
    assert order == [0, 1, 2, 3, 4]


def test_bad_counts_are_refused():
    for bad in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            configure_cpu_permits(bad)


# ---- the permit sits where the spec puts it: inside the memory's prepare, after the wait ----

def _memory_workflow(agents, mode="sync"):
    config = MemoryConfig(durable=False, maintenance=MaintenanceConfig(enabled=False),
                          retrieval_mode=mode)
    wf = Workflow("cpu", memory=config)
    for name in agents:
        AgentNode(wf, name, role="r", llm=CustomLLM(lambda p, **kw: "ok"))
    return wf


def test_concurrent_prepares_never_exceed_the_permits():
    configure_cpu_permits(2)
    names = [f"A{i}" for i in range(8)]
    wf = _memory_workflow(names)
    now, peak, lock = [0], [0], threading.Lock()
    for name in names:
        memory = wf.agent_states[name].memory
        original = memory._prepare

        def counted(*a, _orig=original, **k):
            with lock:
                now[0] += 1
                peak[0] = max(peak[0], now[0])
            try:
                time.sleep(0.01)
                return _orig(*a, **k)
            finally:
                with lock:
                    now[0] -= 1
        memory._prepare = counted
    _threads(lambda i: [wf.send(names[i], f"q{n}") for n in range(3)], 8)
    assert peak[0] <= 2 and cpu_permit_settings()["in_use"] == 0
    wf.close_sync()


def test_the_permit_is_not_held_while_waiting_for_a_pending_state_block():
    """FR-SCH-04: an agent waiting for its previous reply's block must not hold the only permit."""
    configure_cpu_permits(1)
    wf = _memory_workflow(["slow", "quick"])
    blocked, release = threading.Event(), threading.Event()
    slow = wf.agent_states["slow"].memory
    slow.wait_pending = lambda timeout=None: (blocked.set(), release.wait(10))[1]
    first = threading.Thread(target=wf.send, args=("slow", "waits for its block"))
    first.start()
    assert blocked.wait(10)
    started = time.monotonic()
    assert wf.send("quick", "must not be held up").content == "ok"
    assert time.monotonic() - started < 5
    release.set()
    first.join(10)
    assert cpu_permit_settings()["in_use"] == 0
    wf.close_sync()


def test_the_lagged_search_takes_its_own_permit_and_nothing_is_left_held():
    configure_cpu_permits(1)
    wf = _memory_workflow(["A"], mode="lagged")
    for i in range(6):
        wf.send("A", f"turn {i}: what do we know about tariffs?")
    wf.agent_states["A"].memory.wait_pending()
    wf.close_sync()
    time.sleep(0.2)
    assert cpu_permit_settings()["in_use"] == 0


def test_abandoning_a_queued_waiter_removes_it():
    from motif_ai.core.cpu_permits import _Permits, _Waiter
    permits = _Permits(1)
    permits.acquire()
    waiter = _Waiter()
    permits._waiters.append(waiter)
    permits._abandon(waiter)
    assert not permits._waiters and permits.in_use() == 1


def test_a_granted_waiter_that_gives_up_passes_its_permit_on():
    from motif_ai.core.cpu_permits import _Permits, _Waiter
    permits = _Permits(1)
    permits.acquire()
    first, second = _Waiter(), _Waiter()
    permits._waiters.extend([first, second])
    permits.release()                               # first is granted the permit
    assert first.granted and permits.in_use() == 1
    permits._abandon(first)
    assert second.granted and permits.in_use() == 1
    permits.release()
    assert permits.in_use() == 0


def test_an_interrupted_wait_gives_the_place_up(monkeypatch):
    from motif_ai.core.cpu_permits import _Permits
    permits = _Permits(1)
    permits.acquire()
    errors = []

    def waiting():
        try:
            permits.acquire()
        except KeyboardInterrupt:
            errors.append("interrupted")

    import threading as _t
    import time as _time
    original = __import__("threading").Event.wait

    def boom(self, timeout=None):
        if permits._waiters and self is permits._waiters[0].event:
            raise KeyboardInterrupt
        return original(self, timeout)

    monkeypatch.setattr("threading.Event.wait", boom)
    thread = _t.Thread(target=waiting)
    thread.start()
    thread.join(2)
    monkeypatch.undo()
    assert errors == ["interrupted"] and not permits._waiters and permits.in_use() == 1
