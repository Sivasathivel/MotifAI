"""Shared test setup."""

import time

import pytest

_REFERENCE_SECONDS = 0.035   # this workload on the development machine (Apple silicon, Python 3.13)


def _workload() -> float:
    start = time.perf_counter()
    total = 0
    for i in range(300000):
        total += len(str(i))
    table = {}
    for i in range(100000):
        table[str(i)] = i
    return time.perf_counter() - start


@pytest.fixture(scope="session")
def slowdown() -> float:
    """How many times slower than the development machine this machine is (never below 1).

    A test with a time limit multiplies it by this, so a slow CI runner does not fail a test
    that a faster machine passes.  A real regression is many times slower and still fails."""
    return max(1.0, min(_workload() for _ in range(5)) / _REFERENCE_SECONDS)


@pytest.fixture(autouse=True)
def memory_data_dir(tmp_path, monkeypatch):
    """Durable memory goes to a folder of the test, never to the user's data directory."""
    monkeypatch.setenv("MOTIF_AI_DATA_DIR", str(tmp_path / "motif-data"))


@pytest.fixture(autouse=True)
def _no_last_returned_op():
    """The op that last returned to the main thread belongs to one test, not the next."""
    from motif_ai.core import provenance_sink
    provenance_sink._last_done.set("")
    yield
    provenance_sink._last_done.set("")
