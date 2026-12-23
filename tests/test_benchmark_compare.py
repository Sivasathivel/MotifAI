"""The benchmark comparison refuses results taken under different slots or threads."""
from tests.benchmarks.runtime.compare import comparable


def _result(vector=None, threads=None, tuning=True):
    meta = {"machine": "arm64", "python": "3.13", "resources": {"cpu_eff": 8, "memory_bytes": 1}}
    if tuning:
        meta["tuning"] = {"vector_search": vector or {"slots": None, "wait": False},
                          "embedder_threads": threads}
    return {"benchmark": "BM-04", "metadata": meta}


def test_same_tuning_is_comparable():
    assert comparable(_result(), _result()) == []


def test_different_slots_or_threads_are_not():
    assert any("vector_search" in p for p in comparable(_result(), _result({"slots": 2, "wait": True})))
    assert any("embedder_threads" in p for p in comparable(_result(), _result(threads=3)))


def test_a_result_without_the_record_is_not_held_against_the_other():
    assert comparable(_result(tuning=False), _result(vector={"slots": 2, "wait": True})) == []
