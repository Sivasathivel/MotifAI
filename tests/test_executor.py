"""BUG-1: the SDK's own bounded executors for async offloads (core/executor.py)."""
import asyncio
import contextvars
import threading
import time

import pytest

from motif_ai.core import executor as ex
from motif_ai.core.executor import offload, offload_model

marker = contextvars.ContextVar("marker", default="unset")


def test_offload_returns_value_and_passes_arguments():
    async def go():
        return await offload(lambda a, b=0: a + b, 2, b=3), await offload_model(max, 4, 9)
    assert asyncio.run(go()) == (5, 9)


def test_exceptions_pass_through_unchanged():
    def boom():
        raise KeyError("x")

    async def go():
        with pytest.raises(KeyError):
            await offload(boom)
        with pytest.raises(KeyError):
            await offload_model(boom)
    asyncio.run(go())


def test_context_variables_reach_the_worker_thread():
    async def go():
        marker.set("caller")
        return await offload(marker.get), await offload_model(marker.get)
    assert asyncio.run(go()) == ("caller", "caller")


def test_work_runs_on_named_sdk_threads_not_the_default_executor():
    async def go():
        return (await offload(lambda: threading.current_thread().name),
                await offload_model(lambda: threading.current_thread().name))
    work, model = asyncio.run(go())
    assert work.startswith("motif-work") and model.startswith("motif-model")


def test_more_offloads_than_cpus_plus_four_run_at_once():
    """The default executor would run these in waves; the SDK pool does not."""
    count = 40
    barrier = threading.Barrier(count, timeout=10)      # every call must be in flight together

    async def go():
        return await asyncio.gather(*(offload_model(barrier.wait) for _ in range(count)))
    assert len(asyncio.run(go())) == count


def test_a_full_model_pool_does_not_delay_memory_work():
    release = threading.Event()
    size = ex.executor_sizes()["model"]

    async def go():
        blockers = [asyncio.create_task(offload_model(release.wait, 10)) for _ in range(size)]
        await asyncio.sleep(0.05)
        started = time.perf_counter()
        await offload(lambda: None)
        quick = time.perf_counter() - started
        release.set()
        await asyncio.gather(*blockers)
        return quick
    assert asyncio.run(go()) < 0.5


def test_configure_rejects_bad_sizes_and_late_changes():
    with pytest.raises(ValueError):
        ex.configure_executor(work_workers=0)
    with pytest.raises(ValueError):
        ex.configure_executor(model_workers=True)
    asyncio.run(offload(lambda: None))                  # the work pool now exists
    same = ex.executor_sizes()["work"]
    ex.configure_executor(work_workers=same)            # unchanged size is accepted
    with pytest.raises(RuntimeError):
        ex.configure_executor(work_workers=same + 1)


def test_24_agents_answering_through_send_async_finish_within_1_15x_of_ideal():
    """T-BUG-1: plain mode, no runtime.  Ideal is one model latency; the old default executor
    (cpus + 4 threads) ran 24 calls in several waves."""
    from motif_ai import AgentNode, CustomLLM, Workflow
    latency = 0.3

    def generate(prompt, context=None, **kw):
        time.sleep(latency)
        return "ok"

    wf = Workflow("bug1", memory=None)
    for i in range(24):
        AgentNode(wf, f"A{i}", role="r", llm=CustomLLM(generate))

    async def go():
        start = time.perf_counter()
        await asyncio.gather(*(wf.send_async(f"A{i}", "q") for i in range(24)))
        return time.perf_counter() - start

    asyncio.run(wf.send_async("A0", "warm up"))
    best = min(asyncio.run(go()) for _ in range(3))      # the best of three: machine noise only adds
    assert best <= latency * 1.15


def test_the_runtime_sizes_both_pools_from_max_inflight(tmp_path):
    """BM-20: the cap on concurrent model calls is ``runtime.max_inflight``; nothing else sets it."""
    import subprocess
    import sys
    code = ("from motif_ai.runtime.config import Config\n"
            "from motif_ai.runtime import launcher\n"
            "from motif_ai.runtime.resources import discover\n"
            "from motif_ai.core.executor import executor_sizes\n"
            "import dataclasses\n"
            "config = dataclasses.replace(Config(), max_inflight=200)\n"
            "launcher._apply_limits(config, discover())\n"
            "print(executor_sizes())\n")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(tmp_path))
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "{'model': 200, 'work': 200}"
