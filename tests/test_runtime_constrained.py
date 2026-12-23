"""T-RES-CPU: the runtime inside a CPU- and memory-limited container, on Linux and on macOS.

A real limit needs Linux (``taskset``/affinity or a cgroup).  Everywhere, a cgroup-v2 tree with a
1-CPU quota and 512 MiB is written to a temporary folder and read by the same code that reads
``/sys/fs/cgroup``; the budgets it yields are then applied to the SDK and a memory workload is
run under them.  On Linux, the same workload also runs in a process whose affinity is one CPU.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from motif_ai import AgentNode, CustomLLM, MemoryConfig, Workflow
from motif_ai.core import memory
from motif_ai.core.cpu_permits import configure_cpu_permits, cpu_permit_settings
from motif_ai.core.memory import configure_vector_search
from motif_ai.core.thread_count import reset_thread_counts, thread_counts
from motif_ai.runtime import launcher, tuning
from motif_ai.runtime.config import Config
from motif_ai.runtime.resources import discover
from test_memory import FakeEmbedder


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.setattr(memory, "default_embedder", FakeEmbedder)
    reset_thread_counts()
    yield
    launcher._reset_limits()


def _container(tmp_path, cpus=1, memory_bytes=512 * 1024 * 1024, host_cpus=16):
    for rel, text in {"sys/fs/cgroup/cpu.max": f"{int(cpus * 100000)} 100000\n",
                      "sys/fs/cgroup/memory.max": f"{memory_bytes}\n",
                      "proc/meminfo": "MemTotal: 33554432 kB\n"}.items():
        path = os.path.join(str(tmp_path), rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as handle:
            handle.write(text)
    return discover(str(tmp_path), system="linux", cpu_count=host_cpus, allowed=host_cpus)


def _workload(agents=12, turns=3):
    """Memory-on agents taking turns at the same time; returns the highest number of
    ``prepare`` calls running at once and how many turns completed."""
    state = '<motif_state>{"summary": "s"}</motif_state>'
    wf = Workflow("limited", memory=MemoryConfig(durable=False, min_similarity=None))
    for i in range(agents):
        AgentNode(wf, f"A{i}", role="r", llm=CustomLLM(lambda p, context=None, **k: "ok " + state))
    now, peak, lock = [0], [0], threading.Lock()
    for i in range(agents):
        mem = wf.agent_states[f"A{i}"].memory
        original = mem._prepare                  # inside the permit, which prepare() takes

        def prepare(*a, _orig=original, **k):
            with lock:
                now[0] += 1
                peak[0] = max(peak[0], now[0])
            try:
                return _orig(*a, **k)
            finally:
                with lock:
                    now[0] -= 1
        mem._prepare = prepare
    done = []

    def agent(i):
        for t in range(turns):
            done.append(wf.send(f"A{i}", f"turn {t} about item {i}").content)

    with ThreadPoolExecutor(max_workers=agents) as pool:
        list(pool.map(agent, range(agents)))
    wf.close_sync()
    return peak[0], len(done)


def test_a_one_cpu_container_gets_one_cpu_and_a_small_plan(tmp_path):
    resources = _container(tmp_path)
    assert resources.cpu_eff == 1 and resources.memory_bytes == 512 * 1024 * 1024
    assert tuning.plan(resources, load=0) == (1, 2, 0)       # 1 ONNX thread, 2 vector slots
    assert tuning.cpu_permit_count(resources, load=0) == 1
    assert tuning.launch_load(resources, 1) == 0             # host load says nothing in a container


def test_the_workload_completes_in_a_one_cpu_container_with_permits_on(tmp_path):
    resources = _container(tmp_path)
    launcher._apply_limits(Config(cpu_permits="auto", vector_wait="on"), resources)
    try:
        assert cpu_permit_settings()["count"] == 1
        peak, completed = _workload()
        assert completed == 12 * 3
        assert peak <= 1                                     # never more than the CPU there is
        assert cpu_permit_settings()["in_use"] == 0
    finally:
        launcher._reset_limits()


def test_the_workload_completes_in_a_one_cpu_container_with_the_defaults(tmp_path):
    resources = _container(tmp_path)
    launcher._apply_limits(Config(), resources)              # permits off by default
    peak, completed = _workload()
    assert completed == 12 * 3
    counts = thread_counts()
    assert counts.get("vector_query", {}).get("peak", 0) <= 64      # counted, and bounded


@pytest.mark.parametrize("cpus,expected", [(0.25, 1), (0.5, 1), (1.5, 2), (4, 4)])
def test_fractional_and_larger_quotas_give_sound_budgets(tmp_path, cpus, expected):
    resources = _container(tmp_path, cpus=cpus)
    assert resources.cpu_eff == expected
    threads, slots, _ = tuning.plan(resources, load=0)
    assert threads >= 1 and slots >= 2
    assert tuning.cpu_permit_count(resources, load=0) >= 1


def test_a_missing_or_broken_cgroup_never_stops_the_runtime(tmp_path):
    empty = discover(str(tmp_path), system="linux", cpu_count=4, allowed=4)
    assert empty.cpu_eff == 4                                # nothing to read: use the CPUs we have
    (tmp_path / "sys/fs/cgroup").mkdir(parents=True)
    (tmp_path / "sys/fs/cgroup/cpu.max").write_text("garbage\n")
    broken = discover(str(tmp_path), system="linux", cpu_count=4, allowed=4)
    assert broken.cpu_eff == 4
    launcher._apply_limits(Config(), broken)


def test_macos_and_unknown_platforms_use_the_cpus_they_report(monkeypatch):
    mac = discover(system="darwin", cpu_count=8, allowed=8)
    assert mac.cpu_eff == 8 and mac.cpu_quota is None
    launcher._apply_limits(Config(cpu_permits="auto"), mac)
    assert 1 <= cpu_permit_settings()["count"] <= 7           # permits less the CPUs busy at launch
    monkeypatch.setattr(os, "cpu_count", lambda: None)
    monkeypatch.delattr(os, "process_cpu_count", raising=False)
    odd = discover(system="plan9", cpu_count=None, allowed=None)
    assert odd.cpu_eff == 1
    launcher._apply_limits(Config(), odd)


@pytest.mark.skipif(not hasattr(os, "sched_setaffinity"), reason="CPU affinity needs Linux")
def test_a_process_pinned_to_one_cpu_runs_the_workload(tmp_path):
    """The real thing, where the operating system allows it: affinity of one CPU."""
    script = textwrap.dedent("""
        import json, os, sys
        os.sched_setaffinity(0, {sorted(os.sched_getaffinity(0))[0]})
        sys.path.insert(0, %r)
        from motif_ai.runtime.resources import discover
        resources = discover()
        sys.path.insert(0, %r)
        from test_runtime_constrained import _workload
        import test_runtime_constrained as t
        from motif_ai.core import memory
        from test_memory import FakeEmbedder
        memory.default_embedder = FakeEmbedder
        from motif_ai.runtime import launcher
        from motif_ai.runtime.config import Config
        launcher._apply_limits(Config(cpu_permits="auto"), resources)
        peak, done = _workload()
        print(json.dumps({"cpu_eff": resources.cpu_eff, "peak": peak, "done": done}))
    """) % (os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            os.path.dirname(os.path.abspath(__file__)))
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                         timeout=120)
    assert out.returncode == 0, out.stderr
    result = json.loads(out.stdout.strip().splitlines()[-1])
    assert result == {"cpu_eff": 1, "peak": 1, "done": 36}


def test_resetting_gives_back_every_setting_the_launcher_applied(tmp_path):
    """Nothing the runtime sets may outlive the run (a later plain-mode call must behave as before)."""
    from motif_ai.core.agent_fifo import agent_fifo_settings
    from motif_ai.core.episode import episode_concurrency
    from motif_ai.core.memory import vector_search_settings
    from motif_ai.core.permits import provider_limits
    resources = _container(tmp_path, cpus=4)
    launcher._apply_limits(Config(cpu_permits="auto", providers={"http://x.test": 2}), resources)
    assert agent_fifo_settings()["enabled"] and episode_concurrency()["enabled"]
    launcher._reset_limits()
    assert not agent_fifo_settings()["enabled"]
    assert not episode_concurrency()["enabled"]
    assert cpu_permit_settings()["count"] is None
    assert provider_limits() == {}
    assert vector_search_settings()["wait"] is False and vector_search_settings()["slots"] is None
    assert vector_search_settings()["timeout_floor"] is None
