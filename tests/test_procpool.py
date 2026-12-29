"""The process pool of ``cpu_bound`` service nodes (M7-5a, FR-EXE-01, FR-FT-03)."""
from __future__ import annotations

import logging
import os
import signal
import threading
import time

import pytest

import pool_funcs as f
from motif_ai import ServiceNode, Workflow, WorkerCrashedError, WorkerTimeoutError, IsolationUnavailableError
from motif_ai.core import isolation
from motif_ai.runtime.procpool import ProcessIsolation, ProcessPool, RemoteTraceback
from test_replay import env, motif, store_of  # noqa: F401  (fixtures and helpers)


@pytest.fixture
def pool():
    p = ProcessPool(3, max_tasks=500, grace_s=2)
    yield p
    p.close(0)


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_a_call_runs_in_another_process(pool):
    assert pool.run("sq", f.square, (7,), {}) == 49
    assert pool.run("pid", f.pid, (), {}) != os.getpid()


def test_an_exception_comes_back_with_the_traceback_of_the_worker(pool):
    with pytest.raises(ValueError, match="bad input") as info:
        pool.run("boom", f.boom, (), {})
    assert isinstance(info.value.__cause__, RemoteTraceback)
    assert "boom" in info.value.__cause__.text
    assert pool.run("sq", f.square, (3,), {}) == 9          # the worker is still fine


def test_a_dead_worker_fails_only_its_own_call(pool):
    results, errors = {}, {}

    def call(i, fn, *args):
        try:
            results[i] = pool.run("t", fn, args, {})
        except BaseException as exc:                      # noqa: BLE001
            errors[i] = exc

    threads = [threading.Thread(target=call, args=(i, f.sleep_then, i, 0.6)) for i in range(2)]
    threads.append(threading.Thread(target=call, args=(9, f.crash)))
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results == {0: 0, 1: 1}
    assert list(errors) == [9] and isinstance(errors[9], WorkerCrashedError)
    assert "exit code 7" in str(errors[9])
    assert pool.run("sq", f.square, (5,), {}) == 25        # the pool carries on with a new worker


def test_the_arguments_are_checked_before_anything_is_sent(pool):
    with pytest.raises(IsolationUnavailableError, match="cannot be pickled"):
        pool.run("x", f.square, (lambda: 1,), {})
    assert pool.started == 0 or pool.live == 0              # nothing was started for it


def test_a_result_that_cannot_be_pickled_is_an_error_not_a_hang(pool):
    with pytest.raises(Exception, match="pickle|Can't"):
        pool.run("x", f.unpicklable_result, (), {})
    assert pool.run("sq", f.square, (2,), {}) == 4


def test_what_the_callable_prints_does_not_break_the_protocol(pool, capfd):
    assert pool.run("n", f.noisy, (), {}) == 1
    assert "hello from worker" in capfd.readouterr().err


def test_workers_are_replaced_after_max_tasks():
    p = ProcessPool(1, max_tasks=2, grace_s=2)
    try:
        pids = [p.run("p", f.pid, (), {}) for _ in range(4)]
    finally:
        p.close(0)
    assert pids[0] == pids[1] != pids[2] == pids[3]


def test_calls_over_the_size_wait_for_a_worker(pool):
    started = time.perf_counter()
    threads = [threading.Thread(target=pool.run, args=("t", f.sleep_then, (i, 0.3), {})) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert time.perf_counter() - started >= 0.55           # 6 calls of 0.3 s on 3 workers: two rounds
    assert pool.live <= 3


def test_close_kills_what_is_still_running_after_the_grace_and_leaves_no_process():
    p = ProcessPool(2, grace_s=0.3)
    pids, errors = [], []
    p.run("p", f.pid, (), {})                              # start a worker
    pids.extend(w.proc.pid for w in list(p._all))
    t = threading.Thread(target=lambda: errors.append(_expect_crash(p)))
    t.start()
    time.sleep(0.3)
    p.close()
    t.join(10)
    assert isinstance(errors[0], WorkerCrashedError) and "shutdown" in str(errors[0])
    deadline = time.time() + 5
    while any(alive(x) for x in pids) and time.time() < deadline:
        time.sleep(0.05)
    assert not any(alive(x) for x in pids)
    with pytest.raises(RuntimeError, match="closed"):
        p.run("p", f.pid, (), {})


def _expect_crash(p):
    try:
        p.run("slow", f.sleep_then, (1, 60), {})
    except BaseException as exc:                           # noqa: BLE001
        return exc


def test_isolation_checks_the_callable():
    iso = ProcessIsolation(2)
    assert iso.check(f.square) is None
    assert "nested function" in iso.check(lambda x: x)
    main = type(f.square)(f.square.__code__, {}, "main_fn")
    main.__module__ = "__main__"
    assert "entry script" in iso.check(main)
    assert not iso.started                                  # checking starts nothing


# -- ServiceNode -------------------------------------------------------------------------------

@pytest.fixture
def runner():
    iso = ProcessIsolation(2, grace_s=1)
    isolation.configure_isolation(iso)
    yield iso
    isolation.configure_isolation(None)
    iso.close()


def test_a_cpu_bound_node_runs_on_a_worker_and_the_pool_starts_late(runner):
    wf = Workflow("w")
    ServiceNode(wf, "plain", f.pid)
    assert not runner.started                               # building nodes starts nothing
    node = ServiceNode(wf, "heavy", f.pid, cpu_bound=True)
    assert wf.nodes["plain"].execute(wf) == os.getpid()
    assert not runner.started                               # a node that is not cpu_bound never does
    assert node.execute(wf) != os.getpid() and runner.started


def test_cpu_bound_with_effects_or_a_coroutine_is_refused_when_built():
    wf = Workflow("w")

    async def co():
        return 1
    with pytest.raises(ValueError, match="effects"):
        ServiceNode(wf, "a", f.square, effects=True, cpu_bound=True)
    with pytest.raises(ValueError, match="coroutine"):
        ServiceNode(wf, "b", co, cpu_bound=True)
    with pytest.raises(ValueError, match="isolation"):
        ServiceNode(wf, "c", f.square, isolation="thread")


def test_isolation_process_refuses_a_local_function_and_cpu_bound_falls_back(runner, caplog):
    wf = Workflow("w")
    with pytest.raises(IsolationUnavailableError, match="nested function"):
        ServiceNode(wf, "strict", lambda: 1, isolation="process")
    with caplog.at_level(logging.WARNING, logger="motif_ai.core.nodes"):
        node = ServiceNode(wf, "soft", lambda: os.getpid(), cpu_bound=True)
        assert node.execute(wf) == os.getpid() and node.execute(wf) == os.getpid()
    warnings = [r for r in caplog.records if "runs on a thread" in r.getMessage()]
    assert len(warnings) == 1                               # said once, not silently, not every call
    assert not runner.started


def test_a_call_whose_arguments_cannot_be_pickled_falls_back_or_fails(runner):
    wf = Workflow("w")
    soft = ServiceNode(wf, "soft", f.square, cpu_bound=True)
    strict = ServiceNode(wf, "strict", f.square, isolation="process")
    lock = threading.Lock()
    with pytest.raises(TypeError):                          # the thread ran it: x * x on a lock
        soft.execute(wf, lock)
    with pytest.raises(IsolationUnavailableError):
        strict.execute(wf, lock)


def test_without_the_runtime_a_cpu_bound_node_is_a_plain_call():
    assert isolation.runner() is None
    wf = Workflow("w")
    assert ServiceNode(wf, "n", f.pid, cpu_bound=True).execute(wf) == os.getpid()


# -- under the runtime ---------------------------------------------------------------------------

MODULE = '''
import os, time

def work(x):
    with open(os.environ["CALLS_FILE"], "a") as fh:
        fh.write("worker:%d\\n" % os.getpid())
    return {"x": x, "square": x * x, "pid": os.getpid()}

def crash(x):
    os._exit(9)

def burn(n):
    t = 0
    for i in range(n):
        t += i * i
    return t

def hang(x):
    with open(os.environ["CALLS_FILE"], "a") as fh:
        fh.write("hang:%d\\n" % os.getpid())
    time.sleep(120)
'''

APP = '''
import os
from motif_ai import ServiceNode, Workflow, WorkerCrashedError
import heavy

# no __main__ guard on purpose: a worker that re-ran this script would write a second marker
with open(os.environ["CALLS_FILE"], "a") as fh:
    fh.write("script\\n")

wf = Workflow("w")
work = ServiceNode(wf, "work", heavy.work, cpu_bound=True)
crash = ServiceNode(wf, "crash", heavy.crash, cpu_bound=True)
out = [work.execute(wf, i) for i in range(3)]
try:
    crash.execute(wf, 1)
except WorkerCrashedError as exc:
    print("crashed:", exc)
print("after", work.execute(wf, 5)["square"])
'''


def lines(env):
    path = env["CALLS_FILE"]
    return open(path).read().split() if os.path.exists(path) else []


def test_run_records_worker_calls_and_a_worker_never_reruns_the_script(tmp_path, env):
    (tmp_path / "heavy.py").write_text(MODULE)
    script = tmp_path / "app.py"
    script.write_text(APP)
    done = motif(tmp_path, env, "run", str(script))
    assert done.returncode == 0, done.stderr
    assert "crashed:" in done.stdout and "after 25" in done.stdout
    seen = lines(env)
    assert seen.count("script") == 1                         # the entry script ran once, in the parent
    assert len([x for x in seen if x.startswith("worker:")]) == 4
    assert all(x != "worker:%d" % os.getpid() for x in seen)
    store = store_of(tmp_path)
    run = store.list_runs()[0]["run_id"]
    by_node = {o["node_id"]: o for o in store.ops_summary(run)}
    store.close()
    assert (by_node["work"]["ops"], by_node["work"]["errors"]) == (4, 0)
    assert (by_node["crash"]["ops"], by_node["crash"]["errors"]) == (1, 1)    # recorded as failed


def test_replay_answers_from_the_record_without_starting_a_worker(tmp_path, env):
    (tmp_path / "heavy.py").write_text(MODULE)
    script = tmp_path / "app.py"
    script.write_text(APP)
    assert motif(tmp_path, env, "run", str(script)).returncode == 0
    store = store_of(tmp_path)
    run = store.list_runs()[0]["run_id"]
    store.close()
    before = lines(env)
    done = motif(tmp_path, env, "replay", run)
    assert done.returncode == 0, done.stderr
    assert [x for x in lines(env) if x.startswith("worker:")] == [x for x in before if x.startswith("worker:")]


def test_sigterm_leaves_no_worker_behind(tmp_path, env):
    import subprocess
    import sys
    (tmp_path / "heavy.py").write_text(MODULE)
    script = tmp_path / "app.py"
    script.write_text("import heavy\nfrom motif_ai import ServiceNode, Workflow\nwf = Workflow('w')\n"
                      "ServiceNode(wf, 'h', heavy.hang, cpu_bound=True).execute(wf, 1)\n")
    config = tmp_path / "motif.toml"
    config.write_text("[runtime]\nshutdown_grace_s = 0.5\n")
    proc = subprocess.Popen([sys.executable, "-m", "motif_ai", "run", str(script)], env=env,
                            cwd=str(tmp_path), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    deadline = time.time() + 60
    while not [x for x in lines(env) if x.startswith("hang:")]:
        assert proc.poll() is None and time.time() < deadline, proc.stderr.read()
        time.sleep(0.05)
    worker = int([x for x in lines(env) if x.startswith("hang:")][0].split(":")[1])
    proc.send_signal(signal.SIGTERM)
    proc.wait(60)
    deadline = time.time() + 10
    while alive(worker) and time.time() < deadline:
        time.sleep(0.05)
    assert not alive(worker)


def test_the_cpu_time_of_the_worker_is_part_of_the_op(tmp_path, env):
    (tmp_path / "heavy.py").write_text(MODULE)
    script = tmp_path / "app.py"
    script.write_text("import heavy\nfrom motif_ai import ServiceNode, Workflow\nwf = Workflow('w')\n"
                      "ServiceNode(wf, 'b', heavy.burn, cpu_bound=True).execute(wf, 3000000)\n")
    done = motif(tmp_path, env, "run", str(script))
    assert done.returncode == 0, done.stderr
    store = store_of(tmp_path)
    run = store.list_runs()[0]["run_id"]
    rows = store._query("SELECT cpu_time_s FROM ops WHERE run_id=? AND node_id='b'", (run,))
    store.close()
    assert rows[0]["cpu_time_s"] > 0.02                       # the parent thread alone used about 1 ms


# -- the per-call timeout (M8e) ------------------------------------------------------------------
def test_a_call_over_the_time_limit_is_killed_and_fails_alone():
    p = ProcessPool(2, max_tasks=500, grace_s=2, task_timeout_s=0.5)
    results, errors = {}, {}

    def call(i, seconds):
        try:
            results[i] = p.run("t", f.sleep_then, (i, seconds), {})
        except BaseException as exc:                      # noqa: BLE001
            errors[i] = exc
    try:
        threads = [threading.Thread(target=call, args=(0, 0.1)), threading.Thread(target=call, args=(1, 30))]
        started = time.monotonic()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert time.monotonic() - started < 10                      # not 30 s
        assert results == {0: 0}
        assert list(errors) == [1] and isinstance(errors[1], WorkerTimeoutError)
        assert isinstance(errors[1], WorkerCrashedError) and "0.5 s" in str(errors[1])
        assert p.run("sq", f.square, (6,), {}) == 36                # the pool carries on with a new worker
    finally:
        p.close(0)


def test_without_a_limit_a_slow_call_is_left_alone():
    p = ProcessPool(1, task_timeout_s=0.0)
    try:
        assert p.run("t", f.sleep_then, (1, 0.7), {}) == 1
    finally:
        p.close(0)


def test_a_timeout_is_recorded_as_a_failed_op_and_the_run_goes_on(tmp_path, env):
    (tmp_path / "heavy.py").write_text(MODULE)
    script = tmp_path / "app.py"
    script.write_text("import heavy\nfrom motif_ai import ServiceNode, Workflow, WorkerTimeoutError\n"
                      "wf = Workflow('w')\nnode = ServiceNode(wf, 'h', heavy.hang, cpu_bound=True)\n"
                      "try:\n    node.execute(wf, 1)\nexcept WorkerTimeoutError as exc:\n    print('timeout:', exc)\n"
                      "print('after', ServiceNode(wf, 'w', heavy.work, cpu_bound=True).execute(wf, 4)['square'])\n")
    (tmp_path / "motif-ai.toml").write_text("[runtime]\nprocess_task_timeout_s = 1\n")
    done = motif(tmp_path, env, "run", str(script))
    assert done.returncode == 0, done.stderr
    assert "timeout:" in done.stdout and "after 16" in done.stdout
    store = store_of(tmp_path)
    run = store.list_runs()[0]["run_id"]
    by_node = {o["node_id"]: o for o in store.ops_summary(run)}
    store.close()
    assert (by_node["h"]["ops"], by_node["h"]["errors"]) == (1, 1)


def test_an_op_that_used_a_worker_says_so_in_its_cpu_basis(tmp_path, env):
    (tmp_path / "heavy.py").write_text(MODULE)
    script = tmp_path / "app.py"
    script.write_text("import heavy\nfrom motif_ai import ServiceNode, Workflow\nwf = Workflow('w')\n"
                      "ServiceNode(wf, 'b', heavy.burn, cpu_bound=True).execute(wf, 300000)\n"
                      "ServiceNode(wf, 'plain', heavy.burn).execute(wf, 1000)\n")
    assert motif(tmp_path, env, "run", str(script)).returncode == 0
    store = store_of(tmp_path)
    rows = {r["node_id"]: r for r in store._query("SELECT node_id, cpu_time_s, cpu_basis FROM ops")}
    store.close()
    assert rows["b"]["cpu_basis"] == "thread_time+worker" and rows["b"]["cpu_time_s"] > 0
    assert rows["plain"]["cpu_basis"] == "thread_time"
