"""Workflow instances (MEMCHG-2, FR-APP-04, T-APP-04): same-name workflows in one process."""

import gc
import glob
import json
import logging
import os
import signal
import subprocess
import sys
import textwrap
import threading

import pytest

from motif_ai import AgentNode, CustomLLM, MaintenanceConfig, MemoryConfig, Workflow
from motif_ai.core import instances
from motif_ai.core.datadir import workflow_db_path
from motif_ai.core.exceptions import MemoryStoreError


@pytest.fixture(autouse=True)
def _clean_registry():
    instances._reset_for_tests()
    yield
    gc.collect()
    instances._reset_for_tests()


def make(name="inst", instance=None, reuse=True, **config):
    config.setdefault("require_vectors", False)
    config.setdefault("maintenance", MaintenanceConfig(enabled=False))
    wf = Workflow(name, memory=MemoryConfig(**config), instance=instance, reuse=reuse)
    AgentNode(wf, "A", role="r", llm=CustomLLM(lambda prompt, context=None, **kw: "ok"))
    return wf


def users(wf):
    return [m.content for m in wf.get_history("A") if m.role == "user"]


# ---------------------------------------------------------------- keys and ids

def test_ids_follow_the_instance():
    a, b, c = make(), make(), make(instance="west")
    assert (a.workflow_id, a.instance) == ("inst", 0)
    assert (b.workflow_id, b.instance) == ("inst/1", 1)
    assert (c.workflow_id, c.instance) == ("inst/west", "west")
    assert make(instance=0, name="other").workflow_id == "other"


def test_the_default_key_is_the_lowest_free_one():
    a, b = make(), make()
    a.close_sync()
    c = make()                                   # 0 is free again: the same conversations resume
    assert c.workflow_id == "inst"
    assert make().workflow_id == "inst/2"
    b.close_sync()


def test_an_explicit_key_in_use_is_refused():
    a = make(instance="x")
    with pytest.raises(MemoryStoreError, match="already in use"):
        make(instance="x")
    with pytest.raises(MemoryStoreError, match="already in use"):
        make(instance=1) and make(instance="1")      # 1 and "1" are one workflow_id
    a.close_sync()
    make(instance="x").close_sync()


def test_default_keys_step_over_explicit_ones():
    make(instance=1)
    assert make().workflow_id == "inst"
    assert make().workflow_id == "inst/2"


@pytest.mark.parametrize("bad", ["", "a/b", "a~b", "a\nb", "x" * 101, -1, 1.5, True, b"x"])
def test_a_bad_key_is_refused(bad):
    with pytest.raises(ValueError):
        make(instance=bad)


def test_a_second_default_instance_warns_once(caplog):
    with caplog.at_level(logging.WARNING, logger="motif_ai.workflow"):
        make(); make(); make()
    assert len([r for r in caplog.records if "instance" in r.getMessage()]) == 1


def test_explicit_keys_do_not_warn(caplog):
    with caplog.at_level(logging.WARNING, logger="motif_ai.workflow"):
        make(instance=0); make(instance=1)
    assert not caplog.records


def test_a_collected_workflow_gives_its_key_back():
    make().send("A", "x")                        # dropped at once
    gc.collect()
    assert make().workflow_id == "inst"


# ---------------------------------------------------------------- store sharing

def test_instances_share_one_store_with_conversations_apart():
    a, b = make(), make()
    a.send("A", "from a")
    b.send("A", "from b")
    assert a.memory_store is b.memory_store
    assert users(a) == ["from a"] and users(b) == ["from b"]
    assert a.agent_states["A"].memory.conversation_id != b.agent_states["A"].memory.conversation_id
    a.close_sync(); b.close_sync()


def test_the_store_closes_with_its_last_user():
    a, b = make(), make()
    a.send("A", "1"); b.send("A", "2")
    store = a.memory_store
    a.close_sync()
    b.send("A", "3")                             # still usable
    assert users(b) == ["2", "3"]
    b.close_sync()
    c = make()
    assert users(c) == ["1"]                     # instance 0 resumes its own conversation
    c.close_sync()


def test_other_memory_settings_for_a_shared_name_are_refused():
    a = make()
    b = make(fsync="commit")
    a.send("A", "x")
    with pytest.raises(MemoryStoreError, match="same MemoryConfig"):
        b.send("A", "y")
    a.close_sync()


def test_reuse_false_has_a_file_of_its_own(tmp_path):
    a, b = make(), make(reuse=False)
    a.send("A", "shared"); b.send("A", "private")
    assert a.memory_store is not b.memory_store
    assert users(a) == ["shared"] and users(b) == ["private"]
    assert workflow_db_path("inst", 1) != workflow_db_path("inst")
    names = {os.path.basename(p) for p in glob.glob(str(tmp_path / "motif-data" / "memory" / "*"))}
    assert len({n for n in names if n.endswith(".db")}) == 2
    a.close_sync(); b.close_sync()
    assert users(make(reuse=False)) == []        # instance 0 has its own file, inst~0
    again = make(instance=1, reuse=False)        # the private one is inst~1: it resumes there
    assert again.workflow_id == "inst/1" and users(again) == ["private"]
    again.close_sync()


def test_durable_false_instances_are_independent():
    a, b = make(durable=False), make(durable=False)
    a.send("A", "x")
    assert a.memory_store is not b.memory_store and users(b) == []
    a.close_sync(); b.close_sync()


def test_private_memory_keeps_the_plain_name_as_its_id():
    # memory that nobody shares needs no instance key: a leftover workflow must not change ids
    keep = [make(durable=False) for _ in range(3)]
    assert [w.workflow_id for w in keep] == ["inst"] * 3
    assert Workflow("inst", memory=None).workflow_id == "inst"
    assert make(durable=False, instance="x").workflow_id == "inst/x"


def test_a_store_you_pass_is_used_as_it_is():
    from motif_ai import MemoryStore
    with MemoryStore(":memory:", require_vectors=False) as store:
        a, b = make(store=store), make(store=store)
        a.send("A", "x"); b.send("A", "y")
        assert users(a) == ["x"] and users(b) == ["y"]      # told apart by workflow_id
        a.close_sync(); b.close_sync()


def test_a_released_lease_cannot_open_a_store():
    lease = instances.claim("lease-only", None)
    lease.release(lambda store: None)
    with pytest.raises(MemoryStoreError, match="closed"):
        instances.store_for(lease, (), True, lambda: object())


def test_many_threads_building_and_closing_same_name_workflows():
    errors = []

    def work(i):
        try:
            wf = make(instance=f"t{i}")
            wf.send("A", f"hello {i}")
            assert users(wf) == [f"hello {i}"]
            wf.close_sync()
        except BaseException as exc:                 # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert not errors, errors
    assert not instances._registry._stores and not instances._registry._live


# ---------------------------------------------------------------- crash and resume

CHILD = textwrap.dedent("""
    import os, signal
    from motif_ai import AgentNode, CustomLLM, MaintenanceConfig, MemoryConfig, Workflow
    def make(instance):
        wf = Workflow("crash-inst", instance=instance, memory=MemoryConfig(
            require_vectors=False, maintenance=MaintenanceConfig(enabled=False)))
        AgentNode(wf, "A", role="r", llm=CustomLLM(lambda p, context=None, **k: "ok"))
        return wf
    a, b = make("alpha"), make("beta")
    for i in range(3):
        a.send("A", f"alpha {i}")
        b.send("A", f"beta {i}")
    for wf in (a, b):
        wf.agent_states["A"].memory.wait_pending()
    os.kill(os.getpid(), signal.SIGKILL)
""")


@pytest.mark.skipif(sys.platform == "win32", reason="uses SIGKILL")
def test_each_instance_resumes_its_own_conversation_after_a_kill(tmp_path):
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path),
           "MOTIF_AI_DATA_DIR": str(tmp_path / "motif-data")}
    child = subprocess.run([sys.executable, "-I", "-c", CHILD], capture_output=True, text=True,
                           timeout=120, env=env)
    assert child.returncode == -signal.SIGKILL, child.stderr
    a, b = make("crash-inst", "alpha"), make("crash-inst", "beta")
    assert users(a) == [f"alpha {i}" for i in range(3)]
    assert users(b) == [f"beta {i}" for i in range(3)]
    a.close_sync(); b.close_sync()


# ---------------------------------------------------------------- both modes

APP = textwrap.dedent("""
    import json
    from motif_ai import AgentNode, CustomLLM, MaintenanceConfig, MemoryConfig, Workflow

    def make(instance=None, reuse=True):
        wf = Workflow("both-modes", instance=instance, reuse=reuse, memory=MemoryConfig(
            require_vectors=False, maintenance=MaintenanceConfig(enabled=False)))
        AgentNode(wf, "A", role="r", llm=CustomLLM(lambda p, context=None, **k: "ok"))
        return wf

    one, two = make(), make()
    private = make(reuse=False)
    r1 = one.send("A", "to one")
    r2 = two.send("A", "to two")
    r3 = private.send("A", "to private")
    h = lambda wf: [m.content for m in wf.get_history("A") if m.role == "user"]
    print(json.dumps({"ids": [one.workflow_id, two.workflow_id, private.workflow_id],
                      "histories": [h(one), h(two), h(private)],
                      "shared": one.memory_store is two.memory_store,
                      "private": private.memory_store is not one.memory_store,
                      "replies": [r1.content, r2.content, r3.content]}))
""")


def _run(tmp_path, plain):
    script = tmp_path / "app.py"
    script.write_text(APP)
    env = dict(os.environ, MOTIF_AI_DATA_DIR=str(tmp_path / "data"))
    command = [sys.executable, str(script)] if plain else \
        [sys.executable, "-m", "motif_ai", "run", str(script)]
    out = subprocess.run(command, capture_output=True, text=True, cwd=str(tmp_path), env=env,
                         timeout=180)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("plain", [True, False], ids=["plain", "runtime"])
def test_same_name_instances_work_in_both_modes(tmp_path, plain):
    out = _run(tmp_path, plain)
    assert out["ids"] == ["both-modes", "both-modes/1", "both-modes/2"]
    assert out["histories"] == [["to one"], ["to two"], ["to private"]]
    assert out["shared"] and out["private"]
    assert out["replies"] == ["ok", "ok", "ok"]
