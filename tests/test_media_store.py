"""M6c-2c: the MediaStore contract (where a run keeps media bytes): the default files, a registered store, the hash
check on read, a failing store, deletion on prune, and the config key."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys

import pytest

from motif_ai.runtime import media_store as ms
from motif_ai.runtime.config import load_config
from motif_ai.runtime.runstore import RunStore


class Memory(ms.MediaStore):
    def __init__(self):
        self.data, self.deleted, self.puts = {}, [], []

    def put(self, data, *, run_id, kind, mime):
        ref = f"obj/{len(self.data)}"
        self.data[ref] = data
        self.puts.append((run_id, kind, mime))
        return ref

    def get(self, ref):
        return self.data[ref]

    def delete(self, refs):
        self.deleted.extend(refs)


@pytest.fixture
def registered():
    store = Memory()
    ms.register_media_store("mem", store, replace=True)
    yield store
    ms._stores.pop("mem", None)


@pytest.fixture
def run_store(tmp_path):
    s = RunStore(str(tmp_path / "r.db"))
    yield s
    s.close()


def test_the_default_is_files_and_unchanged(run_store):
    ref = run_store.put_media(b"abc", run_id="r", kind="image", mime="image/png")
    assert ref.startswith("media:sha256:") and run_store.read_media(ref) == b"abc"
    assert run_store.blob_key(ref) == ref.rsplit(":", 1)[1]


def test_a_registered_store_keeps_the_bytes_and_a_read_checks_their_hash(run_store, registered):
    run_store.use_media_store("mem")
    ref = run_store.put_media(b"abc", run_id="r1", kind="audio", mime="audio/wav")
    assert ref == "ext:mem:obj/0" and registered.puts == [("r1", "audio", "audio/wav")]
    digest = hashlib.sha256(b"abc").hexdigest()
    assert run_store.read_media(ref, digest) == b"abc"
    with pytest.raises(OSError, match="only be read with the hash"):
        run_store.read_media(ref)
    registered.data["obj/0"] = b"other"
    with pytest.raises(OSError, match="do not match their hash"):
        run_store.read_media(ref, digest)
    assert run_store.blob_key(ref) == ref


def test_a_failing_or_lying_store_costs_the_bytes_not_the_turn(run_store, registered):
    run_store.use_media_store("mem")

    def boom(*a, **k):
        raise RuntimeError("secret detail")
    registered.put = boom
    with pytest.raises(OSError) as err:
        run_store.put_media(b"x")
    assert "secret detail" not in str(err.value) and "RuntimeError" in str(err.value)
    registered.put = lambda *a, **k: ""
    with pytest.raises(OSError, match="bad reference"):
        run_store.put_media(b"x")
    registered.put = lambda *a, **k: "a\nb"
    with pytest.raises(OSError, match="bad reference"):
        run_store.put_media(b"x")


def test_an_unknown_store_is_refused_when_checked_and_costs_only_the_bytes_otherwise(run_store):
    with pytest.raises(ValueError, match="no media store named 'nope'"):
        run_store.use_media_store("nope")
    run_store.use_media_store("nope", check=False)
    with pytest.raises(OSError, match="not registered"):
        run_store.put_media(b"x")
    with pytest.raises(OSError, match="not registered"):
        run_store.read_media("ext:nope:abc", "0" * 64)


def test_registering_is_checked():
    with pytest.raises(ValueError):
        ms.register_media_store("files", Memory())
    with pytest.raises(ValueError):
        ms.register_media_store("Bad Name", Memory())
    with pytest.raises(TypeError):
        ms.register_media_store("x", object())
    ms.register_media_store("dup", Memory())
    try:
        with pytest.raises(ValueError, match="already registered"):
            ms.register_media_store("dup", Memory())
    finally:
        ms._stores.pop("dup", None)


def test_split_ref():
    assert ms.split_ref("ext:mem:obj/0") == ("mem", "obj/0")
    assert ms.split_ref("ext:mem:") is None and ms.split_ref("media:sha256:" + "0" * 64) is None
    assert ms.split_ref("ext:BAD:x") is None


def test_pruning_a_run_deletes_what_only_it_used(run_store, registered):
    run_store.use_media_store("mem")
    for run, started in (("old", 1), ("new", 2)):
        run_store._conn.execute(
            "INSERT INTO runs(run_id, application_id, started, status) VALUES (?,?,?,?)", (run, "a", started, "completed"))
    shared = run_store.put_media(b"shared")
    only_old = run_store.put_media(b"only old")
    for run, ref in (("old", shared), ("old", only_old), ("new", shared)):
        run_store._conn.execute("INSERT INTO run_blobs(run_id, sha256) VALUES (?,?)", (run, ref))
    assert run_store.prune(1) == 1
    assert registered.deleted == ["obj/1"]


def test_a_store_that_fails_to_delete_does_not_fail_the_prune(run_store, registered):
    run_store.use_media_store("mem")
    run_store._conn.execute("INSERT INTO runs(run_id, application_id, started, status) VALUES ('a','x',1,'completed')")
    run_store._conn.execute("INSERT INTO runs(run_id, application_id, started, status) VALUES ('b','x',2,'completed')")
    run_store._conn.execute("INSERT INTO run_blobs(run_id, sha256) VALUES ('a', 'ext:mem:obj/0')")

    def boom(refs):
        raise RuntimeError("down")
    registered.delete = boom
    assert run_store.prune(1) == 1


def test_the_config_key(monkeypatch, tmp_path):
    config, _ = load_config(str(tmp_path), env={})
    assert config.media_store == "files" and config.to_dict()["runs"]["media_store"] == "files"
    assert load_config(str(tmp_path), env={"MOTIF_AI_RUNS_MEDIA_STORE": "mem"})[0].media_store == "mem"


APP = '''
import os
from motif_ai import AgentNode, CustomLLM, ImagePart, Message, Workflow
from motif_ai.runtime.media_store import MediaStore, register_media_store

class Keep(MediaStore):
    def __init__(self):
        self.dir = os.environ["STORE_DIR"]
        os.makedirs(self.dir, exist_ok=True)
    def put(self, data, *, run_id, kind, mime):
        name = f"{kind}-{len(os.listdir(self.dir))}"
        open(os.path.join(self.dir, name), "wb").write(data)
        return name
    def get(self, ref):
        return open(os.path.join(self.dir, ref), "rb").read()

register_media_store("keep", Keep())

class Drawer(CustomLLM):
    def chat(self, messages, tools=None, **kw):
        with open(os.environ["CALLS_FILE"], "a") as f:
            f.write("model\\n")
        return Message(role="assistant", content="drawn", parts=[ImagePart.from_bytes(b"\\x89PNG\\r\\n\\x1a\\n" + b"9" * 50)])

wf = Workflow("w", memory=None)
AgentNode(wf, "A", role="r", llm=Drawer(lambda p, **k: ""))
print("OUT", wf.send("A", "draw").content, flush=True)
'''


def test_a_run_through_an_external_store_replays_without_the_model(tmp_path):
    pytest.importorskip("apsw")
    env = dict(os.environ, MOTIF_AI_DATA_DIR=str(tmp_path / "data"), CALLS_FILE=str(tmp_path / "calls"),
               STORE_DIR=str(tmp_path / "bytes"), MOTIF_AI_RUNS_MEDIA_STORE="keep")
    script = tmp_path / "app.py"
    script.write_text(APP)

    def motif(*args):
        return subprocess.run([sys.executable, "-m", "motif_ai", *args], capture_output=True, text=True,
                              env=env, cwd=str(tmp_path), stdin=subprocess.DEVNULL)
    done = motif("run", str(script))
    assert done.returncode == 0, done.stderr
    assert os.listdir(tmp_path / "bytes") == ["image-0"]
    runs = tmp_path / "data" / "runs"
    store = RunStore([str(runs / n) for n in os.listdir(runs) if n.endswith(".db")][0], create=False)
    run = store.list_runs()[0]["run_id"]
    row = store._query("SELECT phases_json FROM turn_provenance WHERE run_id=?", (run,))[0]
    made = json.loads(row["phases_json"])["media_out"][0]
    assert made["stored"] is True and made["ref"] == "ext:keep:image-0" and made["sha256"]
    assert not os.path.isdir(store.blob_dir) or not os.listdir(store.blob_dir)
    store.close()
    again = motif("replay", run)
    assert again.returncode == 0, again.stderr
    assert "OUT drawn" in again.stdout and open(env["CALLS_FILE"]).read().split().count("model") == 1
