"""Media in the run record (M7b-6a-2b, FR-PRV-01, FR-REP-02): what a run keeps of the media it sent and got, replay
that gives a model's media back exactly (and says so when the run did not keep it), the media of a changed call being
a changed input, ``runs.media`` / ``runs.media_cap_mb``, and ``motif-ai media``."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from motif_ai.runtime.runstore import RunStore

PNG = b"\x89PNG\r\n\x1a\n" + b"7" * 400
APP = '''
import os, sys
from motif_ai import AgentNode, CustomLLM, ImagePart, Message, Workflow

COUNT = os.environ["CALLS_FILE"]
PNG = b"\\x89PNG\\r\\n\\x1a\\n" + b"7" * 400
SENT = PNG + os.environ.get("VARIANT", "").encode()

class Drawer(CustomLLM):
    def chat(self, messages, tools=None, **kw):
        with open(COUNT, "a") as f:
            f.write("model\\n")
        return Message(role="assistant", content="drawn", parts=[ImagePart.from_bytes(PNG + b"out", name="out.png")])

wf = Workflow("w", memory=None)
AgentNode(wf, "A", role="r", llm=Drawer(lambda p, **k: ""))
reply = wf.send("A", "draw a cat", parts=[ImagePart.from_bytes(SENT, name="in.png")])
print("OUT", reply.content, [(p.kind, len(p.data)) for p in reply.parts or []])
sys.exit(0)
'''


@pytest.fixture
def env(tmp_path):
    return dict(os.environ, MOTIF_AI_DATA_DIR=str(tmp_path / "data"), CALLS_FILE=str(tmp_path / "calls.txt"))


def motif(tmp_path, env, *args, **extra):
    return subprocess.run([sys.executable, "-m", "motif_ai", *args], capture_output=True, text=True,
                          env=dict(env, **extra), cwd=str(tmp_path))


def model_calls(env):
    path = env["CALLS_FILE"]
    return open(path).read().split().count("model") if os.path.exists(path) else 0


def store_of(tmp_path):
    runs = tmp_path / "data" / "runs"
    return RunStore([str(runs / n) for n in os.listdir(runs) if n.endswith(".db")][0], create=False)


def record(tmp_path, env, **extra):
    script = tmp_path / "app.py"
    script.write_text(APP)
    done = motif(tmp_path, env, "run", str(script), **extra)
    assert done.returncode == 0, done.stderr
    store = store_of(tmp_path)
    run = store.list_runs()[0]["run_id"]
    return script, run, store


def phases_of(store, run):
    row = store._query("SELECT t.phases_json, t.op_id FROM turn_provenance t WHERE t.run_id=?", (run,))[0]
    return json.loads(row["phases_json"]), row["op_id"]


def test_a_run_keeps_the_media_it_sent_and_got_as_files_named_by_their_hash(tmp_path, env):
    _, run, store = record(tmp_path, env)
    phases, _ = phases_of(store, run)
    sent, made = phases["media_in"][0], phases["media_out"][0]
    assert sent["stored"] is True and made["stored"] is True and sent["kind"] == "image"
    assert sent["size"] == len(PNG) and sent["sha256"] and sent["name"] == "in.png"
    assert store.read_media(sent["ref"]) == PNG and store.read_media(made["ref"]) == PNG + b"out"
    assert phases["input"] == "draw a cat\n[image: in.png, 408 B]" and phases["media_digest"]
    note = json.loads(store.list_runs()[0]["config_json"])["provenance"]["media"]
    assert note == {"mode": "store", "stored_bytes": len(PNG) + len(PNG) + 3, "not_stored": 0}
    store.close()


def test_replay_gives_the_media_back_without_calling_the_model(tmp_path, env):
    script, run, store = record(tmp_path, env)
    store.close()
    assert model_calls(env) == 1
    done = motif(tmp_path, env, "replay", run)
    assert done.returncode == 0, done.stderr
    assert "OUT drawn [('image', %d)]" % (len(PNG) + 3) in done.stdout
    assert model_calls(env) == 1


def test_other_media_is_a_changed_input(tmp_path, env):
    script, run, store = record(tmp_path, env)
    store.close()
    done = motif(tmp_path, env, "replay", run, "--force", VARIANT="x")
    assert done.returncode == 4 and "input differs" in done.stderr


def test_a_run_that_drops_media_keeps_no_bytes_and_a_replay_that_needs_them_says_so(tmp_path, env):
    script, run, store = record(tmp_path, env, MOTIF_AI_RUNS_MEDIA="drop")
    phases, _ = phases_of(store, run)
    assert phases["media_in"][0]["stored"] == "dropped" and "ref" not in phases["media_in"][0]
    assert phases["media_in"][0]["sha256"] and not os.path.isdir(store.blob_dir) or not os.listdir(store.blob_dir)
    store.close()
    done = motif(tmp_path, env, "replay", run, "--force")
    assert done.returncode == 4 and "did not keep" in done.stderr and "runs.media" in done.stderr


def test_media_over_the_cap_is_recorded_as_not_kept(tmp_path, env):
    _, run, store = record(tmp_path, env, MOTIF_AI_RUNS_MEDIA_CAP_MB="0")
    phases, _ = phases_of(store, run)
    assert phases["media_in"][0]["stored"] == "over_cap" and phases["media_out"][0]["stored"] == "over_cap"
    assert json.loads(store.list_runs()[0]["config_json"])["provenance"]["media"]["not_stored"] == 2
    store.close()


def test_the_trace_shows_that_a_call_had_media_and_the_command_writes_the_files(tmp_path, env):
    _, run, store = record(tmp_path, env)
    _, op = phases_of(store, run)
    store.close()
    trace = motif(tmp_path, env, "trace", run)
    assert "media:1in/1out" in trace.stdout
    out = tmp_path / "out"
    done = motif(tmp_path, env, "media", run, op[:8], "--out", str(out))
    assert done.returncode == 0, done.stderr
    listed = json.loads(done.stdout)["media"]
    assert [m["direction"] for m in listed] == ["in", "out"] and all(m["file"].startswith(str(out)) for m in listed)
    assert open(listed[0]["file"], "rb").read() == PNG and open(listed[1]["file"], "rb").read() == PNG + b"out"
    assert listed[0]["file"].endswith("in.png")
    again = motif(tmp_path, env, "media", run, op[:8], "--out", str(out))
    assert again.returncode != 0 and "exists" in again.stderr                # nothing is overwritten


def test_the_command_refuses_a_call_without_media(tmp_path, env):
    script = tmp_path / "plain.py"
    script.write_text(APP.replace(', parts=[ImagePart.from_bytes(SENT, name="in.png")]', "").replace(
        'parts=[ImagePart.from_bytes(PNG + b"out", name="out.png")]', "parts=None"))
    assert motif(tmp_path, env, "run", str(script)).returncode == 0
    store = store_of(tmp_path)
    run = store.list_runs()[0]["run_id"]
    op = store._query("SELECT op_id FROM ops WHERE run_id=? AND kind='send'", (run,))[0]["op_id"]
    store.close()
    done = motif(tmp_path, env, "media", run, op, "--out", str(tmp_path / "o"))
    assert done.returncode != 0 and "no recorded media" in done.stderr


RESUME_APP = APP.replace('sys.exit(0)', '''import signal, time
if os.environ.get("KILL"):
    os.kill(os.getpid(), signal.SIGKILL)
    time.sleep(30)
reply = wf.send("A", "and another", parts=[ImagePart.from_bytes(SENT, name="in2.png")])
print("OUT2", reply.content, [(p.kind, len(p.data)) for p in reply.parts or []])''')


def test_a_resume_gives_back_the_media_a_finished_call_made_and_runs_the_rest(tmp_path, env):
    script = tmp_path / "app.py"
    script.write_text(RESUME_APP)
    first = motif(tmp_path, env, "run", str(script), KILL="1")
    assert first.returncode != 0
    store = store_of(tmp_path)
    run = store.list_runs()[0]["run_id"]
    store.close()
    assert model_calls(env) == 1
    done = motif(tmp_path, env, "resume", run)
    assert done.returncode == 0, done.stderr
    assert "OUT drawn [('image', %d)]" % (len(PNG) + 3) in done.stdout          # the first, from the journal
    assert "OUT2 drawn" in done.stdout and model_calls(env) == 2                  # only the second ran


def test_a_resume_of_a_run_that_dropped_media_says_what_it_cannot_give_back(tmp_path, env):
    script = tmp_path / "app.py"
    script.write_text(RESUME_APP)
    motif(tmp_path, env, "run", str(script), KILL="1", MOTIF_AI_RUNS_MEDIA="drop")
    store = store_of(tmp_path)
    run = store.list_runs()[0]["run_id"]
    store.close()
    done = motif(tmp_path, env, "resume", run)
    assert done.returncode != 0 and "did not keep" in done.stderr


def test_the_run_store_keeps_media_files_by_hash_and_checks_them_when_read(tmp_path):
    store = RunStore(str(tmp_path / "r.db"))
    ref = store.put_media(b"abc")
    assert ref == store.put_media(b"abc") and store.read_media(ref) == b"abc"
    path = os.path.join(store.blob_dir, ref.rsplit(":", 1)[1])
    with open(path, "wb") as handle:
        handle.write(b"tampered")
    with pytest.raises(OSError, match="does not match its hash"):
        store.read_media(ref)
    for bad in ("media:sha256:../../etc/passwd", "blob:sha256:" + "0" * 64, "nonsense"):
        with pytest.raises(OSError, match="bad media reference"):
            store.read_media(bad)
    store.close()
