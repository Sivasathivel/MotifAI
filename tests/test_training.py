"""M11a: the trainer/inference-server integration seam (contracts, not the platforms)."""
from __future__ import annotations

import json

import pytest

from motif_ai.cli import main
from motif_ai.runtime import training as T
from motif_ai.runtime.config import Config, _FIELD_OF_KEY, _KEYS, load_config
from motif_ai.runtime.runstore import RunStore


# -- ModelHandle / JobSpec / JobStatus ---------------------------------------------------------
def test_model_handle_ref_roundtrip_and_validation():
    h = T.ModelHandle(model_id="m", version="v2", backend="fixture", is_delta=True, base="gpt-x",
                      provenance={"job_id": "j1"})
    assert h.ref() == "model:fixture:m:v2"
    assert T.ModelHandle.parse(h.to_dict()) == h
    with pytest.raises(ValueError):
        T.ModelHandle(model_id="bad id", version="v1", backend="fixture")


def test_job_spec_validation():
    T.JobSpec(model_id="m", base_model="gpt", dataset="/d.jsonl").validate()
    with pytest.raises(T.TrainingError):
        T.JobSpec(model_id="m", base_model="gpt", dataset="").validate()
    with pytest.raises(T.TrainingError):
        T.JobSpec(model_id="m", base_model="gpt", dataset="/d", mode="nope").validate()


# -- backends and the registry -----------------------------------------------------------------
def test_fixture_trainer_and_result():
    ft = T.FixtureTrainer()
    job = ft.submit(T.JobSpec(model_id="m", base_model="gpt", dataset="/d.jsonl"))
    status = ft.status(job)
    assert status.done and status.state == "completed"
    handle = ft.result(job)
    assert handle.is_delta and handle.base == "gpt" and handle.model_id == "m"
    assert list(ft.stream_metrics(job)) == [{"loss": 0.0}]


def test_fixture_trainer_cancel_and_unknown_job():
    ft = T.FixtureTrainer()
    with pytest.raises(T.TrainingError):
        ft.status("nope")
    ft.cancel("nope")                                    # no job: quietly ignored


def test_noop_trainer_refuses_clearly():
    with pytest.raises(T.TrainingError):
        T.NoOpTrainer().submit(T.JobSpec(model_id="m", base_model="g", dataset="/d"))


def test_register_and_get_trainer():
    assert T.get_trainer("none").name == "none"
    assert T.get_trainer("").name == "none"
    ft = T.FixtureTrainer()
    T.register_trainer("unit-fixture", ft, replace=True)
    assert T.get_trainer("unit-fixture") is ft
    assert "unit-fixture" in T.known_trainers()
    with pytest.raises(ValueError):
        T.register_trainer("unit-fixture", ft)           # duplicate without replace
    with pytest.raises(ValueError):
        T.register_trainer("none", ft, replace=True)     # 'none' is built in
    with pytest.raises(T.TrainingError):
        T.get_trainer("never-registered")


def test_result_raises_when_not_completed():
    class Failing(T.TrainingBackend):
        name = "failing"
        def submit(self, spec): return "j"
        def status(self, job_id): return T.JobStatus(job_id="j", state="failed", error="boom")
    with pytest.raises(T.TrainingError):
        Failing().result("j")


# -- promotion policy and the inference binding ------------------------------------------------
def _handle(model_id="m", version="v1"):
    return T.ModelHandle(model_id=model_id, version=version, backend="fixture", is_delta=True, base="gpt")


def test_binding_deploy_current_history_rollback():
    b = T.InferenceBinding()
    h1, h2 = _handle(version="v1"), _handle(version="v2")
    b.deploy(h1)
    b.deploy(h2)
    assert b.current("m") == h2
    assert b.models() == ["m"]
    back = b.rollback("m")
    assert back == h1 and b.current("m") == h1
    chosen = b.rollback("m", to_version="v2")
    assert chosen == h2


def test_rollback_without_history_raises():
    b = T.InferenceBinding()
    with pytest.raises(T.TrainingError):
        b.rollback("m")
    b.deploy(_handle(version="v1"))
    with pytest.raises(T.TrainingError):
        b.rollback("m")                                  # only one version, nothing earlier
    b.deploy(_handle(version="v9"))
    with pytest.raises(T.TrainingError):
        b.rollback("m", to_version="missing")            # named version not in history


def test_promotion_policy_gates_deploy():
    b = T.InferenceBinding()

    class Deny(T.PromotionPolicy):
        def allow(self, handle, status):
            return False, "eval not run"

    with pytest.raises(T.PromotionRefused):
        b.deploy(_handle(), policy=Deny())
    assert b.current("m") is None                        # nothing served on refusal

    T.set_promotion_policy(Deny())
    try:
        assert T.get_promotion_policy().allow(_handle(), T.JobStatus("", "completed"))[0] is False
        with pytest.raises(T.PromotionRefused):
            b.deploy(_handle())
    finally:
        T.set_promotion_policy(None)
    b.deploy(_handle())                                  # default policy allows
    assert b.current("m") is not None


def test_pause_blocks_deploy_resume_restores():
    b = T.InferenceBinding()
    b.deploy(_handle(version="v1"))
    b.pause("m")
    assert b.is_paused("m")
    with pytest.raises(T.PromotionRefused):
        b.deploy(_handle(version="v2"))
    b.rollback("m", to_version="v1")                     # rollback is allowed while paused
    b.resume("m")
    assert not b.is_paused("m")
    b.deploy(_handle(version="v2"))
    assert b.current("m").version == "v2"
    b.stop("m")
    assert b.is_paused("m")


def test_set_promotion_policy_type_checked():
    with pytest.raises(TypeError):
        T.set_promotion_policy(object())


# -- signals land on the event bus (no secrets) ------------------------------------------------
def test_signals_emit_on_bus(monkeypatch):
    seen = []
    monkeypatch.setattr("motif_ai.events.emit", lambda name, data: seen.append((name, data)))
    h = _handle(version="v3")
    b = T.InferenceBinding()
    b.deploy(h)
    b.deploy(_handle(version="v4"))
    b.rollback("m")
    b.pause("m")
    names = [n for n, _ in seen]
    assert T.EVENT_DEPLOYED in names and T.EVENT_ROLLED_BACK in names and T.EVENT_LOOP in names
    for _, data in seen:
        blob = json.dumps(data)
        assert "secret" not in blob.lower() and "api_key" not in blob.lower()
    T.signal_epoch("j", 1, {"loss": 0.1})
    T.signal_completed("j", h)
    assert seen[-2][0] == T.EVENT_EPOCH and seen[-1][0] == T.EVENT_COMPLETED


# -- the data socket ---------------------------------------------------------------------------
def _seed(tmp_path):
    store = RunStore(str(tmp_path / "s.db"), create=True)
    store.begin_run(run_id="r1", application_id="app", argv=[], code_hash="h", config={}, host={})
    conn = store._conn
    for op, agent, user, reply in (("o1", "A", "hello SECRET42", "hi there"),
                                   ("o2", "A", "second turn", "second reply")):
        conn.execute("INSERT INTO ops(run_id, op_id, seq, kind, workflow_id, agent_id, state, issued, started, ended)"
                     " VALUES ('r1',?,1,'agent','w',?, 'done',1,1,2)", (op, agent))
        conn.execute("INSERT INTO turn_provenance(run_id, op_id, workflow_id, agent_id, conversation_id, turn,"
                     " model_json, phases_json, reply_text, system_prompt) VALUES ('r1',?,'w',?,'c',1,?,?,?,?)",
                     (op, agent, json.dumps([{"model": "m"}]),
                      json.dumps({"input": user, "prompt_hash": "h"}), reply, "be helpful"))
    # a turn with no captured input is skipped
    conn.execute("INSERT INTO ops(run_id, op_id, seq, kind, workflow_id, agent_id, state, issued, started, ended)"
                 " VALUES ('r1','o3',1,'agent','w','A','done',1,1,2)")
    conn.execute("INSERT INTO turn_provenance(run_id, op_id, workflow_id, agent_id, conversation_id, turn,"
                 " model_json, phases_json, reply_text, system_prompt) VALUES ('r1','o3','w','A','c',1,?,?,?,?)",
                 (json.dumps([{"model": "m"}]), json.dumps({"prompt_hash": "h"}), "orphan reply", "sys"))
    conn.execute("INSERT INTO events(run_id, seq, op_id, workflow_id, agent_id, node_id, kind, data)"
                 " VALUES ('r1',1,'o1','w','A',NULL,'custom',?)", (json.dumps({"rewards": {"A": 0.75}}),))
    store.finish_run("r1", "ok", 0)
    return store


def test_export_sft_with_redaction(tmp_path):
    store = _seed(tmp_path)
    try:
        out = T.export_training_data(store, mode="sft", redact=lambda s: s.replace("SECRET42", "[redacted]"))
    finally:
        store.close()
    recs = out["records_list"]
    assert out["records"] == 2 and out["runs"] == 1 and out["rewards_present"] is None
    first = recs[0]
    assert first["messages"][0] == {"role": "system", "content": "be helpful"}
    assert first["messages"][1]["content"] == "hello [redacted]"
    assert first["completion"] == "hi there"


def test_export_rl_reads_rewards(tmp_path):
    store = _seed(tmp_path)
    try:
        out = T.export_training_data(store, mode="rl")
    finally:
        store.close()
    recs = out["records_list"]
    assert out["rewards_present"] is True
    assert recs[0]["state"] == "hello SECRET42" and recs[0]["action"] == "hi there"
    assert recs[0]["reward"] == 0.75


def test_export_writes_jsonl(tmp_path):
    store = _seed(tmp_path)
    path = str(tmp_path / "ds.jsonl")
    try:
        out = T.export_training_data(store, mode="sft", out=path)
    finally:
        store.close()
    assert out["path"] == path and "records_list" not in out
    lines = [json.loads(line) for line in open(path, encoding="utf-8")]
    assert len(lines) == 2 and lines[0]["completion"] == "hi there"


def test_export_rejects_bad_mode(tmp_path):
    store = RunStore(str(tmp_path / "s.db"), create=True)
    try:
        with pytest.raises(T.TrainingError):
            T.export_training_data(store, mode="nope")
    finally:
        store.close()


# -- config key --------------------------------------------------------------------------------
def test_config_key_and_env(tmp_path):
    assert Config().training_backend == "none"
    assert Config().to_dict()["training"] == {"backend": "none"}
    assert _KEYS["training.backend"][2] == "MOTIF_AI_TRAINING_BACKEND"
    assert _FIELD_OF_KEY["training.backend"] == "training_backend"
    cfg = load_config(str(tmp_path), env={"MOTIF_AI_TRAINING_BACKEND": "fixture"})[0]
    assert cfg.training_backend == "fixture"


# -- CLI ----------------------------------------------------------------------------------------
def test_cli_backends(capsys):
    assert main(["train", "backends"]) == 0
    assert "none" in capsys.readouterr().out


def test_cli_submit_and_status(capsys, monkeypatch):
    T.register_trainer("cli-fixture", T.FixtureTrainer(), replace=True)
    rc = main(["train", "submit", "--model-id", "m", "--base", "gpt", "--dataset", "/d.jsonl",
               "--backend", "cli-fixture", "--json"])
    assert rc == 0
    job = json.loads(capsys.readouterr().out)["job_id"]
    assert main(["train", "status", job, "--backend", "cli-fixture", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["state"] == "completed"


def test_cli_submit_none_backend_exits_5(capsys):
    assert main(["train", "submit", "--model-id", "m", "--base", "g", "--dataset", "/d"]) == 5


def test_cli_train_no_subcommand_exits_2():
    assert main(["train"]) == 2


def test_cli_data_against_store(tmp_path, monkeypatch, capsys):
    store = _seed(tmp_path)
    store.close()
    # point open_all at this store only
    monkeypatch.setattr("motif_ai.runtime.runstore.open_all",
                        lambda app=None: iter([RunStore(str(tmp_path / "s.db"))]))
    rc = main(["train", "data", "--mode", "sft", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["records"] == 2 and len(payload["records_list"]) == 2
