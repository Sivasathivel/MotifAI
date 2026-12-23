"""Sizing of the embedder and vector search from the CPUs (runtime/tuning.py)."""
from motif_ai.runtime import tuning
from motif_ai.runtime.config import load_config
from motif_ai.runtime.resources import Resources


def _res(cpus, quota=None):
    return Resources(platform="linux", cpu_count=cpus, cpus_allowed=cpus, cpu_quota=quota,
                     cpu_eff=cpus, memory_bytes=None, memory_source=None, pressure=None)


def test_threads_and_slots_follow_the_cpu_permits():
    # permits = cpus - 1 for 4 or more CPUs; threads = clamp(permits // 2, 1, 4)
    assert tuning.plan(_res(8), load=0)[:2] == (3, 2)
    assert tuning.plan(_res(16), load=0)[:2] == (4, 3)
    assert tuning.plan(_res(32), load=0)[:2] == (4, 7)
    assert tuning.plan(_res(2), load=0)[:2] == (1, 2)
    assert tuning.plan(_res(1), load=0)[:2] == (1, 2)


def test_busy_cpus_at_launch_are_deducted_but_never_below_one():
    assert tuning.plan(_res(8), load=3)[:2] == (2, 2)
    assert tuning.plan(_res(8), load=6)[:2] == (1, 2)
    assert tuning.plan(_res(2), load=50)[0] == 1


def test_an_explicit_value_wins_over_the_computed_one():
    assert tuning.plan(_res(8), threads=2, slots=9, load=0)[:2] == (2, 9)
    assert tuning.plan(_res(8), threads="auto", slots=9, load=0)[:2] == (3, 9)


def test_the_load_is_capped_at_half_the_permits_and_skipped_where_unknown(monkeypatch):
    monkeypatch.setattr(tuning.os, "getloadavg", lambda: (50.0, 50.0, 50.0), raising=False)
    assert tuning.launch_load(_res(8), 7) == 3                  # half of 7 permits
    assert tuning.launch_load(_res(8, quota=2.0), 1) == 0        # a CPU-limited container
    monkeypatch.delattr(tuning.os, "getloadavg")
    assert tuning.launch_load(_res(8), 7) == 0                   # Windows


def test_config_keys_are_validated(tmp_path):
    (tmp_path / "motif-ai.toml").write_text(
        'schema = 1\n[runtime]\nvector_slots = 3\nvector_wait = "off"\nembedder_threads = "auto"\n')
    config, _ = load_config(str(tmp_path), env={})
    assert (config.vector_slots, config.vector_wait, config.embedder_threads) == (3, "off", "auto")
    for bad in ('vector_slots = 0', 'vector_wait = "maybe"', 'embedder_threads = "many"'):
        (tmp_path / "motif-ai.toml").write_text(f"schema = 1\n[runtime]\n{bad}\n")
        try:
            load_config(str(tmp_path), env={})
        except Exception as exc:
            assert "runtime" in str(exc)
        else:
            raise AssertionError(bad)
    (tmp_path / "motif-ai.toml").write_text("schema = 1\n")
    config, _ = load_config(str(tmp_path), env={"MOTIF_AI_VECTOR_SLOTS": "5"})
    assert config.vector_slots == 5 and config.vector_wait == "on"      # under the runtime a search waits for a slot


def test_agent_fifo_keys_have_the_recommended_defaults_and_are_validated(tmp_path):
    (tmp_path / "motif-ai.toml").write_text("schema = 1\n")
    config, _ = load_config(str(tmp_path), env={})
    assert (config.agent_fifo, config.agent_fifo_timeout_s, config.agent_fifo_on_timeout) == \
        ("on", 60.0, "warn")
    for bad in ('agent_fifo = "maybe"', "agent_fifo_timeout_s = -1",
                'agent_fifo_on_timeout = "ignore"'):
        (tmp_path / "motif-ai.toml").write_text(f"schema = 1\n[runtime]\n{bad}\n")
        try:
            load_config(str(tmp_path), env={})
        except Exception as exc:
            assert "runtime" in str(exc)
        else:
            raise AssertionError(bad)


def test_cpu_permits_follow_the_permits_less_the_busy_cpus():
    assert tuning.cpu_permit_count(_res(8), load=0) == 7
    assert tuning.cpu_permit_count(_res(8), load=3) == 4
    assert tuning.cpu_permit_count(_res(2), load=50) == 1            # never below one
    assert tuning.cpu_permit_count(_res(8), setting=3, load=0) == 3   # an explicit number wins
    assert tuning.cpu_permit_count(_res(8), setting="off", load=0) is None


def test_cpu_permits_key_accepts_auto_off_or_a_number(tmp_path):
    (tmp_path / "motif-ai.toml").write_text("schema = 1\n")
    assert load_config(str(tmp_path), env={})[0].cpu_permits == "off"     # measured slower than plain
    for text, want in (('"auto"', "auto"), ('"off"', "off"), ("4", 4)):
        (tmp_path / "motif-ai.toml").write_text(f"schema = 1\n[runtime]\ncpu_permits = {text}\n")
        assert load_config(str(tmp_path), env={})[0].cpu_permits == want
    (tmp_path / "motif-ai.toml").write_text('schema = 1\n[runtime]\ncpu_permits = "lots"\n')
    try:
        load_config(str(tmp_path), env={})
    except Exception as exc:
        assert "runtime" in str(exc)
    else:
        raise AssertionError("accepted a bad value")


def test_tool_loop_lag_key_defaults_to_half_a_second_and_is_validated(tmp_path):
    (tmp_path / "motif-ai.toml").write_text("schema = 1\n")
    assert load_config(str(tmp_path), env={})[0].tool_loop_lag_warn_s == 0.5
    (tmp_path / "motif-ai.toml").write_text("schema = 1\n[runtime]\ntool_loop_lag_warn_s = -1\n")
    try:
        load_config(str(tmp_path), env={})
    except Exception as exc:
        assert "runtime" in str(exc)
    else:
        raise AssertionError("accepted a negative value")


def test_episode_concurrency_defaults_to_on_and_takes_on_or_off(tmp_path):
    (tmp_path / "motif-ai.toml").write_text("schema = 1\n")
    assert load_config(str(tmp_path), env={})[0].episode_concurrency == "on"
    (tmp_path / "motif-ai.toml").write_text('schema = 1\n[runtime]\nepisode_concurrency = "off"\n')
    assert load_config(str(tmp_path), env={})[0].episode_concurrency == "off"
    (tmp_path / "motif-ai.toml").write_text('schema = 1\n[runtime]\nepisode_concurrency = "maybe"\n')
    try:
        load_config(str(tmp_path), env={})
    except Exception:
        pass
    else:
        raise AssertionError("accepted a value that is neither on nor off")


def test_vector_timeout_floor_defaults_to_half_a_second_and_zero_leaves_it_alone(tmp_path):
    (tmp_path / "motif-ai.toml").write_text("schema = 1\n")
    assert load_config(str(tmp_path), env={})[0].vector_timeout_s == 0.5
    assert load_config(str(tmp_path), env={"MOTIF_AI_VECTOR_TIMEOUT_S": "0"})[0].vector_timeout_s == 0
    try:
        load_config(str(tmp_path), env={"MOTIF_AI_VECTOR_TIMEOUT_S": "-1"})
    except Exception:
        pass
    else:
        raise AssertionError("accepted a negative timeout")
