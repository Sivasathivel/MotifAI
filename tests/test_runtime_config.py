import pytest

from motif_ai.runtime.config import ConfigError, load_config


def _w(path, text):
    path.write_text(text)


def test_defaults(tmp_path):
    cfg, root = load_config(str(tmp_path), env={})
    assert (cfg.parallelism, cfg.window, cfg.max_inflight, cfg.capture, cfg.runs_keep) == \
        ("on", 8, 64, "full", 100)
    assert root == str(tmp_path) and cfg.sources == ()


def test_precedence_pyproject_file_env_flags(tmp_path):
    _w(tmp_path / "pyproject.toml",
       '[tool.motif-ai]\nschema = 1\nname = "p"\n[tool.motif-ai.runtime]\nwindow = 2\nmax_inflight = 10\n')
    _w(tmp_path / "motif-ai.toml", '[runtime]\nwindow = 3\n')
    cfg, _ = load_config(str(tmp_path), env={})
    assert (cfg.name, cfg.window, cfg.max_inflight) == ("p", 3, 10)
    cfg, _ = load_config(str(tmp_path), env={"MOTIF_AI_WINDOW": "4"})
    assert cfg.window == 4
    cfg, _ = load_config(str(tmp_path), env={"MOTIF_AI_PARALLELISM": "on"},
                         overrides={"runtime.parallelism": "off"})
    assert cfg.parallelism == "off"


def test_root_found_upwards(tmp_path):
    _w(tmp_path / "pyproject.toml", "")
    sub = tmp_path / "a" / "b"
    sub.mkdir(parents=True)
    assert load_config(str(sub), env={})[1] == str(tmp_path)


def test_providers_and_lists(tmp_path):
    _w(tmp_path / "motif-ai.toml",
       '[runtime.providers."https://api.openai.com"]\nmax_concurrency = 32\n'
       '[observability]\nredact_patterns = ["sk-.*"]\n')
    cfg, _ = load_config(str(tmp_path), env={})
    assert cfg.providers == {"https://api.openai.com": 32}
    assert cfg.redact_patterns == ("sk-.*",)


@pytest.mark.parametrize("text", [
    "schema = 2", "bogus = 1", "[runtime]\nwindow = 0", "[runtime]\nwindow = true",
    '[runtime]\nparallelism = "maybe"', "[runtime]\ncpu_reserve = -1",
    '[observability]\nredact_patterns = ["("]', "[runtime\n",
    '[runtime.providers."x"]\nmax_concurrency = 0', "[runtime]\nnope = 1",
])
def test_invalid_config_raises(tmp_path, text):
    _w(tmp_path / "motif-ai.toml", text)
    with pytest.raises(ConfigError):
        load_config(str(tmp_path), env={})


def test_invalid_env_and_missing_explicit_file(tmp_path):
    with pytest.raises(ConfigError):
        load_config(str(tmp_path), env={"MOTIF_AI_WINDOW": "many"})
    with pytest.raises(ConfigError):
        load_config(str(tmp_path), config_file=str(tmp_path / "nope.toml"), env={})


def test_cpu_reserve_forms(tmp_path):
    assert load_config(str(tmp_path), env={"MOTIF_AI_CPU_RESERVE": "auto"})[0].cpu_reserve == "auto"
    assert load_config(str(tmp_path), env={"MOTIF_AI_CPU_RESERVE": "2"})[0].cpu_reserve == 2


def test_agentos_retention_overrides_everything(tmp_path):
    (tmp_path / "motif-ai.toml").write_text("[runs]\nkeep = 50\n")
    cfg, _ = load_config(str(tmp_path), env={"MOTIF_AI_RUNS_KEEP": "40", "MOTIF_AGENTOS_RUNS_KEEP": "7"})
    assert (cfg.runs_keep, cfg.retention_source) == (7, "agentos")
    cfg, _ = load_config(str(tmp_path), env={"MOTIF_AI_RUNS_KEEP": "40"})
    assert (cfg.runs_keep, cfg.retention_source) == (40, "config")
    assert load_config(str(tmp_path), env={"MOTIF_AGENTOS_RUNS_KEEP": ""})[0].retention_source == "config"


@pytest.mark.parametrize("bad", ["0", "-3", "1.5", "x"])
def test_agentos_retention_invalid(tmp_path, bad):
    with pytest.raises(ConfigError):
        load_config(str(tmp_path), env={"MOTIF_AGENTOS_RUNS_KEEP": bad})


def test_loops_setting_defaults_on_and_can_be_turned_off(tmp_path):
    from motif_ai.runtime.config import ConfigError, load_config
    cfg, _ = load_config(str(tmp_path), env={})
    assert cfg.loops == "on" and cfg.to_dict()["runtime"]["loops"] == "on"
    cfg, _ = load_config(str(tmp_path), env={"MOTIF_AI_LOOPS": "off"})
    assert cfg.loops == "off"
    cfg, _ = load_config(str(tmp_path), env={}, overrides={"runtime.loops": "off"})
    assert cfg.loops == "off"
    try:
        load_config(str(tmp_path), env={"MOTIF_AI_LOOPS": "maybe"})
    except ConfigError as exc:
        assert "loops" in str(exc)
    else:
        raise AssertionError("an invalid value must be refused")
