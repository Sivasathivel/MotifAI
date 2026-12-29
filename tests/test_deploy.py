"""M10a: ``motif-ai deploy`` — the contract between a run and a ref, the context, the files and the image build
(MOTIF-DEPLOY-SPEC-001 §13).  Real temporary git repositories and a fake container engine on PATH."""
from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess

import pytest

from motif_ai import __version__
from motif_ai.cli import main
from motif_ai.runtime import coderef, runstore
from motif_ai.runtime.deploy import deps, engine, names, settings, source, targets
from motif_ai.runtime.deploy import service
from motif_ai.runtime.deploy.errors import DeployError

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
IDENT = ["-c", "user.email=t@example.com", "-c", "user.name=t", "-c", "commit.gpgsign=false"]
BASE = "registry.example.com/base/python@sha256:" + "a" * 64
APP = "from motif_ai import Workflow\n\ndef make(session):\n    return None\n"


def git(repo, *args):
    done = subprocess.run(["git", *IDENT, "-C", str(repo), *args], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


@pytest.fixture
def data(tmp_path, monkeypatch):
    path = tmp_path / "data"
    monkeypatch.setenv("MOTIF_AI_DATA_DIR", str(path))
    return path


@pytest.fixture
def repo(tmp_path, data, monkeypatch):
    path = tmp_path / "repo"
    path.mkdir()
    git(path, "init", "-q", "-b", "main")
    (path / "app.py").write_text(APP)
    (path / "requirements.txt").write_text("requests==2.31.0\n")
    git(path, "add", ".")
    git(path, "commit", "-q", "-m", "one")
    monkeypatch.chdir(path)
    for name in ("MOTIF_AI_DEPLOY_BASE_IMAGE", "MOTIF_AI_DEPLOY_REGISTRY"):
        monkeypatch.delenv(name, raising=False)
    return path


def make_run(repo, status="completed", commit=None, dirty=False, diff_hash=None, sdk=None, source_kind="git",
             app="deploy-test"):
    """A finished run in the store, as the launcher records one."""
    store = runstore.RunStore(runstore.db_path_for(app))
    run_id = f"run-{os.urandom(4).hex()}"
    ref = {"source": source_kind, "commit": commit or git(repo, "rev-parse", "HEAD"), "branch": "main", "tags": [],
           "dirty": dirty, "diff_hash": diff_hash, "root": str(repo)}
    store.begin_run(run_id=run_id, application_id=app, argv=["app.py"], code_hash=None, config={}, host={},
                    code_ref=ref if source_kind == "git" else None)
    store.set_run_note(run_id, "replay_code", {"motif_ai": sdk or __version__, "files": {}})
    store.finish_run(run_id, status, 0 if status == "completed" else 1)
    store.close()
    return run_id


@pytest.fixture
def fake_engine(tmp_path, monkeypatch):
    """A ``docker`` on PATH that logs its arguments; it never runs a container."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "engine.log"
    script = bin_dir / "docker"
    script.write_text(f"""#!/bin/sh
echo "$@" >> {log}
if [ "$1" = push ]; then echo "tag: digest: sha256:{'b' * 64} size: 1234"; fi
exit 0
""")
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    return log


def request(repo, run, **kw):
    base = dict(ref="main", run=run, path="app.py", workflow="make", repo=str(repo), base_image=BASE)
    base.update(kw)
    return service.Request(**base)


def code_of(call):
    with pytest.raises(DeployError) as info:
        call()
    return info.value.code, str(info.value)


# -- names ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("bad", ["", "-x", "a..b", "a@{u}", "a b", "x;rm", "a/", "x.lock", "a\nb"])
def test_refs_with_odd_characters_are_refused(bad):
    assert code_of(lambda: names.check_ref(bad))[0] == 2


def test_names_that_reach_files_are_checked():
    assert names.check_base_image(BASE) == BASE
    assert code_of(lambda: names.check_base_image("python:3.12"))[0] == 6          # a tag moves
    assert code_of(lambda: names.check_base_image("py thon@sha256:" + "a" * 64))[0] == 2
    assert code_of(lambda: names.check_app_path("../x.py"))[0] == 2
    assert code_of(lambda: names.check_app_path("/x.py"))[0] == 2
    assert code_of(lambda: names.check_env_name("A B"))[0] == 2
    assert code_of(lambda: names.check_label("Bad_Name"))[0] == 2
    assert code_of(lambda: names.check_port(0))[0] == 2 and code_of(lambda: names.check_port(True))[0] == 2
    assert names.slug("My App_2.py") == "my-app-2-py"


# -- the contract --------------------------------------------------------------------------------
@needs_git
def test_a_run_of_the_ref_is_promoted(repo):
    res = service.plan(request(repo, make_run(repo)))
    p = res.plan
    assert p.commit == git(repo, "rev-parse", "HEAD") and p.image == f"motif-app:{p.commit[:12]}"
    assert p.install_sdk and p.has_requirements and p.base_image == BASE and p.sdk == __version__


@needs_git
def test_runs_that_do_not_match_the_ref_are_refused_with_7(repo):
    assert code_of(lambda: service.plan(request(repo, make_run(repo, status="failed"))))[0] == 7
    assert code_of(lambda: service.plan(request(repo, make_run(repo, commit="f" * 40))))[0] == 7
    assert code_of(lambda: service.plan(request(repo, make_run(repo, source_kind="none"))))[0] == 7
    assert code_of(lambda: service.plan(request(repo, make_run(repo, sdk="0.0.1"))))[0] == 7
    assert code_of(lambda: service.plan(request(repo, "no-such-run")))[0] == 2
    code, text = code_of(lambda: service.plan(request(repo, make_run(repo, dirty=True, diff_hash="x"))))
    assert code == 7 and "--allow-dirty-run" in text


@needs_git
def test_a_dirty_run_needs_the_flag_and_the_same_changes(repo):
    (repo / "app.py").write_text(APP + "# edit\n")
    ref, _ = coderef.collect(str(repo))
    run = make_run(repo, dirty=True, diff_hash=ref["diff_hash"])
    res = service.plan(request(repo, run, allow_dirty_run=True))
    assert res.plan.dirty_run and any("uncommitted" in w for w in res.plan.warnings)
    (repo / "app.py").write_text(APP + "# another edit\n")                          # the changes moved on
    assert code_of(lambda: service.plan(request(repo, run, allow_dirty_run=True)))[0] == 7


@needs_git
def test_the_ref_must_exist_and_the_script_must_be_in_it(repo):
    run = make_run(repo)
    assert code_of(lambda: service.plan(request(repo, run, ref="nope")))[0] == 2
    assert code_of(lambda: service.plan(request(repo, run, path="other.py")))[0] == 2


@needs_git
def test_a_missing_sdk_note_is_a_warning(repo):
    run = make_run(repo)
    store = runstore.RunStore(runstore.db_path_for("deploy-test"), create=False)
    store.set_run_note(run, "replay_code", None)
    store.close()
    assert any("SDK version" in w for w in service.plan(request(repo, run)).plan.warnings)


# -- dependencies --------------------------------------------------------------------------------
def test_requirements_are_judged_line_by_line():
    assert deps.read("requests==2.31.0\nnumpy[extra]==1.2 ; python_version>'3'\n# c\n").pinned
    assert deps.read("requests==2.31.0 --hash=sha256:" + "a" * 64 + "\n").pinned
    bad = deps.read("requests>=2\n-e .\ngit+https://x/y\n")
    assert not bad.pinned and len(bad.problems) == 3
    assert not deps.read(None).present


@needs_git
def test_unpinned_dependencies_are_refused_with_6_unless_allowed(repo):
    (repo / "requirements.txt").write_text("requests>=2\n")
    git(repo, "commit", "-q", "-am", "loose")
    run = make_run(repo)
    code, text = code_of(lambda: service.plan(request(repo, run)))
    assert code == 6 and "--allow-unpinned" in text
    assert any("not pinned" in w for w in service.plan(request(repo, run, allow_unpinned=True)).plan.warnings)


@needs_git
def test_no_requirements_file_is_a_refusal_too(repo):
    git(repo, "rm", "-q", "requirements.txt")
    git(repo, "commit", "-q", "-m", "none")
    run = make_run(repo)
    assert code_of(lambda: service.plan(request(repo, run)))[0] == 6
    res = service.plan(request(repo, run, allow_unpinned=True))
    assert not res.plan.has_requirements and res.plan.install_sdk


@needs_git
def test_a_pinned_sdk_is_not_installed_twice(repo):
    (repo / "requirements.txt").write_text(f"motif-ai=={__version__}\n")
    git(repo, "commit", "-q", "-am", "pin")
    assert not service.plan(request(repo, make_run(repo))).plan.install_sdk


# -- secrets and the files -----------------------------------------------------------------------
@needs_git
def test_files_that_look_secret_are_refused_by_name_only(repo):
    (repo / ".env").write_text("KEY=hunter2-hunter2-hunter2\n")
    git(repo, "add", "-f", ".env")
    git(repo, "commit", "-q", "-m", "env")
    run = make_run(repo)
    code, text = code_of(lambda: service.plan(request(repo, run)))
    assert code == 6 and ".env" in text and "hunter2" not in text
    assert service.plan(request(repo, run, allow_files=[".env"])).plan.files >= 3          # listed on purpose
    assert source.is_secret_name("deploy/id_rsa") and source.is_secret_name("a/server.pem")
    assert not source.is_secret_name(".env.example") and not source.is_secret_name("key_notes.txt")


@needs_git
def test_a_credential_inside_a_file_is_refused_without_repeating_it(repo):
    key = "sk-" + "A1b2C3d4" * 4
    (repo / "settings.py").write_text(f'KEY = "{key}"\n')
    git(repo, "add", "settings.py")
    git(repo, "commit", "-q", "-m", "oops")
    code, text = code_of(lambda: service.plan(request(repo, make_run(repo))))
    assert code == 6 and "settings.py" in text and key not in text


@needs_git
def test_an_environment_secret_in_a_file_is_refused(repo, monkeypatch):
    monkeypatch.setenv("MY_SERVICE_TOKEN", "tok-7f3a9c1e2b4d5a6f")
    (repo / "conf.txt").write_text("x tok-7f3a9c1e2b4d5a6f y\n")
    git(repo, "add", "conf.txt")
    git(repo, "commit", "-q", "-m", "conf")
    code, text = code_of(lambda: service.plan(request(repo, make_run(repo))))
    assert code == 6 and "conf.txt" in text and "tok-7f3a" not in text


@needs_git
def test_a_submodule_is_refused(repo):
    git(repo, "update-index", "--add", "--cacheinfo", f"160000,{git(repo, 'rev-parse', 'HEAD')},vendor/sub")
    git(repo, "commit", "-q", "-m", "gitlink")
    code, text = code_of(lambda: service.plan(request(repo, make_run(repo))))
    assert code == 6 and "submodule" in text


def test_names_that_leave_the_context_are_refused():
    for bad in ("../x", "/etc/passwd", "a/../b", "a//b", "a\\b", ""):
        assert code_of(lambda: source._check_member(bad))[0] == 6


@needs_git
def test_the_context_is_private_and_the_files_have_normal_modes(repo, tmp_path):
    (repo / "run.sh").write_text("#!/bin/sh\n")
    (repo / "run.sh").chmod(0o4777)
    git(repo, "add", "run.sh")
    git(repo, "commit", "-q", "-m", "x")
    root = str(repo)
    commit = source.resolve(root, "main")
    ctx = source.extract(root, commit, source.tree(root, commit), parent=str(tmp_path))
    try:
        assert stat.S_IMODE(os.stat(ctx.directory).st_mode) == 0o700
        mode = stat.S_IMODE(os.stat(os.path.join(ctx.directory, "run.sh")).st_mode)
        assert mode & 0o7000 == 0 and mode in (0o755, 0o644)
        assert os.stat(os.path.join(ctx.directory, "app.py")).st_mtime == 0
        assert ctx.names() == sorted(ctx.names()) and ctx.context_hash
    finally:
        source.remove_tree(ctx.directory)
    assert not os.path.exists(ctx.directory)


# -- the base image and the registry -------------------------------------------------------------
@needs_git
def test_without_a_base_image_a_script_is_told_which_key(repo):
    run = make_run(repo)
    io = settings.Io(interactive=lambda: False)
    code, text = code_of(lambda: service.plan(request(repo, run, base_image=None), io))
    assert code == 2 and "[deploy] base_image" in text and "--base-image" in text
    code, _ = code_of(lambda: service.plan(request(repo, run, base_image="python:3.12"), io))
    assert code == 6
    cfg = service.plan(request(repo, run, base_image=None, configured_base_image=BASE), io)
    assert cfg.plan.base_image == BASE


@needs_git
def test_in_a_terminal_the_base_image_is_asked_once_and_saved_only_on_yes(repo):
    run = make_run(repo)
    answers = iter([BASE, "y"])
    said = []
    io = settings.Io(ask=lambda prompt: next(answers), interactive=lambda: True, say=said.append)
    assert service.plan(request(repo, run, base_image=None), io).plan.base_image == BASE
    text = (repo / "motif-ai.toml").read_text()
    assert "[deploy]" in text and BASE in text and said
    (repo / "motif-ai.toml").unlink()
    answers = iter([BASE, "n"])
    io = settings.Io(ask=lambda prompt: next(answers), interactive=lambda: True, say=said.append)
    service.plan(request(repo, run, base_image=None), io)
    assert not (repo / "motif-ai.toml").exists()


def test_a_deploy_section_that_exists_is_never_edited(tmp_path):
    (tmp_path / "motif-ai.toml").write_text('[deploy]\nregistry = "r.io/x"\n')
    message = settings.save_key(str(tmp_path), "base_image", BASE)
    assert "yourself" in message and (tmp_path / "motif-ai.toml").read_text() == '[deploy]\nregistry = "r.io/x"\n'


@needs_git
def test_the_registry_names_the_image(repo):
    res = service.plan(request(repo, make_run(repo), registry="registry.example.com/team"))
    assert res.plan.image == f"registry.example.com/team/app:{res.plan.commit[:12]}"
    assert code_of(lambda: service.plan(request(repo, make_run(repo), registry="http://x")))[0] == 2
    assert code_of(lambda: service.plan(request(repo, make_run(repo), image="app:1", push=True)))[0] == 2


# -- plan changes nothing; build writes ----------------------------------------------------------
@needs_git
def test_plan_writes_nothing(repo, tmp_path):
    run = make_run(repo)
    before = sorted(os.listdir(repo)) + sorted(os.listdir(tmp_path))
    service.plan(request(repo, run))
    assert sorted(os.listdir(repo)) + sorted(os.listdir(tmp_path)) == before


@needs_git
def test_a_dry_run_writes_the_files_but_not_the_app_and_calls_no_engine(repo, tmp_path, fake_engine):
    out = tmp_path / "dry"
    res = service.build(request(repo, make_run(repo), out=str(out), dry_run=True, target="compose"))
    assert res.status == "dry-run"
    assert sorted(os.listdir(out)) == ["Dockerfile", "compose.yaml", "context.txt", "plan.json", "run.sh"]
    assert "app.py" in (out / "context.txt").read_text()
    assert not fake_engine.exists()
    store = runstore.RunStore(runstore.db_path_for("deploy-test"), create=False)
    assert store.deployments() == []
    store.close()
    assert not [n for n in os.listdir(tmp_path) if n.startswith("motif-deploy-")]        # the scratch is gone


@needs_git
def test_a_build_writes_the_folder_calls_the_engine_and_records_the_deployment(repo, tmp_path, fake_engine):
    run = make_run(repo)
    out = tmp_path / "out"
    res = service.build(request(repo, run, out=str(out), registry="registry.example.com/team", push=True))
    assert res.status == "pushed" and res.image_digest == "sha256:" + "b" * 64
    assert (out / "app" / "app.py").read_text() == APP and (out / "app" / "requirements.txt").is_file()
    calls = fake_engine.read_text().splitlines()
    assert calls[0].startswith("build -t registry.example.com/team/app:") and calls[1].startswith("push ")
    docker = (out / "Dockerfile").read_text()
    assert docker.startswith("# generated") and f"FROM {BASE}" in docker and "USER 10001:10001" in docker
    entry = [l for l in docker.splitlines() if l.startswith("ENTRYPOINT ")][0][len("ENTRYPOINT "):]
    assert json.loads(entry)[:3] == ["motif-ai", "serve", "app.py"]
    assert f'LABEL ai.motif.commit="{res.plan.commit}"' in docker and f'LABEL ai.motif.run="{run}"' in docker
    store = runstore.RunStore(runstore.db_path_for("deploy-test"), create=False)
    row = store.deployments()[0]
    store.close()
    assert row["run_id"] == run and row["status"] == "pushed" and row["image_digest"] == "sha256:" + "b" * 64
    assert json.loads(row["plan_json"])["commit"] == res.plan.commit


@needs_git
def test_a_failing_build_records_nothing(repo, tmp_path, monkeypatch):
    script = tmp_path / "bin" / "docker"
    script.parent.mkdir()
    script.write_text("#!/bin/sh\necho 'boom: no such base' >&2\nexit 3\n")
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{script.parent}{os.pathsep}{os.environ['PATH']}")
    code, text = code_of(lambda: service.build(request(repo, make_run(repo), out=str(tmp_path / "o"))))
    assert code == 1 and "boom" in text
    store = runstore.RunStore(runstore.db_path_for("deploy-test"), create=False)
    assert store.deployments() == []
    store.close()


@needs_git
def test_without_an_engine_the_folder_is_written_and_the_tool_says_so(repo, tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "find", lambda preferred=None: None)
    res = service.build(request(repo, make_run(repo), out=str(tmp_path / "o")))
    assert res.status == "planned" and any("neither docker nor podman" in n for n in res.notes) and (tmp_path / "o" / "app").is_dir()


@needs_git
def test_two_builds_of_one_commit_are_the_same_files(repo, tmp_path, fake_engine):
    run = make_run(repo)
    one = service.build(request(repo, run, out=str(tmp_path / "a")))
    two = service.build(request(repo, run, out=str(tmp_path / "b")))
    assert one.plan.context_hash == two.plan.context_hash
    for name in ("Dockerfile", "run.sh", "plan.json"):
        assert (tmp_path / "a" / name).read_text() == (tmp_path / "b" / name).read_text()


@needs_git
def test_a_build_folder_that_exists_is_not_overwritten(repo, tmp_path):
    (tmp_path / "taken").mkdir()
    (tmp_path / "taken" / "x").write_text("x")
    assert code_of(lambda: service.build(request(repo, make_run(repo), out=str(tmp_path / "taken"))))[0] == 2


@needs_git
def test_no_secret_value_reaches_a_generated_file(repo, tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_API_KEY", "key-live-0123456789abcdef")
    monkeypatch.setenv("MOTIF_MCP_TOKEN", "tok-live-0123456789abcdef")
    res = service.build(request(repo, make_run(repo), out=str(tmp_path / "o"), target="compose", dry_run=True,
                                secrets=["MODEL_API_KEY"], env=["REGION"]))
    text = "".join((tmp_path / "o" / n).read_text() for n in os.listdir(tmp_path / "o"))
    assert "0123456789abcdef" not in text
    assert "MODEL_API_KEY" in text and "REGION" in text and "MOTIF_MCP_TOKEN" in text
    run_sh = (tmp_path / "o" / "run.sh").read_text()
    assert "-e MODEL_API_KEY" in run_sh and "-p 127.0.0.1:8000:8000" in run_sh and "--read-only" in run_sh
    assert res.plan.secrets == ["MODEL_API_KEY"]


def test_targets_are_a_base_class_and_a_factory():
    plan = targets._blank() if hasattr(targets, "_blank") else service._blank()
    assert targets.names() == ["compose", "local"]
    assert isinstance(targets.get_target("compose", plan), targets.LocalTarget)
    assert code_of(lambda: targets.get_target("k8s", plan))[0] == 2


@needs_git
def test_the_compose_file_is_valid_yaml_with_names_only(repo, tmp_path):
    yaml = pytest.importorskip("yaml")
    service.build(request(repo, make_run(repo), out=str(tmp_path / "o"), target="compose", dry_run=True, secrets=["K1"]))
    doc = yaml.safe_load((tmp_path / "o" / "compose.yaml").read_text())
    svc = doc["services"]["app"]
    assert svc["read_only"] is True and svc["cap_drop"] == ["ALL"] and svc["ports"] == ["127.0.0.1:8000:8000"]
    assert svc["environment"] == ["MOTIF_MCP_TOKEN", "K1"]


# -- the store -----------------------------------------------------------------------------------
@needs_git
def test_an_older_store_is_migrated_by_the_first_deployment_and_prune_keeps_promoted_runs(repo, data):
    run = make_run(repo)
    old = make_run(repo)
    store = runstore.RunStore(runstore.db_path_for("deploy-test"), create=False)
    assert store.deployments() == [] and store.deployment("abc") is None            # no table yet
    store.add_deployment({"commit": "c" * 40, "run_id": run, "target": "local", "status": "built"})
    assert store.deployments()[0]["run_id"] == run
    assert store.prune(0) >= 1
    ids = {r["run_id"] for r in store.list_runs()}
    store.close()
    assert run in ids and old not in ids


# -- the command line ----------------------------------------------------------------------------
@needs_git
def test_the_command_line_exit_codes_and_json(repo, tmp_path, fake_engine, capsys):
    run = make_run(repo)
    common = ["--ref", "main", "--run", run, "--workflow", "make", "--base-image", BASE]
    assert main(["deploy", "plan", "app.py", *common, "--json"]) == 0
    data_ = json.loads(capsys.readouterr().out)["deploy"]
    assert data_["status"] == "planned" and data_["commit"] == git(repo, "rev-parse", "HEAD")
    assert main(["deploy", "plan", "app.py", "--ref", "main", "--run", make_run(repo, status="failed"),
                 "--workflow", "make", "--base-image", BASE]) == 7
    assert main(["deploy", "plan", "app.py", *common[:6], "--base-image", "python:3.12"]) == 6
    assert main(["deploy", "plan", "app.py", "--ref", "main", "--run", run, "--workflow", "make", "--port", "0",
                 "--base-image", BASE]) == 2
    assert main(["deploy", "plan", "../elsewhere.py", *common]) == 2
    assert main(["deploy"]) == 2
    capsys.readouterr()
    out = tmp_path / "o"
    assert main(["deploy", "build", "app.py", *common, "--out", str(out), "--json"]) == 0
    built = json.loads(capsys.readouterr().out)["deploy"]
    assert built["status"] == "built" and built["deployment"]
    assert main(["deploy", "list", "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)["deployments"]
    assert listed[0]["deploy_id"] == built["deployment"]
    assert main(["deploy", "show", built["deployment"][:10], "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["deployment"]["plan"]["name"] == "app"
    assert main(["deploy", "show", "zz"]) == 2
    assert main(["deploy", "list"]) == 0 and built["deployment"][:12] in capsys.readouterr().out


def test_the_deploy_keys_are_configuration(tmp_path):
    from motif_ai.runtime.config import load_config
    (tmp_path / "motif-ai.toml").write_text(f'[deploy]\nbase_image = "{BASE}"\nregistry = "r.io/t"\nallow_files = ["a.pem"]\n')
    cfg, _ = load_config(str(tmp_path), env={})
    assert (cfg.deploy_base_image, cfg.deploy_registry, cfg.deploy_allow_files) == (BASE, "r.io/t", ("a.pem",))
    env_cfg, _ = load_config(str(tmp_path), env={"MOTIF_AI_DEPLOY_REGISTRY": "other.io/z"})
    assert env_cfg.deploy_registry == "other.io/z"


@needs_git
def test_versions_count_the_deployments_of_a_commit(repo, tmp_path, fake_engine, capsys):
    run = make_run(repo)
    service.build(request(repo, run, out=str(tmp_path / "o")))
    assert main(["versions", "--json"]) == 0
    groups = json.loads(capsys.readouterr().out)["versions"]
    assert groups[0]["deployments"] == 1
    assert main(["versions"]) == 0 and "DEPLOYED" in capsys.readouterr().out
