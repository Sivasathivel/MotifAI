"""M10a: ``motif-ai deploy`` — the contract between a run and a ref, the context, the files and the image build
(MOTIF-DEPLOY-SPEC-001 §13).  Real temporary git repositories and a fake container engine on PATH."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import subprocess

import pytest

from motif_ai import __version__
from motif_ai.cli import main
from motif_ai.runtime import coderef, runstore
from motif_ai.runtime.deploy import deps, engine, names, settings, sizing, source, targets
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
    assert sorted(os.listdir(out)) == ["Dockerfile", "compose.yaml", "context.txt", "plan.json", "run.sh", "sbom.cdx.json"]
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
    plan = service._blank()
    assert targets.names() == ["cloudrun", "compose", "containerapps", "helm", "k8s", "knative", "local"]
    assert isinstance(targets.get_target("compose", plan), targets.LocalTarget)
    assert code_of(lambda: targets.get_target("nowhere", plan))[0] == 2


@needs_git
def test_the_compose_file_is_valid_yaml_with_names_only(repo, tmp_path):
    yaml = pytest.importorskip("yaml")
    service.build(request(repo, make_run(repo), out=str(tmp_path / "o"), target="compose", dry_run=True, secrets=["K1"]))
    doc = yaml.safe_load((tmp_path / "o" / "compose.yaml").read_text())
    svc = doc["services"]["app"]
    assert svc["read_only"] is True and svc["cap_drop"] == ["ALL"] and svc["ports"] == ["127.0.0.1:8000:8000"]
    assert svc["environment"]["MOTIF_MCP_TOKEN"] == "${MOTIF_MCP_TOKEN:?set MOTIF_MCP_TOKEN}"
    assert svc["environment"]["K1"] == "${K1:?set K1}"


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


# -- several services, k8s, helm, templates (M10b) -----------------------------------------------
def two_services(repo, **peers):
    if not (repo / "billing.py").exists():
        (repo / "billing.py").write_text(APP)
        git(repo, "add", "billing.py")
        git(repo, "commit", "-q", "-m", "billing")
    front = service.ServiceSpec(name="front", path="app.py", workflow="make", run="", calls=["billing"], peers=peers,
                                secrets=["FRONT_SECRET_KEY"], env=["REGION"])
    billing = service.ServiceSpec(name="billing", path="billing.py", workflow="make", run="", port=8100)
    run = make_run(repo)
    front.run = billing.run = run
    return [front, billing], run


def multi(repo, tmp_path, target="compose", **kw):
    specs, run = two_services(repo, **kw.pop("peers", {}))
    req = request(repo, "", services=specs, out=str(tmp_path / "o"), target=target, **kw)
    return req, run


@needs_git
def test_services_get_a_folder_each_and_one_compose_file_that_links_them(repo, tmp_path):
    yaml = pytest.importorskip("yaml")
    req, _ = multi(repo, tmp_path, dry_run=True)
    res = service.build(req)
    out = tmp_path / "o"
    assert sorted(os.listdir(out)) == ["billing", "compose.yaml", "front", "plan.json"]
    assert sorted(os.listdir(out / "front")) == ["Dockerfile", "context.txt", "plan.json", "sbom.cdx.json"]
    doc = yaml.safe_load((out / "compose.yaml").read_text())
    front, billing = doc["services"]["front"], doc["services"]["billing"]
    assert front["environment"]["MOTIF_PEER_BILLING_URL"] == "http://billing:8100/sse"
    assert front["environment"]["MOTIF_PEER_BILLING_TOKEN"] == "${BILLING_MCP_TOKEN:?set BILLING_MCP_TOKEN}"
    assert front["environment"]["MOTIF_MCP_TOKEN"] == "${FRONT_MCP_TOKEN:?set FRONT_MCP_TOKEN}"       # one token per service
    assert billing["environment"]["MOTIF_MCP_TOKEN"] == "${BILLING_MCP_TOKEN:?set BILLING_MCP_TOKEN}"
    assert front["depends_on"] == ["billing"] and "depends_on" not in billing
    assert "MOTIF_PEER_BILLING_URL" not in billing["environment"]                    # a callee gets no address of its caller
    assert [p.name for p in res.plans] == ["front", "billing"] and res.plans[1].callers == ["front"]


@needs_git
def test_a_developer_can_set_the_address_of_a_peer(repo, tmp_path):
    req, _ = multi(repo, tmp_path, dry_run=True, peers={"billing": "https://billing.internal.example.com/sse"})
    res = service.build(req)
    assert res.plans[0].peers["billing"]["url"] == "https://billing.internal.example.com/sse"
    assert res.plans[0].peers["billing"]["default"] is False
    assert "https://billing.internal.example.com/sse" in (tmp_path / "o" / "compose.yaml").read_text()


@needs_git
@pytest.mark.parametrize("url,code", [("http://billing.example.com/sse", 6), ("https://u:p@x.example.com/sse", 2),
                                      ("https://x.example.com/sse?token=abc", 2), ("ftp://x/sse", 2), ("https:///sse", 2),
                                      ("https://x.example.com/ s", 2)])
def test_a_peer_address_that_would_leak_or_downgrade_is_refused(repo, tmp_path, url, code):
    req, _ = multi(repo, tmp_path, dry_run=True, peers={"billing": url})
    assert code_of(lambda: service.build(req))[0] == code


@needs_git
def test_links_and_names_are_checked(repo, tmp_path):
    specs, run = two_services(repo)
    def attempt(**change):
        for key, value in change.items():
            setattr(specs[0], key, value)
        return code_of(lambda: service.plan(request(repo, "", services=specs, target="compose")))[0]
    assert attempt(calls=["front"]) == 2                          # itself
    assert attempt(calls=["nobody"]) == 2
    assert attempt(calls=["billing"], peers={"other": "https://x.example.com/sse"}) == 2
    assert attempt(peers={}, env=["MOTIF_MCP_TOKEN"]) == 2        # set by the tool in every service
    assert attempt(env=["MOTIF_PEER_X_URL"]) == 2
    specs[0].env = []
    specs[1].name = "front"
    assert code_of(lambda: service.plan(request(repo, "", services=specs, target="compose")))[0] == 2    # same name twice
    specs[1].name = "billing"
    assert code_of(lambda: service.plan(request(repo, "", services=specs, target="local")))[0] == 2      # nothing links them


@needs_git
def test_k8s_manifests_are_hardened_and_hold_no_secret(repo, tmp_path, monkeypatch):
    yaml = pytest.importorskip("yaml")
    monkeypatch.setenv("FRONT_SECRET_KEY", "front-live-secret-0123456789")
    req, _ = multi(repo, tmp_path, target="k8s", dry_run=True)
    service.build(req)
    out = tmp_path / "o"
    assert sorted(os.listdir(out)) == sorted(["SECRETS.md", "billing", "deployment.billing.yaml", "deployment.front.yaml",
                                       "front", "networkpolicy.billing.yaml", "pvc.billing.yaml", "pvc.front.yaml", "plan.json",
                                       "service.billing.yaml", "service.front.yaml"])
    dep = yaml.safe_load((out / "deployment.front.yaml").read_text())
    pod = dep["spec"]["template"]["spec"]
    box = pod["containers"][0]
    assert dep["spec"]["replicas"] == 1 and dep["spec"]["strategy"] == {"type": "Recreate"}
    assert pod["securityContext"]["runAsNonRoot"] is True and pod["securityContext"]["seccompProfile"] == {"type": "RuntimeDefault"}
    assert pod["automountServiceAccountToken"] is False
    assert box["securityContext"] == {"allowPrivilegeEscalation": False, "readOnlyRootFilesystem": True,
                                      "capabilities": {"drop": ["ALL"]}}
    env = {e["name"]: e for e in box["env"]}
    assert env["MOTIF_MCP_TOKEN"]["valueFrom"]["secretKeyRef"] == {"name": "front-secrets", "key": "MOTIF_MCP_TOKEN"}
    assert env["FRONT_SECRET_KEY"]["valueFrom"]["secretKeyRef"]["name"] == "front-secrets"
    assert env["REGION"]["valueFrom"]["configMapKeyRef"]["name"] == "front-env"
    assert env["MOTIF_PEER_BILLING_TOKEN"]["valueFrom"]["secretKeyRef"]["name"] == "billing-secrets"      # the callee's own token
    assert env["MOTIF_PEER_BILLING_URL"]["value"] == "http://billing:8100/sse"
    policy = yaml.safe_load((out / "networkpolicy.billing.yaml").read_text())
    assert policy["spec"]["ingress"][0]["from"] == [{"podSelector": {"matchLabels": {"app.kubernetes.io/name": "front"}}}]
    assert not (out / "networkpolicy.front.yaml").exists()                      # nobody calls front
    text = "".join(p.read_text() for p in out.rglob("*") if p.is_file())
    assert "front-live-secret" not in text
    assert "kubectl create secret generic front-secrets" in (out / "SECRETS.md").read_text() and "<value>" in (out / "SECRETS.md").read_text()


@needs_git
def test_the_chart_has_the_same_hardening_and_takes_its_values_from_values_yaml(repo, tmp_path):
    yaml = pytest.importorskip("yaml")
    req, _ = multi(repo, tmp_path, target="helm", dry_run=True, peers={"billing": "https://b.example.com/sse"})
    service.build(req)
    out = tmp_path / "o"
    chart = yaml.safe_load((out / "Chart.yaml").read_text())
    assert chart["apiVersion"] == "v2" and chart["appVersion"] == git(repo, "rev-parse", "HEAD")[:12]
    values = yaml.safe_load((out / "values.yaml").read_text())["services"]
    assert values["front"]["port"] == 8000 and values["billing"]["port"] == 8100 and values["front"]["storage"] == "1Gi"
    assert values["front"]["peers"]["billing"]["url"] == "https://b.example.com/sse"
    tpl = (out / "templates" / "deployment.front.yaml").read_text()
    assert 'index .Values.services "front" "image"' in tpl and 'index .Values.services "front" "peers" "billing" "url"' in tpl
    plain = tmp_path / "plain"
    req2, _ = multi(repo, tmp_path, target="k8s", dry_run=True)
    req2.out = str(plain)
    service.build(req2)
    for needle in ("runAsNonRoot: true", "readOnlyRootFilesystem: true", "drop: [ALL]", "allowPrivilegeEscalation: false",
                   "seccompProfile: {type: RuntimeDefault}", "replicas: 1", "type: Recreate"):
        assert needle in tpl and needle in (plain / "deployment.front.yaml").read_text()


@needs_git
def test_after_a_push_the_manifests_name_the_images_by_digest(repo, tmp_path, fake_engine):
    req, run = multi(repo, tmp_path, target="k8s", registry="registry.example.com/team", push=True)
    res = service.build(req)
    text = (tmp_path / "o" / "deployment.billing.yaml").read_text()
    assert f'image: "registry.example.com/team/billing@sha256:{"b" * 64}"' in text
    assert len(res.deploy_ids) == 2 and res.status == "pushed"
    store = runstore.RunStore(runstore.db_path_for("deploy-test"), create=False)
    rows = store.deployments()
    store.close()
    assert sorted(r["image"].split("/")[-1].split(":")[0] for r in rows) == ["billing", "front"]
    assert len(fake_engine.read_text().splitlines()) == 4                 # two builds, two pushes


@needs_git
def test_a_template_of_the_repository_replaces_the_generated_manifests(repo, tmp_path):
    (repo / "deploy" / "templates").mkdir(parents=True)
    (repo / "deploy" / "templates" / "deployment.service.yaml").write_text(
        "name: {{ name }}\nimage: {{ image }}\nport: {{ port }}\ntoken: {{ token_var }}\nbilling: {{ address.billing }}\n{{ port.front }}\n")
    (repo / "deploy" / "templates" / "notes.txt").write_text("{{ services }} at {{ commit12 }}\n")
    git(repo, "add", "deploy")
    git(repo, "commit", "-q", "-m", "templates")
    specs, _ = two_services(repo)
    specs[0].secrets = []
    req = request(repo, "", services=specs, out=str(tmp_path / "o"), target="k8s", dry_run=True, template="deploy/templates")
    res = service.build(req)
    out = tmp_path / "o"
    assert (out / "deployment.front.yaml").read_text() == (
        f"name: front\nimage: motif-front:{res.plans[0].commit[:12]}\nport: 8000\ntoken: FRONT_MCP_TOKEN\n"
        "billing: http://billing:8100/sse\n8000\n")
    assert "front,billing at " in (out / "notes.txt").read_text()
    assert not (out / "SECRETS.md").exists() and not (out / "networkpolicy.billing.yaml").exists()      # the target's own files are not mixed in
    assert any("does not mention" in w for w in res.plans[0].warnings)


@needs_git
def test_a_template_is_checked(repo, tmp_path):
    tdir = repo / "deploy" / "t"
    tdir.mkdir(parents=True)
    specs, _ = two_services(repo)
    def attempt(text, folder="deploy/t"):
        (tdir / "a.service.yaml").write_text(text)
        git(repo, "add", "-A")
        git(repo, "commit", "-q", "--allow-empty", "-m", "t")
        for s in specs:
            s.run = make_run(repo)
        return code_of(lambda: service.plan(request(repo, "", services=specs, target="k8s", template=folder)))
    assert attempt("x: {{ nope }}\n")[0] == 2                                     # an unknown value
    assert attempt("{{#each services}}x{{/each}}\n")[0] == 2                      # code is not a placeholder
    assert attempt("ok: {{ name }}\n", folder="deploy/missing")[0] == 2
    assert attempt("ok\n", folder="../x")[0] == 2
    big = tdir / "big.yaml"
    big.write_text("x" * (300 << 10))
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "big")
    for s in specs:
        s.run = make_run(repo)
    assert code_of(lambda: service.plan(request(repo, "", services=specs, target="k8s", template="deploy/t")))[0] == 6


@needs_git
def test_a_template_that_holds_a_secret_is_refused_without_repeating_it(repo, tmp_path, monkeypatch):
    monkeypatch.setenv("SOME_API_KEY", "key-live-0123456789abcdef")
    (repo / "t").mkdir()
    (repo / "t" / "a.txt").write_text("token: key-live-0123456789abcdef\n")
    git(repo, "add", "t")
    git(repo, "commit", "-q", "-m", "t")
    code, text = code_of(lambda: service.plan(request(repo, make_run(repo), template="t")))
    assert code == 6 and "key-live" not in text


@needs_git
def test_the_command_line_reads_the_services_from_the_configuration(repo, tmp_path, capsys):
    specs, run = two_services(repo)
    (repo / "motif-ai.toml").write_text(f"""
[deploy.services.front]
path = "app.py"
workflow = "make"
calls = ["billing"]
secrets = ["FRONT_SECRET_KEY"]
[deploy.services.front.peers.billing]
url = "https://billing.internal.example.com/sse"
[deploy.services.billing]
path = "billing.py"
workflow = "make"
port = 8100
""")
    common = ["--ref", "main", "--base-image", BASE, "--target", "compose", "--json"]
    assert main(["deploy", "plan", "--all", "--run", run, *common]) == 0
    data_ = json.loads(capsys.readouterr().out)["deploy"]
    assert [s["name"] for s in data_["services"]] == ["front", "billing"]
    assert data_["services"][0]["peers"]["billing"]["default"] is False
    assert main(["deploy", "plan", "--service", "billing", "--run", f"billing={run}", *common]) == 0
    assert [s["name"] for s in json.loads(capsys.readouterr().out)["deploy"]["services"]] == ["billing"]
    assert main(["deploy", "plan", "--service", "nope", "--run", run, *common]) == 2
    assert main(["deploy", "plan", "--all", "--run", run, "--env", "X", *common]) == 2
    assert main(["deploy", "plan", "--run", run, *common]) == 2                          # nothing named
    assert main(["deploy", "plan", "--all", "--run", f"ghost={run}", *common]) == 2
    assert main(["deploy", "plan", "--all", *common]) == 2                               # no run for the services
    capsys.readouterr()


def test_the_services_table_is_checked_by_the_configuration(tmp_path):
    from motif_ai.runtime.config import ConfigError, load_config
    (tmp_path / "motif-ai.toml").write_text('[deploy.services.a]\npath = "a.py"\ncolour = "red"\n')
    with pytest.raises(ConfigError):
        load_config(str(tmp_path), env={})
    (tmp_path / "motif-ai.toml").write_text('[deploy]\ntemplate = "deploy/t"\n[deploy.services.a]\npath = "a.py"\n')
    cfg, _ = load_config(str(tmp_path), env={})
    assert cfg.deploy_template == "deploy/t" and cfg.deploy_services["a"]["path"] == "a.py"


# -- lock files ----------------------------------------------------------------------------------
def fake_tool(tmp_path, monkeypatch, name, body, code=0):
    bin_dir = tmp_path / "tools"
    bin_dir.mkdir(exist_ok=True)
    script = bin_dir / name
    script.write_text(f"#!/bin/sh\n{body}\nexit {code}\n")
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")


def lock_repo(repo, lock="uv.lock"):
    git(repo, "rm", "-q", "requirements.txt")
    (repo / lock).write_text("# a lock file\n")
    git(repo, "add", lock)
    git(repo, "commit", "-q", "-m", "lock")


WRITE = 'out=""; while [ $# -gt 0 ]; do case "$1" in --output-file|--output) out="$2";; esac; shift; done; printf "%s\\n" "$CONTENT" > "$out"'


@needs_git
@pytest.mark.parametrize("lock,tool", [("uv.lock", "uv"), ("poetry.lock", "poetry")])
def test_a_lock_file_is_exported_to_pinned_requirements(repo, tmp_path, monkeypatch, lock, tool):
    lock_repo(repo, lock)
    fake_tool(tmp_path, monkeypatch, tool, WRITE.replace("$CONTENT", "requests==2.31.0 \\\\\n    --hash=sha256:" + "a" * 64))
    res = service.build(request(repo, make_run(repo), out=str(tmp_path / "o"), dry_run=True))
    assert any(f"exported from {lock} with {tool}" in w for w in res.plan.warnings)
    assert res.plan.has_requirements and "requirements.txt" in (tmp_path / "o" / "context.txt").read_text()


@needs_git
def test_a_missing_or_failing_exporter_is_an_error_not_a_fallback(repo, tmp_path, monkeypatch):
    lock_repo(repo)
    monkeypatch.setenv("PATH", str(tmp_path / "nothing") + os.pathsep + "/usr/bin" + os.pathsep + "/bin")
    run = make_run(repo)
    assert code_of(lambda: service.plan(request(repo, run, allow_unpinned=True)))[0] == 2
    fake_tool(tmp_path, monkeypatch, "uv", "echo 'resolver exploded' >&2", code=3)
    code, text = code_of(lambda: service.plan(request(repo, run)))
    assert code == 1 and "resolver exploded" in text
    fake_tool(tmp_path, monkeypatch, "uv", WRITE.replace("$CONTENT", "requests>=2"))
    assert code_of(lambda: service.plan(request(repo, run)))[0] == 6                    # an export that is not pinned


@needs_git
def test_a_requirements_file_wins_over_a_lock_file(repo, tmp_path, monkeypatch):
    (repo / "uv.lock").write_text("x\n")
    git(repo, "add", "uv.lock")
    git(repo, "commit", "-q", "-m", "both")
    monkeypatch.setenv("PATH", str(tmp_path / "nothing") + os.pathsep + "/usr/bin" + os.pathsep + "/bin")      # no uv: not needed
    assert service.plan(request(repo, make_run(repo))).plan.has_requirements


# -- template sections and more lock files (M10b-2) ----------------------------------------------
def fill(text, **values):
    from motif_ai.runtime.deploy import template
    return template._fill(text, values, "t")


def test_a_section_repeats_for_a_list_shows_once_for_a_flag_and_the_inverse_shows_when_empty():
    assert fill("a\n{{#l}}\n- {{n}} of {{who}}\n{{/l}}\nb\n", l=[{"n": "1"}, {"n": "2"}], who="x") == "a\n- 1 of x\n- 2 of x\nb\n"
    assert fill("{{#f}}yes{{/f}}{{^f}}no{{/f}}", f=True) == "yes" and fill("{{#f}}yes{{/f}}{{^f}}no{{/f}}", f=False) == "no"
    assert fill("{{#t}}[{{t}}]{{/t}}{{^t}}none{{/t}}", t="") == "none" and fill("{{#t}}[{{t}}]{{/t}}", t="x") == "[x]"
    assert fill("{{#l}}x{{/l}}{{^l}}empty{{/l}}", l=[]) == "empty"
    assert fill("{{! note }}\nx\n  {{! c }}  \ny") == "x\ny"                              # a comment alone on its line leaves no line
    assert fill("{{#o}}{{#i}}{{a}}{{/i}}{{/o}}", o=[{"i": [{"a": "1"}, {"a": "2"}]}]) == "12"   # an item's list, nested


def test_a_section_is_checked():
    for text, match in (("{{#nope}}x{{/nope}}", "not a value"), ("{{#f}}x", "not closed"), ("x{{/f}}", "not open"),
                        ("{{#f}}x{{/g}}", "not open"), ("{{& f}}", "not a placeholder"),
                        ("{{> part}}", "not a placeholder"), ("{{ f | upper }}", "not a placeholder"),
                        ("{{ l }}", "list or a flag"), ("{{ flag }}", "list or a flag"), ("{{ a.b }}", "not a value")):
        with pytest.raises(DeployError, match=match):
            fill(text, f="x", l=[{"n": "1"}], flag=True)


def test_a_template_cannot_run_away():
    deep = "{{#l}}" * 5 + "x" + "{{/l}}" * 5
    with pytest.raises(DeployError, match="nest more than 4"):
        fill(deep, l=[{"l": [{}]}])
    ok = "{{#l}}" * 4 + "x" + "{{/l}}" * 4
    assert fill(ok, l=[{"l": [{"l": [{"l": [{}]}]}]}]) == "x"
    wide = [{"l": [{"l": [{"l": [{}] * 60}] * 60}] * 60}] * 60              # 60 ** 4 loops: stopped by the step limit
    with pytest.raises(DeployError) as stopped:
        fill("{{#l}}{{#l}}{{#l}}{{#l}}{{/l}}{{/l}}{{/l}}{{/l}}", l=wide)
    assert stopped.value.code == 6
    with pytest.raises(DeployError, match="KiB of output") as big:
        fill("{{#l}}" + "y" * 5000 + "{{/l}}", l=[{}] * 300)
    assert big.value.code == 6


def test_a_value_that_looks_like_a_tag_is_text_and_never_read_again():
    assert fill("{{ v }}", v="{{#f}}x{{/f}} {{ other }}") == "{{#f}}x{{/f}} {{ other }}"


@needs_git
def test_a_template_lists_the_peers_the_secrets_and_the_services(repo, tmp_path):
    (repo / "deploy" / "t").mkdir(parents=True)
    (repo / "deploy" / "t" / "env.service.txt").write_text(
        "{{name}}\n{{#has_peers}}\ncalls:\n{{#peers}}\n  - {{callee}} {{url_env}} {{token_env}} {{url}}\n{{/peers}}\n{{/has_peers}}\n"
        "{{^has_peers}}\nno calls\n{{/has_peers}}\n{{#secrets}}\nsecret {{name}}\n{{/secrets}}\n{{#called}}\ncalled by {{#callers}}{{name}} {{/callers}}\n{{/called}}\n")
    (repo / "deploy" / "t" / "all.txt").write_text("{{#service_list}}\n{{name}} {{port}} {{address}}\n{{/service_list}}\n")
    git(repo, "add", "deploy")
    git(repo, "commit", "-q", "-m", "templates")
    specs, _ = two_services(repo)
    res = service.build(request(repo, "", services=specs, out=str(tmp_path / "o"), target="k8s", dry_run=True, template="deploy/t"))
    out = tmp_path / "o"
    front = (out / "env.front.txt").read_text()
    assert front.startswith("front\ncalls:\n  - billing MOTIF_PEER_BILLING_URL MOTIF_PEER_BILLING_TOKEN http")
    assert "secret FRONT_SECRET_KEY" in front and "called by" not in front
    billing = (out / "env.billing.txt").read_text()
    assert "no calls" in billing and "called by front" in billing
    assert (out / "all.txt").read_text() == "front 8000 http://front:8000/sse\nbilling 8100 http://billing:8100/sse\n"
    assert res.plans


@needs_git
@pytest.mark.parametrize("lock,tool,mark", [("pdm.lock", "pdm", "export"), ("Pipfile.lock", "pipenv", "requirements")])
def test_pdm_and_pipenv_locks_are_exported_from_what_the_tool_prints(repo, tmp_path, monkeypatch, lock, tool, mark):
    lock_repo(repo, lock)
    fake_tool(tmp_path, monkeypatch, tool, f'[ "$1" = "{mark}" ] || exit 9\necho "requests==2.31.0"\necho "    --hash=sha256:{"b" * 64}"')
    res = service.build(request(repo, make_run(repo), out=str(tmp_path / "o"), dry_run=True))
    assert any(f"exported from {lock} with {tool}" in w for w in res.plan.warnings)
    assert res.plan.has_requirements


@needs_git
def test_a_failing_printing_exporter_is_an_error_with_its_message(repo, tmp_path, monkeypatch):
    lock_repo(repo, "Pipfile.lock")
    fake_tool(tmp_path, monkeypatch, "pipenv", "echo 'lock is out of date' >&2", code=2)
    code, text = code_of(lambda: service.plan(request(repo, make_run(repo))))
    assert code == 1 and "lock is out of date" in text
    fake_tool(tmp_path, monkeypatch, "pipenv", 'echo "requests>=2"')
    assert code_of(lambda: service.plan(request(repo, make_run(repo))))[0] == 6          # not pinned: still refused


@needs_git
def test_with_several_lock_files_the_first_is_used_and_the_others_are_named(repo, tmp_path, monkeypatch):
    lock_repo(repo, "uv.lock")
    (repo / "pdm.lock").write_text("x\n")
    git(repo, "add", "pdm.lock")
    git(repo, "commit", "-q", "-m", "two locks")
    fake_tool(tmp_path, monkeypatch, "uv", WRITE.replace("$CONTENT", "requests==2.31.0 \\\n    --hash=sha256:" + "a" * 64))
    res = service.build(request(repo, make_run(repo), out=str(tmp_path / "o"), dry_run=True))
    note = [w for w in res.plan.warnings if "exported from uv.lock" in w][0]
    assert "also found pdm.lock (not used" in note


@needs_git
def test_a_conda_environment_is_not_exported_and_the_way_out_is_said(repo, tmp_path):
    git(repo, "rm", "-q", "requirements.txt")
    (repo / "environment.yml").write_text("name: x\n")
    git(repo, "add", "environment.yml")
    git(repo, "commit", "-q", "-m", "conda")
    run = make_run(repo)
    code, text = code_of(lambda: service.plan(request(repo, run)))
    assert code == 6 and "conda" in text and "pip freeze" in text
    res = service.plan(request(repo, run, allow_unpinned=True))
    assert any("conda" in w for w in res.plan.warnings)


# -- sizing and the serverless targets (M10c) ----------------------------------------------------
def add_ops(run_id, ops, app="deploy-test"):
    """CPU-using ops in a run: ``(started, ended, cpu_s)``."""
    store = runstore.RunStore(runstore.db_path_for(app), create=False)
    for n, (a, b, c) in enumerate(ops):
        store._conn.execute("INSERT INTO ops(run_id, op_id, started, ended, cpu_time_s) VALUES (?,?,?,?,?)", (run_id, f"op{n}-{os.urandom(2).hex()}", a, b, c))
    store.close()


def test_the_average_and_the_peak_come_from_the_ops_of_the_run():
    got = sizing.measure([(0, 10, 5.0), (5, 10, 5.0)])
    assert got["avg"] == 1.0 and got["peak"] == 1.5 and got["wall_s"] == 10.0
    size = sizing.derive([(0, 10, 5.0), (5, 10, 5.0)])
    assert (size.cpu_request, size.cpu_limit, size.cpu_source, size.memory) == (1.0, 2.0, "estimate", None)
    assert any("memory was not measured" in n for n in size.notes)
    small = sizing.derive([(0, 10, 0.01)])
    assert (small.cpu_limit, small.cpu_source) == (1.0, "default") and any("too little CPU" in n for n in small.notes)
    assert sizing.derive([], cpu="500m", memory="1Gi").cpu_limit == 0.5
    assert sizing.derive([(0, 10, 5.0)], cpu="3").cpu_source == "set"
    assert sizing.measure([(0, 1, 0.5), (1, 2, 0.5)])["peak"] == 0.5          # an op that ends is counted out before the next starts
    for bad in ("0", "abc", "-1", "9999"):
        assert code_of(lambda: sizing.parse_cpu(bad))[0] == 2
    assert code_of(lambda: sizing.parse_memory_mib("lots"))[0] == 2


@needs_git
def test_k8s_and_compose_ask_for_what_the_run_used(repo, tmp_path):
    run = make_run(repo)
    add_ops(run, [(0, 10, 5.0), (5, 10, 5.0)])
    res = service.build(request(repo, run, out=str(tmp_path / "o"), target="compose", dry_run=True))
    assert "--cpus 2" in (tmp_path / "o" / "run.sh").read_text()
    assert 'cpus: "2"' in (tmp_path / "o" / "compose.yaml").read_text()
    assert res.plan.sizing.cpu_source == "estimate"
    res = service.build(request(repo, run, out=str(tmp_path / "k"), target="k8s", dry_run=True))
    text = (tmp_path / "k" / "deployment.app.yaml").read_text()
    assert 'requests: {cpu: "1000m"}' in text and 'limits: {cpu: "2"}' in text and "memory" not in text.split("resources:")[1].split("volumeMounts")[0]
    assert json.loads((tmp_path / "k" / "plan.json").read_text())["sizing"]["basis"]["peak"] == 1.5
    over = service.build(request(repo, run, out=str(tmp_path / "s"), target="k8s", dry_run=True, cpu="500m", memory="1Gi"))
    assert over.plan.sizing.cpu_source == "set"
    assert 'limits: {cpu: "0.5", memory: "1Gi"}' in (tmp_path / "s" / "deployment.app.yaml").read_text()
    chart = service.build(request(repo, run, out=str(tmp_path / "h"), target="helm", dry_run=True))
    assert 'cpuLimit: "2"' in (tmp_path / "h" / "values.yaml").read_text()
    assert 'index .Values.services "app" "cpuLimit"' in (tmp_path / "h" / "templates" / "deployment.app.yaml").read_text()


def serverless(repo, tmp_path, target, **kw):
    specs, run = two_services(repo, **kw.pop("peers", {}))
    add_ops(run, [(0, 10, 5.0), (5, 10, 5.0)])
    over = kw.pop("override", {})
    for s in specs:
        for key, value in over.get(s.name, {}).items():
            setattr(s, key, value)
    kw.setdefault("registry", "registry.example.com/team")
    return request(repo, "", services=specs, out=str(tmp_path / "o"), target=target, dry_run=True, **kw)


@needs_git
def test_a_serverless_target_needs_an_image_in_a_registry(repo, tmp_path):
    req = serverless(repo, tmp_path, "knative", registry=None, peers={})
    code, text = code_of(lambda: service.build(req))
    assert code == 2 and "[deploy] registry" in text
    assert code_of(lambda: service.build(serverless(repo, tmp_path, "knative", registry=None, image="app:1")))[0] == 2


@needs_git
def test_cloud_run_descriptors_pin_one_instance_and_refer_to_secrets(repo, tmp_path):
    yaml = pytest.importorskip("yaml")
    req = serverless(repo, tmp_path, "cloudrun", peers={"billing": "https://billing-abc-uc.a.run.app/sse"})
    res = service.build(req)
    out = tmp_path / "o"
    assert sorted(os.listdir(out)) == ["DEPLOY.md", "billing", "front", "plan.json", "service.billing.yaml", "service.front.yaml"]
    front = yaml.safe_load((out / "service.front.yaml").read_text())
    billing = yaml.safe_load((out / "service.billing.yaml").read_text())
    ann = front["spec"]["template"]["metadata"]["annotations"]
    assert ann["autoscaling.knative.dev/minScale"] == "1" == ann["autoscaling.knative.dev/maxScale"]
    assert ann["run.googleapis.com/cpu-throttling"] == "false"
    box = front["spec"]["template"]["spec"]["containers"][0]
    assert box["resources"]["limits"] == {"cpu": "2", "memory": "1Gi"}                  # the estimate fitted to Cloud Run's steps
    env = {e["name"]: e for e in box["env"]}
    assert env["MOTIF_MCP_TOKEN"]["valueFrom"]["secretKeyRef"] == {"name": "front-motif-mcp-token", "key": "latest"}
    assert env["FRONT_SECRET_KEY"]["valueFrom"]["secretKeyRef"]["name"] == "front-front-secret-key"
    assert env["REGION"]["valueFrom"]["secretKeyRef"]["name"] == "front-region"          # a named variable is a reference too
    assert env["MOTIF_PEER_BILLING_TOKEN"]["valueFrom"]["secretKeyRef"]["name"] == "billing-motif-mcp-token"
    assert env["MOTIF_PEER_BILLING_URL"]["value"] == "https://billing-abc-uc.a.run.app/sse"
    assert front["metadata"]["annotations"]["run.googleapis.com/ingress"] == "all"
    assert billing["metadata"]["annotations"]["run.googleapis.com/ingress"] == "internal-and-cloud-load-balancing"
    assert box["image"].startswith("registry.example.com/team/front:")
    notes = (out / "DEPLOY.md").read_text()
    assert "gcloud secrets create front-motif-mcp-token" in notes and "403" in notes and "<REGION>" in notes
    warn = " ".join(res.plans[0].warnings)
    assert "read-only root file system" in warn and "no volume" in warn


@needs_git
def test_cloud_run_needs_the_address_of_a_callee_from_the_developer(repo, tmp_path):
    code, text = code_of(lambda: service.build(serverless(repo, tmp_path, "cloudrun")))
    assert code == 2 and "[deploy.services.front.peers.billing] url" in text
    answers = iter(["https://billing-abc-uc.a.run.app/sse"])
    io = settings.Io(ask=lambda prompt: next(answers), interactive=lambda: True, say=lambda t: None)
    res = service.build(serverless(repo, tmp_path, "cloudrun"), io)
    assert res.plans[0].peers["billing"]["url"] == "https://billing-abc-uc.a.run.app/sse" and res.plans[0].peers["billing"]["default"] is False
    answers = iter(["http://example.com/sse"])
    io = settings.Io(ask=lambda prompt: next(answers), interactive=lambda: True, say=lambda t: None)
    shutil.rmtree(tmp_path / "o")
    assert code_of(lambda: service.build(serverless(repo, tmp_path, "cloudrun"), io))[0] == 6      # plain http outside the platform


@needs_git
def test_cloud_run_cpu_steps_volumes_and_instances(repo, tmp_path):
    peers = {"billing": "https://b.example.com/sse"}
    over = lambda **k: {"front": k}
    assert code_of(lambda: service.build(serverless(repo, tmp_path, "cloudrun", peers=peers, override=over(cpu="3"))))[0] == 2
    assert code_of(lambda: service.build(serverless(repo, tmp_path, "cloudrun", peers=peers, override=over(memory="128Mi"))))[0] == 2
    assert code_of(lambda: service.build(serverless(repo, tmp_path, "cloudrun", peers=peers, override=over(volume="gs://bucket"))))[0] == 2
    assert code_of(lambda: service.build(serverless(repo, tmp_path, "cloudrun", peers=peers, override=over(volume="10.0.0.2:/data", instances=2))))[0] == 2
    res = service.build(serverless(repo, tmp_path, "cloudrun", peers=peers, override=over(instances=3)))
    assert any("3 instances" in w for w in res.plans[0].warnings)
    shutil.rmtree(tmp_path / "o")
    res = service.build(serverless(repo, tmp_path, "cloudrun", peers=peers, override=over(volume="10.0.0.2:/motif")))
    yaml = pytest.importorskip("yaml")
    spec = yaml.safe_load((tmp_path / "o" / "service.front.yaml").read_text())["spec"]["template"]["spec"]
    assert {"name": "data", "nfs": {"server": "10.0.0.2", "path": "/motif", "readOnly": False}} in spec["volumes"]
    assert not any("no volume" in w for w in res.plans[0].warnings)
    shutil.rmtree(tmp_path / "o")
    big = serverless(repo, tmp_path, "cloudrun", peers=peers)
    add_ops(big.services[0].run, [(100, 101, 20.0)])                                      # 20 busy cores at once
    res = service.build(big)
    assert res.plans[0].sizing.cpu_limit == 8.0 and any("split the workflow" in n for n in res.plans[0].sizing.notes)


@needs_git
def test_container_apps_asks_for_what_only_the_developer_knows(repo, tmp_path):
    req = serverless(repo, tmp_path, "containerapps")
    code, text = code_of(lambda: service.build(req))
    assert code == 2 and "azure_location" in text
    cloud = {"azure_location": "westeurope", "azure_key_vault": "https://motif-vault.vault.azure.net",
             "azure_environment_id": "/subscriptions/" + "0" * 8 + "-0000-0000-0000-" + "0" * 12 + "/resourceGroups/rg/providers/Microsoft.App/managedEnvironments/env1"}
    assert code_of(lambda: service.build(serverless(repo, tmp_path, "containerapps", cloud=dict(cloud, azure_key_vault="http://x"))))[0] == 2
    yaml = pytest.importorskip("yaml")
    res = service.build(serverless(repo, tmp_path, "containerapps", cloud=cloud))
    out = tmp_path / "o"
    front = yaml.safe_load((out / "containerapp.front.yaml").read_text())
    billing = yaml.safe_load((out / "containerapp.billing.yaml").read_text())
    assert front["location"] == "westeurope" and front["properties"]["managedEnvironmentId"] == cloud["azure_environment_id"]
    assert front["properties"]["configuration"]["ingress"]["external"] is True
    assert billing["properties"]["configuration"]["ingress"]["external"] is False
    names_ = {s["name"]: s for s in front["properties"]["configuration"]["secrets"]}
    assert names_["front-motif-mcp-token"]["keyVaultUrl"] == "https://motif-vault.vault.azure.net/secrets/front-motif-mcp-token"
    assert "billing-motif-mcp-token" in names_ and names_["front-region"]["identity"] == "system"
    box = front["properties"]["template"]["containers"][0]
    assert box["resources"] == {"cpu": 2, "memory": "4Gi"} or box["resources"] == {"cpu": 2.0, "memory": "4Gi"}
    env = {e["name"]: e for e in box["env"]}
    assert env["MOTIF_PEER_BILLING_URL"]["value"] == "http://billing/sse" and env["MOTIF_PEER_BILLING_TOKEN"]["secretRef"] == "billing-motif-mcp-token"
    assert front["properties"]["template"]["scale"] == {"minReplicas": 1, "maxReplicas": 1}
    assert "az containerapp create" in (out / "DEPLOY.md").read_text() and "Key Vault Secrets User" in (out / "DEPLOY.md").read_text()
    assert any("cannot set a read-only root file system" in w for w in res.plans[0].warnings)
    shutil.rmtree(out)
    assert code_of(lambda: service.build(serverless(repo, tmp_path, "containerapps", cloud=cloud, override={"front": {"cpu": "0.3"}})))[0] == 2


@needs_git
def test_knative_descriptors_keep_the_container_hardening(repo, tmp_path):
    yaml = pytest.importorskip("yaml")
    service.build(serverless(repo, tmp_path, "knative", override={"front": {"volume": "motif-data"}}))
    out = tmp_path / "o"
    front = yaml.safe_load((out / "service.front.yaml").read_text())
    billing = yaml.safe_load((out / "service.billing.yaml").read_text())
    box = front["spec"]["template"]["spec"]["containers"][0]
    assert box["securityContext"]["readOnlyRootFilesystem"] is True and box["securityContext"]["capabilities"] == {"drop": ["ALL"]}
    assert box["securityContext"]["runAsUser"] == 10001
    assert front["spec"]["template"]["metadata"]["annotations"]["autoscaling.knative.dev/max-scale"] == "1"
    assert billing["metadata"]["labels"]["networking.knative.dev/visibility"] == "cluster-local"
    env = {e["name"]: e for e in box["env"]}
    assert env["MOTIF_PEER_BILLING_URL"]["value"] == "http://billing/sse"
    assert env["MOTIF_PEER_BILLING_TOKEN"]["valueFrom"]["secretKeyRef"] == {"name": "billing-secrets", "key": "MOTIF_MCP_TOKEN"}
    assert {"name": "data", "persistentVolumeClaim": {"claimName": "motif-data"}} in front["spec"]["template"]["spec"]["volumes"]
    notes = (out / "DEPLOY.md").read_text()
    assert "kubectl create secret generic front-secrets" in notes and "podspec-persistent-volume-claim" in notes


@needs_git
def test_the_overrides_belong_to_the_targets_that_can_use_them(repo, tmp_path):
    run = make_run(repo)
    assert code_of(lambda: service.plan(request(repo, run, volume="x", target="k8s")))[0] == 2
    assert code_of(lambda: service.plan(request(repo, run, instances=2, target="k8s")))[0] == 2
    assert code_of(lambda: service.plan(request(repo, run, cpu="lots")))[0] == 2


@needs_git
def test_the_command_line_takes_sizes_and_the_azure_settings(repo, tmp_path, capsys, monkeypatch):
    run = make_run(repo)
    add_ops(run, [(0, 10, 5.0)])
    base = ["deploy", "plan", "app.py", "--ref", "main", "--run", run, "--workflow", "make", "--base-image", BASE, "--json",
            "--registry", "registry.example.com/team"]
    assert main([*base, "--target", "knative", "--cpu", "2", "--memory", "1Gi"]) == 0
    size = json.loads(capsys.readouterr().out)["deploy"]["sizing"]
    assert size["cpu_limit"] == 2.0 and size["cpu_source"] == "set" and size["memory"] == "1Gi"
    assert main([*base, "--target", "containerapps"]) == 2
    monkeypatch.setenv("MOTIF_AI_DEPLOY_AZURE_LOCATION", "westeurope")
    assert main([*base, "--target", "containerapps", "--azure-environment-id",
                 "/subscriptions/" + "0" * 8 + "-0000-0000-0000-" + "0" * 12 + "/resourceGroups/rg/providers/Microsoft.App/managedEnvironments/e",
                 "--azure-key-vault", "https://v-vault1.vault.azure.net"]) == 0
    assert json.loads(capsys.readouterr().out)["deploy"]["cloud"]["azure_location"] == "westeurope"
    assert main([*base, "--target", "k8s", "--instances", "2"]) == 2


# -- SBOM, signing, verify (M10f) ----------------------------------------------------------------
HASHED = "requests==2.31.0 \\\n    --hash=sha256:" + "c" * 64 + " \\\n    --hash=sha256:" + "d" * 64 + "\nurllib3==2.0.7\n"


def test_pins_are_read_with_their_hashes():
    assert deps.parse_pins(HASHED) == [("requests", "2.31.0", ["c" * 64, "d" * 64]), ("urllib3", "2.0.7", [])]
    assert deps.parse_pins("Some_Pkg[extra]==1.0 ; python_version>'3'\nloose>=1\n-e .\n") == [("some-pkg", "1.0", [])]
    assert deps.parse_pins(None) == []


@needs_git
def test_the_sbom_lists_what_is_pinned_and_is_the_same_for_the_same_commit(repo, tmp_path):
    (repo / "requirements.txt").write_text(HASHED)
    git(repo, "commit", "-q", "-am", "hashes")
    run = make_run(repo)
    one = service.build(request(repo, run, out=str(tmp_path / "a"), dry_run=True))
    two = service.build(request(repo, run, out=str(tmp_path / "b"), dry_run=True))
    text = (tmp_path / "a" / "sbom.cdx.json").read_text()
    assert text == (tmp_path / "b" / "sbom.cdx.json").read_text()                      # reproducible: time and serial come from the commit
    doc = json.loads(text)
    assert doc["bomFormat"] == "CycloneDX" and doc["specVersion"] == "1.5" and doc["serialNumber"].startswith("urn:uuid:")
    by_ref = {c["bom-ref"]: c for c in doc["components"]}
    assert by_ref["pkg:pypi/requests@2.31.0"]["hashes"] == [{"alg": "SHA-256", "content": "c" * 64}, {"alg": "SHA-256", "content": "d" * 64}]
    assert by_ref["pkg:pypi/motif-ai@" + __version__]["version"] == __version__
    base = by_ref["base-image"]
    assert base["type"] == "container" and base["version"] == "sha256:" + "a" * 64 and base["purl"].startswith("pkg:oci/python@sha256%3A")
    assert doc["metadata"]["component"]["version"] == one.plan.commit[:12]
    assert doc["metadata"]["timestamp"].endswith("Z") and doc["metadata"]["timestamp"] == one.plan.commit_time
    assert doc["dependencies"][0]["dependsOn"][-1] == "base-image"
    assert one.plan.sbom_sha256 == two.plan.sbom_sha256 == hashlib.sha256(text.encode()).hexdigest()
    docker = (tmp_path / "a" / "Dockerfile").read_text()
    assert f'LABEL ai.motif.sbom="{one.plan.sbom_sha256}"' in docker
    assert f'LABEL org.opencontainers.image.revision="{one.plan.commit}"' in docker
    assert f'LABEL org.opencontainers.image.created="{one.plan.commit_time}"' in docker


def cosign_tool(tmp_path, monkeypatch, code=0, name="cosign"):
    log = tmp_path / f"{name}.log"
    bin_dir = tmp_path / "signers"
    bin_dir.mkdir(exist_ok=True)
    script = bin_dir / name
    script.write_text(f'#!/bin/sh\necho "$@ | pw=${{COSIGN_PASSWORD:-}} other=${{OTHER_SECRET_KEY:-}}" >> {log}\nexit {code}\n')
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    return log


def stored(app="deploy-test"):
    store = runstore.RunStore(runstore.db_path_for(app), create=False)
    rows = store.deployments()
    store.close()
    return rows


@needs_git
def test_a_push_writes_the_commands_to_sign_and_signs_nothing_by_itself(repo, tmp_path, fake_engine):
    res = service.build(request(repo, make_run(repo), out=str(tmp_path / "o"), registry="registry.example.com/team", push=True))
    text = (tmp_path / "o" / "SIGNING.md").read_text()
    digest = "sha256:" + "b" * 64
    assert f"cosign sign --yes registry.example.com/team/app@{digest}" in text
    assert f"cosign attest --yes --type cyclonedx --predicate sbom.cdx.json registry.example.com/team/app@{digest}" in text
    assert "cosign verify --certificate-identity" in text and "sign_command" in text
    row = stored()[0]
    assert row["signed"] == 0 and row["signature_ref"] is None and row["sbom_sha256"] == res.plan.sbom_sha256
    assert json.loads(row["sbom_json"])["bomFormat"] == "CycloneDX"


@needs_git
def test_sign_runs_the_standard_commands_after_the_push_with_the_named_variables_only(repo, tmp_path, fake_engine, monkeypatch):
    log = cosign_tool(tmp_path, monkeypatch)
    monkeypatch.setenv("COSIGN_PASSWORD", "pw-value-123456")
    monkeypatch.setenv("OTHER_SECRET_KEY", "other-value-123456")
    res = service.build(request(repo, make_run(repo), out=str(tmp_path / "o"), registry="registry.example.com/team", push=True, sign=True,
                                configured_sign_env=("COSIGN_PASSWORD",)))
    lines = log.read_text().splitlines()
    assert lines[0].startswith("sign --yes registry.example.com/team/app@sha256:" + "b" * 64)
    assert lines[1].startswith("attest --yes --type cyclonedx --predicate ") and lines[1].split("--predicate ")[1].split()[0].endswith("sbom.cdx.json")
    assert "pw=pw-value-123456" in lines[0] and "other= " in lines[0] + " "                 # the named variable only
    row = stored()[0]
    assert row["signed"] == 1 and row["signature_ref"] == f"registry.example.com/team/app@sha256:{'b' * 64}"
    assert any("signed" in n for n in res.notes)


@needs_git
def test_your_own_signer_replaces_cosign(repo, tmp_path, fake_engine, monkeypatch):
    mine = cosign_tool(tmp_path, monkeypatch, name="mysigner")
    cosign = cosign_tool(tmp_path, monkeypatch, name="cosign")
    service.build(request(repo, make_run(repo), out=str(tmp_path / "o"), registry="registry.example.com/team", push=True, sign=True,
                          configured_sign_command=("mysigner", "--image", "{image}", "--sbom", "{sbom}")))
    assert len(mine.read_text().splitlines()) == 1 and "--image registry.example.com/team/app@sha256:" in mine.read_text()
    assert not cosign.exists()


@needs_git
def test_a_failed_signer_leaves_the_push_and_the_record_and_says_so(repo, tmp_path, fake_engine, monkeypatch):
    cosign_tool(tmp_path, monkeypatch, code=4)
    code, text = code_of(lambda: service.build(request(repo, make_run(repo), out=str(tmp_path / "o"),
                                                       registry="registry.example.com/team", push=True, sign=True)))
    assert code == 1 and "pushed but not signed" in text and "SIGNING.md" in text
    assert stored()[0]["status"] == "pushed" and stored()[0]["signed"] == 0
    monkeypatch.setattr(service.engine, "find", lambda preferred=None: None)   # neither docker nor podman on PATH (CI ships a real docker)
    shutil.rmtree(tmp_path / "o")
    code, text = code_of(lambda: service.build(request(repo, make_run(repo), out=str(tmp_path / "o"), runtime="docker",
                                                       registry="registry.example.com/team", push=True, sign=True)))
    assert code == 2 and "--push needs docker or podman" in text and not (tmp_path / "o").exists()     # nothing is skipped quietly


@needs_git
def test_signing_options_are_checked(repo, tmp_path):
    run = make_run(repo)
    assert code_of(lambda: service.plan(request(repo, run, sign=True)))[0] == 2                      # nothing was pushed
    assert code_of(lambda: service.plan(request(repo, run, push=True, registry="r.io/t", configured_require_signature="on")))[0] == 6
    assert code_of(lambda: service.plan(request(repo, run, configured_sign_command=("sh -c x",))))[0] == 2
    assert code_of(lambda: service.plan(request(repo, run, configured_sign_command=("ok",), configured_sign_env=("A B",))))[0] == 2
    assert signing_check_ok()


def signing_check_ok():
    from motif_ai.runtime.deploy import signing
    return signing.check_command(["cosign", "sign", "{image}"], "x") == ["cosign", "sign", "{image}"]


def verify_of(row_id, **kw):
    store = None
    for s in runstore.open_all("deploy-test"):
        store = s
    row = store.deployment(row_id)
    try:
        return service.verify(row, store, kw.pop("verify_command", ()), kw.pop("sign_env", ()), kw.pop("require", False), "docker")
    finally:
        store.close()


@needs_git
def test_verify_checks_the_sbom_the_run_the_label_and_runs_your_verifier(repo, tmp_path, fake_engine, monkeypatch):
    service.build(request(repo, make_run(repo), out=str(tmp_path / "o"), registry="registry.example.com/team", push=True))
    row = stored()[0]
    monkeypatch.setattr(engine, "find", lambda preferred=None: None)
    checks = {c["check"]: c for c in verify_of(row["deploy_id"])}
    assert checks["sbom"]["status"] == "ok" and checks["run"]["status"] == "ok"
    assert checks["image label"]["status"] == "skipped" and checks["signature"]["status"] == "skipped"
    ok = cosign_tool(tmp_path, monkeypatch, name="verifier")
    got = {c["check"]: c for c in verify_of(row["deploy_id"], verify_command=["verifier", "--image", "{image}"])}
    assert got["signature"]["status"] == "ok" and "app@sha256:" + "b" * 64 in ok.read_text()
    cosign_tool(tmp_path, monkeypatch, name="verifier", code=3)
    assert {c["check"]: c for c in verify_of(row["deploy_id"], verify_command=["verifier", "{image}"])}["signature"]["status"] == "fail"
    store = runstore.RunStore(runstore.db_path_for("deploy-test"), create=False)          # the stored SBOM is changed
    store._conn.execute("UPDATE deployments SET sbom_json = sbom_json || ' '")
    store._conn.execute("DELETE FROM runs WHERE run_id=?", (row["run_id"],))
    store.close()
    bad = {c["check"]: c["status"] for c in verify_of(row["deploy_id"])}
    assert bad["sbom"] == "fail" and bad["run"] == "fail"


@needs_git
def test_verify_compares_the_image_label_when_the_image_is_here(repo, tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    script = bin_dir / "docker"
    script.write_text('#!/bin/sh\nif [ "$1" = image ]; then echo "$LABEL_VALUE_FILE" >/dev/null; cat ' + str(tmp_path / "label") + '; fi\nexit 0\n')
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    service.build(request(repo, make_run(repo), out=str(tmp_path / "o")))
    row = stored()[0]
    (tmp_path / "label").write_text(row["sbom_sha256"] + "\n")
    assert {c["check"]: c["status"] for c in verify_of(row["deploy_id"])}["image label"] == "ok"
    (tmp_path / "label").write_text("0" * 64 + "\n")
    assert {c["check"]: c["status"] for c in verify_of(row["deploy_id"])}["image label"] == "fail"


@needs_git
def test_the_command_line_shows_the_sbom_and_verifies_with_exit_codes(repo, tmp_path, fake_engine, capsys, monkeypatch):
    run = make_run(repo)
    assert main(["deploy", "build", "app.py", "--ref", "main", "--run", run, "--workflow", "make", "--base-image", BASE,
                 "--out", str(tmp_path / "o"), "--json"]) == 0
    built = json.loads(capsys.readouterr().out)["deploy"]["deployment"]
    monkeypatch.setattr(engine, "find", lambda preferred=None: None)
    assert main(["deploy", "show", built[:10], "--sbom"]) == 0
    assert json.loads(capsys.readouterr().out)["bomFormat"] == "CycloneDX"
    assert main(["deploy", "show", built[:10], "--json"]) == 0
    shown = json.loads(capsys.readouterr().out)["deployment"]
    assert shown["sbom_sha256"] and "sbom_json" not in shown and shown["signed"] == 0
    assert main(["deploy", "verify", built[:10], "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["verify"]["exit"] == 0
    assert main(["deploy", "verify", "zz"]) == 2
    (repo / "motif-ai.toml").write_text('[deploy]\nrequire_signature = "on"\n')
    assert main(["deploy", "verify", built[:10]]) == 6                                  # a signature is required and not proven
    capsys.readouterr()
    store = runstore.RunStore(runstore.db_path_for("deploy-test"), create=False)
    store._conn.execute("UPDATE deployments SET sbom_sha256 = 'x'")
    store.close()
    assert main(["deploy", "verify", built[:10]]) == 7


@needs_git
def test_a_schema_9_deployments_table_gets_the_new_columns(repo, data):
    store = runstore.RunStore(runstore.db_path_for("deploy-test"))
    store._conn.execute("DROP TABLE deployments")
    store._conn.execute("CREATE TABLE deployments(deploy_id TEXT PRIMARY KEY, created_at REAL NOT NULL, ref TEXT, commit_id TEXT NOT NULL,"
                        " run_id TEXT NOT NULL, target TEXT NOT NULL, workflow TEXT, image TEXT, image_digest TEXT, base_image TEXT,"
                        " plan_json TEXT, status TEXT NOT NULL, note TEXT)")
    store.add_deployment({"commit": "c" * 40, "run_id": "r1", "target": "local", "status": "built", "sbom_sha256": "s", "sbom_json": "{}", "signed": True})
    row = store.deployments()[0]
    store.close()
    assert row["sbom_sha256"] == "s" and row["signed"] == 1
    reopened = runstore.RunStore(runstore.db_path_for("deploy-test"))                    # opening an old store adds the columns too
    reopened.close()
