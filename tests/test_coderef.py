"""M7d: the code reference of a run (git commit, branch, tags, uncommitted changes) and what reads it."""
from __future__ import annotations

import json
import shutil
import subprocess

import pytest

from motif_ai.runtime import coderef
from test_replay import APP, env, motif, store_of  # noqa: F401  (fixtures and helpers)

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
IDENT = ["-c", "user.email=t@example.com", "-c", "user.name=t", "-c", "commit.gpgsign=false"]


def git(repo, *args):
    done = subprocess.run(["git", *IDENT, "-C", str(repo), *args], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


@pytest.fixture
def repo(tmp_path):
    path = tmp_path / "repo"
    path.mkdir()
    git(path, "init", "-q", "-b", "main")
    (path / "app.py").write_text(APP)
    git(path, "add", "app.py")
    git(path, "commit", "-q", "-m", "one")
    return path


# -- collect -----------------------------------------------------------------------------------
@needs_git
def test_clean_dirty_untracked_and_snapshot(repo):
    ref, diff = coderef.collect(str(repo))
    assert ref["source"] == "git" and ref["branch"] == "main" and ref["dirty"] is False and ref["diff_hash"] is None
    assert ref["commit"] == git(repo, "rev-parse", "HEAD") and ref["tags"] == [] and diff is None
    git(repo, "tag", "v1")
    assert coderef.collect(str(repo))[0]["tags"] == ["v1"]
    (repo / "app.py").write_text(APP + "\n# edit\n")
    dirty, diff = coderef.collect(str(repo), snapshot=True)
    assert dirty["dirty"] and dirty["diff_hash"] and dirty["snapshot"] == "diff" and "+# edit" in diff
    assert coderef.collect(str(repo))[0]["diff_hash"] == dirty["diff_hash"]               # stable
    (repo / "new.py").write_text("x = 1\n")                                              # untracked files count
    with_new = coderef.collect(str(repo))[0]
    assert with_new["diff_hash"] != dirty["diff_hash"]
    (repo / "new.py").write_text("x = 2\n")
    assert coderef.collect(str(repo))[0]["diff_hash"] != with_new["diff_hash"]
    only_new = repo.parent / "r2"
    only_new.mkdir()
    git(only_new, "init", "-q")
    (only_new / "a.py").write_text("1")
    ref, diff = coderef.collect(str(only_new), snapshot=True)                             # no commit yet
    assert ref["commit"] is None and ref["dirty"] and ref["diff_hash"] and ref["snapshot"] == "none" and diff is None


@needs_git
def test_ignored_files_do_not_make_a_tree_dirty(repo):
    (repo / ".gitignore").write_text("out/\n")
    git(repo, "add", ".gitignore")
    git(repo, "commit", "-q", "-m", "ignore")
    (repo / "out").mkdir()
    (repo / "out" / "x.log").write_text("noise")
    assert coderef.collect(str(repo))[0]["dirty"] is False


def test_not_a_repository_or_no_git(tmp_path, monkeypatch):
    assert coderef.collect(str(tmp_path))[0] == {"source": "none"}
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(coderef, "_GIT", ("git-does-not-exist",))
    assert coderef.collect(str(tmp_path)) == ({"source": "none"}, None)


@needs_git
def test_budget_and_size_caps(repo, monkeypatch):
    (repo / "app.py").write_text(APP + "x" * 5000)
    monkeypatch.setattr(coderef, "BUDGET_S", 0.0)
    assert coderef.collect(str(repo))[0] == {"source": "none"}                            # out of time: no reference
    monkeypatch.setattr(coderef, "BUDGET_S", 5.0)
    monkeypatch.setattr(coderef, "HASH_CAP", 1000)
    ref, _ = coderef.collect(str(repo), snapshot=True)
    assert ref["dirty"] and ref["diff_hash"] is None and ref["snapshot"] == "too_large"   # compare falls back
    monkeypatch.setattr(coderef, "HASH_CAP", 64 << 20)
    monkeypatch.setattr(coderef, "SNAPSHOT_CAP", 100)
    ref, diff = coderef.collect(str(repo), snapshot=True)
    assert ref["diff_hash"] and ref["snapshot"] == "too_large" and diff is None


@needs_git
def test_a_repository_cannot_make_git_run_programs(repo, tmp_path):
    marker = tmp_path / "ran"
    (repo / ".git" / "config").write_text(
        (repo / ".git" / "config").read_text()
        + f"[core]\n\tfsmonitor = touch {marker}\n[diff]\n\texternal = touch {marker}\n\ttextconv = touch {marker}\n")
    (repo / "app.py").write_text(APP + "# changed\n")
    ref, _ = coderef.collect(str(repo), snapshot=True)
    assert ref["dirty"] and not marker.exists()


# -- reading -----------------------------------------------------------------------------------
def ref(commit="a" * 40, dirty=False, diff_hash=None, tags=(), branch="main"):
    return {"source": "git", "commit": commit, "branch": branch, "tags": list(tags), "dirty": dirty,
            "diff_hash": diff_hash, "root": "/r"}


def test_labels_compare_and_filters():
    assert coderef.short(ref()) == "aaaaaaa" and coderef.short(ref(dirty=True, diff_hash="h")) == "aaaaaaa*"
    assert coderef.short(None) == "-" and coderef.short({"source": "none"}) == "-"
    assert coderef.label(ref(tags=["v1"])) == "v1 (aaaaaaa)" and coderef.label(ref()) == "main@aaaaaaa"
    assert coderef.label(ref(dirty=True, diff_hash="h")).endswith("uncommitted changes")
    assert coderef.label({"source": "none"}) == "not under git"
    assert coderef.compare(ref(), ref())[0] == "same"
    verdict, text = coderef.compare(ref(), ref("b" * 40, tags=["v2"]))
    assert verdict == "differs" and "main@aaaaaaa" in text and "v2 (bbbbbbb)" in text
    assert coderef.compare(ref(), ref(dirty=True, diff_hash="h"))[0] == "differs"
    assert coderef.compare(ref(dirty=True, diff_hash="h"), ref(dirty=True, diff_hash="h"))[0] == "same"
    assert coderef.compare(ref(dirty=True, diff_hash="h"), ref(dirty=True, diff_hash="g"))[0] == "differs"
    for unknown in ({"source": "none"}, None, ref(dirty=True, diff_hash=None), ref(commit=None)):
        assert coderef.compare(ref(), unknown)[0] == "unknown" and coderef.compare(unknown, ref())[0] == "unknown"
    assert coderef.matches(ref(), "aaaa") and coderef.matches(ref(), "main") and coderef.matches(ref(tags=["v1"]), "v1")
    assert not coderef.matches(ref(), "aaa") and not coderef.matches(ref(), "dev") and not coderef.matches(None, "main")


def test_versions_group_by_commit_and_changes():
    def row(n, code, status="finished", kind=None, parent=None, started=None):
        return {"run_id": f"r{n}", "started": started or n, "status": status, "kind": kind, "parent_run_id": parent,
                "application_id": "app", "code_hash": "h" + str(code if isinstance(code, int) else 0),
                "code_ref": json.dumps(code) if isinstance(code, dict) else None}
    rows = [row(1, ref()), row(2, ref(), status="failed"), row(3, ref(), parent="r1"), row(4, ref("b" * 40)),
            row(5, ref("b" * 40), kind="eval"), row(6, ref("b" * 40), kind="eval", status="failed"),
            row(7, ref(dirty=True, diff_hash="h")), row(8, 0), row(9, 0)]
    groups = coderef.versions(rows, cost_of=lambda run: 0.5 if run == "r1" else None)
    by = {g["version"]: g for g in groups}
    first = by["main@aaaaaaa"]
    assert (first["runs"], first["replays"], first["failed"], first["cost_usd"]) == (2, 1, 1, 0.5)
    second = by["main@bbbbbbb"]
    assert (second["runs"], second["evals"], second["evals_passed"]) == (1, 2, 1)
    assert len(groups) == 4 and by["script h0"]["runs"] == 2 and by["main@aaaaaaa, uncommitted changes"]["dirty"]
    assert [g["version"] for g in groups][0] == "script h0"                                # newest first


def test_history_links_and_marks_changes():
    old = {"run_id": "a", "started": 1, "status": "finished", "code_ref": json.dumps(ref()), "code_hash": "1"}
    mid = {"run_id": "b", "started": 2, "status": "finished", "parent_run_id": "a", "code_ref": json.dumps(ref()), "code_hash": "1"}
    new = {"run_id": "c", "started": 3, "status": "finished", "parent_run_id": "b",
           "code_ref": json.dumps(ref("b" * 40)), "code_hash": "2"}
    got = coderef.history({r["run_id"]: r for r in (old, mid, new)}, new)
    assert [h["run_id"] for h in got] == ["c", "b", "a"] and [h["changed"] for h in got] == [True, False, False]
    loop = dict(old, parent_run_id="a")
    assert len(coderef.history({"a": loop}, loop)) == 1                                    # a cycle ends


# -- through the runtime -----------------------------------------------------------------------
@needs_git
def test_runs_record_and_list_their_code(repo, tmp_path, env):
    script = repo / "app.py"
    git(repo, "tag", "v1")
    done = motif(tmp_path, env, "run", str(script))
    assert done.returncode == 0, done.stderr
    store = store_of(tmp_path)
    row = store.list_runs()[0]
    store.close()
    saved = json.loads(row["code_ref"])
    assert saved["commit"] == git(repo, "rev-parse", "HEAD") and saved["tags"] == ["v1"] and saved["dirty"] is False
    listed = json.loads(motif(tmp_path, env, "runs", "list", "--json").stdout)["runs"]
    assert listed[0]["code"]["commit"] == saved["commit"] and "code_ref" not in listed[0]
    text = motif(tmp_path, env, "runs", "list").stdout
    assert saved["commit"][:7] in text
    for wanted, count in ((saved["commit"][:8], 1), ("main", 1), ("v1", 1), ("v2", 0), (saved["commit"][:3], 0)):
        out = json.loads(motif(tmp_path, env, "runs", "list", "--commit", wanted, "--json").stdout)["runs"]
        assert len(out) == count, wanted
    shown = motif(tmp_path, env, "runs", "show", row["run_id"]).stdout
    assert "v1 (" in shown
    versions = json.loads(motif(tmp_path, env, "versions", "--json").stdout)["versions"]
    assert len(versions) == 1 and versions[0]["runs"] == 1 and versions[0]["commit"] == saved["commit"]
    assert saved["commit"][:7] not in motif(tmp_path, env, "versions", "--cost").stderr
    assert "v1 (" in motif(tmp_path, env, "versions").stdout


@needs_git
def test_replay_names_the_commits_when_code_changed(repo, tmp_path, env):
    script = repo / "app.py"
    assert motif(tmp_path, env, "run", str(script)).returncode == 0
    store = store_of(tmp_path)
    run = store.list_runs()[0]["run_id"]
    store.close()
    same = motif(tmp_path, env, "replay", run)
    assert same.returncode == 0, same.stderr
    (repo / "notes.txt").write_text("a change that is not in the script\n")              # any file of the repository
    git(repo, "add", "notes.txt")
    git(repo, "commit", "-q", "-m", "two")
    refused = motif(tmp_path, env, "replay", run)
    assert refused.returncode == 4 and "recorded at main@" in refused.stderr and "now main@" in refused.stderr
    forced = motif(tmp_path, env, "replay", run, "--force")
    assert forced.returncode == 0, forced.stderr
    store = store_of(tmp_path)
    newest = store.list_runs()[0]
    store.close()
    assert json.loads(newest["code_ref"])["commit"] == git(repo, "rev-parse", "HEAD")
    history = json.loads(motif(tmp_path, env, "runs", "show", newest["run_id"], "--history", "--json").stdout)["history"]
    assert [h["run_id"] for h in history][-1] == run and history[0]["changed"] is True
    assert "code changed" in motif(tmp_path, env, "runs", "show", newest["run_id"], "--history").stdout


@needs_git
def test_uncommitted_change_is_noticed_and_snapshot_is_kept_on_request(repo, tmp_path, env):
    script = repo / "app.py"
    (repo / "motif-ai.toml").write_text('"observability.redact_patterns" = ["hunter\\\\d"]\n')
    git(repo, "add", "motif-ai.toml")
    git(repo, "commit", "-q", "-m", "config")
    assert motif(tmp_path, env, "run", str(script)).returncode == 0
    store = store_of(tmp_path)
    clean = store.list_runs()[0]
    store.close()
    assert clean["code_snapshot"] is None
    (repo / "notes.txt").write_text("password=hunter2\n")
    git(repo, "add", "-N", "notes.txt")                                                  # visible to `git diff`
    refused = motif(tmp_path, env, "replay", clean["run_id"])
    assert refused.returncode == 4 and "uncommitted changes" in refused.stderr
    done = motif(tmp_path, env, "run", str(script), MOTIF_AI_CODE_SNAPSHOT="diff")
    assert done.returncode == 0, done.stderr
    store = store_of(tmp_path)
    dirty = store.list_runs()[0]
    store.close()
    assert dirty["code_snapshot"] and json.loads(dirty["code_ref"])["snapshot"] == "diff"
    diff = motif(tmp_path, env, "runs", "show", dirty["run_id"], "--code-diff")
    assert diff.returncode == 0 and "notes.txt" in diff.stdout and "hunter2" not in diff.stdout
    none = motif(tmp_path, env, "runs", "show", clean["run_id"], "--code-diff")
    assert none.returncode != 0 and "clean" in none.stderr
    assert "uncommitted" in motif(tmp_path, env, "runs", "show", dirty["run_id"]).stdout


def test_without_git_the_script_hash_still_decides(tmp_path, env):
    script = tmp_path / "plain" / "app.py"
    script.parent.mkdir()
    script.write_text(APP)
    env = dict(env, GIT_CEILING_DIRECTORIES=str(tmp_path))
    assert motif(tmp_path, env, "run", str(script)).returncode == 0
    store = store_of(tmp_path)
    run = store.list_runs()[0]
    store.close()
    assert run["code_ref"] is None or json.loads(run["code_ref"]) == {"source": "none"}
    assert motif(tmp_path, env, "replay", run["run_id"]).returncode == 0
    script.write_text(APP + "\n# edited\n")
    refused = motif(tmp_path, env, "replay", run["run_id"])
    assert refused.returncode == 4 and "changed since the run" in refused.stderr
    assert "not under git" in motif(tmp_path, env, "runs", "show", run["run_id"]).stdout


# -- M7d-b: the ignore list and the runs made from a run ------------------------------------------------------

@needs_git
def test_ignored_paths_count_for_neither_dirty_nor_the_hash(repo):
    (repo / "logs").mkdir()
    (repo / "logs" / "a.log").write_text("noise")
    (repo / "cache.json").write_text("{}")
    plain = coderef.collect(str(repo))[0]
    assert plain["dirty"] and "ignore" not in plain
    quiet = coderef.collect(str(repo), ignore=["logs/**", "cache.json"])[0]
    assert quiet["dirty"] is False and quiet["diff_hash"] is None and quiet["ignore"] == ["logs/**", "cache.json"]
    (repo / "app.py").write_text(APP + "\n# real change\n")
    base = coderef.collect(str(repo), ignore=["logs/**", "cache.json"])[0]
    assert base["dirty"] and base["diff_hash"]
    (repo / "logs" / "a.log").write_text("more noise")
    (repo / "logs" / "b.log").write_text("new noise")
    assert coderef.collect(str(repo), ignore=["logs/**", "cache.json"])[0]["diff_hash"] == base["diff_hash"]
    assert coderef.collect(str(repo))[0]["diff_hash"] != base["diff_hash"]               # without the list it counts


@needs_git
def test_a_tracked_file_that_changes_can_be_ignored_too(repo):
    (repo / "app.py").write_text(APP + "\n# edit\n")
    assert coderef.collect(str(repo), ignore=["app.py"])[0]["dirty"] is False


@needs_git
def test_the_patterns_are_from_the_repository_root_even_from_a_subfolder(repo):
    (repo / "sub").mkdir()
    (repo / "sub" / "run.py").write_text("print(1)\n")
    git(repo, "add", "sub/run.py")
    git(repo, "commit", "-q", "-m", "sub")
    (repo / "out").mkdir()
    (repo / "out" / "x").write_text("1")
    assert coderef.collect(str(repo / "sub"), ignore=["out/**"])[0]["dirty"] is False
    assert coderef.collect(str(repo / "sub"), ignore=["sub/out/**"])[0]["dirty"] is True


def test_bad_patterns_are_refused():
    for bad in ("/etc/passwd", "../x", "a/../b", ":(top)x", ":!x", "!x", "~x", "", "  ", "a\nb", "a\x00b", "x" * 201):
        with pytest.raises(ValueError):
            coderef.check_ignore([bad])
    with pytest.raises(ValueError, match="at most"):
        coderef.check_ignore([f"p{i}" for i in range(101)])
    with pytest.raises(ValueError):
        coderef.check_ignore([3])                                                      # type: ignore[list-item]
    assert coderef.check_ignore(["a/**", "a/**", "b*.log"]) == ("a/**", "b*.log")      # duplicates dropped, order kept


@needs_git
def test_a_bad_pattern_gives_no_reference_not_a_crash(repo):
    assert coderef.collect(str(repo), ignore=["../x"])[0] == {"source": "none"}


@needs_git
def test_the_config_key_is_checked_and_reaches_the_run(repo, tmp_path, env):
    (repo / "motif-ai.toml").write_text('"runtime.code_ignore" = ["out/**"]\n')
    (repo / "out").mkdir()
    (repo / "out" / "x").write_text("1")
    git(repo, "add", "motif-ai.toml")
    git(repo, "commit", "-q", "-m", "cfg")
    done = motif(repo, env, "run", str(repo / "app.py"))
    assert done.returncode == 0, done.stderr
    store = store_of(tmp_path)
    ref = json.loads(store.list_runs()[0]["code_ref"])
    store.close()
    assert ref["dirty"] is False and ref["ignore"] == ["out/**"]
    (repo / "motif-ai.toml").write_text('"runtime.code_ignore" = ["../x"]\n')
    bad = motif(repo, env, "run", str(repo / "app.py"))
    assert bad.returncode != 0 and "runtime.code_ignore" in bad.stderr


def _row(run_id, parent, started, commit="a", kind=None, status="finished"):
    row = {"run_id": run_id, "started": started, "status": status, "code_ref": json.dumps(ref(commit * 40)),
           "code_hash": commit}
    if parent:
        row["parent_run_id"] = parent
    if kind:
        row["kind"] = kind
    return row


def test_descendants_are_the_replays_and_their_replays_oldest_first():
    rows = [_row("root", None, 1), _row("r1", "root", 2, "a"), _row("r2", "root", 3, "b"),
            _row("r1a", "r1", 4, "b"), _row("other", None, 5), _row("orphan", "missing", 6)]
    got = coderef.descendants(rows, "root")
    assert [(d["run_id"], d["depth"]) for d in got] == [("r1", 1), ("r2", 1), ("r1a", 2)]
    assert [d["changed"] for d in got] == [False, True, True]
    assert got[0]["parent_run_id"] == "root" and got[0]["kind"] == "run"
    assert coderef.descendants(rows, "other") == [] and coderef.descendants(rows, "nope") == []


def test_descendants_are_bounded_and_a_cycle_ends():
    chain = [_row("n0", None, 0)] + [_row(f"n{i}", f"n{i - 1}", i) for i in range(1, 30)]
    assert len(coderef.descendants(chain, "n0", depth=3)) == 3
    assert len(coderef.descendants(chain, "n0", limit=5)) == 5
    loop = [dict(_row("a", "b", 1)), dict(_row("b", "a", 2))]
    assert [d["run_id"] for d in coderef.descendants(loop, "a")] == ["b"]


@needs_git
def test_runs_show_history_lists_the_replays(repo, tmp_path, env):
    first = motif(tmp_path, env, "run", str(repo / "app.py"))
    assert first.returncode == 0, first.stderr
    store = store_of(tmp_path)
    run = store.list_runs()[0]["run_id"]
    store.close()
    assert motif(tmp_path, env, "replay", run).returncode == 0
    shown = motif(tmp_path, env, "runs", "show", run, "--history", "--json")
    assert shown.returncode == 0, shown.stderr
    data = json.loads(shown.stdout)
    assert [h["run_id"] for h in data["history"]] == [run]
    assert len(data["descendants"]) == 1 and data["descendants"][0]["parent_run_id"] == run
    text = motif(tmp_path, env, "runs", "show", run, "--history").stdout
    assert "made from it (1)" in text
