"""M4b 2c: the import hook, the compile cache, and the launcher running transformed code
(T-APP-01 with transformation on, T-APP-03)."""
from __future__ import annotations

import glob
import importlib
import json
import os
import sqlite3
import subprocess
import sys
import textwrap
import time

import pytest

from motif_ai.runtime import importhook
from motif_ai.runtime.importhook import ApplicationHook, Compiler, Selection

CALLS = "def f(wf):\n    x = wf.call('s')\n    return x\n"


# -- which files are application code ------------------------------------------------------------
@pytest.fixture
def project(tmp_path):
    root = tmp_path / "proj"
    (root / "pkg").mkdir(parents=True)
    (root / ".venv" / "lib" / "site-packages" / "dep").mkdir(parents=True)
    (root / ".venv" / "pyvenv.cfg").write_text("home = x")
    (root / "venv2" / "lib").mkdir(parents=True)
    (root / "venv2" / "pyvenv.cfg").write_text("home = x")
    for rel in ("app.py", "pkg/a.py", ".venv/lib/site-packages/dep/d.py", "venv2/lib/v.py",
                "tests_data.py"):
        (root / rel).write_text("x = 1\n")
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "o.py").write_text("x = 1\n")
    return root, outside


def test_selection_rules(project):
    root, outside = project
    sel = Selection(str(root), str(root / "app.py"))
    assert sel.matches(str(root / "app.py")) and sel.matches(str(root / "pkg" / "a.py"))
    assert not sel.matches(str(root / ".venv/lib/site-packages/dep/d.py"))
    assert not sel.matches(str(root / "venv2/lib/v.py"))          # a folder with pyvenv.cfg
    assert not sel.matches(str(outside / "o.py"))
    assert not sel.matches(os.__file__)                            # the standard library
    assert not sel.matches(importhook.__file__)                    # motif_ai itself


def test_include_and_exclude_globs(project):
    root, outside = project
    sel = Selection(str(root), str(root / "app.py"), include=[str(outside / "*.py")],
                    exclude=["pkg/*.py", "tests_*.py"])
    assert sel.matches(str(outside / "o.py"))                      # listed, though outside the root
    assert not sel.matches(str(root / "pkg" / "a.py")) and not sel.matches(str(root / "tests_data.py"))
    assert sel.matches(str(root / "app.py"))


def test_site_packages_only_if_listed(project):
    root, _ = project
    dep = str(root / ".venv/lib/site-packages/dep/d.py")
    assert Selection(str(root), str(root / "app.py"), include=["*/dep/*.py"]).matches(dep)


# -- the compiler and its cache ---------------------------------------------------------------
def test_transformed_code_is_cached_by_source(tmp_path):
    cache = str(tmp_path / "cache")
    path = str(tmp_path / "m.py")
    compiler = Compiler(cache)
    code = compiler.code_for(path, CALLS.encode())
    assert "__motif_rt__" in code.co_names                       # the import of rt
    assert compiler.counts["transformed"] == 1 and compiler.counts["cached"] == 0
    again = Compiler(cache)                                        # a new run
    again.code_for(path, CALLS.encode())
    assert again.counts["cached"] == 1 and again.counts["transformed"] == 1
    again.code_for(path, (CALLS + "y = 2\n").encode())             # other source: other key
    assert again.counts["cached"] == 1


def test_unchanged_code_is_compiled_as_written(tmp_path):
    compiler = Compiler(str(tmp_path / "cache"))
    code = compiler.code_for(str(tmp_path / "m.py"), b"x = 1\n")
    assert compiler.counts == {"transformed": 0, "unchanged": 1, "failed": 0, "cached": 0,
                               "loop_modules": 0}
    ns = {}
    exec(code, ns)
    assert ns["x"] == 1 and "__motif_rt__" not in ns


def test_a_broken_cache_file_is_a_miss(tmp_path):
    cache = tmp_path / "cache"
    compiler = Compiler(str(cache))
    path = str(tmp_path / "m.py")
    compiler.code_for(path, CALLS.encode())
    for f in cache.glob("*.bin"):
        f.write_bytes(b"Tgarbage")
    other = Compiler(str(cache))
    other.code_for(path, CALLS.encode())
    assert other.counts["cached"] == 0 and other.counts["transformed"] == 1


def test_a_failing_transform_runs_the_original_and_warns(tmp_path, monkeypatch, caplog):
    def boom(*a, **k):
        raise RuntimeError("transformer bug")
    monkeypatch.setattr(importhook, "transform_source", boom)
    compiler = Compiler(None)
    with caplog.at_level("WARNING", logger="motif_ai.runtime"):
        code = compiler.code_for(str(tmp_path / "m.py"), CALLS.encode())
    ns = {}
    exec(code, ns)
    assert "f" in ns and compiler.counts["failed"] == 1
    assert compiler.failed[0]["reason"].startswith("RuntimeError")
    assert "was not transformed" in caplog.text


def test_the_cache_is_per_path(tmp_path):
    compiler = Compiler(str(tmp_path / "cache"))
    compiler.code_for(str(tmp_path / "a.py"), CALLS.encode())
    compiler.code_for(str(tmp_path / "b.py"), CALLS.encode())
    assert compiler.counts["cached"] == 0                          # the file name is in the code


# -- the hook ---------------------------------------------------------------------------------
@pytest.fixture
def hooked(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    sys.path.insert(0, str(root))
    before = list(sys.meta_path)
    made = []

    def make(**kw):
        hook = ApplicationHook(str(root), str(root / "app.py"), cache_dir=None, **kw)
        made.append(hook)
        return root, hook
    yield make
    for hook in made:
        hook.uninstall()
    sys.path.remove(str(root))
    for name in [m for m in sys.modules if m.startswith("hk_")]:
        del sys.modules[name]
    assert sys.meta_path == before


def test_the_hook_transforms_application_modules_only(hooked):
    root, hook = hooked()
    (root / "hk_mod.py").write_text(CALLS)
    hook.install()
    mod = importlib.import_module("hk_mod")
    assert hasattr(mod, "__motif_rt__")
    import json as stdlib_json
    assert not hasattr(stdlib_json, "__motif_rt__")
    assert hook.summary()["transformed"] == 1 and hook.summary()["modules"] == 1


def test_a_stale_pyc_does_not_bring_back_untransformed_code(hooked):
    root, hook = hooked()
    source = root / "hk_stale.py"
    source.write_text(CALLS)
    importlib.import_module("hk_stale")                            # plain import writes a .pyc
    del sys.modules["hk_stale"]
    pycs = list((root / "__pycache__").glob("hk_stale*.pyc"))
    assert pycs
    before = {p: p.stat().st_mtime_ns for p in pycs}
    hook.install()
    mod = importlib.import_module("hk_stale")
    assert hasattr(mod, "__motif_rt__")                            # the .pyc was ignored
    assert {p: p.stat().st_mtime_ns for p in pycs} == before       # and not rewritten


def test_a_module_outside_the_root_is_left_alone(hooked, tmp_path):
    root, hook = hooked()
    outside = tmp_path / "ext"
    outside.mkdir()
    (outside / "hk_ext.py").write_text(CALLS)
    sys.path.insert(0, str(outside))
    try:
        hook.install()
        assert not hasattr(importlib.import_module("hk_ext"), "__motif_rt__")
    finally:
        sys.path.remove(str(outside))


def test_uninstall_restores_meta_path(hooked):
    root, hook = hooked()
    before = list(sys.meta_path)
    hook.install()
    assert sys.meta_path[0] is not before[0] and len(sys.meta_path) == len(before) + 1
    hook.uninstall()
    assert sys.meta_path == before


def test_a_syntax_error_in_a_module_is_python_s_own(hooked):
    root, hook = hooked()
    (root / "hk_bad.py").write_text("def f(:\n")
    hook.install()
    with pytest.raises(SyntaxError):
        importlib.import_module("hk_bad")


# -- through the launcher ---------------------------------------------------------------------
HELPER = '''
import time
def stage(wf):
    a = wf.send("A", "one").content
    b = wf.send("B", "two").content
    return a + "|" + b
'''
APP = '''
import sys, time
from motif_ai import AgentNode, CustomLLM, Workflow
import helper

def slow(name):
    def generate(prompt, context=None, **kw):
        time.sleep(0.4)
        return "reply " + name
    return generate

def main():
    wf = Workflow("w", memory=None)
    for n in "AB":
        AgentNode(wf, n, role="r", llm=CustomLLM(slow(n)))
    start = time.perf_counter()
    x = wf.send("A", "x").content
    y = wf.send("B", "y").content
    out = helper.stage(wf)
    print(x, y, out, "elapsed", round(time.perf_counter() - start, 1), __name__, sys.argv[1:])

main()
'''


def _run_app(tmp_path, *flags):
    (tmp_path / "helper.py").write_text(HELPER)
    (tmp_path / "app.py").write_text(APP)
    env = dict(os.environ, MOTIF_AI_DATA_DIR=str(tmp_path / "data"))
    out = subprocess.run([sys.executable, "-m", "motif_ai", "run", str(tmp_path / "app.py"),
                          *flags, "--", "arg1"], capture_output=True, text=True, cwd=str(tmp_path),
                         env=env, timeout=120)
    return out


def _note(tmp_path):
    for db in glob.glob(str(tmp_path / "data" / "**" / "*.db"), recursive=True):
        con = sqlite3.connect(db)
        try:
            rows = con.execute("SELECT config_json FROM runs ORDER BY started DESC").fetchall()
        except sqlite3.Error:
            continue
        finally:
            con.close()
        if rows:
            return json.loads(rows[0][0]).get("transform")
    return None


def test_the_launcher_runs_an_application_transformed_and_faster(tmp_path):
    out = _run_app(tmp_path)
    assert out.returncode == 0, out.stderr
    line = out.stdout.strip()
    assert line.startswith("reply A reply B reply A|reply B elapsed ")
    assert line.endswith("__main__ ['arg1']")
    elapsed = float(line.split("elapsed ")[1].split()[0])
    assert elapsed < 1.5                       # 4 calls of 0.4 s; the sequential run takes 1.6 s
    note = _note(tmp_path)
    assert note["transformed"] == 2 and note["failed"] == 0      # app.py and helper.py


def test_parallelism_off_runs_untransformed_with_the_same_output(tmp_path):
    on = _run_app(tmp_path)
    off = _run_app(tmp_path, "--parallelism", "off")
    assert off.returncode == 0, off.stderr

    def values(o):
        return o.stdout.strip().split(" elapsed ")[0], o.stdout.strip().split("__main__")[1]
    assert values(on) == values(off)
    elapsed = float(off.stdout.split("elapsed ")[1].split()[0])
    assert elapsed >= 1.5                      # nothing started early
    note = _note(tmp_path)          # the loader is on for the clock (FR-RSM-04), but rewrites no call
    assert note is None or note.get("transformed") == 0


def test_a_traceback_from_transformed_code_looks_like_python_s(tmp_path):
    script = tmp_path / "boom.py"
    script.write_text("from motif_ai import Workflow\n\ndef f(wf):\n    x = wf.call('nope')\n"
                      "    return x\n\nf(Workflow('w', memory=None))\n")
    env = dict(os.environ, MOTIF_AI_DATA_DIR=str(tmp_path / "data"))
    ours = subprocess.run([sys.executable, "-m", "motif_ai", "run", str(script)],
                          capture_output=True, text=True, cwd=str(tmp_path), env=env)
    plain = subprocess.run([sys.executable, str(script)], capture_output=True, text=True,
                           cwd=str(tmp_path), env=env)
    assert ours.returncode == plain.returncode == 1
    assert f'File "{script}", line 4, in f' in ours.stderr
    assert ours.stderr.strip().splitlines()[-1] == plain.stderr.strip().splitlines()[-1]
    assert "importhook" not in ours.stderr and "runpy" not in ours.stderr


def test_a_script_that_does_not_compile_reports_python_s_error(tmp_path):
    script = tmp_path / "bad.py"
    script.write_text("def f(:\n")
    env = dict(os.environ, MOTIF_AI_DATA_DIR=str(tmp_path / "data"))
    ours = subprocess.run([sys.executable, "-m", "motif_ai", "run", str(script)],
                          capture_output=True, text=True, env=env)
    assert ours.returncode == 1 and "SyntaxError" in ours.stderr


def test_meta_path_is_untouched_without_the_runtime():             # T-APP-03
    code = ("import sys; before = list(sys.meta_path); import motif_ai; "
            "from motif_ai import Workflow; assert sys.meta_path == before; print('ok')")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.stdout.strip() == "ok", out.stderr


def test_the_hook_is_gone_after_a_run(tmp_path):
    script = tmp_path / "app.py"
    script.write_text("import sys; print(len(sys.meta_path))")
    env = dict(os.environ, MOTIF_AI_DATA_DIR=str(tmp_path / "data"))
    inside = subprocess.run([sys.executable, "-m", "motif_ai", "run", str(script)],
                            capture_output=True, text=True, env=env).stdout.strip()
    outside = subprocess.run([sys.executable, str(script)], capture_output=True, text=True,
                             env=env).stdout.strip()
    assert int(inside) == int(outside) + 1                          # ours is there during the run
    from motif_ai.runtime import launcher
    assert launcher._hook is None


def test_a_module_with_a_loop_that_may_overlap_is_counted_and_cached(tmp_path):
    source = (b"def run(wf, items, results):\n    for item in items:\n"
              b"        results.append(wf.send('A', item).content)\n")
    compiler = Compiler(str(tmp_path / "cache"))
    path = str(tmp_path / "app.py")
    compiler.code_for(path, source)
    assert compiler.counts["loop_modules"] == 1 and compiler.counts["transformed"] == 1
    again = Compiler(str(tmp_path / "cache"))
    again.code_for(path, source)
    assert again.counts["cached"] == 1 and again.counts["loop_modules"] == 1
