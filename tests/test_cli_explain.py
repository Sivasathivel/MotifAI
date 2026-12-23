"""``motif-ai explain PATH``: static, read-only, never runs the application."""
import json
import os
import subprocess
import sys
import textwrap

SOURCE = textwrap.dedent('''
    import sys
    sys.stderr.write("THE APPLICATION RAN\\n")        # explain must never execute this

    def run(wf, text):
        a = wf.send("A", text)
        b = wf.send("B", text)
        print(a, b)

    def stays(wf):
        if wf:
            return wf.send("A", "x")

    async def later(wf):
        return await wf.send_async("A", "x")
''')


def _explain(*args, cwd=None):
    return subprocess.run([sys.executable, "-m", "motif_ai", "explain", *args],
                          capture_output=True, text=True, cwd=cwd, timeout=60)


def test_text_report_names_each_decision_and_never_runs_the_file(tmp_path):
    path = tmp_path / "app.py"
    path.write_text(SOURCE)
    out = _explain(str(path))
    assert out.returncode == 0, out.stderr
    assert "THE APPLICATION RAN" not in out.stderr + out.stdout
    text = out.stdout
    assert "run (line 5): analysed" in text and "line 6" in text
    assert "started early; result needed at line 8 (read of a); overlaps another call" in text
    assert "runs where it is" in text
    assert "later (line 14): refused, async function" in text
    assert "4 managed call(s): 2 could start early, 2 of them overlapping another call" in text


def test_json_report_has_the_same_facts(tmp_path):
    path = tmp_path / "app.py"
    path.write_text(SOURCE)
    out = _explain(str(path), "--json")
    data = json.loads(out.stdout)
    assert data["schema"] == 1 and data["totals"]["files"] == 1
    run = next(f for f in data["files"][0]["functions"] if f["name"] == "run")
    assert [s["deferred"] for s in run["sites"]] == [True, True]
    assert run["sites"][0]["waited_at"] == 8 and run["sites"][0]["wait_reason"] == "read of a"
    assert any(f["status"] == "refused" for f in data["files"][0]["functions"])


def test_a_folder_is_walked_and_a_broken_file_is_reported_not_fatal(tmp_path):
    (tmp_path / "ok.py").write_text(SOURCE)
    (tmp_path / "broken.py").write_text("def x(:\n")
    (tmp_path / "venv").mkdir()
    (tmp_path / "venv" / "pyvenv.cfg").write_text("")
    (tmp_path / "venv" / "skipped.py").write_text(SOURCE)
    out = _explain(str(tmp_path))
    assert out.returncode == 0
    assert "broken.py" in out.stdout and "cannot be analysed" in out.stdout
    assert "skipped.py" not in out.stdout and "2 file(s)" in out.stdout
    assert "1 file(s) could not be read" in out.stdout


def test_a_missing_path_is_a_usage_error():
    out = _explain("/no/such/place")
    assert out.returncode == 2 and "no such file" in out.stderr


def test_a_file_with_no_managed_calls_says_so_briefly(tmp_path):
    (tmp_path / "plain.py").write_text("def f():\n    return 1\n")
    out = _explain(str(tmp_path / "plain.py"))
    assert out.returncode == 0 and "0 managed call(s)" in out.stdout
