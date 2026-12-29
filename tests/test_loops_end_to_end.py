"""T-INF-07 (FR-INF-07, S2) through the real command: ``motif-ai run`` on a script with a loop
overlaps the iterations, commits the reductions in iteration order, and prints what plain Python
prints; ``runtime.loops = off`` and ``--parallelism off`` give the same output without the
overlap.  (The episode-journal half of T-INF-07 is S3: ``tests/test_episode_concurrent.py`` and
``tests/test_journal.py``.)"""
from __future__ import annotations

import glob
import json
import os
import sqlite3
import subprocess
import sys
import textwrap

APP = textwrap.dedent('''
    import json, time
    from motif_ai import AgentNode, CustomLLM, Workflow

    DELAYS = {"Router": 0.25, "Desk": 0.25, "QA": 0.25}

    def model(name):
        def generate(prompt, context=None, **kw):
            time.sleep(DELAYS[name])
            return f"{name} answered {context[-1].content[:12]}" if context else name
        return generate

    def process(wf, state, cases):
        results = []
        for index, case in enumerate(cases, start=1):
            routed = wf.send("Router", f"case {case}").content
            draft = wf.send("Desk", f"{routed} {index}").content
            if case % 2 == 0:
                state["escalated"] = state["escalated"] + [case]
            final = wf.send("QA", draft).content
            state["order"][str(index)] = final
            results.append((index, final))
        return results

    wf = Workflow("e2e", memory=None)
    for name in DELAYS:
        AgentNode(wf, name, role="r", llm=CustomLLM(model(name)))
    state = {"escalated": [], "order": {}}
    began = time.perf_counter()
    results = process(wf, state, [1, 2, 3, 4])
    took = time.perf_counter() - began
    print(json.dumps({"results": results, "state": state}, sort_keys=True))
    print("elapsed", round(took, 2))
''')


MORE = textwrap.dedent('''
    import json, time
    import motif_ai
    from motif_ai import AgentNode, CustomLLM, Workflow

    def model(prompt, context=None, **kw):
        time.sleep(0.25)
        return f"a-{context[-1].content[:8]}" if context else "a"

    SAVED = []

    @motif_ai.reduction
    def save(index, text):
        SAVED.append(f"{index}:{text}")

    class Tally:
        def __init__(self):
            self.count = 0
            self.words = []

        @motif_ai.reduction
        def keep(self, text):
            self.words.append(text.upper())

        def run(self, wf, cases):
            tags, seen, groups, sizes = set(), set(), {}, {"n": 0}
            for index, case in enumerate(cases):
                text = wf.send(f"A{case}", f"case {case}").content
                self.count += 1
                sizes["n"] -= len(text)
                tags.add(text)
                seen |= {index % 2}
                groups.setdefault(index % 2, []).append(text)
                self.words.extend([text, text])
                save(index, text)
                self.keep(text)
            return sorted(tags), sorted(seen), groups, sizes, self.count, self.words

    wf = Workflow("e2e2", memory=None)
    for n in range(1, 5):
        AgentNode(wf, f"A{n}", role="r", llm=CustomLLM(model))
    began = time.perf_counter()
    out = Tally().run(wf, [1, 2, 3, 4])
    took = time.perf_counter() - began
    print(json.dumps({"out": out, "saved": SAVED}, sort_keys=True))
    print("elapsed", round(took, 2))
''')


def _run(tmp_path, env_extra=None, plain=False, flags=(), app=None):
    tmp_path.mkdir(exist_ok=True)
    script = tmp_path / "app.py"
    script.write_text(app or APP)
    env = dict(os.environ, MOTIF_AI_DATA_DIR=str(tmp_path / "data"), **(env_extra or {}))
    command = [sys.executable, str(script)] if plain else \
        [sys.executable, "-m", "motif_ai", "run", str(script), *flags]
    out = subprocess.run(command, capture_output=True, text=True, cwd=str(tmp_path), env=env,
                         timeout=180)
    assert out.returncode == 0, out.stderr
    lines = out.stdout.strip().splitlines()
    return json.loads(lines[0]), float(lines[1].split()[1])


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


def test_a_loop_run_by_the_command_gives_the_plain_result_and_overlaps(tmp_path):
    plain, plain_time = _run(tmp_path / "plain", plain=True)
    ours, our_time = _run(tmp_path / "ours")
    assert ours == plain                                    # results and reductions, in order
    assert ours["state"]["escalated"] == [2, 4]
    assert [r[0] for r in ours["results"]] == [1, 2, 3, 4]
    assert plain_time >= 0.25 * 3 * 4 * 0.9                 # 12 turns in a row
    assert our_time < plain_time * 0.7, (our_time, plain_time)
    note = _note(tmp_path / "ours")
    assert note["loop_modules"] == 1 and note["failed"] == 0


def test_loops_off_and_parallelism_off_give_the_same_output_without_overlap(tmp_path):
    plain, _ = _run(tmp_path / "plain", plain=True)
    no_loops, t_loops = _run(tmp_path / "loops", {"MOTIF_AI_LOOPS": "off"})
    no_par, t_par = _run(tmp_path / "par", flags=("--parallelism", "off"))
    assert no_loops == plain and no_par == plain
    assert t_loops >= 0.25 * 3 * 4 * 0.9 and t_par >= 0.25 * 3 * 4 * 0.9


def test_the_wider_reductions_overlap_and_commit_in_iteration_order(tmp_path):
    plain, plain_time = _run(tmp_path / "plain", plain=True, app=MORE)
    ours, our_time = _run(tmp_path / "ours", app=MORE)
    assert ours == plain
    assert ours["saved"][0].startswith("0:") and len(ours["saved"]) == 4
    assert plain_time >= 0.25 * 4 * 0.9
    assert our_time < plain_time * 0.7, (our_time, plain_time)
    assert _note(tmp_path / "ours")["loop_modules"] == 1
