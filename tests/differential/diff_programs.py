"""Generated programs for the differential suite (T-INF-DIFF, FR-INF-02/03).

A program is the source of ``def run(wf, log): ...`` over three agents (A, B, C) and three
services (``pure``, ``eff`` declared with effects, ``boom`` that fails on a marker).  The
statements are the ones the transformer must handle: managed calls assigned to names and used
later (directly, derived, rebound), calls the analyser leaves where they are (inside ``if`` and
``for``, unassigned, not ``.content``), and every barrier kind.  Some programs inject a failure.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List

from hypothesis import strategies as st

AGENTS = ("A", "B", "C")
MARK = "FAIL"


@dataclass
class Program:
    source: str
    fails: bool
    seed: int
    window: int


def _expr(draw, names: List[str], inject: List[bool]) -> str:
    """A string expression over the names defined so far."""
    literal = lambda: repr(f"t{draw(st.integers(0, 9))}")           # noqa: E731
    options = [literal, literal, literal]                         # independent arguments are the point
    if names:
        name = draw(st.sampled_from(names))
        options += [lambda: name, lambda: f"{name} + '-x'", lambda: f"f'{{{name}}}/{draw(st.integers(0, 3))}'",
                    lambda: f"str({name}).upper()", lambda: f"{name}[:6]"]
    text = draw(st.sampled_from(options))()
    if inject and inject[0] is False and draw(st.integers(0, 24)) == 0:
        inject[0] = True
        text = repr(f"{MARK}-{draw(st.integers(0, 9))}")
    return text


@st.composite
def programs(draw, fail: bool = False) -> Program:
    names: List[str] = []
    sent: List[str] = []
    lines: List[str] = []
    inject = []                                  # failures are put in afterwards, on purpose

    def expr():
        return _expr(draw, names, inject)

    def new_name() -> str:
        name = f"v{len(names) if draw(st.booleans()) or not names else draw(st.integers(0, len(names) - 1))}"
        if name not in names:
            names.append(name)
        return name

    def send_expr() -> str:
        agent = draw(st.sampled_from(AGENTS))
        refs = ""
        if sent and draw(st.integers(0, 2)) == 0:
            refs = f", refs=[{draw(st.sampled_from(sent))!r}]"
            if agent in refs:
                refs = ""
        sent.append(agent)
        return f"wf.send({agent!r}, {expr()}{refs})"

    def call_expr() -> str:
        service = draw(st.sampled_from(("pure", "pure", "eff", "eff", "boom")))
        return f"wf.call({service!r}, {expr()})"

    def statement(indent: str, depth: int) -> List[str]:
        kind = draw(st.sampled_from(
            ["send"] * 8 + ["call"] * 4 + ["plain", "rebind", "log", "try", "assert", "del", "with"]
            + ["unassigned"] * 2 + ["history"] * 3 + ["if"] * 2 + ["for"] * 2 if depth == 0 else
            ["send", "call", "log"]))
        if kind == "send":
            value = f"{send_expr()}.content"
            return [f"{indent}{new_name()} = {value}"]
        if kind == "call":
            value = call_expr()
            return [f"{indent}{new_name()} = {value}"]
        if kind == "plain":
            value = expr()                          # read before the name exists
            return [f"{indent}{new_name()} = {value}"]
        if kind == "rebind" and names:
            name = draw(st.sampled_from(names))
            return [f"{indent}{name} = {expr()}"]
        if kind == "log" or kind == "rebind":
            return [f"{indent}log.append({expr()})"]
        if kind == "unassigned":
            return [f"{indent}{send_expr() if draw(st.booleans()) else call_expr()}"]
        if kind == "try":
            return [f"{indent}try:", f"{indent}    log.append({expr()})",
                    f"{indent}finally:", f"{indent}    log.append('done')"]
        if kind == "assert":
            return [f"{indent}assert len({expr()}) > 0"]
        if kind == "history":
            return [f"{indent}log.append(len(wf.get_history({draw(st.sampled_from(AGENTS))!r})))"]
        if kind == "del" and names:
            name = draw(st.sampled_from(names))
            names.remove(name)
            return [f"{indent}{name} = {expr()}", f"{indent}del {name}"]
        if kind == "with":
            return [f"{indent}with LOCK:", f"{indent}    log.append({expr()})"]
        if kind == "if":
            test = f"len({expr()}) % 2 == 0"
            before = list(names)
            body = statement(indent + "    ", 1)
            other = statement(indent + "    ", 1)
            for n in list(names):                # a name bound in one branch only is not safe
                if n not in before:
                    names.remove(n)
            return [f"{indent}if {test}:", *body, f"{indent}else:", *other]
        if kind == "for":
            before = list(names)
            body = statement(indent + "    ", 1)
            for n in list(names):
                if n not in before:
                    names.remove(n)
            return [f"{indent}for _ in range({draw(st.integers(1, 3))}):", *body]
        return [f"{indent}log.append('noop')"]

    blocks: List[List[str]] = []                   # one per top-level statement
    for _ in range(draw(st.integers(1, 10))):
        blocks.append(statement("    ", 0))
    lines = [f"    return log, [{', '.join(names)}]"]
    if fail:
        places = [i for i, block in enumerate(blocks)
                  if re.search(r"wf\.(send|call)\('\w+', 't\d'", "\n".join(block))]
        if places:
            i = places[draw(st.integers(0, len(places) - 1))]
            extras = [
                "    v9 = wf.call('eff', 't8')",                    # an effect the program must not reach
                "    wf.call('eff', 't7')",
                "    for _ in range(1):\n        wf.call('eff', 't6')",   # ... also from a barrier
                "    v8 = wf.send('B', 't5').content",
                "    log.append(len(wf.get_history('A')))",
                "    v7 = wf.send('C', 't4').content",
                "    _ = {}['own']",                                 # a statement that raises by itself
                "    log.append(1 // 0)",
            ]
            later = sorted(draw(st.lists(st.integers(i + 1, len(blocks)), min_size=1, max_size=3)))
            for offset, position in enumerate(later):
                blocks.insert(position + offset, [draw(st.sampled_from(extras))])
            blocks[i] = ["\n".join(blocks[i])]
            blocks[i][0] = re.sub(r"(wf\.(?:send|call)\('\w+', )'t\d'", rf"\1'{MARK}-{i}'", blocks[i][0], count=1)
    source = "def run(wf, log):\n" + "\n".join(line for block in blocks for line in block) + "\n" + lines[0] + "\n"
    return Program(source=source, fails=MARK in source,
                   seed=draw(st.integers(0, 10 ** 6)), window=draw(st.integers(1, 8)))
