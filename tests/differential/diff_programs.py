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
    loop: bool = False                  # a program built around a ``for`` loop (Tier S2)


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


# -- loops (Tier S2) -------------------------------------------------------------------------------
ITEMS = ("alpha", "b", "gamma", "dd", "epsilon", "f")


@st.composite
def loop_programs(draw, fail: bool = False) -> Program:
    """``def run(wf, log)`` with one ``for`` loop: independent iterations (pipelines of calls to
    named and computed agents, services with and without effects, conditionals, ``continue``, an
    inner loop, reads of other agents' notes) writing only reductions (``log``, ``STATE``), and,
    now and then, a loop that must stay sequential (an accumulator carried from one iteration to
    the next, a counter, a read of the history).  ``fail`` puts a failure in one iteration."""
    count = draw(st.integers(2, 5))
    item_var = draw(st.booleans())
    items = list(ITEMS[:count])
    iterable = f"enumerate({items!r})" if item_var else f"range({count})"
    target = "i, item" if item_var else "i"
    pre = draw(st.booleans())
    lines: List[str] = []
    slots: List[str] = []                              # the arguments, so one can be made to fail
    names: List[str] = []
    variant = draw(st.sampled_from(["plain"] * 8 + ["carried", "counter", "history", "readlog"]))

    def token(expr: str) -> str:
        slots.append(expr)
        return f"@@{len(slots) - 1}@@"

    def expr() -> str:
        options = [lambda: repr(f"t{draw(st.integers(0, 9))}"), lambda: "str(i)",
                   lambda: f"f'{{i}}-{draw(st.integers(0, 3))}'"]
        if item_var:
            options += [lambda: "item", lambda: "item.upper()"]
        if pre:
            options += [lambda: "pre", lambda: "pre[:5]"]
        if names:
            name = draw(st.sampled_from(names))
            options += [lambda: name, lambda: f"{name} + '-y'", lambda: f"{name}[:6]"]
        return draw(st.sampled_from(options))()

    def agent() -> str:
        if draw(st.integers(0, 3)) == 0:
            return f'"ABC"[{"len(item)" if item_var and draw(st.booleans()) else "i"} % 3]'
        return repr(draw(st.sampled_from(AGENTS)))

    def sent() -> str:
        refs = ""
        if draw(st.integers(0, 5)) == 0:
            refs = f", refs=[{draw(st.sampled_from(AGENTS))!r}]"
        return f"wf.send({agent()}, {token(expr())}{refs})"

    def service() -> str:
        name = draw(st.sampled_from(("pure", "pure", "eff", "eff", "eff", "boom")))
        return f"wf.call({name!r}, {token(expr())})"

    def reduction(indent: str) -> str:
        kind = draw(st.sampled_from(["append", "append", "extend", "concat", "item", "lextend",
                                     "add", "update", "ior", "attr", "entry", "group", "declared"]))
        value = expr()
        if kind == "lextend":
            return f"{indent}log.extend([{value}, {value}])"
        if kind == "add":
            return f"{indent}STATE['s'].add({value})"
        if kind == "update":
            return f"{indent}STATE['d'].update({{'u' + str(i): {value}}})"
        if kind == "ior":
            return f"{indent}STATE['s'] |= {{{value}}}"
        if kind == "attr":
            return f"{indent}STATE['o'].count {draw(st.sampled_from(['+=', '-=']))} len({value})"
        if kind == "entry":
            return f"{indent}STATE['n'][str(i % 3)] {draw(st.sampled_from(['+=', '-=']))} len({value})"
        if kind == "group":
            return f"{indent}STATE['g'].setdefault(str(i % 2), []).append({value})"
        if kind == "declared":
            return f"{indent}note({value})"
        if kind == "append":
            return f"{indent}log.append({value})"
        if kind == "extend":
            return f"{indent}log += [{value}]"
        if kind == "concat":
            return f"{indent}STATE['k'] = STATE['k'] + [{value}]"
        return f"{indent}STATE['d'][str(i)] = {value}"

    def statement(indent: str, depth: int) -> List[str]:
        kind = draw(st.sampled_from(
            ["send"] * 6 + ["call"] * 4 + ["reduce"] * 5 + ["unassigned"] * 2
            + (["if", "continue", "inner", "try"] * 1 if depth == 0 else [])))
        if kind == "send":
            name = f"b{len(names)}"
            line = f"{indent}{name} = {sent()}.content"
            names.append(name)
            return [line]
        if kind == "call":
            name = f"b{len(names)}"
            line = f"{indent}{name} = {service()}"
            names.append(name)
            return [line]
        if kind == "unassigned":
            return [f"{indent}{sent() if draw(st.booleans()) else service()}"]
        if kind == "reduce":
            return [reduction(indent)]
        if kind == "if":
            before = list(names)
            test = f"len({expr()}) % 2 == 0"
            body = statement(indent + "    ", 1)
            other = statement(indent + "    ", 1)
            names[:] = before                              # a name set on one path only is unsafe
            return [f"{indent}if {test}:", *body, f"{indent}else:", *other]
        if kind == "continue":
            return [f"{indent}if len({expr()}) % 3 == 0:", f"{indent}    continue"]
        if kind == "inner":
            before = list(names)
            body = f"{indent}    log.append({sent()}.content)"
            names[:] = before
            return [f"{indent}for _ in range({draw(st.integers(1, 2))}):", body]
        if kind == "try":
            return [f"{indent}try:", f"{indent}    {service()}", f"{indent}except RuntimeError:",
                    f"{indent}    log.append('caught')"]
        return [f"{indent}log.append('noop')"]

    body: List[str] = []
    if variant == "carried":
        body.append("        acc = acc + str(i)")
    for _ in range(draw(st.integers(1, 5))):
        body.extend(statement("        ", 0))
    if variant == "carried":
        body.append(f"        log.append(wf.send('A', 'k' + acc).content)")
    elif variant == "counter":
        body.append("        total += 1")
    elif variant == "history":
        body.append("        log.append(len(wf.get_history('A')))")
    elif variant == "readlog":
        body.append("        log.append(len(log))")
    lines.append("import motif_ai")
    lines.append("@motif_ai.reduction")
    lines.append("def note(x):")
    lines.append("    STATE['r'].append(x)")
    lines.append("def run(wf, log):")
    if pre:
        lines.append("    pre = wf.send('C', 't0').content")
    if variant == "carried":
        lines.append("    acc = ''")
    if variant == "counter":
        lines.append("    total = 0")
    lazy = not item_var and draw(st.integers(0, 7)) == 0       # a generator with a side effect
    if lazy:
        lines.append("    def produce(n):")
        lines.append("        for k in range(n):")
        lines.append("            log.append(f'made {k}')")
        lines.append("            yield k")
        iterable = f"produce({count})"
    lines.append(f"    for {target} in {iterable}:")
    lines.extend(body)
    if draw(st.booleans()):
        lines.append("    log.append(len(wf.get_history('A')))")
    if draw(st.booleans()):
        lines.append("    post = wf.send('B', 'tend').content")
        lines.append("    log.append(post)")
    lines.append(f"    return log, [{'pre' if pre else ''}]")
    text = "\n".join(lines) + "\n"
    fail_at = draw(st.integers(0, count - 1)) if fail and slots else -1
    chosen = draw(st.integers(0, len(slots) - 1)) if fail_at >= 0 else -1
    for index, original in enumerate(slots):
        replacement = (f"('{MARK}-{fail_at}' if i == {fail_at} else {original})"
                       if index == chosen else original)
        text = text.replace(f"@@{index}@@", replacement)
    return Program(source=text, fails=chosen >= 0, seed=draw(st.integers(0, 10 ** 6)),
                   window=draw(st.integers(1, 8)), loop=True)
