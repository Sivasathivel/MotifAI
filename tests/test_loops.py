"""Tier S2 loop analysis (``runtime/loops.py``): which ``for`` loops may run their iterations at
the same time, and why the others may not."""
import ast
import textwrap

import pytest

from motif_ai.runtime.analysis import analyse_source


def loops(body: str, header: str = "def run(self, items, results):\n", extra: str = ""):
    source = extra + header + textwrap.indent(textwrap.dedent(body), "    ")
    report = analyse_source(source)
    assert not report.error, report.error
    found = [lp for f in report.functions for lp in f.loops]
    assert len(found) == 1, found
    return found[0]


def refused(body: str, text: str, **kw):
    lp = loops(body, **kw)
    assert not lp.eligible, "expected a refusal"
    assert text in lp.reason, lp.reason
    return lp


def test_a_loop_of_independent_calls_with_a_reduction_is_eligible():
    lp = loops("""
        for i, item in enumerate(items):
            r = self.send("A", item).content
            results.append(r)
        """)
    assert lp.eligible and lp.index == 0
    assert lp.targets == ["i", "item"] and lp.locals == ["r"]
    assert [(s.kind, s.target, s.position) for s in lp.sites] == [("agent", "A", 1)]
    assert [(r.kind, r.path) for r in lp.reductions] == [("append", "results")]


def test_sites_are_numbered_in_source_order_with_their_kinds():
    lp = loops("""
        for item in items:
            s = self.case_formatter.execute(self, item)
            route = self.send("Router", s).content
            owner = "X" if route else "Y"
            d = self.send(owner, s).content
            if d:
                d = self.send("Risk", d).content
            t = self.call("svc", d)
        """)
    assert lp.eligible
    assert [(s.position, s.kind, s.target, s.conditional) for s in lp.sites] == [
        (1, "service", "self.case_formatter", False), (2, "agent", "Router", False),
        (3, "dynamic", "owner", False), (4, "agent", "Risk", True), (5, "service", "svc", False)]


def test_reductions_of_every_recognised_form():
    lp = loops("""
        for item in items:
            r = self.send("A", item).content
            results += [r]
            self.state["a"] = self.state["a"] + [r]
            self.cache[item] = r
        """)
    assert lp.eligible
    assert sorted((r.kind, r.path) for r in lp.reductions) == [
        ("concat", "results"), ("concat", "self.state['a']"), ("item", "self.cache")]


def test_a_loop_without_a_managed_call_is_not_reported():
    report = analyse_source("def f(self, xs):\n    for x in xs:\n        print(x)\n")
    assert report.functions[0].loops == []


def test_a_loop_inside_another_statement_is_reported_as_not_modelled():
    lp = loops("""
        if items:
            for item in items:
                self.send("A", item)
        """)
    assert not lp.eligible and lp.index == -1 and "not modelled" in lp.reason


def test_a_while_loop_is_not_modelled():
    lp = loops("""
        while items:
            self.send("A", items.pop())
        """)
    assert not lp.eligible and "While" in lp.reason


@pytest.mark.parametrize("body,text", [
    ("for i in items:\n    self.send('A', i)\nelse:\n    pass\n", "else"),
    ("for i in (x for x in items):\n    self.send('A', i)\n", "generator"),
    ("for self.i in items:\n    self.send('A', 1)\n", "plain name"),
    ("for i in items:\n    if i:\n        break\n    self.send('A', i)\n", "break"),
    ("for i in items:\n    if i:\n        return 1\n    self.send('A', i)\n", "return"),
    ("for i in items:\n    f = lambda: i\n    self.send('A', i)\n", "lambda"),
    ("for i in items:\n    def g(): pass\n    self.send('A', i)\n", "function"),
    ("for i in items:\n    h = self.get_history('A')\n    self.send('A', i)\n", "get_history"),
    ("for i in items:\n    print(i)\n    self.send('A', i)\n", "print"),
    ("for i in items:\n    self.log.info(i)\n    self.send('A', i)\n", "info"),
    ("for i in items:\n    x = random.random()\n    self.send('A', i)\n", "random"),
    ("for i in items:\n    self.stream('A', i)\n", "stream"),
    ("for i in items:\n    eval('1')\n    self.send('A', i)\n", "eval"),
    ("for i in items:\n    g = (x for x in items)\n    self.send('A', i)\n", "generator"),
])
def test_constructs_that_stop_the_loop_from_overlapping(body, text):
    refused(body, text)


def test_continue_is_allowed_and_recorded():
    lp = loops("""
        for item in items:
            if not item:
                continue
            results.append(self.send("A", item).content)
        """)
    assert lp.eligible and lp.has_continue


def test_a_generator_expression_consumed_by_a_call_is_fine():
    lp = loops("""
        for item in items:
            n = sum(1 for c in item if c)
            self.send("A", str(n))
        """)
    assert lp.eligible


# -- one iteration must not depend on another ----------------------------------------------------
def test_a_name_carried_from_one_iteration_to_the_next_is_refused():
    refused("""
        prev = ""
        for item in items:
            r = self.send("A", prev + item).content
            prev = r
        """, "prev is read at line", )


def test_a_name_set_only_on_some_paths_and_then_read_is_loop_carried():
    refused("""
        for item in items:
            if item:
                note = "x"
            self.send("A", note)
        """, "note is read at line")


def test_a_name_set_on_every_path_is_local():
    lp = loops("""
        for item in items:
            if item == 1:
                owner = "A"
            elif item == 2:
                owner = "B"
            else:
                owner = "C"
            self.send(owner, "x")
        """)
    assert lp.eligible


def test_a_name_set_in_the_loop_and_read_after_it_is_refused():
    refused("""
        for item in items:
            last = self.send("A", item).content
        return last
        """, "after it")


def test_the_loop_variable_read_after_the_loop_is_refused():
    refused("""
        for item in items:
            self.send("A", item)
        results.append(item)
        """, "after it")


def test_a_name_set_again_after_the_loop_before_it_is_read_is_fine():
    lp = loops("""
        for item in items:
            r = self.send("A", item).content
        r = 1
        results.append(r)
        """)
    assert lp.eligible


def test_a_nested_function_using_a_loop_name_refuses_the_loop():
    refused("""
        for item in items:
            r = self.send("A", item).content
        def later():
            return r
        """, "nested function")


def test_a_counter_is_not_a_reduction():
    refused("""
        n = 0
        for item in items:
            self.send("A", item)
            n += 1
        """, "augmented assignment")


@pytest.mark.parametrize("stmt,text", [
    ("self.total = 1", "self.total"),
    ("results.pop()", "the reductions are"),
    ("seen.discard(r)", "the reductions are"),
    ("results.extend([r], r)", "the reductions are"),
    ("del results[0]", "deletes"),
    ("next(it)", "next(it)"),
    ("results[0] *= 2", "augmented"),
])
def test_other_writes_to_what_exists_before_the_loop_are_refused(stmt, text):
    refused(f"""
        for item in items:
            r = self.send("A", item).content
            {stmt}
        """, text, header="def run(self, items, results, seen, it):\n")


def test_a_reduction_target_read_elsewhere_in_the_body_is_refused():
    refused("""
        for item in items:
            r = self.send("A", item + str(len(results))).content
            results.append(r)
        """, "read at line")


def test_a_reduction_element_that_reads_the_target_is_refused():
    refused("""
        for item in items:
            results.append(len(results))
            self.send("A", item)
        """, "read at line")


def test_a_reduction_target_that_is_also_the_iterable_is_refused():
    refused("""
        for item in items:
            items.append(self.send("A", item).content)
        """, "iterates")


def test_two_kinds_of_change_to_one_target_are_refused_but_append_and_extend_mix():
    refused("""
        for item in items:
            r = self.send("A", item).content
            results.append(r)
            results[0] = r
        """, "two ways")
    lp = loops("""
        for item in items:
            r = self.send("A", item).content
            results.append(r)
            results += [r]
        """)
    assert lp.eligible and sorted(x.kind for x in lp.reductions) == ["append", "concat"]


def test_a_state_path_read_next_to_a_reduction_is_refused_but_another_key_is_fine():
    refused("""
        for item in items:
            r = self.send("A", item).content
            self.state["a"] = self.state["a"] + [r]
            n = len(self.state["a"])
        """, "read at line")
    lp = loops("""
        for item in items:
            r = self.send("A", item).content
            self.state["a"] = self.state["a"] + [r]
            n = self.state["other"]
        """)
    assert lp.eligible


def test_passing_the_owner_of_a_reduction_target_is_an_assumption_not_a_refusal():
    lp = loops("""
        for item in items:
            s = self.helper.execute(self, item)
            self.state["a"] = self.state["a"] + [s]
        """)
    assert lp.eligible and any("assumed" in a for a in lp.assumptions)


# -- self.method(...) ----------------------------------------------------------------------------
CLASS = """
class W:
    def pure(self, x):
        return x * 2
    def writes(self, x):
        self.last = x
    def mutates(self, x):
        self.items.append(x)
    def reads_state(self):
        return self.state["a"]
    def chains(self, x):
        return self.pure(x)
    def run(self, items):
        for item in items:
            r = self.send("A", item).content
            {call}
            self.state["a"] = self.state["a"] + [r]
"""


def method_loop(call: str):
    report = analyse_source(CLASS.format(call=call))
    return [lp for f in report.functions if f.qualname == "W.run" for lp in f.loops][0]


def test_a_method_of_the_class_that_writes_nothing_is_accepted():
    assert method_loop("self.pure(r)").eligible


@pytest.mark.parametrize("call,text", [
    ("self.writes(r)", "changes self.last"),
    ("self.mutates(r)", "changes self.items"),
    ("self.reads_state()", "reads self.state"),
    ("self.chains(r)", "not followed"),
    ("self.unknown(r)", "can be checked"),
])
def test_a_method_that_may_touch_shared_state_refuses_the_loop(call, text):
    lp = method_loop(call)
    assert not lp.eligible and text in lp.reason, lp.reason


# -- the report ----------------------------------------------------------------------------------
def test_an_inner_loop_belongs_to_the_outer_one_and_repeats_its_sites():
    lp = loops("""
        for item in items:
            for part in item:
                self.send("A", part)
            self.send("B", "done")
        """)
    assert lp.eligible
    assert [(s.target, s.repeats) for s in lp.sites] == [("A", True), ("B", False)]


def test_the_headline_example_is_eligible():
    from motif_ai.runtime.analysis import analyse_file
    report = analyse_file("examples/customer_ops_url.py")
    found = [lp for f in report.functions for lp in f.loops]
    assert len(found) == 1 and found[0].eligible
    assert [r.path for r in found[0].reductions] == [
        "self.state['escalations']", "self.state['follow_ups']", "results"]
    assert ast.parse("x")          # the example is analysed, never run


def test_to_dict_is_json_ready():
    import json
    lp = loops("""
        for item in items:
            results.append(self.send("A", item).content)
        """)
    json.dumps(lp.to_dict())


# -- what the rewrite needs (3c) --------------------------------------------------------------------
def test_a_reduction_used_as_a_value_is_refused():
    refused("""
        for item in items:
            r = self.send("A", item).content
            if results.append(r):
                pass
        """, "used as a value")


@pytest.mark.parametrize("text", ["super().go()", "x = __class__"])
def test_names_that_do_not_work_in_a_nested_function_are_refused(text):
    lp = loops(f"""
        for item in items:
            self.send("A", item)
            {text}
        """)
    assert not lp.eligible and ("super()" in lp.reason or "__class__" in lp.reason)


def test_a_chained_assignment_to_shared_values_is_refused():
    refused("""
        for item in items:
            r = self.send("A", item).content
            results[0] = results[1] = r
        """, "chained assignment")


def test_concatenation_into_a_different_key_is_not_a_concat_reduction():
    refused("""
        for item in items:
            r = self.send("A", item).content
            self.state[item] = self.state[item + 1] + [r]
        """, "read at line")


def test_an_annotated_assignment_to_a_shared_value_is_refused():
    refused("""
        for item in items:
            r = self.send("A", item).content
            self.state["a"]: list = [r]
        """, "annotation")


def test_sites_are_numbered_in_the_order_they_run():
    lp = loops("""
        for item in items:
            results.append(self.send("A", self.send("B", item).content).content)
        """)
    assert [(s.position, s.target) for s in lp.sites] == [(1, "B"), (2, "A")]


# -- ENH-S2: more reductions ------------------------------------------------------------------
HEAD = "def run(self, items, results, seen, totals, stats):\n"


@pytest.mark.parametrize("stmt,kind", [
    ("results.extend([r])", "extend"),
    ("seen.add(r)", "add"),
    ("totals.update({item: r})", "update"),
    ("seen |= {r}", "ior"),
    ("totals[item] += len(r)", "aug"),
    ("totals[item] -= len(r)", "aug"),
    ("stats.count += 1", "aug"),
    ("totals.setdefault(item, []).append(r)", "setdefault_append"),
])
def test_more_shapes_are_reductions(stmt, kind):
    lp = loops(f"""
        for item in items:
            r = self.send("A", item).content
            {stmt}
        """, header=HEAD)
    assert lp.eligible, lp.reason
    assert [x.kind for x in lp.reductions] == [kind]


def test_a_total_kept_in_a_plain_name_is_refused_with_advice():
    refused("""
        total = 0
        for item in items:
            total += len(self.send("A", item).content)
        """, "keep the total in an attribute")


def test_a_reduction_used_as_a_value_is_refused():
    refused("""
        for item in items:
            r = self.send("A", item).content
            x = seen.add(r)
        """, "used as a value", header=HEAD)


def test_list_and_set_reductions_do_not_mix_on_one_target():
    refused("""
        for item in items:
            r = self.send("A", item).content
            seen.add(r)
            seen.append(r)
        """, "two ways", header=HEAD)


DECLARED = """
import motif_ai

@motif_ai.reduction
def save(x):
    pass

def plain(x):
    pass

"""


def test_a_declared_reduction_function_is_a_reduction():
    lp = loops("""
        for item in items:
            r = self.send("A", item).content
            save(r)
        """, header=HEAD, extra=DECLARED)
    assert lp.eligible, lp.reason
    assert [(x.kind, x.path) for x in lp.reductions] == [("call", "save")]
    assert any("declared @reduction" in a for a in lp.assumptions)


def test_a_function_that_is_not_declared_is_not_a_reduction():
    lp = loops("""
        for item in items:
            r = self.send("A", item).content
            plain(r)
        """, header=HEAD, extra=DECLARED)
    assert lp.reductions == []


@pytest.mark.parametrize("stmt,text", [
    ("x = save(r)", "result is used"),
    ("save(*r)", "* or **"),
    ("save(**r)", "* or **"),
])
def test_a_declared_reduction_must_be_a_plain_statement(stmt, text):
    refused(f"""
        for item in items:
            r = self.send("A", item).content
            {stmt}
        """, text, header=HEAD, extra=DECLARED)


def test_a_declared_method_of_the_class_is_a_reduction():
    source = textwrap.dedent("""
        import motif_ai

        class App:
            @motif_ai.reduction
            def record(self, r):
                self.log.append(r)

            def run(self, items):
                for item in items:
                    r = self.send("A", item).content
                    self.record(r)
        """)
    report = analyse_source(source)
    found = [lp for f in report.functions for lp in f.loops]
    assert len(found) == 1 and found[0].eligible, found[0].reason
    assert [(x.kind, x.path) for x in found[0].reductions] == [("call", "self.record")]
