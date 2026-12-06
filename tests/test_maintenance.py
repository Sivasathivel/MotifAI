"""Decay, relevance and merging: the pure functions of motif_ai.core.maintenance."""

import pytest

from motif_ai import StateNode
from motif_ai.core.maintenance import (
    MaintenanceConfig,
    beliefs_of,
    effective_confidence,
    mark_merged,
    merge_into_child,
    merge_summaries,
    relevance,
)

CFG = MaintenanceConfig()


def node(turn=0, **kwargs):
    kwargs.setdefault("conversation_id", "c")
    return StateNode("wf", "a", turn_start=turn, turn_end=turn, **kwargs)


def with_seq(n, seq):
    """Pretend the node was committed at ``seq`` (entries without their own stamp get it)."""
    n.seq = seq
    for entry in n._entries():
        entry.setdefault("updated_seq", seq)
        entry.setdefault("updated_turn", n.turn_end)
    return n


# ---------------------------------------------------------------------------
# Decay
# ---------------------------------------------------------------------------

def test_a_belief_loses_its_decay_factor_for_each_turn():
    n = node(turn=2)
    n.set_belief("k", "v", confidence=0.8, decay=0.5)
    entry = n.beliefs["level1"]["k"]
    assert effective_confidence(n, entry, 0.5, now_turn=2, config=CFG) == pytest.approx(0.8)
    assert effective_confidence(n, entry, 0.5, now_turn=5, config=CFG) == pytest.approx(0.8 * 0.125)
    assert effective_confidence(n, entry, 0.5, now_turn=0, config=CFG) == pytest.approx(0.8)  # never grows


def test_a_belief_without_its_own_decay_uses_the_default_and_its_own_write_turn():
    n = node(turn=10)
    n.set_belief("k", "v", confidence=1.0)
    n.beliefs["level1"]["k"]["updated_turn"] = 4        # written earlier than the node ended
    assert effective_confidence(n, n.beliefs["level1"]["k"], None, 14, CFG) == pytest.approx(0.9 ** 10)
    del n.beliefs["level1"]["k"]["updated_turn"]        # an old entry: the node's own turn
    assert effective_confidence(n, n.beliefs["level1"]["k"], None, 14, CFG) == pytest.approx(0.9 ** 4)


def test_beliefs_of_lists_both_levels_with_their_decays():
    n = node()
    n.set_belief("a", 1, decay=0.7)
    n.set_agent_belief("Canada", "b", 2, decay=0.6)
    n.set_agent_belief("Mexico", "c", 3)
    found = {(level, agent, key): decay for level, agent, key, _, decay in beliefs_of(n)}
    assert found == {("level1", "", "a"): 0.7, ("level2", "Canada", "b"): 0.6, ("level2", "Mexico", "c"): None}


# ---------------------------------------------------------------------------
# Relevance
# ---------------------------------------------------------------------------

def test_a_node_without_beliefs_fades_with_age():
    n = node(turn=0)
    scores = [relevance(n, t, None, CFG) for t in (0, 1, 5, 15, 16, 30)]
    assert scores == sorted(scores, reverse=True)
    assert scores[0] == 1.0 and scores[3] > 0.2 > scores[4]    # 0.9 ** 15 = 0.206, 0.9 ** 16 = 0.185


def test_a_strong_belief_keeps_a_node_relevant_longer():
    plain, believing = node(turn=0), node(turn=0)
    believing.set_belief("k", "v", confidence=1.0, decay=0.97)
    assert relevance(plain, 30, None, CFG) < 0.2 < relevance(believing, 30, None, CFG)
    assert relevance(believing, 80, None, CFG) < 0.2


def test_a_removed_belief_does_not_count():
    n = node(turn=0)
    n.set_belief("k", None, confidence=1.0, decay=0.99)
    assert relevance(n, 30, None, CFG) < 0.2


def test_pinned_values_and_state_do_not_keep_a_node_relevant():
    n = node(turn=0)
    n.set_state("rate", 0.1, pinned=True)
    assert relevance(n, 30, None, CFG) < 0.2


def test_retrieving_a_node_makes_it_fresh_again():
    n = node(turn=0)
    assert relevance(n, 30, 28, CFG) == pytest.approx(0.9 ** 2)
    assert relevance(n, 30, -5, CFG) == relevance(n, 30, None, CFG)     # an older access changes nothing


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------

def test_the_childs_rolling_summary_is_kept_as_it_is():
    old = node(1, summary="Steel at 10%.")
    child = node(2, summary="Steel at 10%; dairy next.")
    assert merge_summaries(old, child, 600) == "Steel at 10%; dairy next."
    long = "x " * 800                                    # no cap on a summary the model wrote
    assert merge_summaries(old, node(2, summary=long), 100) == long.strip()


def test_a_provisional_or_empty_child_gets_the_summaries_joined_oldest_first():
    old = node(1, summary="First.")
    assert merge_summaries(old, node(2, summary="Second.", provisional=True), 100) == "First. Second."
    assert merge_summaries(old, node(2, summary=""), 100) == "First."
    assert merge_summaries(node(1), node(2, summary=""), 100) == ""


def test_too_long_a_joined_summary_loses_its_oldest_text_first():
    old, new = node(1, summary="old " * 30), node(2, summary="the newest fact", provisional=True)
    merged = merge_summaries(old, new, 60)
    assert len(merged) <= 60 and merged.startswith("…") and merged.endswith("the newest fact")


# ---------------------------------------------------------------------------
# Merging a node into its child
# ---------------------------------------------------------------------------

def test_merge_combines_content_and_leaves_the_old_node_alone():
    old = with_seq(node(3, topic="tariffs", intent="get a deal", summary="Steel at 10%.",
                        parent_node_ids=["root"], refs=[{"agent_id": "b", "node_id": "n1"}]), 10)
    child = with_seq(node(4, topic="dairy", summary="Dairy next.", parent_node_ids=[old.node_id]), 20)
    before = old.to_json()
    merged = merge_into_child(old, child, now_turn=5, config=CFG)
    assert merged.node_id == child.node_id and old.to_json() == before
    assert merged.parent_node_ids == ["root"]                    # the old node is spliced out
    assert (merged.turn_start, merged.turn_end) == (3, 4)
    assert merged.topic == "dairy" and merged.intent == "get a deal"   # the child's wins when it has one
    assert merged.summary == "Dairy next."          # the child's rolling summary already covers it
    assert merged.refs == [{"agent_id": "b", "node_id": "n1"}]
    assert merged.conversation_id == child.conversation_id


def test_the_latest_write_of_a_variable_wins_and_keeps_its_pin():
    old = node(1)
    old.state_variables = {"rate": {"value": 0.1, "pinned": True, "updated_seq": 5},
                           "only_old": {"value": "x", "pinned": False, "updated_seq": 5}}
    child = node(2)
    child.state_variables = {"rate": {"value": 0.2, "pinned": True, "updated_seq": 9},
                             "only_new": {"value": "y", "pinned": False, "updated_seq": 9}}
    merged = merge_into_child(old, child, 3, CFG)
    assert merged.state_variables["rate"]["value"] == 0.2 and merged.state_variables["rate"]["pinned"] is True
    assert set(merged.state_variables) == {"rate", "only_old", "only_new"}
    # an entry keeps its own stamp, so it is not mistaken for a new write
    assert merged.state_variables["only_old"]["updated_seq"] == 5


def test_it_is_the_entrys_own_stamp_that_decides_not_which_node_it_is_in():
    old, child = node(1), node(2)
    old.state_variables = {"k": {"value": "newer write", "pinned": False, "updated_seq": 50}}
    child.state_variables = {"k": {"value": "older write", "pinned": False, "updated_seq": 40}}
    assert merge_into_child(old, child, 3, CFG).state_variables["k"]["value"] == "newer write"


def test_a_removal_consumes_the_value_it_removed():
    old, child = node(1), node(2)
    old.state_variables = {"temp": {"value": 1, "pinned": False, "updated_seq": 5},
                           "kept": {"value": 2, "pinned": True, "updated_seq": 5}}
    child.state_variables = {"temp": {"value": None, "pinned": False, "updated_seq": 9}}
    merged = merge_into_child(old, child, 3, CFG)
    assert "temp" not in merged.state_variables and merged.state_variables["kept"]["value"] == 2


def test_only_beliefs_above_the_threshold_are_carried():
    old = node(0)
    old.set_belief("strong", "s", confidence=1.0, decay=0.99)
    old.set_belief("weak", "w", confidence=0.3, decay=0.5)
    old.set_agent_belief("Canada", "stance", "firm", confidence=1.0, decay=0.99)
    old.set_agent_belief("Canada", "mood", "calm", confidence=0.3, decay=0.5)
    child = node(1)
    child.set_belief("fresh", "f", confidence=0.8, decay=0.9)
    for n, seq in ((old, 5), (child, 9)):
        with_seq(n, seq)
    merged = merge_into_child(old, child, now_turn=4, config=CFG)
    assert set(merged.beliefs["level1"]) == {"strong", "fresh"}
    assert set(merged.beliefs["level2"]["Canada"]) == {"stance"}
    assert merged.beliefs["level1_decay"]["strong"] == 0.99
    assert merged.beliefs["level2_decay"]["Canada"]["stance"] == 0.99
    # decay goes on from when the belief was written, not from the merge
    assert merged.beliefs["level1"]["strong"]["updated_turn"] == 0


def test_the_newer_belief_wins_and_a_removed_one_is_dropped():
    old, child = node(0), node(1)
    old.set_belief("k", "old value", confidence=1.0, decay=0.99)
    child.set_belief("k", "new value", confidence=0.9, decay=0.98)
    old.set_belief("gone", "x", confidence=1.0, decay=0.99)
    child.set_belief("gone", None, confidence=1.0, decay=0.99)
    with_seq(old, 5), with_seq(child, 9)
    merged = merge_into_child(old, child, 2, CFG)
    assert merged.beliefs["level1"]["k"]["value"] == "new value" and merged.beliefs["level1_decay"]["k"] == 0.98
    assert "gone" not in merged.beliefs["level1"]


def test_a_node_stays_provisional_only_if_both_were():
    a, b = node(0, provisional=True), node(1, provisional=True)
    assert merge_into_child(a, b, 2, CFG).provisional is True
    b.provisional = False
    assert merge_into_child(a, b, 2, CFG).provisional is False


def test_mark_merged_changes_only_the_marks():
    old = with_seq(node(0, topic="t", summary="s"), 3)
    marked = mark_merged(old, "child-id")
    assert (marked.status, marked.merged_into) == ("merged", "child-id")
    assert marked.node_id == old.node_id and marked.summary == "s" and old.status == "hot"


def test_the_config_is_validated():
    for bad in ({"threshold": 1.5}, {"decay": 0}, {"interval": 0}, {"min_new_turns": 0},
                {"summary_chars": 0}):
        with pytest.raises(ValueError):
            MaintenanceConfig(**bad)
    assert MaintenanceConfig().enabled
