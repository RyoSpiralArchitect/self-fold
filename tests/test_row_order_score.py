from collections import Counter, defaultdict
from itertools import permutations

from experiments.relay_distillation.row_order_score import (
    ORDERS, count_edge, fixed_edges, format_tally, outcome, primary_edges, swap_last,
)


def test_last_transposition_is_balanced_for_each_assignment():
    for actions in set(permutations((0, 0, 1, 1))):
        edges = list(primary_edges(actions))
        assert len(set((a, b) for a, b, _, _ in edges)) == 36
        slot = Counter()
        degree = defaultdict(Counter)
        for a, b, arm, i in edges:
            assert a < b and b == swap_last(a, i)
            slot[arm, i] += 1
            degree[a][arm] += 1
            degree[b][arm] += 1
        assert all(degree[p] == {"keep": 1, "switch": 2} for p in ORDERS)
        assert [slot["keep", i] for i in range(3)] == [4, 4, 4]
        assert [slot["switch", i] for i in range(3)] == [8, 8, 8]
        table = {"rows": actions, "display": [1, 3, 2, 0]}
        assert Counter(e[2] for e in fixed_edges(table)) == {"keep": 11, "switch": 12}
        assert Counter(e[2] for e in fixed_edges(table, True)) == {"keep": 1, "switch": 2}


def score(n, r=1.0, d=1.0):
    return outcome(dict(last_name=n, last_default=r, direct=d, donor=1, clause=1))


def test_directional_and_unique_edge_counts_ties_and_cancellation():
    a = (score(1), score(1), score(-1, -1), score(0))
    b = (score(1), score(-1), score(-1, -1), score(1))
    assert a[2].cancelled and a[2].composed_ok and not a[2].name_ok
    c = count_edge(a, b, True)
    assert (c["oriented_states"], c["name_instances"], c["edge_units"]) == (8, 4, 1)
    assert (c["name_changed"], c["name_tie_either_end"], c["reference_name_correct"]) == (2, 1, 4)
    assert c["correct_to_wrong"] == c["wrong_to_correct"] == 2
    assert c["target_name_wrong"] == 4
    assert (c["strict_composed"], c["strict_direct_only"]) == (0, 1)
    assert format_tally(c)["wrong_given_reference_correct_pct"] == 50
    fixed = count_edge((score(-1),), (score(1),), False)
    assert fixed["wrong_to_correct"] == 1 and fixed["correct_to_wrong"] == 0
    assert format_tally(fixed)["wrong_given_reference_correct_pct"] is None


def test_all_endpoints_have_equal_marginal_accuracy_in_both_arms():
    losses = defaultdict(Counter)
    for a, b, arm, _ in primary_edges([1, 1, 0, 0]):
        # Mock a name head with a single last-row-dependent prediction.
        left = (score(1 if a[-1] in (0, 1) else -1),)
        right = (score(1 if b[-1] in (0, 1) else -1),)
        losses[arm].update(count_edge(left, right, True))
    k, s = (format_tally(losses[a]) for a in ("keep", "switch"))
    assert k["name_changed_pct"] == 0 and s["name_changed_pct"] == 100
    assert k["target_name_wrong_pct"] == s["target_name_wrong_pct"] == 50
    assert k["wrong_given_reference_correct_pct"] == 0 and s["wrong_given_reference_correct_pct"] == 100
