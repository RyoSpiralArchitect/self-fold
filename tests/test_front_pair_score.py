import numpy as np

from experiments.relay_distillation.front_pair_score import changes, order_edges, primary_decision, score
from experiments.relay_distillation.row_order_score import CELLS, ORDERS


def fixture():
    actions = [1, 1, 0, 0]
    edges = order_edges(actions)
    assert len(edges) == 8 and len({idx for edge in edges for idx in edge}) == 16
    for a, b in edges:
        p, q = ORDERS[a], ORDERS[b]
        assert q == (p[1], p[0], p[2], p[3]) and actions[p[0]] != actions[q[0]]
    role = np.tile([2 * c - 1 for c, d in CELLS], (1, 24, 1))
    default = np.tile([2 * d - 1 for c, d in CELLS], (1, 24, 1))
    return np.array([edges]), role, default


def test_stability_without_opposed_reversal_and_one_failed_endpoint():
    edges, role, default = fixture()
    name = role * default
    mask = np.array([True])
    exact = score(name, role, default, edges)
    collapse = score(np.ones_like(name), role, default, edges)
    c = collapse.totals(mask)
    assert c["exchanges"] == 32 and c["name_flips"] == 0
    assert c["composed_correct"] == 48 and c["strict_composed"] == 0 and c["strict_all24"] == 0
    assert c["correct_to_wrong"] == 0 and c["correct_origins"] == 32
    name[0, edges[0, 0, 0], 0] = 0
    imperfect = score(name, role, default, edges)
    k = imperfect.totals(mask)
    assert k["name_flips"] == k["tie_either_end"] == k["name_ties"] == 1
    assert k["correct_to_wrong"] == 1 and k["correct_origins"] == 63
    assert k["strict_composed"] == 7 and k["strict_all24"] == 0 and k["strict_direct"] == 8
    assert changes(exact, imperfect, mask) == {
        "stable_name": {"gained": 1, "lost": 0}, "strict_composed": {"gained": 1, "lost": 0},
        "strict_all24": {"gained": 1, "lost": 0}}


def test_gate_uses_paired_median_direction_and_all24_accuracy():
    def decide(flips, strict, accuracy):
        rows = [dict(flips_reduced=f, strict_gained_net=s, all24_single_composed_gain_net=a)
                for f, s, a in zip(flips, strict, accuracy, strict=True)]
        return primary_decision(rows, 100, 100, 100)
    strict = [-10, 0, 5, 5, 5, 5, 6, 10]
    flips = [11, 10, 0, 10, 10, -100, 10, 15]
    assert decide(flips, strict, [0] * 8)["passed"]
    assert not decide(flips, [100] * 5 + [0] * 3, [0] * 8)["passed"]
    assert not decide([10] * 4 + [9] * 4, strict, [0] * 8)["passed"]
    assert not decide(flips, strict, [0] * 7 + [-1])["passed"]
