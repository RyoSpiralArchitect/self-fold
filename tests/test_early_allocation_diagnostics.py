"""Checks for the supplementary diagnostics, separate from the registered decisions."""

from itertools import product
from math import comb
import unittest

from experiments.relay_distillation.allocation_choice import actions
from provenance.early_allocation_20261221 import feasibility as bounds, signals


def example(advantage):
    """Four Cedar-favoured draws and four Birch-favoured draws, or three identical candidates."""
    rows = []
    for step, k, pool in product((2, 4), range(8), bounds.POOLS):
        win = pool == bounds.POOLS[k // 4]
        full = int(win or not advantage)
        rows.append(dict(step=step, seed=bounds.SEEDS[k], pool=pool, chose1=str(int(win)),
                         chose4=str(int(win)), full=full, table=full, target=1, losses=0))
    means = {}
    for kind, x in (("blind", "1/3"), ("mix", "1/2"), ("early", 1), ("late", 1)):
        for step in (2, 4):
            value = x if advantage else 1
            means[f"{kind}{step}"] = dict(full=value, table=value, target=1, losses=0)
    return rows, dict(means=means, primary=dict(budget4=advantage, budget12=advantage))


class Supplemental(unittest.TestCase):
    def test_equal_candidates_have_no_strict_advantage(self):
        for step in (2, 4):
            result = bounds.analyze(*example(False), step)
            self.assertEqual(result["with_any_counts"]["assignments"], 3**8)
            self.assertEqual(result["with_observed_counts"]["assignments"], comb(8, 4))
            self.assertEqual(result["with_any_counts"]["meets_all"], 0)
            self.assertIsNone(result["with_any_counts"]["best_full_meeting_all"])

    def test_assignment_counts_match_combinatorics(self):
        early, late = [bounds.analyze(*example(True), s) for s in (2, 4)]
        # Beats uniform at three or more hits. For a fixed 4/4 split, hits come in pairs.
        self.assertEqual(early["with_any_counts"]["meets_all"],
                         sum(comb(8, k) * 2**(8-k) for k in range(3, 9)))
        self.assertEqual(early["with_observed_counts"]["meets_all"],
                         sum(comb(4, k)**2 for k in range(2, 5)))
        # Against the matched control, four hits only tie. A late win needs six or eight.
        self.assertEqual(late["with_observed_counts"]["meets_all"], comb(4, 3)**2 + 1)

    def test_stripping_preserves_physical_votes_and_ties(self):
        questions = [dict(row=r, order=o, a=7.5*r, b=2.3*o, label=0)
                     for r, o in product(range(4), range(2))]
        raw = dict(id="item-d0", recipient_op="restore0", source_op="restore1", bank="x",
                   menu_order=0, policy=2, cells={"copy": {"key": 1}, "m": {"judgments": questions}})
        changed = signals.stripped(raw)
        votes = changed["cells"]["m"]["judgments"]
        self.assertNotIn("policy", changed)
        self.assertEqual(changed["id"], "item-d1")
        self.assertEqual(changed["cells"]["copy"], {})
        self.assertNotIn("label", votes[0])
        self.assertEqual(actions(questions), actions(votes))
        self.assertIn(-1, actions(votes))
        exchanged = signals.stripped(raw, swap=True)["cells"]["m"]["judgments"]
        self.assertEqual(actions(exchanged), tuple(actions(votes)[i ^ 1] for i in range(8)))

    def test_reasons_cover_multiple_issues(self):
        cases = ((0, 0, 0, 1, 0, 0, -1, 1), (0, 0, 0, 0, 1, 1, 0, 1))
        self.assertEqual(signals.explain(0, cases), set(signals.REASONS))
        self.assertEqual(signals.explain(3, ((0,)*8, (0,)*6+(1,)*2)), set())


if __name__ == "__main__":
    unittest.main()
