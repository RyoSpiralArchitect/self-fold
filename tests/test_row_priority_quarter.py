"""Budget, blinding and tie tests for the supplemental saved-answer diagnostic."""

from fractions import Fraction
import math
import unittest

from experiments.relay_distillation.replay_csv import compare_rows
from provenance.row_priority_20261220 import quarter


def copies(signed):
    rows = []
    for donor in (0, 1):
        choices = []
        for r in range(3):
            for o in (0, 1):
                x = signed[2*donor+o] if r == 1 else 9
                choices.append(dict(row=r, order=o, a=x*(1-2*o), b=0))
        choices.append(dict(row=3, order=1))  # deliberately no logits at the destination
        rows.append(dict(judgments=choices))
    return rows


class QuarterTests(unittest.TestCase):
    def test_platform_rounding_cannot_change_selection_or_fill_missing_widths(self):
        expected = [dict(width="0.25", weight="1/2"), dict(width="", weight="0")]
        rows = [dict(width=math.nextafter(0.25, 0), weight=Fraction(1, 2)), dict(width="", weight=0)]
        self.assertEqual(len(compare_rows(expected, rows, ("width",))), 1)
        for changed in ([dict(rows[0], weight=1), rows[1]], [rows[0], dict(rows[1], width=0.0)]):
            with self.assertRaises(ValueError):
                compare_rows(expected, changed, ("width",))

    def test_features_use_only_copy_responses_and_ignore_target(self):
        cells = copies([1, 2, 1, 3])
        self.assertEqual(quarter.features(cells, 3), (quarter.spread([1, 2, 1, 3]), 1))
        self.assertEqual(quarter.features(cells, 3), quarter.features(copies([-1, -2, -1, -3]), 3))
        self.assertIsNone(quarter.features(copies([1, 2, 0, 3]), 3))
        self.assertIsNone(quarter.features(copies([1, 2, -1, 3]), 3))
        cells[0]["judgments"].pop(0)
        with self.assertRaises(ValueError):
            quarter.features(cells, 3)

    def test_direction_rank_ignores_initial_layout_and_answer_names(self):
        data, blocks = {}, {}
        for h in ("glen", "delta"):
            for i in range(4):
                first, second = copies([i+1, 7, 7, 7])
                key = (f"item-{h}-{i}", 1, 0, 3)
                data[key] = [([0, 1, 0, 1], first), ([0, 1, 0, 1], second)]
                blocks[key] = h+"2"
        allocations, ledger = quarter.schedule(data, blocks)
        self.assertEqual(len(allocations), 8)
        self.assertEqual(len(ledger), 8)
        for key, p in allocations.items():
            self.assertEqual(p["range_matched"], Fraction(1, 4))
            self.assertEqual(p["range"], int(key[0].endswith("-0")))
        data[next(iter(data))][0] = ([0, 0, 1, 1], copies([1, 7, 7, 7])[0])
        updated, _ = quarter.schedule(data, blocks)
        for k, p in allocations.items():
            self.assertEqual(updated[k]["range"], p["range"])
        self.assertEqual(updated[next(iter(data))]["range_matched"], 1)

    def test_ties_have_exact_cost_and_controls_preserve_stratum_totals(self):
        features = {k: (x, 1+k) for k, x in enumerate([8, 9, 10, 9, 9, 3, 5, 6, 8])}
        features[9] = None
        strata = {k: k % 2 for k in features}
        p = quarter.allocation(features, strata)
        self.assertEqual([p[i]["range"] for i in (0, 1, 2, 9)], [0, Fraction(1, 3), 1, 0])
        self.assertEqual([p[i]["weak"] for i in (0, 1, 2, 9)], [1, 1, 0, 0])
        self.assertEqual(p[0]["uniform_sample"], Fraction(2, 9))
        for rule in quarter.RULES:
            self.assertEqual(sum(row[rule] for row in p.values()), 10 if rule == "complete" else 2)
        for rule in ("range", "weak"):
            for group in (0, 1):
                eligible = [k for k in features if features[k] and strata[k] == group]
                self.assertEqual(len({p[k][rule+"_matched"] for k in eligible}), 1)
                self.assertEqual(sum(p[k][rule] for k in eligible), sum(p[k][rule+"_matched"] for k in eligible))

    def test_no_followup_without_four_unanimous_directions(self):
        for scores in ({}, {0: None}, {0: (1, 1), 1: (1, 1), 2: (1, 1), 3: None}):
            probs = quarter.allocation(scores, dict.fromkeys(scores, "same"))
            self.assertTrue(all(p["range"] == p["weak"] == p["uniform_sample"] == 0 for p in probs.values()))

    def test_fixed_subset_reuses_the_same_direction_across_repetitions(self):
        statuses = [(True, True), (True, True), (False, True), (True, False)]
        row = quarter.tally(Fraction(1, 3), statuses)
        self.assertEqual(row["selected_losses"], 1)
        self.assertEqual(row["hits"], Fraction(2, 3))
        self.assertEqual(row["distinct_hit"], Fraction(1, 3))
        self.assertEqual(row["false_alarms"], Fraction(1, 3))
        self.assertEqual(row["lost"], 3)
        self.assertEqual(quarter.tally(0, statuses)["hits"], 0)

    def test_favorable_pooled_result_cannot_override_a_tie(self):
        rows = [dict(method="uniform", panel=h, rule=r, hits=1+int(r == "range"),
                     distinct_hit=1+int(r == "range"))
                for h in (*quarter.HALVES, "all") for r in quarter.RULES]
        self.assertTrue(quarter.verdict(rows))
        next(r for r in rows if r["panel"] == "delta" and r["rule"] == "range")["distinct_hit"] = 1
        self.assertFalse(quarter.verdict(rows))


if __name__ == "__main__":
    unittest.main()
