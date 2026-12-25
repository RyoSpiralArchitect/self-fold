"""Cross-check scoring units and agreement with the separate acquisition audit."""

from fractions import Fraction
import unittest

from provenance.within_pool_20261224 import audit, forecast, historical, units


class MatchedDiagnostics(unittest.TestCase):
    def test_independent_sampling(self):
        self.assertEqual(audit.screen(), {"batches": 24, "distinct": 24})

    def test_joint_support_ignores_different_starts(self):
        full = {("a", 2): {1, 2}, ("b", 2): {2}, ("a", 6): {1, 3}, ("b", 6): {2}}
        kept = {("a", 2): {1, 2, 3}, ("b", 2): {1, 2, 3}, ("a", 6): {1, 3}, ("b", 6): {2, 3}}
        risk = {"all": {1, 2, 3}, "kept": {2, 3}}
        early = historical.differences(("a", "b"), {"a": 3, "b": 4}, full, kept, risk)
        self.assertEqual([early[k] for k in ("gain", "repair", "spoil", "split", "fresh")], [0, 1, 1, 1, 1])
        tied = historical.differences(("a", "b"), {"a": 4, "b": 4}, full, kept, risk)
        self.assertEqual(tied["flag_tie"], 1)
        self.assertEqual(tied["end"], 0)
        rows = [dict(r, fit_a="a", fit_b="b", shared=2) for r in (early, tied)]
        self.assertEqual(historical.aggregate(rows)["end_vs_uniform"], Fraction(1, 4))

    def test_reciprocal_and_table_can_reverse_per_answer_ranking(self):
        # Candidate x misses one answer on each return. Candidate y loses four in one place.
        data = {"copy": {k: (16, 1, 1) for k in range(4)}}
        for n in (1, 2, 6, 8):
            data[f"x_s{n}"] = {k: (16-k%2, 1-k%2, 1) for k in range(4)}
            data[f"y_s{n}"] = {k: ((12, 0, 1) if k == 0 else (16, 1, 1)) for k in range(4)}
        tab = {k: k//2 for k in range(4)}
        denom, out = units.inspect(data, tab, tab, ["x", "y"])
        self.assertEqual(denom["answers"], 64)
        self.assertEqual([out[m]["answers6"] for m in "xy"], [62, 60])
        for k in ("reciprocal6", "strict6"):
            self.assertEqual([out[m][k] for m in "xy"], [0, 1])

    def test_strict_checks_and_repair_are_not_interchangeable(self):
        data = {"copy": {1: (16, 1, 1), 2: (12, 0, 1)}}
        for n in (1, 2, 6, 8):
            data[f"x_s{n}"] = {1: (15, 0, 0) if n == 1 else (16, 1, 1),
                               2: (16, 1, 1) if n >= 6 else (12, 0, 1)}
        _, summary = units.inspect(data, {1: 0, 2: 0}, {1: 0, 2: 0}, ["x"])
        self.assertEqual([summary["x"][k] for k in ("complete6", "complete_1_2_6", "early_damage",
                                                    "restored_by6", "damage6")], [2, 0, 1, 1, 0])

    def test_all_forecast_conditions_matter(self):
        blind = dict(both_failed=8, both_passed=5, risk=13, separate=2,
                     gain=3, repaired=5, spoiled=2, fresh=1)
        win = dict(blind, repaired=6, gain=4)
        self.assertTrue(forecast.matched(win, blind))
        for key, value in (("gain", 3), ("repaired", 5), ("spoiled", 3), ("fresh", 2)):
            self.assertFalse(forecast.matched(dict(win, **{key: value}), blind))
        self.assertIsNone(forecast.matched(dict(win, risk=0), dict(blind, risk=0)))
        self.assertEqual([len(x) for x in forecast.SUBSETS.values()], [12, 6, 6, 6, 4, 2])

    def test_move_support_keeps_cell_pair_and_endpoint_distinct(self):
        from provenance.within_pool_20261224.exposure_groups import category, NAMES
        cells = {(3, 1, i, j) for i in [1, 2] for j in [3]}
        cells |= {(3, 1, j, i) for _, _, i, j in cells}
        for direction in (1, -1):
            values = [category(cells, mask, clause, *pair[::direction])
                      for mask, clause, pair in [(3, 1, (1, 3)), (3, 0, (1, 3)), (12, 1, (1, 3)),
                                                  (3, 1, (1, 2)), (3, 1, (0, 3))]]
            self.assertEqual(values, [NAMES[i] for i in (0, 1, 1, 2, 3)])

    def test_histories_distinguish_recovery_from_first_observed_success(self):
        from provenance.within_pool_20261224.histories import paths, summarize
        from itertools import product

        states = list(product((0, 1), repeat=4))
        data = {"copy": {k: (16*b, b, b) for k, (b, *_) in enumerate(states)}}
        for i, t in enumerate((1, 2, 6), 1):
            data[f"a_s{t}"] = {k: (16*w[i], w[i], w[i]) for k, w in enumerate(states)}
            data[f"b_s{t}"] = {k: (0, 0, 0) for k in range(16)}
        full = paths(data, ["a", "b"], 1)
        failed = summarize(full["a", "both_failed"])
        self.assertEqual([failed[k] for k in ("observed", "repaired", "first_at_six", "regained")], [8, 4, 1, 3])
        self.assertEqual(summarize(full["a", "separate"])["spoiled"], 4)
        kept = paths(data, ["a", "b"], 2)
        self.assertEqual(summarize(kept["a", "both_failed"])["first_at_six"], 0)
        self.assertEqual(summarize(kept["a", "separate"])["all_four"], 1)
        self.assertEqual(summarize(kept["a", "both_passed"])["observed"], 0)

    def test_return_requires_the_same_start_and_both_orientations(self):
        from provenance.within_pool_20261224.roundtrips import classify, error_kind

        for a, b in (((1, 0), (0, 1)), ((0, 1), (1, 0))):
            self.assertIsNone(classify((a, b), a))
            self.assertEqual(classify((a, a), b), "reverse_only")
            self.assertEqual(classify((a, a), a), "same_only")
            self.assertEqual(classify((a, a), (1, 1)), "both")
            self.assertEqual(classify((a, a), (0, 0)), "neither")
        for a in ((0, 0), (1, 1)):
            self.assertIsNone(classify((a, a), a))
        initial = ("x", "x", "y", "y")
        self.assertEqual(error_kind(initial, "x", 1, 1), "already_default")
        self.assertEqual(error_kind(initial, "y", 1, 1), "needs_change")
        self.assertEqual(error_kind(initial, "y", 1, 0), "other_row")
