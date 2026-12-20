"""Limits of the retrospective whole-direction check and paired fit selection."""

from fractions import Fraction
from itertools import product
import unittest

from provenance.row_priority_20261220 import choose_fit, pool_control, relations


class RelationTests(unittest.TestCase):
    def test_all_binary_answers_and_all_destinations(self):
        # No assignments are visible to the test. 2 orientations * 2^3 common rows pass.
        accepted = [0]*4
        for bits in product((0, 1), repeat=16):
            a, b = [tuple(zip(bits[i:i+8:2], bits[i+1:i+8:2])) for i in (0, 8)]
            for j in range(4):
                kind, alert = relations.inspect(a, b, j)
                accepted[j] += int(kind == "opposite" and not alert)
        self.assertEqual(accepted, [16]*4)

    def test_blind_to_stable_wrong_orientation_and_shared_mistakes(self):
        a = ((0, 0), (0, 0), (1, 1), (1, 1))
        b = ((1, 1), (0, 0), (1, 1), (1, 1))
        for x, y in ((a, b), (b, a), ((a[0], (1, 1), *a[2:]), (b[0], (1, 1), *b[2:]))):
            self.assertEqual(relations.inspect(x, y, 0), ("opposite", False))
        for row, kind in (((None, 0), "tie"), ((0, 1), "unstable"), ((0, 0), "same")):
            self.assertEqual(relations.inspect(a, (row, *b[1:]), 0), (kind, False))
        self.assertEqual(relations.inspect(a, (b[0], (1, 1), *b[2:]), 0), ("opposite", True))

    def test_order_changes_label_but_not_action(self):
        qs = [dict(a=o, b=1-o, row=r, order=o) for r in range(4) for o in range(2)]
        self.assertEqual(relations.align({"judgments": qs}), ((1, 1),)*4)
        qs[0]["a"] = qs[0]["b"]
        self.assertEqual(relations.align({"judgments": qs})[0][0], None)
        with self.assertRaises(ValueError):
            relations.align({"judgments": qs[:-1]})

    def test_rule_preserves_all_and_only_tied_minima(self):
        pair = dict(copy=("same", True), a=("same", False), b=("opposite", False), c=("opposite", True))
        d = choose_fit.rank(["a", "b", "c"], [pair])
        self.assertEqual(d["onset"]["ties"], 3)
        self.assertEqual(d["relation"]["probs"], {"a": 0, "b": 1, "c": 0})
        pair["a"] = pair["b"]
        d = choose_fit.rank(["a", "b", "c"], [pair])
        self.assertEqual(d["relation"]["probs"], {"a": Fraction(1, 2), "b": Fraction(1, 2), "c": 0})

    def test_same_noun_different_assignment_is_not_disjoint(self):
        with self.assertRaises(ValueError):
            choose_fit.partition(["x", "y"], {("table-apple-12",): "x1", ("table-apple-03",): "y2"})

    def test_fixed_mix_is_the_exact_average_over_reassigned_seeds(self):
        from itertools import permutations
        selections = [pool_control.pick(x) for x in [{"x": 1, "z": 2}, {"x": 0, "z": 0}, {"x": 0, "z": 1}]]
        mixed = pool_control.fixed_mix(selections)
        self.assertEqual(mixed, {"x": Fraction(5, 6), "z": Fraction(1, 6)})
        scores = [{"x": 4, "z": 7}, {"x": 3, "z": 2}, {"x": 8, "z": 0}]
        expected = sum(c[k]*s[k] for perm in permutations(selections)
                       for c, s in zip(perm, scores, strict=True) for k in s)/6
        self.assertEqual(expected, sum(mixed[k]*s[k] for s in scores for k in s))

    def test_no_mix_across_different_candidate_pools(self):
        with self.assertRaises(ValueError):
            pool_control.fixed_mix([{"x": 1, "y": 0}, {"x": 0, "z": 1}])

    def test_performance_cannot_trade_off_against_new_damage(self):
        good = dict(full=1, table=Fraction(1, 20), target=0, losses=0)
        self.assertTrue(choose_fit.meets(good))
        for key, value in (("losses", 1), ("full", 0), ("target", -1), ("table", 0)):
            self.assertFalse(choose_fit.meets({**good, key: value}))


if __name__ == "__main__":
    unittest.main()
