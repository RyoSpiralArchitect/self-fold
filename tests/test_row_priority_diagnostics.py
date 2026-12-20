"""Known counterexamples to disagreement detection and matched forecast comparisons."""

from fractions import Fraction
from hashlib import sha256
from itertools import product
import unittest

from experiments.relay_distillation.pilot_panel import questions
from experiments.relay_distillation.row_priority_panel import candidates
from provenance.row_priority_20261220 import disjoint, effects, protection, sensitivity, summaries


def responses(actions):
    """Choose donor × order answers at row 0. Return gold answers on every other row."""
    donors = []
    for case in candidates()["hazel1"]["cases"][:2]:
        d = case["donor"]
        records = []
        for q in questions(case):
            r, o = q["row"], q["order"]
            value = (d if r == 3 else case["rows"][r]) if r else actions[d][o]
            sign = 0 if value is None else 1 if value == o else -1
            records.append(dict(row=r, order=o, a=sign, b=0, prompt_sha256=sha256(q["text"].encode()).hexdigest()))
        donors.append((case, {"arm": {"judgments": records}}))
    return donors


class DiagnosticTests(unittest.TestCase):
    def test_sensitivity_drops_a_whole_menu_across_layouts_and_fits(self):
        rows = {}
        for table in ("word-transfer-figs-03", "word-transfer-figs-06", "word-transfer-nuts-12"):
            for i, j in ((0, 3), (3, 0)):
                kept = "nuts" in table
                rows[table, 0, i, j] = dict(copy=(True, False), a=(kept, True), b=(not kept, True),
                                             c=(True, True), d=(True, False))
        result = sensitivity.summaries(rows, {"first": ("a", "b"), "second": ("c", "d")})
        self.assertEqual(len(result), 5)
        checks = {r["omitted"]: r for r in result}
        self.assertEqual(checks["figs"]["tables"], 1)
        self.assertEqual(checks["figs"]["table"], 1)
        self.assertEqual(checks["nuts"]["table"], 0)
        self.assertEqual(checks[""]["table"], Fraction(1, 3))
        self.assertEqual(checks["second"]["table"], Fraction(-1, 3))

    def test_blind_inspection_keeps_all_ties(self):
        counts = {m: 4 for m in disjoint.METHODS}
        self.assertEqual(set(disjoint.choose(counts).values()), {Fraction(1, 3)})
        counts["own"] += 1
        self.assertEqual(disjoint.choose(counts), dict(own=0, swap=Fraction(1, 2), uniform=Fraction(1, 2)))
        picked = disjoint.select({"aspen_121711_"+m: n for m, n in counts.items()})
        self.assertEqual(len(picked), 1)
        totals = {"aspen_121711_"+m: {k: v for k in disjoint.FIELDS} for m, v in
                  (("uniform", 3), ("own", 100), ("swap", 2))}
        rows = disjoint.score_draw(picked[0], totals)
        self.assertEqual([x["full"] for x in rows], [Fraction(5, 2), 35, 3])
        self.assertEqual(picked[0]["own_prob"], 0)

    def test_missing_inspection_counts_are_not_zeros(self):
        with self.assertRaises(ValueError):
            disjoint.select({"aspen_121711_own": 3})
        self.assertFalse(disjoint.select({}))

    def test_gain_distance_over_entire_tensor(self):
        x = [[[0] * 4 for _ in range(2)] for _ in range(42)]
        y = [[[1] * 4 for _ in range(2)] for _ in range(42)]
        self.assertEqual(effects.distance(x, y), 1)
        self.assertEqual(effects.distance(y, y), 0)
        x[0][1][3] = 2
        self.assertAlmostEqual(effects.distance(x, [[[0]*4]*2]*42), (4/336)**.5)
        with self.assertRaises(ValueError):
            effects.distance(x, x[:41])

    def test_both_checks_required_and_ties_fail(self):
        for choices in (((0, 0), (1, 1)), ((0, 1), (0, 1)), ((1, 1), (None, 1))):
            self.assertEqual(protection.inspect(responses(choices), "arm", 3), ({0}, {0}, True))

    def test_new_shared_error_is_a_miss(self):
        before, old, _ = protection.inspect(responses(((1, 1), (1, 1))), "arm", 3)
        after, new, _ = protection.inspect(responses(((0, 0), (0, 0))), "arm", 3)
        self.assertEqual((before, after, old, new), (set(), set(), set(), {0}))
        self.assertEqual(protection.outcome(before, after, old, new), "missed")

    def test_shared_error_at_copy_can_produce_false_alarm(self):
        before, old, _ = protection.inspect(responses(((0, 0), (0, 0))), "arm", 3)
        after, new, _ = protection.inspect(responses(((1, 1), (0, 0))), "arm", 3)
        self.assertEqual(protection.outcome(before, after, old, new), "false_alarm")
        self.assertEqual(protection.outcome(before, after, set(), new), "hit")
        self.assertEqual(protection.outcome(after, after, old, new), "true_negative")

    def test_matched_reference_excludes_different_layout_clause_move_and_same_noun(self):
        votes = {0: Fraction(1), 1: Fraction(0), 2: Fraction(0)}
        other = {0: Fraction(0), 1: Fraction(1), 2: Fraction(0)}
        x, y = (1, 1, 0, 0), (0, 1, 0, 1)
        cases = {("t", 1, 0, 3): (x, "tree", votes), ("u", 1, 0, 3): (x, "apple", other),
                 ("v", 1, 0, 3): (x, "tree", votes), ("w", 0, 0, 3): (x, "box", votes),
                 ("j", 1, 1, 3): (x, "pear", votes), ("h", 1, 0, 3): (y, "cake", votes)}
        rows = protection.protected_rows(cases, protection.Counter())
        expected = [r for r in rows if r["table"] == "t"]
        self.assertEqual([r["control"] for r in expected], [0, 1, 0])
        self.assertTrue(all(r["matches"] == 1 for r in expected))
        self.assertTrue(all(r["control"] is None for r in rows if r["table"] in ("h", "j", "w")))

    def test_two_row_damage_counts_one_direction_and_two_rows(self):
        # Repeated error counts on two rows of one direction. Exactly one
        # vote is available per fit even when several rows are damaged.
        data = [dict(uniform=n, matches=1, old=old, votes=v, control=1-v) for n, old, v in
                [(3, 1, Fraction(1, 2)), (2, 0, Fraction(1, 2)), (0, 0, Fraction())]]
        summary = protection.forecasts(data, [dict(method="uniform", fits=4, initially_protected=1)])
        self.assertEqual([x["cases"] for x in summary], [2, 5])
        self.assertEqual([x["priority"] for x in summary], [1, Fraction(5, 2)])
        self.assertEqual([x["opportunities"] for x in summary], [3, 12])

    def test_unequal_direction_counts_can_reverse_table_result(self):
        cases = {}
        for t, n in (("x", 3), ("y", 2)):
            for i, j in product(range(n), repeat=2):
                if i == j:
                    continue
                cases[t, 0, i, j] = dict(copy=(True, False),
                                         a=(True, t == "x" and i != 0), b=(True, t == "y"))
        totals, _ = summaries.totals(cases, ("copy", "a", "b"))
        delta = summaries.difference(totals["a"], totals["b"])
        self.assertEqual(delta["full"], 2)
        self.assertEqual(delta["table"], Fraction(-1, 6))

    def test_repair_with_new_damage_is_not_safe(self):
        rows = {("a", 0, 1, 3): dict(copy=(True, False), a=(False, True), b=(True, False)),
                ("a", 0, 3, 1): dict(copy=(True, False), a=(True, True), b=(False, True))}
        totals, _ = summaries.totals(rows, ("copy", "a", "b"))
        self.assertEqual(totals["a"]["repaired"], 2)
        self.assertEqual(totals["a"]["safe_repairs"], 1)
        self.assertEqual(totals["a"]["repaired_with_loss"], 1)
        net = summaries.deltas(rows, "a", "b")
        self.assertEqual(net["protected_only_left"], net["protected_only_right"])
        self.assertEqual(net["damaged_both"], 0)


if __name__ == "__main__":
    unittest.main()
