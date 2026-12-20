"""Paired row weighting, native-independent checks on selection, scoring and guardrails."""

from collections import Counter, defaultdict
import csv
from fractions import Fraction
from itertools import product
import math
import unittest

from experiments.relay_distillation import row_priority_panel as p
from experiments.relay_distillation import row_priority_score as s
from provenance.row_priority_20261220 import audit


def donor(gaps):
    return [dict(row=r, order=o, a=gaps[r][o]*(1-2*o), b=0)
            for r, o in product(range(4), range(2))]


def synthetic(count=6, same=False):
    data, layout = [], {}
    for index in range(count):
        rid = f"word-transfer-noun{index}-03-c1-d0"
        layout[rid] = (1, 1, 0, 0)
        for i, j in ((0, 3), (3, 0)):
            w = [.5] * 4
            w[j] = 1
            w[1 if same or i or index % 2 else 2] = 2
            data.append(dict(id=f"{rid}:0:set{i}:set{j}", stratum=f"1/set{i}/set{j}",
                             stable_collapse=False, priority=w))
    return data, layout


def fake_unit(labels, table, i, j, broken, miss=()):
    hits, arms, margins = {}, {}, {}
    for m in labels:
        method = m.split("_")[-1]
        rows = [4]*4
        if method in broken:
            rows[i] = 3
        if method in miss:
            rows[j] = 3
        total = sum(rows)
        hits[m] = rows
        arms[m] = dict(category="source" if total == 16 else "other", source_hits=total,
                       new_address_hits=rows[j], restored_old_address_hits=rows[i],
                       other_two_hits=total-rows[j]-rows[i])
        margins[m] = dict(new_row=[1, 1], old_row=[1, 1])
    return dict(block="glen1", table=table, clause=1, recipient_op=f"set{i}", source_op=f"set{j}",
                options=["red "+table, "blue "+table], arms=arms, margins=margins, row_hits=hits,
                signal=dict(flips=0, tied_pairs=0, stable_collapse=False, stable_other_split=False))


class RowPriorityTests(unittest.TestCase):
    def test_fresh_menus(self):
        banks = p.candidates()
        self.assertEqual((len(p.ACQUISITION), len(p.TEST)), (15, 12))
        reports = [r for bank in banks.values() for r in bank["cases"]]
        self.assertEqual(len(reports), 2592)
        self.assertEqual(len({r["text_sha256"] for r in reports}), 2592)
        self.assertEqual(len({r["menu"] for r in reports}), 108)
        self.assertTrue(all(sum(r["rows"]) == 2 for r in reports))
        self.assertEqual(Counter((r["clause"], r["donor"]) for r in reports),
                         {k: 648 for k in product(range(2), repeat=2)})
        self.assertTrue(all(p.read(p.HERE / k / "candidates.json") == v for k, v in banks.items()))

    def test_probability_range_across_two_donors_and_orders(self):
        one = donor([(20, 40), (-1, 1), (2, 2), (-10, 10)])
        two = donor([(40, 20), (1, -1), (2, 2), (10, -10)])
        r = p.copy_signal([one, two], 3)
        self.assertEqual(r["priority"], [.5, 2, .5, 1])
        self.assertAlmostEqual(r["ranges"][1], math.tanh(.5))
        self.assertIsNone(r["ranges"][3])
        self.assertEqual(r, p.copy_signal([two[::-1], one[::-1]], 3))
        flipped = [[dict(q, a=-q["a"], gold="wrong") for q in who] for who in (one, two)]
        self.assertEqual(p.copy_signal(flipped, 3)["priority"], r["priority"])
        for who in (one, two):
            for q in who:
                if q["row"] == 3:
                    q["a"] = 0
        self.assertEqual(p.copy_signal([one, two], 3)["priority"], r["priority"])

    def test_top_ties_and_all_equal(self):
        a = donor([(-1, 1), (1, -1), (1, 1), (5, 5)])
        self.assertEqual(p.copy_signal([a, a], 2)["priority"], [1.25, 1.25, 1, .5])
        b = donor([(4, 4)]*4)
        self.assertEqual(p.copy_signal([b, b], 2)["priority"], [1, 1, 1, 1])

    def test_reject_incomplete_orders_duplicate_and_nonfinite(self):
        a = donor([(0, 1)]*4)
        for items in ([a], [a, a[:-1]], [a, a[1:]+[a[-1]]], [a, a[:-1]+[dict(a[-1], a=float("nan"))]]):
            with self.assertRaises(ValueError):
                p.copy_signal(items, 2)

    def test_archive_reconstructs_all_prior_dry_draws(self):
        old = p.previous
        signals = p.read(old.HERE / "selection.json")["signals"]
        donor_pairs = defaultdict(list)
        for r in p.base.rows(old.HERE / "screen/records.jsonl.gz"):
            uid = r["id"].rsplit("-d", 1)[0] + "-d0:0:" + r["recipient_op"] + ":" + r["source_op"]
            donor_pairs[uid].append(r["cells"]["copy"]["judgments"])
        for data in signals.values():
            for record in data:
                key = record["id"]
                record.update(p.copy_signal(donor_pairs[key], int(key[-1])))
        plan = p.plan(signals, old.layouts())
        with (old.HERE / "screen/priority_matched.csv").open(newline="") as stream:
            expected = list(csv.DictReader(stream))
        self.assertEqual(len(plan["fits"]), 72)
        for row in expected:
            draw = plan["draws"][row["pool"]+"_"+row["seed"]]
            self.assertEqual(draw["slots"], row["slots"].split("|"))
            self.assertEqual(draw["changed"], int(row["changed"]))
        self.assertEqual(sum(d["changed"] for d in plan["draws"].values()), 164)

    def test_matching_excludes_address_layout_and_noun_mismatches(self):
        data, layout = synthetic()
        for change in ("layout", "noun", "address"):
            points, layouts = data.copy(), layout.copy()
            if change == "layout":
                layouts[points[0]["id"].split(":")[0]] = (0, 1, 1, 0)
            elif change == "noun":
                for i in [0, 1]:
                    points[i] = dict(points[i], id=points[i]["id"].replace("noun0-03", "noun1-05"))
                    layouts[points[i]["id"].split(":")[0]] = (1, 1, 0, 0)
            else:
                for i in [0, 1]:
                    points[i] = dict(points[i], id=points[i]["id"].replace("set3", "set2"),
                                     stratum=points[i]["stratum"].replace("set3", "set2"))
            self.assertFalse(p.plan({"x": points}, layouts)["fits"], change)

    def test_exactly_six_names_and_same_per_direction_dose(self):
        points, layout = synthetic()
        plan = p.plan({"x": points}, layout)
        self.assertEqual(len(plan["fits"]), 24)
        self.assertEqual({d["changed"] for d in plan["draws"].values()}, {6})
        for seed in p.SEEDS:
            labels = [p.model_id("x", seed, method) for method in p.METHODS]
            self.assertEqual(len({tuple(plan["fits"][label]) for label in labels}), 1)
            u, a, b = [plan["weights"][label] for label in labels]
            self.assertEqual(len(a), 12)
            self.assertTrue(all(w == [1]*4 for w in u.values()))
            for arm in (a, b):
                self.assertTrue(all(sum(w) == 4 and w[int(k[-1])] == 1 for k, w in arm.items()))
            def totals(x):
                return Counter((k.split(":")[-2], k[-1], tuple(w)) for k, w in x.items())
            self.assertEqual(totals(a), totals(b))
            self.assertEqual(sum(a[k] != b[k] for k in a), 6)

    def test_no_fallback_or_replacement_on_shortfall(self):
        for points, layout in (synthetic(5), synthetic(6, same=True), synthetic(0)):
            plan = p.plan({"x": points}, layout)
            self.assertFalse(plan["fits"])
            self.assertEqual(len(plan["draws"]), 8)
            self.assertTrue(all(not d["slots"] for d in plan["draws"].values()))

    def test_missing_reverse_and_duplicate(self):
        points, layout = synthetic()
        for trial in (points[:-1], points+points[:1]):
            with self.assertRaises(ValueError):
                p.plan({"x": trial}, layout)

    def test_selector_is_independent_of_collapse_flags(self):
        points, layout = synthetic(10)
        before = p.plan({"x": points}, layout)
        after = p.plan({"x": [dict(q, stable_collapse=True) for q in reversed(points)]}, layout)
        self.assertEqual(before, after)

    def test_independent_matching_on_synthetic_data(self):
        points, layout = synthetic(9)
        values, names, layouts = {}, {}, {}
        for q in points:
            rid, _, i, j = q["id"].split(":")
            table = rid.split("-c")[0]
            values[table, 1, int(i[-1]), int(j[-1])] = q["priority"]
            names[table] = table.split("-")[-2]
            layouts[table] = layout[rid]
        plan = p.plan({"x": points}, layout)
        for seed in p.SEEDS:
            options, slots, maps = audit.draw(values, names, layouts, seed)
            draw = plan["draws"][f"x_{seed}"]
            self.assertEqual((slots, options), (draw["slots"], draw["options"]))
            for method, assignment in maps.items():
                self.assertEqual(assignment, plan["weights"][p.model_id("x", seed, method)])

    def test_gate_requires_strict_retention_improvement_and_three_nonlosses(self):
        self.assertTrue(s.decision(-1, 0, 0, 0))
        self.assertFalse(s.decision(0, 1, 1, 1))
        self.assertFalse(s.decision(1, 1, 1, 1))
        self.assertFalse(s.decision(-2, -1, 1, 1))
        self.assertFalse(s.decision(-2, 1, Fraction(-1, 10**20), 1))
        self.assertFalse(s.decision(-2, 1, 1, -1))

    def test_safe_repair_and_primary_gate(self):
        labels = ["copy"] + [p.model_id(*k) for k in product(p.POOLS, p.SEEDS, p.METHODS)]
        cases = [fake_unit(labels, "t", i, j, ["uniform", "swap"], ["copy"]) for i, j in [(0, 3), (3, 0)]]
        a = s.summarize(cases, labels, {})
        self.assertTrue(a["primary"])
        self.assertEqual(a["repairable"], 2)
        self.assertEqual(a["arms"]["hazel_121711_own"]["safe_repairs"], 2)
        self.assertEqual(a["arms"]["hazel_121711_uniform"]["safe_repairs"], 0)
        self.assertEqual(a["arms"]["hazel_121711_own"]["pair_full"], 1)
        self.assertEqual(a["comparison"]["aspen"]["uniform"]["means"]["losses"], "-2")
        self.assertIsNone(s.summarize(cases, labels[:-1], {})["primary"])

    def test_losses_count_directions_not_individual_answers(self):
        labels = ["copy", "x"]
        u = fake_unit(labels, "table", 0, 3, ["x"])
        u["arms"]["x"].update(other_two_hits=4, source_hits=11)
        u["row_hits"]["x"][2] = 0
        v = fake_unit(labels, "table", 3, 0, ["copy", "x"])
        result = s.summarize([u, v], labels, {})
        self.assertEqual(len(result["arms"]["x"]["retention_losses"]), 1)
        self.assertEqual(sum(result["arms"]["x"]["row_losses"].values()), 2)
        self.assertEqual(result["arms"]["copy"]["retained"], 1)

    def test_no_loss_ties_and_zero_risk_are_separate(self):
        labels = ["copy"] + [p.model_id(*k) for k in product(p.POOLS, p.SEEDS, p.METHODS)]
        for broken, expected in (([], False), (labels, None)):
            broken = ["copy", *p.METHODS] if broken else []
            cases = [fake_unit(labels, "t", i, j, broken) for i, j in [(0, 3), (3, 0)]]
            self.assertIs(s.summarize(cases, labels, {})["primary"], expected)
        self.assertIsNone(s.summarize([], labels, {})["primary"])


if __name__ == "__main__":
    unittest.main()
