"""Pair both directions before fitting and separate selection, coverage and retention."""

from collections import Counter
from itertools import combinations
import unittest
from unittest.mock import patch

from experiments.relay_distillation import reciprocal_selection_panel as panel
from experiments.relay_distillation import reciprocal_selection_score as scores
from provenance.reciprocal_selection_20261218 import audit, double_priority, summaries
from provenance.reciprocal_selection_20261218.acquisition import check_draw, opportunity, scan


def signals(n=30, flagged=12, pool="x"):
    rows = []
    for k in range(n):
        low, high = (("set0", "set2"), ("set1", "set3"), ("set0", "set1"))[k % 3]
        c = k % 2
        for a, b in ((low, high), (high, low)):
            rows.append(dict(id=f"{pool}-{k}-c{c}-d0:0:{a}:{b}", stratum=f"{c}/{a}/{b}",
                             stable_collapse=k < flagged and a == (low if k % 4 else high), flips=0))
    return rows


def sample_unit(labels, table, i, j, good, block="lake1", damage=(), clause=1):
    """Specify physical row scores for opposing donors as counts out of four."""
    arms, hits, margins = {}, {}, {}
    for label in labels:
        target = 4 if label.split("_")[-1] in good else 2
        per_row = [4]*4
        per_row[j] = target
        if label.split("_")[-1] in damage and j != 2:
            per_row[2] = 3
        arms[label] = dict(category="source" if sum(per_row) == 16 else "other", source_hits=sum(per_row),
                           new_address_hits=target, restored_old_address_hits=per_row[i],
                           other_two_hits=sum(per_row[r] for r in range(4) if r not in (i, j)))
        hits[label] = per_row
        margins[label] = dict(new_row=[1, 2], old_row=[1, 2])
    return dict(block=block, table=table, clause=clause, options=["dark " + table, "light " + table],
                arms=arms, recipient_op=f"set{i}", source_op=f"set{j}", row_hits=hits, margins=margins,
                signal=dict(flips=0, tied_pairs=0, stable_collapse=True, stable_other_split=False))


class ReciprocalSelectionTest(unittest.TestCase):
    def test_panel_identity_and_disjoint_previous_failures(self):
        banks = panel.candidates()
        self.assertEqual(len(panel.ACQUISITION), 15)
        self.assertEqual(len(panel.TEST), 12)
        self.assertEqual(len(banks), 27)
        cases = [c for bank in banks.values() for c in bank["cases"]]
        self.assertEqual(len({c["id"] for c in cases}), 2592)
        self.assertEqual(len({c["text_sha256"] for c in cases}), 2592)
        self.assertEqual(set(Counter(c["menu"] for c in cases).values()), {24})
        self.assertEqual(len({c["menu"] for c in cases}), 108)
        self.assertEqual({tuple(c["display"]) for c in cases}, {(2, 0, 1, 3)})
        self.assertEqual(Counter((c["donor"], c["clause"]) for c in cases),
                         {(d, o): 648 for d in (0, 1) for o in (0, 1)})
        units, _, _ = panel.collect((panel.SENTINEL,))
        self.assertEqual({(u["table"], u["clause"], u["recipient_op"], u["source_op"]) for u in units},
                         panel.recurrence_keys())
        self.assertEqual(len(units), 10)
        self.assertFalse({u["table"] for u in units} & {c["table"] for c in cases})

    def test_any_flag_is_one_vote_even_when_both_or_only_reverse_are_flagged(self):
        one = signals(flagged=18)
        both = [dict(r, stable_collapse=k < 36) for k, r in enumerate(one)]
        reverse = [dict(r, stable_collapse=k < 36 and not r["stable_collapse"]) for k, r in enumerate(one)]
        self.assertEqual(panel.pairs(one), panel.pairs(both))
        self.assertEqual(panel.pairs(one), panel.pairs(reverse))
        for seed in panel.SEEDS:
            for m in panel.RECIPROCAL:
                self.assertEqual(panel.select(one, seed)[m], panel.select(both, seed)[m])
                self.assertEqual(panel.select(one, seed)[m], panel.select(reverse, seed)[m])

    def test_reject_broken_or_cross_table_pairs(self):
        data = signals(2)
        for items in (data[1:], data + data[:1], data[::2],
                      [dict(data[0], id=data[0]["id"].replace("x-0", "x-1")), *data[1:]],
                      [dict(data[0], stratum="1/set0/set2"), *data[1:]],
                      [dict(data[0], stable_collapse=1), *data[1:]]):
            with self.assertRaises(ValueError):
                panel.select(items, 1)

    def test_shuffling_and_priority_do_not_depend_on_answers_or_confidence(self):
        data = signals()
        other = [dict(s, gold="wrong", score=3.0, flips=i*100) for i, s in enumerate(data)]
        for seed in panel.SEEDS:
            draw = panel.select(data, seed)
            self.assertEqual(draw, panel.select(other[::-1], seed))
            self.assertEqual(draw["single"], panel.prior.select(data, seed)["collapse"])
            self.assertEqual(draw["uniform"], panel.prior.select(data, seed)["random"])
            self.assertEqual(set(draw), set(panel.METHODS))

    def test_expected_number_of_changed_pairs_agrees_with_enumeration(self):
        for n in range(10):
            k = min(n, 6)
            for f in range(n + 1):
                obs = opportunity(n, f, k)
                deficits = [min(f, k) - sum(v < f for v in sample) for sample in combinations(range(n), k)]
                self.assertAlmostEqual(obs["same_probability"], deficits.count(0) / len(deficits))
                self.assertAlmostEqual(obs["expected_replaced"], sum(deficits) / len(deficits))

    def test_early_scan_stops_only_after_enough_flags_and_preserves_selection(self):
        for n in (0, 3, 10, 32):
            for f in (0, 4, 6, 12, 32):
                data = signals(n, f)
                for seed in panel.SEEDS:
                    expected = panel.select(data, seed)
                    for method in ("active", "single"):
                        choice, visits = scan(data, seed, method == "active")
                        self.assertEqual(choice, expected[method])
                        self.assertEqual(len(visits), len(set(visits)))
                        if f == 0:
                            self.assertEqual(len(visits), 2*n)
        data = [dict(x, stable_collapse=True) for x in signals()]
        self.assertEqual(len(scan(data, 7, True)[1]), 6)
        self.assertEqual(len(scan(data, 7, False)[1]), 12)

    def test_retrospective_upgrades_keep_repeated_tables_and_name_counts(self):
        names = ["word-transfer-cabbages-09-c1-d0:0:set1:set2", "word-transfer-cabbages-10-c1-d0:0:set1:set3"]
        self.assertEqual(double_priority.identity(names[0]), ("word-transfer-cabbages", "word-transfer-cabbages-09"))
        original = panel.read(panel.HERE / "selection.json")
        for pool in panel.POOLS:
            data = original["signals"][pool]
            pairs = panel.pairs(data)
            for seed in panel.SEEDS:
                draw, one, two, count = double_priority.propose(data, seed)
                self.assertEqual((draw, one, two, count), double_priority.propose(data[::-1], seed))
                self.assertEqual(sorted(uid for key in draw for uid in pairs[key]["ids"]),
                                 original["fits"][panel.model_id(pool, seed, "random")])
                self.assertEqual([count[k] > 0 for k in one], [count[k] > 0 for k in two])
                for keys in (one, two):
                    self.assertEqual(len(set(keys)), 6)
                    for i, key in enumerate(keys):
                        self.assertEqual(pairs[key]["stratum"], pairs[draw[i]]["stratum"])
                        for j in range(2):
                            def same(a, b):
                                return double_priority.identity(a)[j] == double_priority.identity(b)[j]
                            self.assertEqual([same(key, z) for z in keys], [same(draw[i], z) for z in draw])
                for d, a, b in zip(draw, one, two):
                    if d != a:
                        self.assertEqual((count[d], count[a] > 0), (0, True))
                    if a != b:
                        self.assertEqual((count[a], count[b]), (1, 2))

    def test_shortfall_and_full_pool(self):
        for n in (0, 1, 6, 8, 24):
            data = signals(n, 0)
            draw = panel.select(data, 4)
            self.assertTrue(all(len(set(chosen)) == min(2*n, 12) for chosen in draw.values()))
            self.assertTrue(all(draw[m] == draw["random"] for m in panel.RECIPROCAL))
            if n <= 6:
                self.assertEqual(draw["single"], draw["active"])
        self.assertEqual(panel.plan({"fir": []}), {})
        data = signals(14, 2)
        self.assertTrue({r["id"] for r in data[:4]}.issubset(panel.select(data, 6)["active"]))

    def test_quota_crosses_keep_both_directions_in_the_same_clause_and_table(self):
        data = signals(48, 16)
        pairs = panel.pairs(data)
        for seed in panel.SEEDS:
            draw = panel.select(data, seed)
            for m in panel.RECIPROCAL:
                selected = draw[m]
                self.assertEqual(len(set(selected)), 12)
                self.assertEqual(selected, sorted(selected))
                self.assertEqual(sum(set(p["ids"]).issubset(selected) for p in pairs.values()), 6)
                self.assertEqual(Counter(s.split(":")[2] for s in selected),
                                 Counter(s.split(":")[3] for s in selected))
            self.assertEqual(2*check_draw(pairs, draw["active"], draw["random"], False),
                             len(set(draw["active"]) - set(draw["random"])))
            for active, control in (("active", "matched"), ("within", "random")):
                self.assertEqual(2*check_draw(pairs, draw[active], draw[control], True),
                                 len(set(draw[active]) - set(draw[control])))
                def frequencies(m):
                    return Counter(s["stratum"] for s in data if s["id"] in draw[m])
                self.assertEqual(frequencies(active), frequencies(control))
                for kind in {s["stratum"] for s in pairs.values()}:
                    group = [s for s in pairs.values() if s["stratum"] == kind]
                    used = [s for s in group if s["ids"][0] in draw[active]]
                    self.assertEqual(sum(s["flagged"] for s in used), min(len(used), sum(s["flagged"] for s in group)))

    def test_replay_prior_screen_and_all_earlier_directed_draws(self):
        last = panel.read(panel.prior.HERE / "selection.json")
        for pool, expected in zip(("ash", "elm", "oak"), ((47, 35), (45, 32), (53, 40)), strict=True):
            rows = last["signals"][pool]
            pairs = panel.pairs(rows)
            self.assertEqual((len(pairs), sum(s["flagged"] for s in pairs.values())), expected)
            independent = {}
            for row in rows:
                rid, _, i, j = row["id"].split(":")
                independent[rid[:-6], int(rid[-4]), int(i[-1]), int(j[-1])] = row["stable_collapse"]
            for seed in panel.SEEDS:
                draw = panel.select(rows, seed)
                self.assertEqual(draw, audit.draw(independent, seed))
                for m, old in (("single", "collapse"), ("uniform", "random")):
                    self.assertEqual(draw[m], last["fits"][f"{pool}_{seed}_{old}"])

    def test_all_32_require_two_independent_passes_from_one_table(self):
        labels = ["copy", "fit"]
        a = sample_unit(labels, "x", 1, 3, {"fit", "copy"})
        b = sample_unit(labels, "x", 3, 1, {"fit"})
        result = scores.summarize([a, b], labels, None)
        self.assertEqual(result["pairs"], 1)
        self.assertEqual(result["arms"]["copy"]["pair_full"], 0)
        self.assertEqual(result["arms"]["fit"]["pair_full"], 1)
        for bad in ([a], [a, a], [a, {**b, "clause": 0}], [a, {**b, "table": "y"}]):
            with self.assertRaises(ValueError):
                scores.pair_units(bad)

    def test_only_previously_intact_directions_count_for_row_loss(self):
        labels = ["copy", "fit"]
        a = sample_unit(labels, "x", 2, 1, {"fit"}, damage=("fit",))
        b = sample_unit(labels, "x", 1, 2, {"fit"})
        c = sample_unit(labels, "y", 1, 0, {"fit"}, damage=("copy", "fit"))
        d = sample_unit(labels, "y", 0, 1, {"fit"}, damage=("copy",))
        result = scores.summarize([a, b, c, d], labels, None)
        self.assertEqual(result["opportunities"]["set2"], 1)
        self.assertEqual(result["arms"]["fit"]["row_losses"]["set2"], 1)
        self.assertEqual(len(result["arms"]["fit"]["retention_losses"]), 1)
        self.assertEqual(result["arms"]["fit"]["full"], 2)

    def test_separate_primary_ranking_and_balance_decisions(self):
        points = {p: signals(pool=p) for p in panel.POOLS}
        plan = dict(signals=points, fits=panel.plan(points))
        labels = ["copy", "layerwise_4", *plan["fits"]]
        self.assertEqual(len(plan["fits"]), 144)

        def evaluate(good, damage, j=1, n=24):
            rows = [sample_unit(labels, "x", 0, j, good, damage=damage),
                    sample_unit(labels, "x", j, 0, good, damage=damage)]
            inputs = {**plan, "signals": {k: v[:n] for k, v in points.items()}}
            return scores.summarize(rows, labels, inputs, compare_methods=True)["comparison"]

        positive = evaluate({"active", "within"}, {"single"})
        self.assertTrue(all(positive[k] for k in ("primary", "ranking", "reduction", "both_random")))
        tie = evaluate({"active", "matched", "uniform"}, set())
        self.assertTrue(tie["primary"])
        self.assertFalse(any(tie[k] for k in ("ranking", "reduction", "both_random")))
        unavailable = evaluate({"active"}, set(), n=12)
        self.assertTrue(all(unavailable[k] is None for k in ("primary", "ranking", "reduction", "both_random")))

    def test_row_balance_null_when_there_are_no_initially_protected_opportunities(self):
        points = {p: signals(pool=p) for p in panel.POOLS}
        plan = dict(signals=points, fits=panel.plan(points))
        labels = ["copy", "layerwise_4", *plan["fits"]]
        fresh = [sample_unit(labels, "x", i, j, {"active"}, damage=("copy",))
                 for i, j in ((0, 1), (1, 0))]
        result = scores.summarize(fresh, labels, plan, compare_methods=True)
        self.assertEqual(result["opportunities"]["set2"], 0)
        self.assertTrue(result["comparison"]["primary"])
        self.assertIsNone(result["comparison"]["reduction"])

    def test_disagreements_partition_the_actual_losing_donor(self):
        names = ["copy", "fir_121711_active", "fir_121711_random"]
        rows = []
        for k, (switch, stay, protected) in enumerate(((0, 2, True), (2, 1, True), (1, 0, True),
                                                       (2, 2, False), (2, 0, False))):
            winner, loser = ("active", "random") if k % 2 == 0 else ("random", "active")
            u = sample_unit(names, str(k), 0, 1, {winner}, damage=() if protected else {loser})
            for name, a in u["arms"].items():
                a["new_address_changed_hits"] = a["new_address_hits"] - 2
                if name.endswith(loser):
                    a.update(new_address_changed_hits=switch, new_address_hits=switch+stay)
            rows.append(u)
        data = {"active_vs_random": {"paired": [dict(seed=121711, gain=3, loss=2)]}}
        result = dict(comparison=dict(pools={"fir": dict(contrasts=data)}))
        differences = list(summaries.disagreements(rows, result))
        self.assertEqual({d["missed_by_loser"]: d["net"] for d in differences},
                         dict(switch=1, stay=-1, both_donors=1, off_target=-1, mixed=1))
        with self.assertRaises(ValueError):
            list(summaries.disagreements(rows + [dict(rows[0], block=panel.SENTINEL)], result))
        with self.assertRaises(ValueError):
            list(summaries.disagreements(rows[1:], result))

    def test_exposed_directions_cannot_change_the_primary(self):
        points = {p: signals(pool=p) for p in panel.POOLS}
        plan = dict(signals=points, fits=panel.plan(points))
        labels = ["copy", "layerwise_4", *plan["fits"]]
        fresh = [sample_unit(labels, "x", i, j, {"active"}) for i, j in ((0, 1), (1, 0))]
        exposed = [sample_unit(labels, t, int(i[-1]), int(j[-1]), {"random"}, panel.SENTINEL, clause=c)
                   for t, c, i, j in panel.recurrence_keys()]
        with (patch.object(scores, "read", return_value=plan), patch.object(scores, "file_hash", return_value="x"),
              patch.object(scores.scoring, "coverage", return_value={})):
            result = scores.tabulate("evaluate", fresh + exposed)
            self.assertTrue(result["comparison"]["primary"])
            self.assertEqual(result["directions"], 2)
            self.assertEqual(result["sentinel"]["directions"], 10)
            self.assertIsNone(result["sentinel"]["pairs"])
            self.assertIsNone(scores.tabulate("evaluate", exposed)["comparison"]["primary"])
            with self.assertRaises(ValueError):
                scores.tabulate("evaluate", fresh + exposed[1:])


if __name__ == "__main__":
    unittest.main()
