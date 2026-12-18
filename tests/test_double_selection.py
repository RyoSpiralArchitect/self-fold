"""Exercise the fixed comparison and its independent, literal-option selector."""

from collections import Counter
import csv
from itertools import permutations
import unittest

from experiments.relay_distillation import double_selection_panel as panel
from experiments.relay_distillation import double_selection_score as scores
from provenance.double_selection_20261218 import acquisition, audit, breakdown, protection, reverse_check, summaries


def synthetic(n=30, prefix="case", binary_only=False):
    """Multiple tables per menu, two row pairs and both clause orders."""
    out = []
    for z in range(n):
        low, high = (0, 3) if z % 2 else (1, 2)
        clause = z % 3 == 0
        table = f"word-transfer-{prefix}{z//4}-{z//2:02d}"
        for i, j in permutations((low, high)):
            key = table, int(clause), i, j
            flag = z % 5 == 0 or (z % 5 in (1, 2) and j > i)
            out.append(dict(id=audit.unit_id(key), stratum=f"{int(clause)}/set{i}/set{j}",
                            stable_collapse=flag and (not binary_only or i < j)))
    return out


def reconstruct(rows, seed):
    data, names = {}, {}
    for entry in rows:
        t = entry["id"].split(":")[0].rsplit("-c", 1)[0]
        c, i, j = entry["stratum"].split("/")
        data[t, int(c), int(i[-1]), int(j[-1])] = entry["stable_collapse"]
        noun = t.rsplit("-", 1)[0]
        names[t] = ("left "+noun, "right "+noun)
    return audit.draw(data, names, seed)


def sample_unit(labels, table, i, j, good, block="north1", damage=(), clause=1):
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


class DoubleSelectionTest(unittest.TestCase):
    def test_disjoint_banks_and_balanced_cases(self):
        data = panel.candidates()
        self.assertEqual(len(panel.ACQUISITION), 15)
        self.assertEqual(len(panel.TEST), 12)
        self.assertEqual(set(data), set(panel.ACQUISITION + panel.TEST))
        cases = [c for bank in data.values() for c in bank["cases"]]
        self.assertEqual(len(cases), 2592)
        self.assertEqual(len({c["text_sha256"] for c in cases}), len(cases))
        self.assertEqual(len({c["id"] for c in cases}), len(cases))
        self.assertEqual(len({c["menu"] for c in cases}), 108)
        self.assertEqual(Counter((c["donor"], c["clause"]) for c in cases),
                         {(d, o): 648 for d in (0, 1) for o in (0, 1)})
        for k, bank in data.items():
            self.assertEqual(bank, panel.read(panel.HERE/k/"candidates.json"))

    def test_recover_every_preceding_proposal_slot(self):
        old = panel.previous.HERE
        signals = panel.read(old / "selection.json")["signals"]
        with (old / "screen/proposed_draws.csv").open(newline="") as stream:
            previous = list(csv.DictReader(stream))
        self.assertEqual(len(previous), 24)
        for r in previous:
            rows, seed = signals[r["pool"]], int(r["seed"])
            draws = panel.select(rows, seed)
            self.assertEqual(draws, reconstruct(rows, seed))
            for method, name in zip(panel.METHODS, ("random", "any_flag", "two_flags")):
                self.assertEqual(draws[method]["slots"], r[name].split("|"))

    def test_membership_is_independent_of_scores_and_input_order(self):
        data = synthetic(68)
        other = [dict(x, gold="A", margin="-100", flips=99) for x in reversed(data)]
        for seed in panel.SEEDS:
            self.assertEqual(panel.select(data, seed), panel.select(other, seed))

    def test_quota_and_repetition_in_every_slot(self):
        for n in (0, 1, 5, 6, 9, 60):
            data = synthetic(n)
            for seed in panel.SEEDS:
                draws = panel.select(data, seed)
                self.assertEqual(draws, reconstruct(data, seed))
                for d in draws.values():
                    self.assertEqual(len(set(d["ids"])), min(12, n*2))
                    self.assertEqual(d["ids"], sorted(d["ids"]))
                    self.assertEqual(Counter(uid.split(":")[2] for uid in d["ids"]),
                                     Counter(uid.split(":")[3] for uid in d["ids"]))
                for d, e, b in zip(*(draws[m]["counts"] for m in panel.METHODS)):
                    self.assertTrue(d == e or d == 0 < e)
                    self.assertTrue(e == b or (e == 1 and b == 2))
                if n <= 6:
                    self.assertEqual(draws["random"], draws["both"])

    def test_missing_reverse_duplicate_and_off_stratum(self):
        data = synthetic(12)
        for broken in (data[1:], data + data[-1:], [dict(data[0], stratum="0/set1/set2"), *data[1:]],
                       [dict(data[0], stable_collapse=1), *data[1:]]):
            with self.assertRaises(ValueError):
                panel.select(broken, 2)

    def test_scan_matches_full_information_and_short_circuits(self):
        for n in (0, 4, 12, 72):
            rows = synthetic(n)
            for seed in panel.SEEDS:
                costs = acquisition.scan(rows, seed)
                expected = panel.select(rows, seed)
                for m, (keys, used) in costs.items():
                    self.assertEqual(keys, expected[m]["slots"])
                    self.assertLessEqual(len(used), len(rows))
                self.assertFalse(costs["random"][1])
                self.assertLessEqual(costs["either"][1], costs["both"][1])
        all_hits = acquisition.scan([dict(x, stable_collapse=True) for x in synthetic()], 3)
        self.assertEqual([len(all_hits[m][1]) for m in panel.METHODS], [0, 6, 12])

    def test_empty_pools_and_all_priority_ties(self):
        self.assertEqual(panel.plan({"cedar": []}), {})
        data = [dict(x, stable_collapse=False) for x in synthetic()]
        for seed in panel.SEEDS:
            draws = panel.select(data, seed)
            self.assertEqual(draws["random"], draws["either"])
            self.assertEqual(draws["random"], draws["both"])

    def test_one_way_and_two_way_success_are_different(self):
        units = [sample_unit(["copy"],"x",0,1,{"copy"}), sample_unit(["copy"],"x",1,0,set())]
        summary = scores.previous.summarize(units, ["copy"], {})
        self.assertEqual(summary["arms"]["copy"]["full"], 1)
        self.assertEqual(summary["arms"]["copy"]["pair_full"], 0)
        with self.assertRaises(ValueError):
            scores.previous.pair_units(units[:1])

    def compare(self, good, damage=(), binary_only=False, n=96):
        signals = {p: synthetic(n, p, binary_only) for p in panel.POOLS}
        draws = panel.plan(signals)
        selection = dict(signals=signals, draws=draws, fits={k: v["ids"] for k, v in draws.items()})
        labels = ["copy", *draws]
        units = [sample_unit(labels, "x", i, j, good, damage=damage) for i, j in ((0, 2), (2, 0))]
        summary = scores.previous.summarize(units, labels, selection)
        return scores.compare(units, summary["arms"], selection)

    def test_requires_beating_both_controls(self):
        self.assertTrue(self.compare({"both"})["primary"])
        for control in ("random", "either"):
            result = self.compare({"both", control})
            self.assertFalse(result["primary"])
            self.assertFalse(result[f"both_vs_{control}"])

    def test_no_credit_for_losing_retention(self):
        result = self.compare({"both"}, damage={"both"})
        for group in result["pools"].values():
            for control in ("random", "either"):
                metric = group["contrasts"][f"both_vs_{control}"]["differences"]
                self.assertEqual((metric["full"], metric["table_mean"], metric["retention_losses"]), (1, .5, 1))
        self.assertFalse(result["primary"])
        self.assertTrue(self.compare({"both"}, damage={"both", "copy"})["primary"])

    def test_a_pooled_win_cannot_cover_an_equal_table_loss(self):
        points = {p: synthetic(96, p) for p in panel.POOLS}
        draws = panel.plan(points)
        selection = dict(signals=points, fits={k: v["ids"] for k, v in draws.items()})
        labels = ["copy", *draws]
        units = [sample_unit(labels, "x", i, j, {"both"}) for i, j in permutations(range(3), 2)]
        units.extend(sample_unit(labels, "y", i, j, {"either", "random"}) for i, j in [(0, 1), (1, 0)])
        summary = scores.previous.summarize(units, labels, selection)
        result = scores.compare(units, summary["arms"], selection)
        for group in result["pools"].values():
            c = group["contrasts"]["both_vs_random"]
            self.assertEqual((c["differences"]["full"], c["differences"]["table_mean"]), (4, 0))
            self.assertFalse(c["criterion"])
        self.assertFalse(result["primary"])

    def test_zero_disagreements_at_identical_training_sets(self):
        row = dict(gain=1, loss=1, full=0, changed=0, table_mean=0, pair_full=0, retention_losses=0, on_off=0)
        data = {"both_vs_either": {"paired": [row]}}
        report = {"comparison": {"pools": {"cedar": {"contrasts": data}}}}
        with self.assertRaises(ValueError):
            list(summaries.paired_draws(report))
        row.update(gain=0, loss=0)
        self.assertEqual(len(list(summaries.paired_draws(report))), 1)

    def test_complete_pairs_partition_and_switch_errors(self):
        labels = ["copy", "cedar_121711_both"]
        units = [sample_unit(labels, "x", i, j, {"both"}) for i, j in ((0, 1), (1, 0))]
        for u in units:
            for label, result in u["arms"].items():
                result["new_address_changed_hits"] = 0 if label == "copy" else 2
        details = list(summaries.per_pair(units, labels))
        self.assertEqual([(r["flags"], r["pair_full"], r["switch"], r["stay"]) for r in details],
                         [(2, 0, 0, 2), (2, 1, 2, 2)])
        grouped = [x for x in summaries.pairs_summary(units, labels) if x["method"] == "both"]
        self.assertEqual([x["both"] for x in grouped], [1, 0, 0, 1])

    def test_unchanged_draws_or_missing_pool_are_unmeasured(self):
        self.assertIsNone(self.compare(set(), binary_only=True)["primary"])
        self.assertIsNone(self.compare(set(), n=6)["primary"])
        self.assertIsNone(self.compare(set(), n=0)["primary"])


class ProtectionTests(unittest.TestCase):
    def test_equal_damage_can_hide_two_different_losses(self):
        a, b, c, d = [(t, 1, 0, 3) for t in "abcd"]
        all_dirs = {a, b, c, d}
        filled = {"random": {b}, "either": {c}, "both": {a, b}}
        kept = {"copy": all_dirs, "both": {a, b, c}, "random": {b, c, d}, "either": {a, b, c}}
        row = protection.draw(filled, kept, all_dirs)
        self.assertEqual((row["random_both_only_loss"], row["random_control_only_loss"],
                          row["either_common_loss"]), (1, 1, 1))
        self.assertEqual((row["wins_both"], row["wins_no_new"]), (1, 0))
        kept["copy"] = {a, b, c}
        row = protection.draw(filled, kept, all_dirs)
        self.assertEqual((row["wins_no_new"], row["wins_all_kept"]), (1, 0))
        kept["both"] = all_dirs
        row = protection.draw(filled, kept, all_dirs)
        self.assertEqual((row["wins_all_kept"], row["restored"]), (1, 1))

    def test_each_control_must_lose_on_both_scales(self):
        a, b, c, d = [(t, 1, i, 3) for i, t in enumerate("xxxy")]
        all_dirs = {a, b, c, d}
        filled = {"random": {d}, "either": {a}, "both": {a, b, c}}
        kept = {k: all_dirs for k in ("copy", *panel.METHODS)}
        row = protection.draw(filled, kept, all_dirs)
        self.assertEqual((row["random_delta"], row["random_table_delta"], row["wins_both"]), (2, 0, 0))


class ReadbackTests(unittest.TestCase):
    def test_reverse_success_belongs_to_single_collapse_only(self):
        flagged = dict(collapse=True, flips=0, tied=False, full=False)
        passed = dict(flagged, collapse=False, full=True)
        for unstable in (dict(flagged, flips=1), dict(flagged, tied=True)):
            self.assertEqual(breakdown.bucket(unstable, flagged), "one_flag_reverse_failed")
            self.assertEqual(breakdown.bucket(unstable, passed), "no_flags")
        self.assertEqual(breakdown.bucket(passed, flagged), "one_flag_reverse_correct")
        self.assertEqual(breakdown.bucket(flagged, passed), "one_flag_marked")
        self.assertEqual(breakdown.bucket(flagged, flagged), "two_flags")

    def test_proposed_reverse_must_keep_layout_and_direction_and_avoid_splits(self):
        keys = [f"word-transfer-{m}-06-c1-d0" for m in ("old", "new")]
        layouts = {k: (0, 1, 1, 0) for k in keys}
        units = [dict(id=f"{k}:0:set{i}:set{j}", stratum=f"1/set{i}/set{j}",
                      stable_collapse=i == 1, stable_other_split=False,
                      flips=int(k == keys[0] and i == 2), tied_pairs=0)
                 for k in keys for i, j in ((1, 2), (2, 1))]

        def changed(values, arrangement=layouts):
            return reverse_check.diagnose(values, arrangement, [units[0]["id"]], 123)["changed"]

        self.assertEqual(changed(units), 1)
        self.assertEqual(changed(units, {**layouts, keys[1]: (1, 0, 0, 1)}), 0)
        self.assertEqual(changed([*units[:2], dict(units[2], stable_collapse=False),
                                  dict(units[3], stable_collapse=True)]), 0)
        for d in (dict(flips=1), dict(tied_pairs=1), dict(stable_other_split=True)):
            self.assertEqual(changed([*units[:3], dict(units[3], **d)]), 0)
        self.assertEqual(changed([*units[:2], dict(units[2], stable_other_split=True), units[3]]), 0)


if __name__ == "__main__":
    unittest.main()
