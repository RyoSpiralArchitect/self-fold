"""Prospective checks for the matched stable-reverse comparison."""

from collections import Counter
import csv
from itertools import permutations
import unittest

from experiments.relay_distillation import reverse_selection_panel as panel
from experiments.relay_distillation import reverse_selection_score as scores


def archived_inputs():
    bank = panel.archived
    layouts = {c["id"]: tuple(c["rows"]) for block in bank.ACQUISITION
               for c in panel.read(bank.HERE / block / "candidates.json")["cases"]}
    data = panel.read(bank.HERE / "selection.json")["signals"]
    return {p: data[old] for p, old in zip(panel.POOLS, bank.POOLS, strict=True)}, layouts


def sample_unit(labels, table, i, j, good, block="coast1", damage=(), clause=1):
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


class ReverseSelectionTest(unittest.TestCase):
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

    def test_same_proposal_as_the_archived_dry_draws(self):
        old = panel.archived
        raw = panel.read(old.HERE / "selection.json")
        _, layouts = archived_inputs()
        with (old.HERE / "reverse_check.csv").open(newline="") as stream:
            previous = list(csv.DictReader(stream))
        self.assertEqual(len(previous), 24)
        changes = 0
        for r in previous:
            p, seed = r["pool"], int(r["seed"])
            result = panel.select(raw["signals"][p], seed, layouts)
            for m in ("random", "either"):
                self.assertEqual(result[m], raw["draws"][panel.model_id(p, seed, m)])
            self.assertEqual(result["reverse"]["slots"], r["after"].split("|"))
            self.assertEqual(result["reverse"]["counts"], result["either"]["counts"])
            changes += len(set(result["reverse"]["slots"])-set(result["either"]["slots"]))
            for row in result.values():
                self.assertEqual(len(set(row["ids"])), 12)
                self.assertEqual(Counter(k.split(":")[-1] for k in row["ids"]),
                                 Counter(k.split(":")[-2] for k in row["ids"]))
        self.assertEqual(changes, 19)

    def test_separate_the_two_exposed_directions(self):
        known = [dict(block=k, **panel.load_block(k)[0]["units"][0]) for k in panel.KNOWN]
        fresh = [dict(block="coast1", table="fresh")]
        self.assertEqual(scores.partition(fresh+known), (fresh, known))
        for broken in (known[:1], known*2, [dict(known[0], source_op="set1"), known[1]],
                       [*known, dict(block="coast1", table=known[0]["table"])]):
            with self.assertRaises(ValueError):
                scores.partition(broken)

    def test_no_flag_substitutions_without_valid_alternatives(self):
        data, assignments = archived_inputs()
        sample = next(iter(data.values()))
        lookup = {s["id"]: s for s in sample}
        cleared = [dict(lookup[k], stable_collapse=False)
                   for pair in panel.previous.pairs(sample).values() for k in pair["ids"]]
        with self.assertRaises(ValueError):
            panel.select(cleared[:3], 1, assignments)
        for n in (0, 2, 4, 10, 12, len(cleared)):
            result = panel.select(cleared[:n], 1, assignments)
            if n:
                self.assertEqual(result["random"], result["reverse"])
                self.assertEqual(len(result["random"]["ids"]), min(12, n))
            else:
                self.assertEqual(result, {})

    def compare(self, good, damage=(), same=False):
        signals, layouts = archived_inputs()
        if same:
            signals = {p: [dict(u, stable_collapse=False) for u in rows] for p, rows in signals.items()}
        draws = panel.plan(signals, layouts)
        selection = dict(signals=signals, draws=draws, fits={k: v["ids"] for k, v in draws.items()})
        labels = ["copy", *draws]
        units = [sample_unit(labels, "x", i, j, good, damage=damage) for i, j in ((0, 2), (2, 0))]
        summary = scores.previous.summarize(units, labels, selection)
        return scores.compare(units, summary["arms"], selection)

    def test_unchanged_across_every_draw_is_unmeasured(self):
        self.assertIsNone(self.compare(set(), same=True)["primary"])

    def test_requires_beating_both_controls(self):
        self.assertTrue(self.compare({"reverse"})["primary"])
        for control in ("random", "either"):
            result = self.compare({"reverse", control})
            self.assertFalse(result["primary"])
            self.assertFalse(result[f"reverse_vs_{control}"])

    def test_no_credit_for_losing_retention(self):
        result = self.compare({"reverse"}, damage={"reverse"})
        for group in result["pools"].values():
            for control in ("random", "either"):
                metric = group["contrasts"][f"reverse_vs_{control}"]["differences"]
                self.assertEqual((metric["full"], metric["table_mean"], metric["retention_losses"]), (1, .5, 1))
        self.assertFalse(result["primary"])
        self.assertTrue(self.compare({"reverse"}, damage={"reverse", "copy"})["primary"])

    def test_a_pooled_win_cannot_cover_an_equal_table_loss(self):
        points, layouts = archived_inputs()
        draws = panel.plan(points, layouts)
        selection = dict(signals=points, fits={k: v["ids"] for k, v in draws.items()})
        labels = ["copy", *draws]
        units = [sample_unit(labels, "x", i, j, {"reverse"}) for i, j in permutations(range(3), 2)]
        units.extend(sample_unit(labels, "y", i, j, {"either", "random"}) for i, j in [(0, 1), (1, 0)])
        summary = scores.previous.summarize(units, labels, selection)
        result = scores.compare(units, summary["arms"], selection)
        for group in result["pools"].values():
            c = group["contrasts"]["reverse_vs_random"]
            self.assertEqual((c["differences"]["full"], c["differences"]["table_mean"]), (4, 0))
            self.assertFalse(c["criterion"])
        self.assertFalse(result["primary"])


if __name__ == "__main__":
    unittest.main()
