"""Prospective checks for the matched stable-reverse comparison."""

from collections import Counter
import csv
import math
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from itertools import permutations, product
import unittest

from experiments.relay_distillation.replay_csv import compare_rows, verify_derived_csv
from experiments.relay_distillation import reverse_selection_panel as panel
from experiments.relay_distillation import reverse_selection_score as scores
from provenance.reverse_selection_20261219 import (
    acquisition, audit, onset, precheck, priority_check, protection, relations, summaries,
)


class SubstitutionReplayTests(unittest.TestCase):
    def test_only_one_step_in_computed_values_is_portable(self):
        row = dict(uid="x", n=16, loss=0.25, slope=0.1)
        reference = [{k: str(v) for k, v in row.items()}]
        def verify(expected, observed):
            return compare_rows(expected, observed, ("loss", "slope"))

        self.assertEqual(verify(reference, [row]), [])
        loss = math.nextafter(row["loss"], 0.0)
        self.assertEqual(verify(reference, [dict(row, loss=loss)]), [(2, "loss", 0.25, loss)])
        for change in (dict(uid="y"), dict(n=15), dict(loss=math.nextafter(loss, 0.0)),
                       dict(loss=math.nan), dict(slope=math.inf), dict(extra=0)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                verify(reference, [dict(row, **change)])
        with self.assertRaises(ValueError):
            verify(reference, [])

    def test_digest_precedes_a_numerical_comparison(self):
        raw = b"uid,loss\nx,0.25\n"
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.csv"
            path.write_bytes(raw + b"\n")
            with self.assertRaisesRegex(ValueError, "digest"):
                verify_derived_csv(path, sha256(raw).hexdigest(), [dict(uid="x", loss=0.25)], ("loss",))
            self.assertEqual(path.read_bytes(), raw + b"\n")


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
                           new_address_hits=target, new_address_changed_hits=target-2,
                           restored_old_address_hits=per_row[i],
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

    def test_independent_draw_and_partial_screen_on_archived_inputs(self):
        points, layouts = archived_inputs()
        cases = [c for b in panel.archived.ACQUISITION
                 for c in panel.read(panel.archived.HERE / b / "candidates.json")["cases"]]
        names = {c["table"]: tuple(c["options"]) for c in cases}
        rows = {c["table"]: tuple(c["rows"]) for c in cases}
        for sample in points.values():
            flags, stable = {}, {}
            for s in sample:
                rid, _, i, j = s["id"].split(":")
                table, clause = rid.rsplit("-c", 1)
                k = table, int(clause[0]), int(i[-1]), int(j[-1])
                flags[k] = s["stable_collapse"]
                stable[k] = acquisition.clean(s)
            for seed in panel.SEEDS:
                exact = audit.draw(flags, names, seed, rows, stable)
                self.assertEqual(exact, panel.select(sample, seed, layouts))
                visits = acquisition.scan(sample, seed, layouts)
                for m, (slots, queried) in visits.items():
                    self.assertEqual(slots, exact[m]["slots"])
                    self.assertLessEqual(len(queried), len(sample))
                self.assertFalse(visits["random"][1])
                self.assertLessEqual(visits["either"][1], visits["reverse"][1])
                self.assertLessEqual(set(exact["reverse"]["ids"]), visits["reverse"][1])

    def test_only_a_clean_reverse_with_the_same_flag_and_layout_can_replace(self):
        seed = panel.SEEDS[0]
        movements = {}
        assignments = {}
        for noun in ("red", "orange", "green", "teal", "blue", "purple", "gray"):
            rid = f"word-transfer-{noun}-03-c1-d0"
            assignments[rid] = (0, 0, 1, 1)
            rows = [dict(id=f"{rid}:0:set{i}:set{j}", stratum=f"1/set{i}/set{j}", stable_collapse=True,
                         tied_pairs=0, flips=0, stable_other_split=False) for i, j in ((0, 2), (2, 0))]
            movements[rows[0]["id"]] = rows
        order = sorted(movements, key=lambda uid: acquisition.ranking(seed, "pair/"+uid))
        old, spare = order[0], order[-1]
        movements[old][1].update(stable_collapse=False, flips=1)
        movements[spare][1]["stable_collapse"] = False

        def verify(expected, adjustments=None, mismatch=False):
            signals = [dict(item) for k in order for item in movements[k]]
            for index, fields in (adjustments or {}).items():
                signals[index].update(fields)
            layouts = assignments.copy()
            if mismatch:
                layouts[spare.split(":")[0]] = (1, 1, 0, 0)
            result = panel.select(signals, seed, layouts)
            self.assertEqual(result["either"]["slots"], order[:6])
            self.assertEqual(result["reverse"]["slots"], [expected, *order[1:6]])
            scans = acquisition.scan(signals, seed, layouts)
            self.assertEqual(scans["reverse"][0], result["reverse"]["slots"])
            if mismatch:
                self.assertNotIn(spare, scans["reverse"][1])

        verify(spare)
        verify(old, mismatch=True)
        verify(old, {-2: dict(stable_collapse=False), -1: dict(stable_collapse=True)})
        verify(old, {-1: dict(tied_pairs=1)})
        verify(old, {-1: dict(flips=1)})
        for index in (-1, -2):
            verify(old, {index: dict(stable_other_split=True)})
        verify(old, {1: dict(flips=0)})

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

    def test_a_recovered_switch_does_not_imply_preservation_of_the_reverse(self):
        names = ["copy", "p_1_reverse"]
        flagged = sample_unit(names, "x", 0, 1, {"reverse"})
        other = sample_unit(names, "x", 1, 0, {"copy", "reverse"}, damage={"reverse"})
        other["signal"]["stable_collapse"] = False
        copy, learner = summaries.single_flag_pairs([other, flagged], names)
        self.assertEqual((copy["flag_switch"], copy["reverse_full"]), (0, 1))
        self.assertEqual((learner["flag_new_switch"], learner["flag_full"], learner["reverse_switch"]), (1, 1, 1))
        self.assertEqual((learner["initial_reverse_full"], learner["reverse_protected"], learner["both_full"]),
                         (1, 0, 0))
        self.assertEqual(list(summaries.single_flag_pairs([flagged, flagged | {"recipient_op": "set1",
                                                                             "source_op": "set0"}], names)), [])

    def test_best_per_draw_needs_both_metrics_and_no_new_retention_loss(self):
        total = {(t, i) for t in ("a", "b") for i in range(2)}
        base = {("b", 1)}
        fuller = base | {("a", 0)}
        full = dict(random=base, either=base, reverse=fuller)
        kept = {k: total for k in ("copy", *full)}
        self.assertEqual(protection.draw(full, kept, total)["wins_no_new"], 1)
        damaged = dict(kept, reverse=total-{("a", 1)})
        row = protection.draw(full, damaged, total)
        self.assertEqual((row["wins_both"], row["wins_no_new"], row["random_reverse_only_loss"]), (1, 0, 1))
        self.assertEqual(protection.draw(dict(full, either=fuller), kept, total)["wins_no_new"], 0)

    def test_two_donors_in_both_orders_exhaustive_with_ties(self):
        # The target is not inspected. Its margins must have no effect, even if tied.
        for j in range(4):
            for r in set(range(4)) - {j}:
                for values in product((-1, 0, 1), repeat=4):
                    cells, answers = [], []
                    for donor in (0, 1):
                        gaps = [[1, 1] for _ in range(4)]
                        gaps[j] = [0, 0]
                        gaps[r] = list(values[2*donor:2*donor+2])
                        cells.append(dict(judgments=[
                            dict(row=i, order=o, a=gaps[i][o]*(1-2*o), b=0)
                            for i in range(4) for o in (0, 1)]))
                        answers.append([[v or None for v in x] for x in gaps])
                    unanimous = values in ((1,)*4, (-1,)*4)
                    flags = relations.alert(answers, [i for i in range(4) if i != j])
                    self.assertEqual(flags["combined"], not unanimous)
                    self.assertEqual(onset.inspect_pair(*cells, j), set() if unanimous else {r})
                    self.assertEqual(flags["within_donor"], 0 in values or
                                     values[0] != values[1] or values[2] != values[3])
                    self.assertEqual(flags["across_donors"], 0 in values or values[:2] != values[2:])

    def test_a_shared_stable_wrong_answer_is_invisible_to_relation_checks(self):
        wrong = [[["red", "red"]] * 4 for _ in (0, 1)]
        self.assertNotEqual(wrong[0][0][0], "blue")
        self.assertFalse(any(relations.alert(wrong, [0, 1, 2]).values()))

    def test_exploratory_weights_do_not_consult_the_destination_or_prefer_an_action_name(self):
        gaps = {0: [10, 9, 6, 8], 1: [3, 0, 7, 9], 3: [-3, -3, -3, -3]}
        w = priority_check.weights(gaps, 2)
        self.assertEqual(w, (.5, 2, 1, .5))
        self.assertEqual(w, priority_check.weights({r: [-v for v in group] for r, group in gaps.items()}, 2))
        self.assertEqual(priority_check.weights({**gaps, 0: gaps[1]}, 2), (1.25, 1.25, 1, .5))
        self.assertEqual(priority_check.weights({k: gaps[0] for k in gaps}, 2), (1, 1, 1, 1))
        with self.assertRaises(ValueError):
            priority_check.weights({**gaps, 2: gaps[1]}, 2)

    def test_priority_dry_run_changes_the_assignment_within_matched_edits(self):
        a, b = "one:0:set0:set1", "two:0:set0:set1"
        c, d = "one:0:set1:set0", "two:0:set1:set0"
        weights = {a: (2, 1, .5, .5), b: (.5, 1, 2, .5), c: (1, .5, 2, .5), d: (1, .5, 2, .5)}
        swapped = priority_check.rotation([a, b, d, c], weights)
        self.assertEqual(swapped, {a: weights[b], b: weights[a], c: weights[c], d: weights[d]})

    def test_precheck_excludes_unmatched_rows_only_for_its_matched_scores(self):
        sparse = dict(matches=0, repetitions=2, votes=1, old=1, control=None)
        supported = dict(matches=2, repetitions=3, votes=0, old=1, control=.5)
        once, counted = [precheck.summary("test", [sparse, supported], rep) for rep in (False, True)]
        self.assertEqual((once["cases"], once["priority"], once["matched"], once["expected_credit"]), (2, 1, 1, .5))
        self.assertEqual((counted["cases"], counted["priority"], counted["matched"], counted["matched_priority"],
                          counted["expected_credit"]), (5, 2, 3, 0, 1.5))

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
