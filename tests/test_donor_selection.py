"""Stable collapse must be detectable without truth and separable from movement quotas."""

from collections import Counter
import unittest
from unittest.mock import patch

from experiments.relay_distillation import active_edit_panel as old
from experiments.relay_distillation import donor_selection_panel as panel
from experiments.relay_distillation import donor_selection_score as scores
from provenance.donor_selection_20261217 import retention
from provenance.donor_selection_20261217.donors import parts
from provenance.donor_selection_20261217.screen_cost import costed_flag, draw
from provenance.donor_selection_20261217.summaries import decomposition


def stable(j, collapse):
    def answer(d, r, o):
        action = int(d == 1 and r == j and not collapse)
        return dict(row=r, order=o, a=2 if o == action else 0, b=1, gold="ignored")
    return [[answer(d, r, o) for r in range(4) for o in range(2)] for d in range(2)]


def candidates(n, collapsed=13):
    return [dict(id=str(k), stratum=str(k % 4), stable_collapse=k < collapsed,
                 flips=int(k >= collapsed and k % 2 == 0)) for k in range(n)]


class DonorSelectionTest(unittest.TestCase):
    def test_partitions_are_disjoint_and_balanced(self):
        banks = panel.candidates()
        self.assertEqual(len(panel.ACQUISITION), 15)
        self.assertEqual(len(panel.TEST), 12)
        self.assertEqual(set(banks), set(panel.PHASES["screen"] + panel.TEST))
        self.assertNotIn(panel.SENTINEL, banks)
        old_nouns = {item.split()[-1] for b in old.candidates().values() for m in b["menus"] for item in m}
        nouns = set()
        for b in banks.values():
            self.assertEqual(len(b["cases"]), 96)
            self.assertEqual(len({c["text_sha256"] for c in b["cases"]}), 96)
            self.assertEqual(Counter((c["donor"], c["clause"]) for c in b["cases"]),
                             {(d, o): 24 for d in (0, 1) for o in (0, 1)})
            nouns.update(c["menu"] for c in b["cases"])
        self.assertEqual(len(nouns), 108)
        self.assertFalse(nouns & old_nouns)
        units, _, _ = panel.collect((panel.SENTINEL,))
        self.assertEqual(len(units), 6)
        self.assertEqual({u["table"] for u in units}, {panel.SENTINEL_TABLE})

    def test_physical_actions_not_letters_confidence_or_truth(self):
        for j in range(4):
            pair = stable(j, True)
            s = panel.signal(pair, j)
            self.assertTrue(s["stable_collapse"])
            self.assertFalse(s["stable_other_split"])
            for donor in pair:
                for q in donor:
                    q["a"], q["b"] = 100 * q["a"], 100 * q["b"]
                    q["gold"] = "B" if q["order"] else "A"
                donor.reverse()
            self.assertEqual(panel.signal(pair[::-1], j), s)
            self.assertFalse(panel.signal(stable(j, False), j)["stable_collapse"])
            self.assertFalse(panel.signal(stable(j, False)[::-1], j)["stable_collapse"])

    def test_flip_or_tie_elsewhere_disqualifies_collapse(self):
        pair = stable(2, True)
        pair[0][0]["a"] = 0
        self.assertEqual(panel.signal(pair, 2), dict(flips=1, tied_pairs=0, stable_collapse=False,
                                                     stable_other_split=False))
        pair[0][0]["a"] = 1
        self.assertEqual(panel.signal(pair, 2), dict(flips=0, tied_pairs=1, stable_collapse=False,
                                                     stable_other_split=False))
        pair[0][0]["a"] = 0
        pair[0][1]["a"] = 2
        self.assertTrue(panel.signal(pair, 2)["stable_other_split"])
        self.assertTrue(panel.signal(pair, 2)["stable_collapse"])
        self.assertEqual(scores.stratum({"signal": panel.signal(pair, 2)}), "collapse")
        self.assertEqual(scores.stratum({"signal": panel.signal(stable(1, False), 1)}), "consistent")

    def test_reject_incomplete_nonfinite_or_duplicated_input(self):
        pair = stable(2, True)
        with self.assertRaises(ValueError):
            panel.signal(pair, 4)
        with self.assertRaises(ValueError):
            panel.signal(pair[:1], 2)
        with self.assertRaises(ValueError):
            panel.signal([pair[0], pair[1][:-1]], 2)
        pair[0][0]["b"] = float("nan")
        with self.assertRaises(ValueError):
            panel.signal(pair, 2)
        with self.assertRaises(ValueError):
            panel.select(candidates(21) + candidates(1), panel.SEEDS[0])

    def test_crossed_quotas_and_tie_breaks(self):
        all_rows = candidates(47)
        by_id = {s["id"]: s for s in all_rows}
        for seed in panel.SEEDS:
            draw = panel.select(all_rows, seed)
            self.assertEqual(draw, panel.select(list(reversed(all_rows)), seed))
            self.assertEqual(set(draw), set(panel.METHODS))
            self.assertEqual(draw["random"], old.select(all_rows, seed)["random"])
            self.assertEqual(draw["flip"], old.select(all_rows, seed)["active"])
            for chosen in draw.values():
                self.assertEqual(len(chosen), 12)
                self.assertEqual(sorted(set(chosen)), chosen)
            for template, control in (("collapse", "matched"), ("within", "random")):
                def quota(key):
                    return Counter(by_id[x]["stratum"] for x in draw[key])
                self.assertEqual(quota(template), quota(control))
                for group, n in quota(template).items():
                    eligible = [r for r in all_rows if r["stratum"] == group]
                    used = [by_id[x] for x in draw[template] if by_id[x]["stratum"] == group]
                    self.assertEqual(sum(r["stable_collapse"] for r in used),
                                     min(n, sum(r["stable_collapse"] for r in eligible)))
            self.assertTrue(all(by_id[x]["stable_collapse"] for x in draw["collapse"]))

    def test_shortfalls_filled_without_replacement_and_no_spurious_advantage(self):
        for n in (0, 7, 12, 41):
            data = candidates(n, 0)
            draw = panel.select(data, 7)
            self.assertTrue(all(len(set(chosen)) == min(12, n) for chosen in draw.values()))
            self.assertEqual(draw["collapse"], draw["random"])
            self.assertEqual(draw["within"], draw["random"])
            self.assertEqual(draw["matched"], draw["random"])
        self.assertFalse(panel.plan({"ash": []}))
        sets = panel.select(candidates(28, 2), 7)
        self.assertTrue({"0", "1"}.issubset(sets["collapse"]))
        inputs = {k: candidates(42) for k in panel.POOLS}
        self.assertEqual(len(panel.plan(inputs)), 120)

    def test_collapse_replicates_previous_error_census_without_seeing_the_keys(self):
        # Counts motivating the study came from a locked archive of transfer judgments.
        observed = old.rows(old.HERE / "screen/records.jsonl.gz")
        grouped = {}
        for record in observed:
            key = record["id"][:-2], record["recipient_op"], record["source_op"]
            votes = record["cells"]["copy"]["judgments"]
            stripped = [{k: q[k] for k in ("a", "b", "row", "order")} for q in votes]
            grouped.setdefault(key, []).append(stripped)
        signals = [panel.signal(p, int(j[-1])) for (_, i, j), p in grouped.items()]
        self.assertEqual(len(signals), 78)
        self.assertEqual(sum(s["stable_collapse"] for s in signals), 32)
        self.assertEqual(sum(s["flips"] > 0 for s in signals), 20)

    def test_gate_requires_table_mean_and_retention_in_addition_to_full_count(self):
        signals = {"ash": candidates(20)}
        selection = dict(signals=signals, fits=panel.plan(signals))
        labels = list(selection["fits"])

        def compare(a, b, losses=0):
            units = []
            for n, (left, right) in enumerate(zip(a, b, strict=True)):
                table = "one" if n < 6 else "two"
                result = {k: {"category": "source" if (left if k.endswith("_collapse") else right)
                              else "other"} for k in labels}
                units.append(dict(table=table, options=["x " + table], arms=result))
            arms = {k: dict(full=sum(a if k.endswith("_collapse") else b),
                            retention_losses=[0]*losses if k.endswith("_collapse") else []) for k in labels}
            return scores.contrast(units, arms, selection, "ash", "collapse", "random")

        positive = [1]*6 + [0, 0]
        self.assertTrue(compare(positive, [0]*8)["criterion"])
        self.assertFalse(compare(positive, [0]*8, 1)["criterion"])
        tied = compare(positive, [0]*6 + [1, 1])
        self.assertGreater(tied["differences"]["full"], 0)
        self.assertEqual(tied["differences"]["table_mean"], 0)
        self.assertFalse(tied["criterion"])
        self.assertFalse(compare([1]*4 + [0]*4, [0]*6 + [1, 1])["criterion"])
        self.assertIsNone(scores.contrast([], {}, selection, "ash", "collapse", "random"))
        selection["signals"]["ash"] = candidates(12)
        self.assertIsNone(compare(positive, [0]*8))

    def test_only_new_tables_can_decide_the_outcome_even_if_all_sentinel_results_reverse(self):
        signals = {p: candidates(42) for p in panel.POOLS}
        selection = dict(signals=signals, fits=panel.plan(signals))
        labels = ["copy", "layerwise_4", *selection["fits"]]

        def example(block, table, reverse=False, movement=0, destination=1):
            arms, hits, margins = {}, {}, {}
            for name in labels:
                success = name.endswith(("_collapse", "_within")) != reverse
                row_hits = [4]*4
                row_hits[destination] = 4 if success else 2
                arms[name] = dict(category="source" if success else "other", source_hits=sum(row_hits),
                                  restored_old_address_hits=4, new_address_hits=row_hits[destination], other_two_hits=8)
                hits[name] = row_hits
                margins[name] = dict(new_row=[1, 2])
            return dict(table=table, block=block, options=["x " + table, "y " + table], clause=1,
                        recipient_op=f"set{movement}", source_op=f"set{destination}", arms=arms, row_hits=hits,
                        margins=margins, signal=panel.signal(stable(destination, not reverse), destination))

        bank = [example("east1", "one"), example("west2", "two")]
        sentinel = [example("boards", panel.SENTINEL_TABLE, True, i, j)
                    for i in (0, 2, 3) for j in (0, 2, 3) if i != j]
        with (patch.object(scores, "read", return_value=selection),
              patch.object(scores, "file_hash", return_value="offline"),
              patch.object(scores.scoring, "coverage", return_value={})):
            result = scores.tabulate("evaluate", bank+sentinel)
            self.assertTrue(result["comparison"]["primary"])
            self.assertTrue(result["comparison"]["ranking"])
            self.assertEqual(result["directions"], 2)
            self.assertEqual(result["sentinel"]["directions"], 6)
            self.assertEqual(result["arms"]["copy"]["full"], 0)
            self.assertEqual(result["sentinel"]["arms"]["copy"]["full"], 6)
            self.assertIsNone(scores.tabulate("evaluate", sentinel)["comparison"]["primary"])
            signals["ash"] = candidates(12)
            self.assertIsNone(scores.tabulate("evaluate", bank+sentinel)["comparison"]["primary"])

    def test_switches_require_the_other_donor_to_stay_and_the_old_edit_to_be_restored(self):
        def count(switch, stay, protected, complete):
            stats = dict(new_address_changed_hits=switch, new_address_hits=switch+stay,
                         restored_old_address_hits=4 if protected else 3, other_two_hits=8,
                         category="source" if complete else "other")
            return parts(dict(id="example", arms={"model": stats}), "model")
        self.assertTrue(count(0, 2, True, False)["stay"])
        self.assertFalse(count(0, 2, True, False)["switch"])
        self.assertFalse(count(2, 1, True, False)["both"])
        self.assertTrue(count(2, 2, False, False)["target_only"])
        self.assertTrue(count(2, 2, True, True)["full"])
        with self.assertRaises(ValueError):
            count(2, 2, False, True)

    def test_protected_errors_use_the_original_row_and_are_named_by_the_editing_donor(self):
        rows = ("green", "blue", "blue", "green")
        pair = [("green", {"fit": [["green", "blue"], ["blue", "blue"],
                                   ["blue", "green"], ["green", "green"]]}),
                ("blue", {"fit": [["green", "green"], ["green", None],
                                  ["blue", "blue"], ["green", "green"]]})]
        with (patch.object(retention, "policy", side_effect=lambda default: (rows, default)),
              patch.object(retention, "actions", side_effect=lambda _, cell: cell)):
            result = retention.readout(pair, 2, "fit")
            self.assertEqual(result, {0: {"alternative": 1}, 1: {"alternative": 1, "tie": 1},
                                      2: {"alternative": 1}})
            # At row 2 the donor whose default is green must now keep blue in both orders.
            result = retention.readout(pair, 3, "fit")
            self.assertEqual(result[2], {"default": 1})
            self.assertEqual(result[3], {"alternative": 2})

    def test_short_circuit_obeys_the_full_rule_even_when_the_shortcut_fails(self):
        def zeros():
            return {(r, o, d): 0 for r in range(4) for o in range(2) for d in range(2)}
        x = zeros()
        full, target, used = costed_flag(x, 0, 3)
        self.assertTrue(full and target)
        self.assertEqual(len(used), 8)
        x[0, 1, 0] = 1
        self.assertEqual(costed_flag(x, 0, 3)[:2], (False, True))
        x[3, 0, 1] = None
        self.assertEqual(costed_flag(x, 0, 3), (False, False, {(3, 0)}))
        for r in range(4):
            for o in (0, 1):
                for d in (0, 1):
                    for changed in (1, None):
                        x = zeros()
                        x[r, o, d] = changed
                        full, short, used = costed_flag(x, 0, 3)
                        self.assertFalse(full)
                        self.assertEqual(short, r != 3)
                        self.assertIn((r, o), used)

    def test_early_stop_returns_the_same_set_at_shortfall_and_at_surplus(self):
        for n in (0, 1, 11, 12, 39, 49):
            data = candidates(49, n)
            flags = {s["id"]: (s["stable_collapse"], True, {(0, 1)}) for s in data}
            for seed in panel.SEEDS:
                sample, count, _ = draw(flags, seed, 12)
                self.assertEqual(sample, panel.select(data, seed)["collapse"])
                if n < 12:
                    self.assertEqual(count, 49)
                if n == 49:
                    self.assertEqual(count, 12)

    def test_two_paths_agree_on_total_even_when_their_contributions_cancel(self):
        self.assertEqual(decomposition(4, 6, 2, 4),
                         dict(total=0, ranking=-2.0, quotas=2.0, interaction=0))
        self.assertEqual(decomposition(7, 4, 3, 5),
                         dict(total=2, ranking=0.5, quotas=1.5, interaction=5))


if __name__ == "__main__":
    unittest.main()
