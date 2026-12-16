"""Tests of prospective eligibility, disagreement, equal budgets and paired endpoints."""

from collections import Counter
from copy import deepcopy
import unittest

from experiments.relay_distillation.active_edit_panel import (
    BUDGET, PHASES, SEEDS, candidates, model_id, old_traces, order_signal, plan, select,
)
from experiments.relay_distillation.active_edit_score import (
    arm_summary, compare_draws, gain_values, inputs_for_fit, macro, signal_summary,
)
from provenance.active_edit_20261217.audit import signal


def votes():
    return [[dict(row=r, order=o, a=1-o, b=o) for r in range(4) for o in range(2)] for _ in range(2)]


def signals(n):
    return [dict(id=str(j), stratum=str(j % 3), flips=j % 4, tied_pairs=int(j % 7 == 0)) for j in range(n)]


class ActiveEditTest(unittest.TestCase):
    def test_registered_panels_are_disjoint_in_actions_and_complete(self):
        names = set()
        for role, size in zip(PHASES.values(), (96, 144, 144), strict=True):
            cases = [c for block in role for c in candidates()[block]["cases"]]
            self.assertEqual(len(cases), 4*size)
            self.assertEqual(len({c["table"] for c in cases}), size)
            self.assertEqual(len({c["text_sha256"] for c in cases}), 4*size)
            new = {name for c in cases for name in c["options"]}
            self.assertFalse(names & new)
            names.update(new)
            for block in role:
                bank = candidates()[block]
                self.assertEqual(set(bank["destination_operations"]), {f"set{i}" for i in range(4)})
                self.assertEqual(Counter(c["clause"] for c in bank["cases"]), {0: 48, 1: 48})
                self.assertEqual({c["mask"] for c in bank["cases"]}, {3, 5, 6, 9, 10, 12})
        self.assertEqual(len(names), 128)

    def test_replication_is_the_original_checkpoint_not_a_refit(self):
        earlier = old_traces()
        gains = gain_values("replicate")
        self.assertEqual(gain_values("screen"), {"copy": [1.0]})
        self.assertEqual(gains["layerwise_4"], earlier["layerwise"][3]["gain"])
        self.assertEqual(gains["shared_4"], earlier["shared"][3]["gain"])
        self.assertNotEqual(gains["layerwise_4"], gains["layerwise_16"])

    def test_physical_flips_ignore_letter_reversals_ties_and_gold(self):
        pair = votes()
        self.assertEqual(order_signal(pair), dict(flips=0, tied_pairs=0))
        pair[1][1].update(a=1, b=0)
        pair[0][2].update(a=0, b=0)
        self.assertEqual(order_signal(pair), dict(flips=1, tied_pairs=1))
        for donor in pair:
            for q in donor:
                q["gold"] = "A"
        self.assertEqual(order_signal([list(reversed(d)) for d in pair]), dict(flips=1, tied_pairs=1))
        pair[1][2]["row"] = 0
        with self.assertRaises(ValueError):
            order_signal(pair)

    def test_selection_has_exact_matched_quotas_and_no_replacement(self):
        data = signals(41)
        by_id = {s["id"]: s for s in data}
        a = select(data, 7)
        self.assertEqual(a, select(list(reversed(data)), 7))
        self.assertNotEqual(a["random"], select(data, 8)["random"])
        self.assertEqual(len(plan({"north": data, "south": signals(0)})), 18)
        for group in a.values():
            self.assertEqual(len(set(group)), BUDGET)
            self.assertEqual(group, sorted(group))
        self.assertEqual(sorted(by_id[i]["flips"] for i in a["active"]),
                         sorted(s["flips"] for s in data)[-BUDGET:])
        def quotas(group):
            return Counter(by_id[i]["stratum"] for i in a[group])
        self.assertEqual(quotas("active"), quotas("matched"))
        self.assertFalse(quotas("active") == quotas("random") and a["random"] != a["matched"])
        self.assertEqual(select(signals(2), 5)["active"], select(signals(2), 5)["random"])
        with self.assertRaises(ValueError):
            select(data + data, 7)
        with self.assertRaises(ValueError):
            inputs_for_fit("model", ["nonexistent"], by_id)
        with self.assertRaises(ValueError):
            inputs_for_fit("model", ["2", "2"], by_id)

    def test_macro_counts_tables_once_and_stable_errors_are_visible(self):
        def unit(table, status, flips=0, ties=0):
            return dict(table=table, arms={"copy": dict(category=status)},
                        signal=dict(flips=flips, tied_pairs=ties))

        bank = [unit("x", "source"), unit("x", "other", 1), unit("x", "source"),
                unit("y", "other"), unit("y", "other", ties=1)]
        self.assertAlmostEqual(macro(bank, "copy"), 1/3)
        self.assertIsNone(macro([], "copy"))
        audit = signal_summary(bank)
        self.assertEqual(audit["stable"], dict(n=3, copy_failed=1))
        self.assertEqual(audit["flips"], dict(n=1, copy_failed=1))
        self.assertEqual(audit["tied_only"], dict(n=1, copy_failed=1))

    def test_donor_consistency_exposes_stable_errors_but_cannot_certify_truth(self):
        pair = [[["red"]*2, ["blue"]*2, [d]*2, ["red"]*2] for d in ("blue", "red")]
        # Swapping donors preserves this necessary relation even when each default becomes wrong.
        for hypothesis in (pair, list(reversed(pair))):
            self.assertEqual(signal(hypothesis, 2)["kind"], "consistent")
        wrong = deepcopy(pair)
        wrong[0][2] = ["red"]*2
        self.assertEqual(signal(wrong, 2)["kind"], "stable_donor_error")
        self.assertTrue(signal(wrong, 2)["collapse"])
        self.assertFalse(signal(wrong, 2)["split"])
        wrong[1][1] = ["red"]*2
        self.assertTrue(signal(wrong, 2)["split"])
        wrong[1][1][0] = None
        self.assertEqual(signal(wrong, 2)["kind"], "tie_only")
        wrong[0][0][1] = "blue"
        self.assertEqual(signal(wrong, 2)["kind"], "order_flip")

    def test_active_comparison_cannot_ignore_collateral_damage_or_empty_pools(self):
        names = [model_id("north", seed, method) for seed in SEEDS for method in ("active", "random")]

        def example(t, damaged):
            arms, hits, margins = {}, {}, {}
            for name in ["copy", *names]:
                active = name.endswith("_active")
                scores = [4, 4 if active else 2, 4, 4]
                if damaged and active:
                    scores[3] = 3
                arms[name] = dict(category="source" if sum(scores) == 16 else "other",
                                  restored_old_address_hits=4, new_address_hits=scores[1],
                                  other_two_hits=sum(scores[2:]), source_hits=sum(scores))
                hits[name] = scores
                margins[name] = dict(new_row=[1, 2])
            return dict(table=t, options=["a " + t, "b " + t], clause=1, recipient_op="set0",
                        source_op="set1", arms=arms, row_hits=hits, margins=margins)

        def compare(with_damage, n):
            units = [example("first", False), example("second", False), example("third", with_damage)]
            arms = {label: arm_summary(units, label) for label in names}
            return compare_draws(units, arms, {"signals": {"north": signals(n)}}, "north", "random")

        self.assertIsNone(compare(False, BUDGET))
        self.assertTrue(compare(False, BUDGET+1)["criterion"])
        damaged = compare(True, BUDGET+1)
        self.assertFalse(damaged["criterion"])
        self.assertEqual(damaged["wins"], len(SEEDS))
        self.assertEqual(damaged["differences"]["retention_losses"], 1)


if __name__ == "__main__":
    unittest.main()
