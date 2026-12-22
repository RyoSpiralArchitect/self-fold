"""Independent checks for ties, directional accounting and answer relations."""

from fractions import Fraction as Q
import importlib.util
import json
from itertools import product
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments.relay_distillation import allocation_choice as selector, eight_score
from provenance.eight_updates_20261222 import bounds, choice_distance, copy_drift, depth, forecast, noun_rates, realizations


class Diagnostics(unittest.TestCase):
    def test_tied_minima_bound_and_fixed_realization(self):
        decisions = selector.choose({f: int(f.startswith("pine")) for f in depth.FITS}, 1)
        candidates = {}
        for fit in depth.FITS:
            for step in (4, 6, 8):
                n = (5 if fit.startswith("birch") else 3) if step == 6 else 4
                candidates[f"{fit}_s{step}"] = dict(full=n, table=Q(n, 6), target=n+1, losses=0)
        data = eight_score.compare(candidates, decisions)
        r = bounds.analyze(dict(candidates=candidates, **data), decisions)
        self.assertEqual(r["tie_choices"]["assignments"], 2**8)
        self.assertEqual(r["unrestricted"]["assignments"], 3**8)
        self.assertEqual(r["primary_full"], 4)
        self.assertEqual(r["separate_ceilings"]["target"]["average"], 6)
        self.assertEqual(r["unrestricted"]["joint"], 0)  # pool frequencies explain all wins
        self.assertEqual(data["primary"]["against_focus"], "tie")

    def test_single_draw_outcomes_count_ties_and_tradeoffs_separately(self):
        a = (5, Q(5, 6), 5, 1)
        b = (4, Q(4, 6), 4, 0)
        c = (3, Q(3, 6), 3, 1)
        r = realizations.summarize([a, b], [a, b, c])
        self.assertEqual(r["possibilities"], 6)
        self.assertEqual(r["complete"], dict(selection=3, tie=2, concentration=1))
        self.assertEqual(r["four_conditions"], dict(selection=2, tie=2, tradeoff=2))

    def test_noun_average_ignores_multiplicity_and_finds_reversed_modifier_pair(self):
        def unit(noun, a, b, trained, moves):
            return dict(noun=noun, first=a, second=b, training_slots=trained, inspection_moves=0, scoring_moves=moves)

        support = noun_rates.support([unit("A", "red", "blue", 1, 0), unit("B", "blue", "red", 0, 6),
                                      unit("C", "big", "small", 0, 2)])
        self.assertEqual((support["B"]["trained"], support["C"]["trained"]), (1, 0))
        choices = selector.choose({f: 0 for f in depth.FITS}, 1)
        scores = {f"{fit}_s{k}": dict(full=6, table=Q(1, 2), target=8, losses=0)
                  for fit in depth.FITS for k in (4, 6, 8)}
        result = dict(candidates=scores, copy=next(iter(scores.values())), coverage={"test": {"directions": 8}},
                      **eight_score.compare(scores, choices))
        rows = [dict(table=f"word-transfer-{noun}-03", direction=i, fit=f, full=int(noun=="B"),
                     target=1, new_loss=0) for noun, v in support.items()
                for i in range(v["directions"]) for f in ("copy", *scores)]
        _, rates = noun_rates.by_noun(rows, support, choices, result)
        for rate in rates:
            self.assertEqual((rate["per_direction"], rate["per_noun"]), (Q(3, 4), Q(1, 2)))
        with self.assertRaises(ValueError):
            noun_rates.by_noun(rows[:-1], support, choices, result)

    def test_hindsight_distance_uses_set_membership_including_ties(self):
        decisions = {s: {"tied": ["birch", "pine"]} for s in bounds.SEEDS}
        picks = ("birch", "pine")*4
        self.assertEqual(choice_distance.distance(picks, decisions), 0)
        self.assertEqual(choice_distance.distance(("cedar",)*2+picks[2:], decisions), 2)
        with self.assertRaises(ValueError):
            choice_distance.distance(picks[1:], decisions)

    def test_drift_flags_shared_changes_including_corrections_of_silent_errors(self):
        one, other = ("x",)*4, ("y",)*4
        clean = (one, other, one)
        shared = (one, one, one)
        self.assertEqual(copy_drift.alerts(clean, clean), (False, False))
        self.assertEqual(copy_drift.alerts(clean, shared), (False, True))
        self.assertEqual(copy_drift.alerts(shared, clean), (False, True))
        for value in (None, "x"):
            mixed = (one, (value, "y", "y", "y"), one)
            self.assertEqual(copy_drift.alerts(clean, mixed), (True, True))
            self.assertEqual(copy_drift.alerts(mixed, clean), (False, False))
        with self.assertRaises(ValueError):
            copy_drift.alerts(clean, shared[:2])

    def test_all_binary_patterns_from_a_correct_unanimous_copy(self):
        base = (("a",)*4, ("b",)*4, ("a",)*4)
        counts = [0, 0]
        for values in product(("a", "b"), repeat=12):
            other = tuple(values[i:i+4] for i in range(0, 12, 4))
            split, change = copy_drift.alerts(base, other)
            self.assertEqual(change, other != base)
            counts[0] += split
            counts[1] += change
        self.assertEqual(counts, [2**12-2**3, 2**12-1])

    def test_pairing_switches_and_simultaneous_success(self):
        def row(a, b):
            return {f"m_s{k}": depth.Outcome(v, v, True, True, True, False)
                    for k, v in zip((6, 8), (a, b), strict=True)}

        g = {"w": row(1, 0), "x": row(0, 1), "y": row(0, 1), "z": row(1, 1)}
        r = depth.pair_transition(g, [("w", "x"), ("y", "z")], "m", 6, 8)
        self.assertEqual((r["x_only_to_y_only"], r["y_only_to_x_only"]), (1, 0))
        self.assertEqual((r["gained_both"], r["lost_both"]), (1, 0))
        self.assertEqual((r["both_before"], r["both_after"]), (0, 1))

    def test_incomplete_move_losing_multiple_non_target_rows_counts_once(self):
        no = depth.Outcome(False, False, True, True, True, False)
        lost = depth.Outcome(False, False, False, False, False, True)
        kept = depth.Outcome(True, True, True, True, True, False)
        r = depth.compare_moves([{"copy": no, "m_s4": no, "m_s6": lost},
                                 {"copy": kept, "m_s4": lost, "m_s6": kept}], "m", 4, 6)
        self.assertEqual((r["old_row_failed"], r["other_row_failed"]), (1, 1))
        self.assertEqual((r["lost_end"], r["regressed"], r["already_incomplete_at_copy"]), (1, 0, 1))
        self.assertEqual((r["newly_lost"], r["recovered"], r["persistent"]), (1, 1, 0))

    def test_no_pairing_across_clause_orders(self):
        r = dict(direction="a", fit="copy", table="t", clause=0, origin="set1", destination="set2")
        with self.assertRaises(ValueError):
            depth.index([r, dict(r, direction="b", origin="set2", destination="set1", clause=1)])

    def test_protected_tie_and_shared_error(self):
        left = [0]*8
        right = [0, 0, 1, 1, 0, 0, 0, 0]
        self.assertEqual(forecast.flags(1, [left, right]), (False, False))
        self.assertEqual(forecast.flags(1, [left, left]), (True, False))
        left[0] = right[0] = left[1] = right[1] = 1  # shared change leaves the relation intact
        self.assertEqual(forecast.flags(1, [left, right]), (False, False))
        right[1] = -1
        self.assertEqual(forecast.flags(1, [left, right]), (True, True))

    def test_early_equality_has_no_directional_prediction(self):
        early = {k: 1 for k in depth.FITS}
        late = {k: i for i, k in enumerate(depth.FITS)}
        self.assertEqual(forecast.rank(early, late),
                         dict(tied_early=24, concordant=0, tied_later=0, discordant=0))
        self.assertEqual(forecast.rank(late, late)["concordant"], 24)
        self.assertEqual(forecast.rank(late, {k: -n for k, n in late.items()})["discordant"], 24)

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"),
                         "Optional tensor packages")
    def test_same_eight_updates_through_both_segment_schedules(self):
        import torch
        from experiments.relay_distillation import allocation_native as optimizer, eight_native as runner

        def forward(host, gain, prompts):
            a = gain.reshape(-1, 8).mean(0) * torch.linspace(-1., 1., 8)
            return torch.stack([a, -a], 1)

        expected = forward(None, torch.ones((42, 2, 4)), None)
        host = SimpleNamespace(reference=SimpleNamespace(device="cpu", depth=42),
                               read=lambda state, prompts: (expected, None))
        raw = (None, None, None, [dict(text=str(i)) for i in range(8)])
        signs = torch.tensor([1., 1., -1., 1., 1., -1., -1., 1.])
        examples = [(*raw, signs, torch.ones(8), expected)]*2
        with patch.multiple(optimizer, patch=lambda a, b, x, i: x, as_cpu=lambda x: x, answer_logits=forward):
            continuous = runner.train(host, examples, None, 8)
            for checkpoints in ((1, 8), (1, 6, 8)):
                parent, steps = None, []
                for stop in checkpoints:
                    steps += runner.train(host, examples, parent, stop)
                    parent = json.loads(json.dumps(steps[-1]))
                self.assertEqual(steps, continuous)
