"""Confirm assignment bounds and retention accounting without accessing model outputs."""

from fractions import Fraction as Q
import importlib.util
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments.relay_distillation import six_score
from provenance.six_updates_20261222 import bounds, depth, destination_depth, followup


class Diagnostics(unittest.TestCase):
    def test_paired_moves_are_matched_within_clause(self):
        x = dict(direction="x", fit="copy", table="t", clause="0", origin="set1", destination="set2")
        y = dict(x, direction="y", origin="set2", destination="set1")
        self.assertEqual(len(destination_depth.index([x, y])), 2)
        with self.assertRaises(ValueError):
            destination_depth.index([x, dict(y, clause="1")])
        with self.assertRaises(ValueError):
            destination_depth.index([x, y, x])

    def test_reverse_success_is_distinct_from_both_passing(self):
        def cell(before, after):
            return {"fit_s4": (before,), "fit_s6": (after,)}

        # Only the first pair switches its successful direction. The second gains both.
        grid = {"w": cell(1, 0), "x": cell(0, 1), "y": cell(0, 1), "z": cell(0, 1)}
        moves = {(table, "0", start, end): d
                 for table, keys in (("t", "wx"), ("u", "yz"))
                 for start, end, d in (("b", "a", keys[0]), ("a", "b", keys[1]))}
        r = destination_depth.reciprocal(grid, moves, ["fit"], "a", "b")
        self.assertEqual((r["observations"], r["a_to_b"], r["b_to_a"]), (2, 1, 0))
        self.assertEqual((r["both4"], r["both6"], r["both_fixed"], r["both_broken"]), (0, 1, 1, 0))
        self.assertEqual((r["to_a4"], r["to_b4"], r["to_a6"], r["to_b6"]), (1, 0, 1, 2))

    def test_more_complete_moves_cannot_offset_a_failed_guard(self):
        base = (2, Q(1, 2), 3, 0)
        self.assertTrue(followup.favorable((3, Q(2, 3), 3, 0), base))
        self.assertFalse(followup.favorable((3, Q(2, 3), 3, 1), base))
        self.assertFalse(followup.favorable((3, Q(2, 3), 2, 0), base))
        self.assertFalse(followup.favorable((3, Q(1, 2), 3, 0), base))

    def test_enumeration_with_two_way_tie(self):
        decisions, scores = {}, {}
        for i, seed in enumerate(bounds.SEEDS):
            gold = "cedar" if i < 4 else "birch"
            tied = ["cedar", "pine"] if not i else [gold]
            decisions[seed] = dict(fit=f"{gold}_{seed}_uniform", winner=gold, tied=tied)
            for p in bounds.POOLS:
                for step in (4, 6):
                    k = f"{p}_{seed}_uniform_s{step}"
                    hits = 2 * (p == gold) if step == 4 else 1
                    scores[k] = dict(full=hits, table=Q(hits, 2), target=hits, losses=0)
        data = six_score.compare(scores, decisions)
        result = bounds.analyze(dict(candidates=scores, **data), decisions)
        self.assertEqual(result["tie_choices"]["assignments"], 2)
        self.assertEqual(result["tie_choices"]["full_min"], Q(7, 4))
        self.assertEqual(result["unrestricted"]["assignments"], 3**8)
        self.assertEqual(result["matched_counts"]["assignments"], 70)
        self.assertEqual(result["matched_counts"]["joint"], 17)  # six or eight of the eight selected
        self.assertEqual(result["full_ceiling_minus_focus"], 1)
        self.assertEqual(result["unrestricted"]["at_least_observed_full"], 1)

    def test_shared_non_target_failures_count_once(self):
        frozen = (False, False, True)
        lost = (False, True, False)
        success = (True, True, True)
        grid = {0: {"copy": frozen, "c_s4": frozen, "c_s6": lost},
                1: {"copy": success, "c_s4": lost, "c_s6": success},
                2: {"copy": frozen, "c_s4": lost, "c_s6": lost},
                3: {"copy": lost, "c_s4": success, "c_s6": lost}}
        r = depth.changes(grid, ["c"])
        self.assertEqual((r["fixed"], r["regressed"]), (1, 1))
        self.assertEqual((r["first_lost6"], r["recovered6"], r["persistent"]), (1, 1, 1))
        self.assertEqual(r["already_incomplete_at_four"], 1)
        self.assertEqual(r["already_incomplete_at_copy6"], 2)
        self.assertEqual((r["lost4"], r["lost6"], r["affected_directions"]), (2, 2, 3))

    def test_malformed_direction_rows_rejected(self):
        row = dict(direction="a", fit="copy", destination="set0", full=0, target=0, kept=1,
                   row0=0, row1=4, row2=4, row3=4)
        with self.assertRaises(ValueError):
            depth.directions([row], 1)
        with self.assertRaises(ValueError):
            depth.directions([row, row], 1)
        with self.assertRaises(ValueError):
            depth.directions([dict(row, full=1)], 1)

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"),
                         "Optional tensor packages")
    def test_six_steps_after_json_reload(self):
        import torch
        from experiments.relay_distillation import allocation_native as optimizer, six_native as runner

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
            continuous = runner.train(host, examples, None, 6)
            for checkpoints in ((1, 6), (1, 4, 6)):
                parent, steps = None, []
                for stop in checkpoints:
                    steps += runner.train(host, examples, parent, stop)
                    parent = json.loads(json.dumps(steps[-1]))
                self.assertEqual(steps, continuous)
