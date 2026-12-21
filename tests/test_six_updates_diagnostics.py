"""Confirm assignment bounds and retention accounting without accessing model outputs."""

from fractions import Fraction as Q
import importlib.util
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments.relay_distillation import six_score
from provenance.six_updates_20261222 import bounds, depth


class Diagnostics(unittest.TestCase):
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
