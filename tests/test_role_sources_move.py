"""Falsify the factor crossing and byte-preservation invariants with known tiny caches."""

import unittest
from types import SimpleNamespace

import torch

from experiments.kv_midpoint_20261202.kv_host import FullSnapshot
from experiments.relay_distillation import role_sources_cross as cross, role_sources_move as run
from experiments.relay_distillation import role_sources_panel as p, role_sources_views as v


def state(value, width=30, next_position=414):
    tensor = torch.full((1, 1, width, 2), value, dtype=torch.bfloat16)
    return FullSnapshot(((tensor, -tensor),), next_position)


class TinyReader:
    def __init__(self):
        self.reads = []

    def read(self, cache, prompts):
        self.reads.append((cache, prompts))
        marker = float(cache.layers[0][0][..., 0, 0].item())
        return torch.tensor([[marker, 0.]] * 8), torch.arange(8)


class CrossedMoves(unittest.TestCase):
    def test_patch_zero_and_untouched(self):
        own, incoming = state(4), state(2)
        incoming.layers[0][0][..., 12, 0] = -0.0
        gain = torch.tensor([[[1., 0., 2., 0.5], [1., 1., 1., 1.]]])
        result = run.patches(own, incoming, gain)
        for arm in result.values():
            self.assertTrue(torch.signbit(arm.layers[0][0][..., 12, 0]).item())
            self.assertEqual(arm.layers[0][0][..., 13, 0].item(), 4)
        self.assertEqual(result["four"].layers[0][0][0, 0, cross.SLOTS, 1].tolist(), [2., 4., 0., 3.])
        self.assertEqual(result["copy"].layers[0][0][0, 0, cross.SLOTS, 1].tolist(), [2.] * 4)
        result["four"].layers[0][0][..., 13, 1] = 0
        with self.assertRaises(ValueError):
            run.check_learned(own, incoming, result["four"], gain)

    def test_absolute_donors_and_visible_prefix(self):
        grid = next(iter(p.tables(p.read(p.HERE / "reed/candidates.json")).values()))
        full = {k: state(20+n, 20 if k in cross.FULL else 14, 392)
                for n, k in enumerate(cross.REPORTS)}
        tails = {k: {op: state(4*n+i) for i, op in enumerate(p.OPS)} for n, k in enumerate(cross.EDITS)}
        header = dict(updates={k: {op: run.native.identity(t) for op, t in states.items()}
                               for k, states in tails.items()})
        env = SimpleNamespace(host=TinyReader(), gain=torch.full((1, 2, 4), 2.), signature="test")
        name, prompts = grid[0, 0]["table"], v.prompt_list(grid[0, 0])
        result = run.examine(env, name, 0, 3, full, tails, header, prompts)
        cross.verify_move(result, "test", name, 0, 3, header)
        self.assertEqual(len(env.host.reads), 186)
        self.assertTrue(all(qs == prompts for _, qs in env.host.reads))
        self.assertEqual(cross.COUNTS["judgments"], 186 * 8 * 12 * 96)
        choice = result["moves"]["c1d0-c0d1"]["arms"]["copy"]
        self.assertEqual(choice["answers"]["c0d0"][0][0], 20)
        self.assertEqual(choice["answers"]["c1d1"][0][0], 23)
        self.assertNotIn("rows", choice["answers"])
        evidence = result["moves"]["c1d0-c1d1"]["arms"]["four"]
        self.assertEqual(evidence["answers"]["bare"][0][0], 8)
        self.assertEqual(evidence["answers"]["opposite_rows"][0][0], 25)
        del evidence["answers"]["rows"]
        with self.assertRaises(ValueError):
            cross.verify_move(result, "test", name, 0, 3, header)

    def test_historical_pair(self):
        self.assertEqual(len(cross.control()), 2)
        self.assertEqual(cross.settings()["absolute_positions"], [396, 398, 399, 403])
