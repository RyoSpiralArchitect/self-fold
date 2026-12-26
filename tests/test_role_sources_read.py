"""Exercise every report route with a tiny synthetic cache. No model or network."""

from types import SimpleNamespace
import unittest

import torch

from experiments.kv_midpoint_20261202.kv_host import KVHost, FullSnapshot
from experiments.relay_distillation import role_sources_native as native, role_sources_panel as p
from experiments.relay_distillation import role_sources_read as run, role_sources_routes as routes
from experiments.relay_distillation import role_sources_views as v
from experiments.relay_distillation.report_cut_timing import suffix


class Tiny:
    width = 384
    relay = list(range(8))
    tokenizer = SimpleNamespace(bos_token_id=1)
    _save = staticmethod(KVHost._save)

    def __init__(self):
        self.reference = self
        self.reads = []

    @staticmethod
    def _ids(text):
        return list(text.encode())

    def _forward(self, state, sequences, start, relay_tail):
        assert len(sequences) == 1 and not relay_tail
        old = torch.empty(1, 1, 0, 1) if state is None else state.layers[0][0]
        added = torch.tensor(sequences[0]).float().view(1, 1, -1, 1)
        assert state is None or state.next_pos == start
        slope = torch.arange(old.numel()).float()
        values = added.cumsum(2) + (slope * old.flatten()).sum().remainder(251) + start
        array = torch.cat((old, values), dim=2)
        return None, ((array, -array),)

    def read(self, state, prompts):
        assert type(state) is FullSnapshot and state.next_pos == 414
        self.reads.append((state, prompts))
        x = float(state.layers[0][0].sum())
        return torch.tensor([[x, -x]] * 8), torch.arange(8)


def prepare(case, grid):
    host = Tiny()
    reports = {}
    for paired in grid.values():
        for other in paired.values():
            reports[other["id"]] = dict(reports={
                "P4": {"text": p.rows_only(other)}, "P6": {"text": other["text"]},
                "Z4": {"text": ""}, "Z6": {"text": "invalid output\n"},
            })
    texts = routes.texts(case, grid, reports)
    full = native.capture(host, texts["P"])
    reports[case["id"]]["states"] = dict(P=native.identity(full), Z=native.identity(suffix(full, 8)))
    return SimpleNamespace(host=host, written=reports, signature="run",
                           ids={op: [i + 1] * 22 for i, op in enumerate(p.OPS)}), texts


class NativeReads(unittest.TestCase):
    def test_interventions_and_cut(self):
        grid = p.tables(p.read(p.HERE / "reed/candidates.json"))
        case = next(iter(grid.values()))[1, 1]
        env, texts = prepare(case, grid)
        row = run.examine(env, case, texts)
        self.assertEqual(len(env.host.reads), len(routes.ROUTES) * 4)
        self.assertEqual(len(routes.ROUTES), 42)
        endpoints = {op: dict(physical=row["captures"]["P"]["physical"]+22,
                              state_sha256=item["rejoined_sha256"]) for op, item in row["edits"].items()}
        routes.verify_record(row, case, texts, env.written[case["id"]], endpoints, "run")
        states = {name: pair[0] for name, pair in zip(routes.ROUTES, env.host.reads)}
        self.assertTrue(all(questions == v.prompt_list(case) for _, questions in env.host.reads))
        for mode in routes.FOUR:
            for ending in ("late", "cross", "yoke"):
                self.assertEqual(suffix(states[mode + "." + ending], 30).sha256(), states["P.none"].sha256())
            for ending in ("split", "split_cross"):
                self.assertEqual(suffix(states[mode + "." + ending], 30).sha256(), states["role.none"].sha256())
            self.assertEqual(suffix(states[mode + ".last8"], 8).sha256(), states["P.end8"].sha256())
        self.assertEqual(texts["Z4"], "")
        self.assertNotEqual(texts["P4"], texts["P4.twin"])
        self.assertNotIn("default", texts["P4"])
        self.assertNotIn("applies at", texts["role"])
        self.assertEqual(states["P6.late"].sha256(), states["intact"].sha256())
        self.assertEqual(states["P6.pre"].sha256(), states["intact"].sha256())
        self.assertEqual(states["P6.cut"].sha256(), states["L"].sha256())
        self.assertNotEqual(states["S4.late"].sha256(), states["S4.text"].sha256())
        row["edits"]["set3"]["cells"]["L"]["votes"][0][0] += 1
        with self.assertRaises(ValueError):
            routes.verify_record(row, case, texts, env.written[case["id"]], endpoints, "run")

    def test_answer_order_and_tie(self):
        self.assertEqual(v.answers([[1., 0., 0], [1., 0., 0], [0., 0., 0], [2., 3., 0]] * 2),
                         (0, 1, None, 0) * 2)
        with self.assertRaises(ValueError):
            v.answers([[float("nan"), 1., 0]] * 8)
