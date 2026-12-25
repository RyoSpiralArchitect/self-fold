"""Regressions for reciprocal weighting, registered strata, replay and support."""

from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
import importlib.util
import io
from itertools import product
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments.relay_distillation import reciprocal_loss_evidence as e
from experiments.relay_distillation import reciprocal_loss_panel as p
from experiments.relay_distillation import reciprocal_loss_score as s


def make(start, uniform, paired, rows=(1, 3), panel="cove"):
    def counts(a, j):
        return s.FULL if a == "1" else "4"*j+"3"+"4"*(3-j)

    return tuple(s.Move(panel, "fit", f"table:0:set{i}:set{j}", "table", 1, i, j,
                        s.FULL, counts(start[z], j), *(counts(a[z], j) for a in (uniform, paired)*2))
                 for z, (i, j) in enumerate((rows, rows[::-1])))


def sample():
    return [make("10", "01", "11"), make("11", "11", "11", (0, 2))]


class ReturnLoss(unittest.TestCase):
    def test_inputs_locked_without_evaluation(self):
        self.assertEqual(p.specifications(), p.read(p.HERE / "selection.json"))
        self.assertEqual(len(e.selection()), 24)
        for batch in e.selection().values():
            e.check_order(batch)
        self.assertRaises(ValueError, e.check_order, [f"case{i:02}:set0:set1" for i in range(12)])
        self.assertEqual(len(p.candidates()), 24)
        for block, bank in p.candidates().items():
            self.assertEqual(bank, p.read(p.HERE / block / "candidates.json"))
        self.assertEqual(len(p.legacy_ids()), 32)
        self.assertEqual(len(p.legacy_cases()["pairs"]), 107)
        for path in e.bindings("uniform"):
            self.assertNotIn("legacy_cases", path)
            self.assertNotIn("/evaluate/", path)
            self.assertNotIn("/reef", path)
            self.assertNotIn("/cove", path)
            self.assertNotIn("/vale", path)

    def test_normalization_and_ties(self):
        loss = [4., 2., 1., 7., 3., 3.]*2
        w = e.multipliers("paired", loss)
        self.assertEqual(w, [1.5, .5, .5, 1.5, 1., 1.]*2)
        self.assertEqual(e.multipliers("uniform", loss), [1.]*12)
        self.assertEqual(sum(a*b for a, b in zip(loss, w)), .5*sum(loss)+sum(max(x, y)
                         for x, y in zip(loss[::2], loss[1::2])))
        for bad in (loss[:11], [0.]*13, [float("nan")]*12, [-1.]*12):
            self.assertRaises(ValueError, e.multipliers, "paired", bad)
        self.assertRaises(ValueError, e.multipliers, "other", loss)

    def test_all_transitions(self):
        for bits in product(("00", "01", "10", "11"), repeat=3):
            pair = make(*bits)
            for label, end in zip(("uniform8", "paired8"), bits[1:]):
                v = s.tally([pair], label)
                self.assertEqual(v["transitions"][bits[0]][end], 1)
                self.assertEqual(v["both"], end == "11")
                self.assertEqual(v["directions"], end.count("1"))
                self.assertEqual(v["destinations"], end.count("1"))
                self.assertEqual(v["new_losses"], 0)
                self.assertEqual(v["correct"], 30+end.count("1"))
                self.assertEqual(v["both_lost"], bits[0] == "11" and end != "11")
                if bits[0].count("1") == 1:
                    self.assertEqual(v["original_lost"], end[bits[0].index("1")] == "0")
                    self.assertEqual(v["repairs"], end[bits[0].index("0")] == "1")
                    self.assertEqual(v["one"]["reverse_only"], end.count("1") == 1 and bits[0] != end)
                else:
                    self.assertEqual(sum(v["one"].values()), 0)

    def test_reverse_and_preservation_checks(self):
        data = sample()
        gates = s.compare(data)["step8"]
        self.assertTrue(gates["paired"]["joint"])
        self.assertFalse(gates["uniform"]["joint"])
        self.assertTrue(s.compare([make("01", "11", "10"), data[1]])["step8"]["uniform"]["joint"])
        self.assertFalse(s.compare([*data, make("01", "11", "00")])["step8"]["paired"]["learn_keep"])
        trade = [*data, make("10", "01", "10"), make("01", "10", "01")]
        self.assertFalse(s.compare(trade)["step8"]["paired"]["learn_keep"])
        one, other = data
        broken = other[0]._replace(paired8="3344")
        score = s.compare([one, (broken, other[1])])
        self.assertTrue(score["step8"]["paired"]["learn_keep"])
        self.assertFalse(score["step8"]["paired"]["preserve"])
        self.assertEqual(score["counts"]["paired8"]["new_losses"], 1)
        self.assertFalse(broken.protects("paired8"))
        self.assertTrue(one[0].protects("uniform8"))
        self.assertEqual(s.tally([(broken._replace(copy="2444"), other[1])], "paired8")["new_losses"], 0)

    def test_missing_denominators_and_no_historical_pooling(self):
        pairs = sample()
        self.assertIsNone(s.compare(pairs[:1])["step8"]["paired"]["joint"])
        self.assertIsNone(s.compare(pairs[1:])["step8"]["paired"]["learn_keep"])
        self.assertRaises(ValueError, s.primary, {"cove": pairs})
        self.assertRaises(ValueError, s.primary, {"cove": pairs, "reef": [make("01", "10", "11", panel="legacy")]})
        self.assertIsNone(s.primary({"cove": pairs, "reef": []})["verdict"]["paired"]["joint"])
        good = s.primary({"cove": pairs, "reef": [make("01", "10", "11", panel="reef")]})
        self.assertTrue(all(good["verdict"]["paired"].values()))
        self.assertFalse(good["verdict"]["uniform"]["joint"])
        self.assertEqual(good["pooled"]["counts"]["start"]["pairs"], 3)

    def test_no_matching_between_clause_orders(self):
        unit = dict(id="t-c1-d0:0:set1:set3", table="t", clause=1, block="c", options=("a", "b"),
                    recipient_op="set1", source_op="set3")
        reverse = dict(unit, id="t-c1-d0:0:set3:set1", recipient_op="set3", source_op="set1", clause=0)
        for bad in ([unit], [unit, unit], [unit, reverse]):
            self.assertRaises(ValueError, s.make_pairs, "cove", bad)

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"),
                         "Optional tensor packages")
    def test_gradient_reconstruction_and_resume(self):
        import torch
        from experiments.relay_distillation import reciprocal_loss_native as native

        # A tiny differentiable substitute for the frozen endpoint. The examples
        # retain all 24 donors in their actual archived order and real teacher signs.
        host = SimpleNamespace(reference=SimpleNamespace(device="cpu"), read=lambda state, _: (state, None))
        units, _, cells = p.collect(p.ACQUISITION)
        batch = next(iter(e.selection().values()))
        selected = e.scoring.inputs_for_fit("toy", batch, {e.identify(u): u for u in units})
        gen = torch.Generator().manual_seed(121)
        examples = []
        for u in selected:
            for rid in u["donor_ids"]:
                targets = cells[(rid, u["menu_order"]), u["source_op"]]["judgments"]
                signs = torch.tensor([1. if q["a"] > q["b"] else -1. for q in targets])
                x = torch.randn((16, 336), generator=gen) / 24
                logits = (x @ torch.ones(336)).view(8, 2)
                examples.append((x, None, None, [{"text": ""}]*8, signs, torch.ones(8), logits))

        with ExitStack() as stack, redirect_stdout(io.StringIO()):
            for module in (native.edit_learning_native, native.allocation_native):
                stack.enter_context(patch.object(module, "patch", lambda x, _, g, idx: (x @ g.flatten()).view(8, 2)))
                stack.enter_context(patch.object(module, "answer_logits", lambda h, x, prompts: x))
                stack.enter_context(patch.object(module, "as_cpu", lambda x: x))
            control = native.allocation_native.train(host, examples, None, 8)
            equal, items = native.train(host, examples, None, 8, "uniform", selected)
            self.assertEqual(equal, control)
            rest, _ = native.train(host, examples, equal[1], 8, "uniform", selected)
            self.assertEqual(rest, equal[2:])
            continuation, more = native.train(host, examples, equal[1], 8, "paired", selected)
            self.assertNotEqual(continuation[0]["grad"], equal[2]["grad"])
            for arm, terms, trace in (("uniform", items, equal), ("paired", more, continuation)):
                for rec, step in zip(terms, trace, strict=True):
                    e.verify_parts(rec, step, selected, cells, arm)
            for field in ("sign", "mean", "weight", "gradient", "id"):
                bad = deepcopy(more[0])
                d = bad["donors"][0]
                if field == "sign":
                    d["signs"][0] *= -1
                if field == "weight":
                    bad["weights"][0] = 1.0
                if field == "mean":
                    d["mean"] += .3
                if field == "gradient":
                    d["grad"] = bad["donors"][1]["grad"]
                if field == "id":
                    d["donor"] += "x"
                self.assertRaises(ValueError, e.verify_parts, bad, continuation[0], selected, cells, "paired")


if __name__ == "__main__":
    unittest.main()
