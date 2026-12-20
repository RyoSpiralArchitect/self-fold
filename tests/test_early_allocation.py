"""Regression tests for the choice boundary, update budget and paired comparisons."""

from fractions import Fraction as F
import importlib.util
import json
import unittest

from experiments.relay_distillation import allocation_choice as c, allocation_evidence as e
from experiments.relay_distillation import allocation_panel as p, allocation_score as s


def votes(physical):
    return [{"row": r, "order": o, "a": float(physical[r] == o), "b": float(physical[r] != o)}
            for r in range(4) for o in range(2)]


def fits():
    return [p.fit_id(pool, seed) for seed in p.SEEDS for pool in p.POOLS]


def choices(winner):
    return c.choose({k: int(not k.startswith(winner + "_")) for k in fits()}, 1)


class AllocationTrial(unittest.TestCase):
    def test_registered_language(self):
        labels = []
        for b, bank in p.candidates().items():
            self.assertEqual(p.read(p.HERE / b / "candidates.json"), bank)
            self.assertEqual(len(bank["cases"]), 96)
            labels.extend(group[0].split()[-1] for group in bank["menus"])
        self.assertEqual(len(set(labels)), 108)
        self.assertEqual(tuple(map(len, p.PANELS.values())), (15, 6, 6))

    def test_relations_and_blind_spot(self):
        a = c.actions(votes([0, 0, 1, 1]))
        b = c.actions(votes([1, 0, 1, 1]))
        self.assertFalse(c.violation(0, [a, b]))
        self.assertFalse(c.violation(0, [b, a]))  # both defaults could be reversed
        self.assertTrue(c.violation(1, [a, b]))
        self.assertTrue(c.violation(0, [a, a]))
        self.assertTrue(c.violation(0, [(-1, -1) + a[2:], b]))
        self.assertTrue(c.violation(0, [a[:-1] + (0,), b]))

    def test_partial_or_nonfinite(self):
        cells = votes([0]*4)
        with self.assertRaises(ValueError):
            c.actions(cells[:-1])
        with self.assertRaises(ValueError):
            c.actions(cells + [cells[0]])
        cells[0]["a"] = float("nan")
        with self.assertRaises(ValueError):
            c.actions(cells)

    def test_inspection_ignores_gold_and_order_of_donors(self):
        def raw(d, invert):
            values = votes([d, 0, 1, 1])
            for q in values:
                q["gold"] = "A" if invert else "B"
            cells = {c.checkpoint(k, 1): {"judgments": values} for k in fits()}
            cells["copy"] = {}
            return dict(id=f"foo-d{d ^ invert}", bank="brook1", menu_order=0, recipient_op="set1",
                        source_op="set0", cells=cells)
        expected = {("foo", "set1", "set0"): "brook1"}
        views = [list(c.project([raw(0, i), raw(1, i)], expected, 1)) for i in (0, 1)]
        self.assertEqual(views[0], views[1])
        self.assertEqual(c.select(views[0])["directions"], 1)
        with self.assertRaises(ValueError):
            list(c.project([raw(0, 0)], expected, 1))
        with self.assertRaises(ValueError):
            list(c.project([raw(0, 0), raw(1, 0)], expected, 4))
        with self.assertRaises(ValueError):
            list(c.project([raw(0, 0), raw(1, 0)], {next(iter(expected)): "field1"}, 1))

    def test_ties_and_missing_candidates(self):
        counts = {k: 1 for k in fits()}
        draws = c.choose(counts, 2)
        for seed in p.SEEDS:
            self.assertEqual(draws[str(seed)]["tied"], c.tie_order(seed))
            self.assertEqual(draws[str(seed)]["winner"], c.tie_order(seed)[0])
        del counts[fits()[3]]
        with self.assertRaises(ValueError):
            c.choose(counts, 2)

    def test_spend_once_then_finish(self):
        batch = fits()
        a = e.schedule("first", batch)
        first = {k: [dict(step=1)] for k in a}
        chosen = choices("pine")
        b = e.schedule("spend", batch, first, chosen)
        second = {k: [dict(step=2)] for k in b}
        d = e.schedule("finish", batch, first, chosen, second)
        self.assertEqual(set(b), {k for k in batch if k.startswith("pine_")})
        self.assertEqual([sum(e.budget(*x)["updates"] for x in group.values())
                          for group in (a, b, d)], [24, 8, 64])
        self.assertEqual(sum(e.budget(*x)["copy_parity_choices"] for group in (a, b, d)
                             for x in group.values()), 4608)
        second.pop(next(iter(second)))
        with self.assertRaises(ValueError):
            e.schedule("finish", batch, first, chosen, second)

    def test_strict_primary_terms(self):
        ok = dict(full=1, table=F(1, 100000), target=0, losses=0)
        self.assertTrue(s.passes_gate(ok))
        for metric, v in zip(s.METRICS, (0, 0, -1, 1)):
            self.assertFalse(s.passes_gate(dict(ok, **{metric: v})))

    def test_identical_pool_winners_fail_frequency_control(self):
        data = {}
        for step in (2, 4):
            for k in fits():
                n = 1 + step + int(k.startswith("birch_"))
                data[c.checkpoint(k, step)] = dict(full=n, table=F(n, 12), target=n, losses=0)
        out = s.compare(data, choices("birch"), choices("birch"))
        self.assertTrue(out["contrasts"]["early2-blind2"]["criterion"])
        self.assertFalse(out["primary"]["budget4"])
        self.assertTrue(out["contrasts"]["late4-blind4"]["criterion"])
        self.assertFalse(out["primary"]["budget12"])
        self.assertEqual(out["means"]["mix4"], out["means"]["late4"])
        self.assertEqual(out["contrasts"]["early2-blind2"]["mean"]["full"], F(2, 3))

    def test_macro_and_new_loss(self):
        def direction(table, copied, kept):
            def cell(ok):
                return dict(category="source" if ok else "other", new_address_hits=4,
                            restored_old_address_hits=4 if ok else 3, other_two_hits=8)
            return dict(table=table, arms={"copy": cell(copied), "fit": cell(kept)})
        moves = [direction("a", True, False), direction("a", False, False),
                 direction("b", True, True)]
        self.assertEqual(s.metric(moves, "fit"), dict(full=1, target=3, table=F(1, 2), losses=1))


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch required for optimizer replay")
class Resume(unittest.TestCase):
    def test_adam_checkpoint_roundtrip(self):
        import torch
        from experiments.relay_distillation.allocation_native import resume, step_record

        def run(cuts):
            trace = []
            for n in range(1, 5):
                if n == 1 or n in cuts:
                    x, adam = resume("cpu", json.loads(json.dumps(trace[-1])) if trace else None)
                adam.zero_grad(set_to_none=True)
                x.grad = (torch.arange(336).view_as(x).float() - n*50) / 337
                norm = x.grad.norm().item()
                adam.step()
                trace.append(step_record(x, adam, 1., norm))
            return trace
        self.assertEqual(run({2, 3}), run({2}))
        self.assertEqual(run(set()), run({2, 3}))


if __name__ == "__main__":
    unittest.main()
