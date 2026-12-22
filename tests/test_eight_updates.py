"""Synthetic tests for the eight-update prospective comparison."""

from fractions import Fraction as Q
import importlib.util
import unittest
from unittest.mock import patch

from experiments.relay_distillation import allocation_choice as selector, six_panel as prev
from experiments.relay_distillation import eight_evidence as e, eight_panel as p, eight_score as s


def grid():
    return [p.fit_id(pool, seed) for seed in p.SEEDS for pool in p.POOLS]


def choices():
    # The first seed prefers pine. All the others prefer cedar.
    return selector.choose({p.fit_id(pool, seed): int(pool != ("pine" if seed == p.SEEDS[0] else "cedar"))
                            for seed in p.SEEDS for pool in p.POOLS}, 1)


def toy(focus=8, damage=0):
    ch = choices()
    result = {}
    for model in grid():
        win = any(r["fit"] == model for r in ch.values())
        for step in (4, 6, 8):
            n = (9 if win else 3) if step == 6 else focus
            loss = damage if step == 6 and win else 0
            result[selector.checkpoint(model, step)] = dict(
                full=n, table=Q(n, 12), target=n+loss, losses=loss)
    return result


class EightUpdates(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"),
                         "Optional tensor packages")
    def test_signed_copy_scoped_even_on_failure(self):
        from experiments.relay_distillation import eight_native as native

        def verify(_):
            self.assertIs(native.edit_learning_native.patch, native.unit_copy.exact_patch)
            self.assertIs(native.allocation_native.patch, native.unit_copy.exact_patch)
            raise RuntimeError("interruption")

        with patch.object(native, "run_checked", verify):
            with self.assertRaisesRegex(RuntimeError, "interruption"):
                native.run(None)
        self.assertIs(native.allocation_native.patch, native.unit_copy.ORIGINAL)
        self.assertIs(native.edit_learning_native.patch, native.unit_copy.ORIGINAL)

    def test_partitions_and_model_coordinates(self):
        self.assertEqual(p.POOLS, prev.POOLS)
        self.assertEqual(p.SEEDS, prev.SEEDS)
        self.assertEqual(p.STAGES, ("intake", "screen", "first", "inspect", "look1",
                                    "spend", "finish", "test", "evaluate"))
        self.assertEqual(e.LOOK, {"look1": 1})
        nouns = set()
        for block, bank in p.candidates().items():
            self.assertEqual(p.read(p.HERE / block / "candidates.json"), bank)
            self.assertEqual(len(bank["cases"]), 96)
            nouns.update(c["menu"] for c in bank["cases"])
        self.assertEqual(len(nouns), 108)
        self.assertFalse(nouns & {c["menu"] for b in prev.candidates().values() for c in b["cases"]})

    def test_budget_and_continuation(self):
        first = {k: [{"step": 1}] for k in grid()}
        plan = e.schedule("spend", grid(), first, choices())
        self.assertEqual(set(plan), {r["fit"] for r in choices().values()})
        spent = {k: [{"step": t} for t in (2, 3, 4, 5, 6)] for k in plan}
        last = e.schedule("finish", grid(), first, choices(), spent)
        self.assertEqual([len(x) for x in (first, plan, last)], [24, 8, 24])
        totals = []
        for batch in (e.schedule("first", grid()), plan, last):
            totals.append(sum(e.budget(start, stop)["updates"] for start, stop in batch.values()))
        self.assertEqual(totals, [24, 40, 128])
        for k, (start, stop) in last.items():
            self.assertIs(start, (spent.get(k) or first[k])[-1])
            self.assertEqual(stop, 8)
        with self.assertRaises(ValueError):
            e.budget(None, 9)
        with self.assertRaises(ValueError):
            e.schedule("finish", grid(), first, choices(), {})
        spent[next(iter(plan))].pop()
        with self.assertRaises(ValueError):
            e.schedule("finish", grid(), first, choices(), spent)

    def test_no_cross_seed_or_reselection(self):
        first = {k: [{"step": 1}] for k in grid()}
        ch = choices()
        ch[str(p.SEEDS[0])] = ch[str(p.SEEDS[1])]
        with self.assertRaises(ValueError):
            e.schedule("spend", grid(), first, ch)
        with self.assertRaises(ValueError):
            s.compare(toy(), ch)
        with self.assertRaises(ValueError):
            e.gains("look4")

    def test_secondary_checkpoints_never_rescue_a_loss(self):
        win = s.compare(toy(), choices())
        self.assertTrue(win["primary"]["joint"])
        self.assertEqual(win["means"]["blind6"]["full"], 5)
        self.assertEqual(win["means"]["mix6"]["full"], Q(9) - 6*Q(14, 64))
        self.assertEqual(win["means"]["tie6"]["full"], 9)
        self.assertEqual(win["means"]["blind8"]["full"], 8)
        loss = s.compare(toy(10), choices())
        self.assertEqual(loss["primary"]["against_focus"], "concentration")
        self.assertFalse(loss["primary"]["joint"])
        self.assertEqual(s.compare(toy(9), choices())["primary"]["against_focus"], "tie")
        cost = s.compare(toy(8, 1), choices())
        self.assertEqual(cost["primary"]["against_focus"], "tradeoff")
        self.assertFalse(cost["primary"]["joint"])

    def test_ties_and_reweighted_pool_mix(self):
        ch = selector.choose(dict.fromkeys(grid(), 0), 1)
        result = s.compare(toy(), ch)
        for k in ("tie6", "tie_mix6"):
            self.assertEqual(result["means"][k], result["means"]["blind6"])
        self.assertFalse(result["primary"]["joint"])
        two = list(s.policies(choices(), p.SEEDS[:2]))
        self.assertEqual(two[1][1]["mix6"][1], {"pine": Q(1, 2), "cedar": Q(1, 2), "birch": 0})
        sub = s.compare(toy(), choices(), p.SEEDS[1:])
        self.assertFalse(sub["primary"]["joint"])  # same pool in every draw
        self.assertEqual(sub["means"]["mix6"], sub["means"]["tie6"])

    def test_uniform_minima_are_the_primary_comparison(self):
        tied = selector.choose(dict.fromkeys(grid(), 0), 1)
        result = s.compare(toy(), tied)
        self.assertNotEqual(result["means"]["selected6"], result["means"]["tie6"])
        self.assertEqual(result["means"]["tie_mix6"], result["means"]["blind6"])
        self.assertFalse(result["primary"]["joint"])
        self.assertEqual(set(result["primary"]["controls"]), {"blind6", "tie_mix6", "blind8"})
        tied[str(p.SEEDS[0])]["tied"].pop()
        with self.assertRaises(ValueError):
            s.compare(toy(), tied)

    def test_primary_uses_half_of_each_tied_minimum(self):
        ch = selector.choose({p.fit_id(pool, seed): int(pool == "pine")
                              for seed in p.SEEDS for pool in p.POOLS}, 1)
        result = s.compare(toy(), ch)
        self.assertEqual(result["means"]["tie6"]["full"], Q(45, 8))
        self.assertEqual(result["means"]["tie_mix6"], result["means"]["tie6"])
        self.assertFalse(result["primary"]["joint"])
        self.assertEqual(result["primary"]["against_focus"], "concentration")

    def test_retention_can_fail_twice_in_one_direction(self):
        unit = dict(id="case", source_op="edit2", arms={
            "copy": dict(restored_old_address_hits=4, other_two_hits=8, new_address_hits=0),
            "fit": dict(restored_old_address_hits=3, other_two_hits=7, new_address_hits=1)},
            row_hits={"fit": [3, 3, 1, 4]})
        self.assertEqual(s.events([unit], ["fit"]), [
            dict(direction="case", fit="fit", failed=[0, 1], destination=False)])
        unit["arms"]["copy"]["other_two_hits"] = 7
        self.assertFalse(s.events([unit], ["fit"]))
