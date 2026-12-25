"""Check the sealed matched design, tie handling and time-specific outcomes."""

from fractions import Fraction as Q
import importlib.util
import unittest
from unittest.mock import patch

from experiments.relay_distillation import within_choice as selector, timing_panel as prev
from experiments.relay_distillation import within_evidence as e, within_panel as p, within_score as s


def grid():
    return [p.fit_id(pool, seed) for seed in p.SEEDS for pool in p.SIDES]


def choices():
    # The first seed prefers right. All the others prefer left.
    return selector.choose({p.fit_id(pool, seed): int(pool != ("right" if seed == p.SEEDS[0] else "left"))
                            for seed in p.SEEDS for pool in p.SIDES}, 1)


def toy(focus=8, damage=0):
    ch = choices()
    result = {}
    for model in grid():
        win = any(r["fit"] == model for r in ch.values())
        for step in e.READ_STEPS:
            n = (9 if win else 3) if step == 6 else focus
            loss = damage if step == 6 and win else 0
            result[selector.checkpoint(model, step)] = dict(
                full=n, table=Q(n, 12), target=n+loss, losses=loss)
    return result


class WithinPool(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"),
                         "Optional tensor packages")
    def test_signed_copy_scoped_even_on_failure(self):
        from experiments.relay_distillation import within_native as native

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
        self.assertEqual(set(p.SIDES), {'left', 'right'})
        self.assertEqual(len(p.SEEDS), 12)
        self.assertEqual(p.STAGES, ("first", "inspect", "look1", "second", "look2",
                                    "spend", "finish", "test", "evaluate"))
        self.assertEqual(e.LOOK, {"look1": 1, "look2": 2})
        nouns = set()
        for block, bank in p.candidates().items():
            self.assertEqual(p.read(p.HERE / block / "candidates.json"), bank)
            self.assertEqual(len(bank["cases"]), 96)
            nouns.update(c["menu"] for c in bank["cases"])
        self.assertEqual(len(nouns), 96)
        self.assertFalse(nouns & {c["menu"] for b in prev.candidates().values() for c in b["cases"]})

    def test_budget_and_continuation(self):
        first = {k: [{"step": 1}] for k in grid()}
        second = {k: [{"step": 2}] for k in grid()}
        plan = e.schedule("spend", grid(), first, second, choices())
        self.assertEqual(set(plan), {r["fit"] for r in choices().values()})
        spent = {k: [{"step": t} for t in (3, 4, 5, 6)] for k in plan}
        last = e.schedule("finish", grid(), first, second, choices(), spent)
        self.assertEqual([len(x) for x in (first, plan, last)], [24, 12, 24])
        totals = []
        for batch in (e.schedule("first", grid()), e.schedule("second", grid(), first), plan, last):
            totals.append(sum(e.budget(start, stop)["updates"] for start, stop in batch.values()))
        self.assertEqual(totals, [24, 24, 48, 96])
        for k, (start, stop) in last.items():
            self.assertIs(start, (spent.get(k) or second[k])[-1])
            self.assertEqual(stop, 8)
        with self.assertRaises(ValueError):
            e.budget(None, 9)
        with self.assertRaises(ValueError):
            e.schedule("finish", grid(), first, second, choices(), {})
        spent[next(iter(plan))].pop()
        with self.assertRaises(ValueError):
            e.schedule("finish", grid(), first, second, choices(), spent)

    def test_no_cross_seed_or_reselection(self):
        first = {k: [{"step": 1}] for k in grid()}
        second = {k: [{"step": 2}] for k in grid()}
        ch = choices()
        ch[str(p.SEEDS[0])] = ch[str(p.SEEDS[1])]
        with self.assertRaises(ValueError):
            e.schedule("spend", grid(), first, second, ch)
        with self.assertRaises(ValueError):
            s.compare(toy(), choices(), ch)
        with self.assertRaises(ValueError):
            e.gains("look4")

    def test_fixed_comparison_and_tradeoffs(self):
        early = selector.choose(dict.fromkeys(grid(), 0), 1)
        win = s.compare(toy(), early, choices())
        self.assertTrue(win["primary"]["joint"])
        self.assertEqual(win["means"]["blind6"]["full"], 6)
        self.assertEqual(win["means"]["mix2_6"]["full"], Q(9) - 6*Q(22, 144))
        self.assertEqual(win["means"]["late6"]["full"], 9)
        self.assertEqual(win["means"]["blind8"]["full"], 8)
        self.assertEqual(win["growth"]["late6-early6"]["mean"]["full"], 3)
        loss = s.compare(toy(10), early, choices())
        self.assertEqual(loss["primary"]["against_focus"], "concentration")
        self.assertFalse(loss["primary"]["joint"])
        self.assertEqual(s.compare(toy(9), early, choices())["primary"]["against_focus"], "tie")
        cost = s.compare(toy(8, 1), early, choices())
        self.assertEqual(cost["primary"]["against_focus"], "tradeoff")
        self.assertFalse(cost["primary"]["joint"])

    def test_current_lead_does_not_imply_later_learning(self):
        data = toy()
        early = selector.choose(dict.fromkeys(grid(), 0), 1)
        for k in grid():
            data[selector.checkpoint(k, 2)] = data[selector.checkpoint(k, 6)]
        result = s.compare(data, early, choices())
        self.assertTrue(result["primary"]["joint"])
        self.assertEqual(result["growth"]["late6-early6"]["mean"]["full"], 0)
        self.assertFalse(s.compare(data, choices(), choices())["primary"]["joint"])

    def test_ties_and_reweighted_pool_mix(self):
        ch = selector.choose(dict.fromkeys(grid(), 0), 1)
        result = s.compare(toy(), choices(), ch)
        for k in ("late6", "mix2_6"):
            self.assertEqual(result["means"][k], result["means"]["blind6"])
        self.assertFalse(result["primary"]["joint"])
        two = list(s.policies(ch, choices(), p.SEEDS[:2]))
        self.assertEqual(two[1][1]["mix2_6"][1], {"right": Q(1, 2), "left": Q(1, 2)})
        sub = s.compare(toy(), ch, choices(), p.SEEDS[1:])
        self.assertFalse(sub["primary"]["joint"])
        self.assertEqual(sub["means"]["mix2_6"], sub["means"]["late6"])
        self.assertEqual(set(result["primary"]["controls"]), {"early6", "left6", "right6", "blind6", "blind8"})
        ch[str(p.SEEDS[0])]["tied"].pop()
        with self.assertRaises(ValueError):
            s.compare(toy(), choices(), ch)

    def test_look_uses_just_its_own_step_and_no_copy_answers(self):
        def fake(stage):
            t = {"first": 1, "second": 2}[stage]
            return {k: [{"step": t, "gain": [t]}] for k in grid()}

        with patch.object(e, "checked", side_effect=fake) as read:
            self.assertEqual(set(e.gains("look2")), {"copy", *(selector.checkpoint(k, 2) for k in grid())})
            read.assert_called_once_with("second")
        questions = [{"row": r, "order": o, "a": 1-o, "b": o, "correct": "A"}
                     for r in range(4) for o in range(2)]
        cells = {selector.checkpoint(k, 2): {"judgments": questions} for k in grid()}
        records = [{"id": f"case-d{d}", "bank": "glen1", "menu_order": 0, "cells": {**cells, "copy": None},
                    "recipient_op": "edit1", "source_op": "edit0"} for d in (0, 1)]
        expected = {("case", "edit1", "edit0"): "glen1"}
        anonymous = list(selector.project(records, expected, 2))
        self.assertEqual(anonymous, [(0, {k: [(0,)*8]*2 for k in grid()})])
        with self.assertRaises(ValueError):
            list(selector.project(records, expected, 1))
        for q in questions:
            q["correct"] = "B"
        self.assertEqual(list(selector.project(records, expected, 2)), anonymous)
        self.assertEqual(selector.select(anonymous)["choices"], selector.choose(dict.fromkeys(grid(), 1), 1))

    def test_retention_can_fail_twice_in_one_direction(self):
        unit = dict(id="case", source_op="edit2", arms={
            "copy": dict(restored_old_address_hits=4, other_two_hits=8, new_address_hits=0),
            "fit": dict(restored_old_address_hits=3, other_two_hits=7, new_address_hits=1)},
            row_hits={"fit": [3, 3, 1, 4]})
        self.assertEqual(s.events([unit], ["fit"]), [
            dict(direction="case", fit="fit", failed=[0, 1], destination=False)])
        unit["arms"]["copy"]["other_two_hits"] = 7
        self.assertFalse(s.events([unit], ["fit"]))

    def test_draw_contract_and_no_field_dependency(self):
        plan = p.build_selection()
        self.assertEqual(p.read(p.HERE / "selection.json"), plan)
        self.assertEqual(len(plan["draws"]), 12)
        self.assertEqual(len(set(map(tuple, plan["fits"].values()))), 24)
        self.assertEqual(set(grid()), e.selection().keys())
        self.assertEqual(len(e.jobs("first")), 24)
        self.assertFalse(any("/vale" in k or "/glen" in k or "/evaluate/" in k
                             for k in e.bindings("first")))
        from collections import Counter
        for n, draw in plan["draws"].items():
            menus = set()
            exposure = []
            for side in p.SIDES:
                batch = plan["fits"][p.fit_id(side, int(n))]
                self.assertEqual(len(batch), 12)
                names = {k.split("-")[2] for k in batch}
                self.assertEqual(len(names), 6)
                self.assertFalse(menus & names)
                menus |= names
                self.assertTrue(names <= {word for s in prev.NOUNS[draw["pool"]] for word in s.split()})
                exposure.append(Counter(k.split("-", 3)[-1] for k in batch))
                for row in batch:
                    key, m, a, b = row.split(":")
                    self.assertIn(f"{key}:{m}:{b}:{a}", batch)
            self.assertEqual(*exposure)
        with self.assertRaises(ValueError):
            e.measurements("look2")

    def test_deny_shared_nouns_and_mismatched_exposure(self):
        info = next(iter(p.build_selection()["draws"].values()))
        data = p.read(prev.HERE / "selection.json")["signals"][info["pool"]]
        cases = {c["id"]: c for block in prev.POOLS[info["pool"]] for c in prev.candidates()[block]["cases"]}
        groups = prev.last.reciprocal.pairs(data)
        with self.assertRaisesRegex(ValueError, "Reused noun"):
            p.verify_draw(info["template"], dict.fromkeys(p.SIDES, info["slots"]["left"]), groups, cases)
        with self.assertRaisesRegex(ValueError, "exposure"):
            p.verify_draw("BBB", info["slots"], groups, cases)
        with self.assertRaisesRegex(ValueError, "packing"):
            p.pack(1, "AAA", {p.TYPES["A"]: [("a", "b")]}, {"a": "x", "b": "y"})

    def test_side_bias_cannot_pass(self):
        ch = selector.choose({k: int("right" in k) for k in grid()}, 1)
        result = s.compare(toy(), choices(), ch)
        self.assertEqual(result["means"]["late6"], result["means"]["left6"])
        self.assertFalse(result["primary"]["controls"]["left6"])
        self.assertFalse(result["primary"]["joint"])

    def test_paired_repairs_and_spoilage_are_separate(self):
        def unit(left, right, base=1):
            def arm(status):
                return {"category": "source" if status == 1 else "error",
                        "restored_old_address_hits": 4 if status >= 0 else 3, "other_two_hits": 8}
            data = {"copy": arm(base)}
            for side, states in zip(p.SIDES, (left, right)):
                for step, value in zip((2, 6), states):
                    data[selector.checkpoint(p.fit_id(side, p.SEEDS[0]), step)] = arm(value)
            return {"arms": data}
        stats = s.transitions([unit((0, 1), (0, 0)), unit((1, -1), (1, 1)),
                               unit((1, 1), (0, -1), -1)], p.SEEDS[0])
        for r in stats.values():
            self.assertEqual([r[k] for k in ("both_failed", "both_passed", "separate", "risk")], [1, 1, 1, 2])
        self.assertEqual([stats["left"][k] for k in ("repaired", "spoiled", "fresh", "gain")], [1, 1, 1, 0])
        self.assertEqual([stats["right"][k] for k in ("repaired", "spoiled", "fresh", "gain")], [0, 0, 0, 0])

    def test_forecast_requires_more_than_fixing_mistakes(self):
        def unit(left, right):
            def arm(status):
                return {"category": "source" if status == 1 else "error",
                        "new_address_hits": int(status != 0)*4,
                        "restored_old_address_hits": 4 if status >= 0 else 3, "other_two_hits": 8}
            data = {"copy": arm(1)}
            for side, states in zip(p.SIDES, (left, right)):
                for seed in p.SEEDS:
                    for step, value in zip(e.READ_STEPS, states):
                        data[selector.checkpoint(p.fit_id(side, seed), step)] = arm(value)
            return {"table": "same", "arms": data}

        tied = selector.choose(dict.fromkeys(grid(), 0), 1)
        left = selector.choose({k: int("right" in k) for k in grid()}, 1)
        failed = unit([0, 0, 1, 1], [0, 0, 0, 1])
        safe = unit([1]*4, [1]*4)
        loss = unit([1, 1, -1, 1], [1]*4)
        for units, verdict in [([failed], None), ([failed, safe], True),
                               ([failed, failed, loss], False)]:
            summary = {k: s.metric(units, k) for k in units[0]["arms"]}
            result = s.compare(summary, tied, left)
            forecast = s.future(units, tied, left, result)
            self.assertIs(forecast["matched_forecast"], verdict)
            self.assertGreater(forecast["totals"]["late6"]["gain"], forecast["totals"]["blind6"]["gain"])
