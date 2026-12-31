"""Only the manipulated position should carry an imposed synthetic position cost."""

import unittest
from itertools import product

from experiments.relay_distillation import stored_start_panel as s, stored_start_summary as summary
from experiments.relay_distillation import stored_start_effects as effects
from provenance.stored_start_20261227 import reuse


def controlled(condition):
    """Populate only fields used to test the contrast machinery. No study measurements."""
    keys = s.cohorts()
    grid = {}
    for start, r in product(range(4), repeat=2):
        data = grid["written", start, r] = {}
        for key in keys:
            noun = key.split("-")[2]
            j = int(key[-1])
            visible = s.q.rotation(r).index(j)
            stored = s.q.rotation(start).index(j)
            failure = {"visible": visible == 0, "stored": stored == 0, "address": j == 2,
                       "matching": r == start}[condition]
            data[key] = dict(key=key, s=start, r=r, noun=noun, mask=int(key.split("-")[3]),
                             clause=int(key[-4]), names="xy", visible_slot=visible, source_slot=stored, j=j,
                             any_follow=int(failure), follow_events=255 if failure else 0, target=int(not failure),
                             kept=1, passed=int(not failure))
    return grid


class Checks(unittest.TestCase):
    def test_selects_strength_under_both_orientations(self):
        inverse = "11110000"*2
        fail = "00001111"+"00001110"
        def inspect(k):
            return inverse if k == 1 else fail
        self.assertEqual(reuse.choose(2, inspect), (1, 2, True))
        self.assertEqual(reuse.choose(0, inspect), (1, 3, True))
        self.assertEqual(reuse.choose(3, inspect), (1, 4, True))
        self.assertEqual(reuse.choose(0, lambda k: "?"*16), (0, 4, False))
        self.assertEqual(reuse.other_key("unit-c0-j3", 0, 3), "unit-c1-j3")

    def test_other_clause_decides(self):
        grid = {}
        for r in range(4):
            grid["written", 0, r] = {f"x-c{c}-j3": dict(
                noun="w", mask=5, names="a b", clause=c, j=3, s=0,
                choices="00001111"*2 if r == c else "00000000"*2) for c in (0, 1)}
        first, second = reuse.pick_orders(grid, 0)
        self.assertEqual((first["r"], second["r"]), (1, 0))
        self.assertEqual((first["queries"], second["queries"]), (48, 16))

    def test_discordance_is_per_bit(self):
        old = dict(target=1, kept_own_cells=2, follow_events=0b10111010)
        new = dict(target=0, kept_own_cells=1, follow_events=0b11110000)
        contrast = summary.compare([(old, new)], fields=tuple(old))
        self.assertEqual(contrast["kept_own_cells"]["loss"], 1)
        self.assertEqual(contrast["kept_own_cells"]["gain"], 1)
        self.assertEqual(contrast["target"]["net"], -1)
        self.assertEqual(contrast["follow_events"], dict(n=8, old=5, new=4, both=3, gain=1, loss=2, net=-1, neither=2))

    def test_known_signal_and_nulls(self):
        for cause in effects.EFFECTS:
            grid = controlled(cause)
            for estimate in effects.EFFECTS:
                edges = effects.edges(grid, "written", estimate)
                comparisons = summary.compare(edges, fields=("follow_events", "passed", "kept"))
                follow = comparisons["follow_events"]
                self.assertEqual(follow["n"], 1152*12*8)
                self.assertEqual(follow["net"], follow["n"] if cause == estimate else 0)
                self.assertEqual(comparisons["kept"]["loss"], 0)
                self.assertEqual(comparisons["passed"]["net"], -follow["net"]//8)
        stats = effects.grouped(effects.edges(grid, "written", "matching"), "matching")
        self.assertTrue(effects.position_check(stats)["shared"])
        self.assertEqual(stats["omit.laptops"]["follow_events"]["n"], 1152*12*7)

    def test_focal_rule_names_the_original_first_address(self):
        grid = controlled("visible")
        defaults = dict.fromkeys((*summary.FLAGS, *summary.SPECIAL), 0)
        for k, items in grid.items():
            for name in items:
                items[name] = {**defaults, **items[name]}
        result = summary.operational(grid)
        self.assertTrue(result["preceding"]["passed"])
        self.assertEqual(result["preceding"]["all_pairs"]["all"]["passed"]["gain"], 288)
        self.assertEqual(result["preceding"]["cohorts"]["own"]["target"]["gain"], 42)
        self.assertFalse(result["match"]["passed"])
