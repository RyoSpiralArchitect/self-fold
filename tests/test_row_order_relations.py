"""Audit reuse across exchanged reports, visible-only controls and serial position tests."""
from itertools import product
import unittest

from experiments.relay_distillation import row_order_panel as q, row_order_fresh as f
from experiments.relay_distillation import role_sources_panel as p, role_sources_units as u
from experiments.relay_distillation.role_sources_routes import complementary
from provenance.row_order_20261226 import compatibility, cross_order, decompose, first_name, selection_scores, serial


class RelationTests(unittest.TestCase):
    def test_separate_order_ceilings(self):
        def task(columns):
            return dict.fromkeys(compatibility.FIELDS, columns)

        for cols in product(({0}, {1}, {0, 1}, set()), repeat=4):
            grid = task([cols[:2], cols[2:]])
            counts = compatibility.classify(grid)
            possibilities = [p for p in product((0, 1), repeat=4)
                             if all(k in cell for k, cell in zip(p, cols, strict=True))]
            self.assertEqual(counts["individually"], bool(possibilities))
            self.assertEqual(counts["identical"], any(a == b and x == y for a, b, x, y in possibilities))
            self.assertEqual(counts["uniform"], any(len(set(p)) == 1 for p in possibilities))
            self.assertEqual(counts["original"], (0, 0, 0, 0) in possibilities)
            self.assertEqual(compatibility.best([grid], range(2)), counts["identical"])

        a = task([[{0}, {0}], [{1}, {1}]])
        b = task([[{1}, {1}], [{0}, {0}]])
        self.assertEqual(compatibility.best([a, b, a], range(2)), 2)
        self.assertEqual(compatibility.classify(compatibility.combine([a, b]))["individually"], 0)

    def test_order_can_protect_each_outcome_separately_and_fail_together(self):
        grid = {"complete": [[{0}, {1}], [{0}, {0}]],
                "protected": [[{0}, {0, 1}], [{0}, {0}]],
                "target": [[{0, 1}, {1}], [{0}, {0}]]}
        self.assertEqual(compatibility.classify(grid)["blocked_joint"], 1)
        grid["target"] = grid["complete"]
        self.assertEqual(compatibility.classify(grid)["blocked_target"], 1)

    def test_orders_can_follow_visible_words_without_the_original(self):
        for a in q.MASKS:
            for mode in ("fixed0", "fixed1", "visible", "reverse_visible"):
                self.assertEqual(len({cross_order.shift(mode, b, a) for b in q.MASKS}), 1)
            for mode in ("rotate_exchange", "rotate_own"):
                self.assertNotEqual(cross_order.shift(mode, a, a), cross_order.shift(mode, 15-a, a))

    def test_serial_transform_preserves_names_but_may_change_every_address(self):
        for a, k in product(q.MASKS, q.SHIFTS):
            b = serial.move_names(a, k)
            self.assertEqual([a >> h & 1 for h in q.DISPLAY], [b >> h & 1 for h in q.rotation(k)])
            if k == 1:
                self.assertEqual((b ^ a).bit_count(), 4 if a in (6, 9) else 2)

    def test_two_agreements_pair_complements_for_every_order(self):
        for a, k in product(q.MASKS, q.SHIFTS):
            b = serial.move_names(a, k)
            self.assertEqual(first_name.agreements(a, b, k), [True] * 4)
            self.assertEqual(first_name.agreements(a, 15-b, k), [False] * 4)
            pairs = [m for m in (3, 5, 6) if m not in (b, 15-b)]
            self.assertEqual(len(pairs), 2)
            for m in pairs:
                agree = first_name.agreements(a, m, k)
                self.assertEqual(sum(agree), 2)
                self.assertEqual(first_name.agreements(a, 15-m, k), [not flag for flag in agree])
        for a in (3, 5, 10, 12):
            b = a if a in (5, 10) else 15-a
            self.assertEqual(first_name.agreements(a, b, 1), [True, False, True, False])

    def test_decompose_no_double_count(self):
        rows = [dict(Q0=a, Q1=b, S0=c, S1=d) for a, b, c, d in product((False, True), repeat=4)]
        self.assertEqual(decompose.counts(rows)["gained"],
                         {"write_sufficient": 1, "display_sufficient": 1, "both_needed": 1})

    def test_visible_producer_chooses_report(self):
        case = f.case_for("laptops", "red blue", 3, 0, 0)
        data, picks = {}, {}
        for d in (0, 1):
            rid = f'{case["table"]}-c0-d{d}'
            other = f'{complementary(case)}-c0-d{d}'
            picks[rid], picks[other] = {"cue": 0}, {"cue": 1}

            def ballot(mask):
                votes = []
                for i, o in product(q.SHIFTS, p.ORDERS):
                    name = d if i == 0 else (mask >> i) & 1
                    votes.append([(-1.)**(name ^ o), 0., u.LABELS[name ^ o]])
                return dict(votes=votes)

            data[rid] = {"set0": {"original.own": ballot(3), "original.text": ballot(3),
                         "hidden": ballot(0), "reset.opposite": ballot(12), "original.opposite": ballot(3)}}
        correct = selection_scores.read_route(case, 0, "cue", data, picks)
        self.assertTrue(correct["opposite"].complete and correct["own"].complete)
        picks[other]["cue"] = 0
        changed = selection_scores.read_route(case, 0, "cue", data, picks)
        self.assertTrue(changed["own"].complete and changed["opposite"].target)
        self.assertFalse(changed["opposite"].complete)
