"""The out-of-panel checks must fail for shortcuts and preserve the original support."""
from copy import deepcopy
from itertools import product
import unittest

from experiments.relay_distillation import role_sources_panel as p, role_sources_units as u
from experiments.relay_distillation import row_order_crossing as design, row_order_fresh as f
from experiments.relay_distillation import row_order_panel as q, row_order_test_scores as scoring


def perfect_writing(banks):
    return {case["id"]: dict(reports={
        key: dict(text=q.visible(case, case["mask"], shift), stop="eos")
        for key, (_, shift) in f.arms(case).items()}) for bank in banks.values() for case in bank["cases"]}


def vote(mask, donor, j):
    data = []
    for row, order in product(q.SHIFTS, p.ORDERS):
        index = donor if row == j else (mask >> row) & 1
        data.append([(-1.)**(index ^ order), 0., u.LABELS[index ^ order]])
    return dict(votes=data)


def fixture(banks):
    """Synthetic unit-test votes only. The prefix supplies rows, the edit supplies the default."""
    data = {}
    for bank in banks.values():
        for case in bank["cases"]:
            data[case["id"]] = edits = {}
            m, d = case["mask"], case["donor"]
            for j, op in enumerate(p.OPS):
                own, other = vote(m, d, j), vote(15-m, d, j)
                pure = vote(m, 0, None)
                edits[op] = {key: (vote(0, d, j) if key == "hidden" else pure if key in design.TEXT
                                   else own if key.endswith(".own") else other) for key in design.READS}
    return data


class FreshReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.banks = f.panels()
        cls.writer = perfect_writing(cls.banks)
        cls.first = cls.banks["reed"]["cases"][0]

    def test_equal_coverage(self):
        for panel in self.banks.values():
            for noun in panel["nouns"]:
                for names in f.PAIR_NAMES:
                    entries = [c for c in panel["cases"] if c["menu"] == noun and c["pair"] == names]
                    self.assertEqual(len(entries), 24)
                    self.assertEqual({(x["mask"], x["donor"], x["clause"]) for x in entries},
                                     set(product(q.MASKS, p.ORDERS, p.ORDERS)))
        self.assertEqual(sum(len(x["reports"]) for x in self.writer.values()), 3456)
        self.assertEqual(design.cost(self.banks, self.writer)["nominal_judgments"], 589824)

    def test_no_repair_or_use_of_labels(self):
        self.assertEqual(design.reset("c\nb\na\nd"), "d\nc\nb\na")
        self.assertEqual(design.reset("bad\nx\nx\ny"), "y\nbad\nx\nx")
        for text in ("", "abc", "x\nx", "x\ny\nz\nw\n"):
            self.assertEqual(design.reset(text), text)
        changes = deepcopy(self.writer)
        changes[self.first["id"]]["reports"]["next"]["text"] = "broken"
        story, quartets, aux = scoring.writing(self.banks, changes)
        self.assertEqual((len(quartets), len(aux)), (288, 192))
        self.assertEqual(story["quartets"]["paired"]["loss"], 1)
        self.assertFalse(story["primary"]["passed"])
        self.assertEqual(design.materials(self.first, changes)["reset.own"], "broken")

    def test_own_opposite_and_isolation(self):
        ts = design.materials(self.first, self.writer)
        aliases = design.representatives(ts)
        self.assertEqual(len(set(aliases.values())), 7)
        self.assertEqual(aliases["original.own"], aliases["reset.own"])
        self.assertNotEqual(aliases["original.own"], aliases["original.opposite"])
        self.assertNotEqual(aliases["original.own"], aliases["original.text"])
        self.assertNotEqual(aliases["next.own"], aliases["original.own"])
        self.assertEqual(ts["supplied.opposite"], p.rows_only(self.first, True))
        self.assertEqual(ts["reset.own"], p.rows_only(self.first))
        del ts["next.own"]
        with self.assertRaises(ValueError):
            design.representatives(ts)

    def test_both_origins_and_failure_of_isolated_controls(self):
        views = fixture(self.banks)
        views[self.first["id"]]["set0"]["hidden"] = views[self.first["id"]]["set0"]["original.own"]
        views[self.first["partner_id"]]["set0"]["hidden"] = views[self.first["partner_id"]]["set0"]["original.own"]
        _, quartets, _ = scoring.writing(self.banks, self.writer)
        cases, scores, _ = scoring.collect(self.banks, views)
        paired = scoring.paired_outcomes(cases, scores, quartets, views)
        report = scoring.aggregate(paired)
        self.assertEqual(report["all"]["original"], 1151)
        self.assertEqual(report["both_clauses"]["original"], 575)
        self.assertEqual(report["all"]["supplied_aligned"], 1152)
        self.assertFalse(scoring.route_comparison(paired, scores)["next"]["passed"])
        self.assertFalse(scoring.adjective_screen(report)["passed"])
        self.assertFalse(scoring.predict(paired)["passed"])
        self.assertIsNone(scoring.predict(paired)["checks"]["all"]["passed"])
        # One malformed quartet loses four commands, even when the downstream votes are perfect.
        quartets[-1]["next"] = False
        edited = scoring.aggregate(scoring.paired_outcomes(cases, scores, quartets, views))
        self.assertEqual((edited["all"]["next"], edited["all"]["reset"]), (1147, 1147))
