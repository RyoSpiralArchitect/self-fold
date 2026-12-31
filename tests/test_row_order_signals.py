"""An address is different from a position. A donor contrast is different from confidence."""
import unittest
from itertools import product

from experiments.relay_distillation import role_sources_panel as p, role_sources_units as u
from experiments.relay_distillation import row_order_panel as q, row_order_signals as signals
from experiments.relay_distillation import row_order_reader_scores as reader
from experiments.relay_distillation.active_edit_panel import read


def example(m, d, j, bias=0.0, fail=None):
    results = []
    for row, order in product(q.SHIFTS, p.ORDERS):
        goal = d if row == j else (m >> row) & 1
        score = 2. * (-1)**goal + (bias if row == j else 0.)
        score *= (-1)**order
        if fail == (row, order):
            score = 0.
        results.append([score, 0., u.LABELS[goal ^ order]])
    return results


class DonorDiagnostic(unittest.TestCase):
    def test_isolate_owner_from_common_answer_prior(self):
        for bias in (0., 1., 5.):
            both = {(m, d): example(m, d, 0, bias) for m, d in product((3, 12), p.ORDERS)}
            data = signals.summarize(both, 0)
            self.assertEqual((data["gap"], data["floor"], data["low_bias"]),
                             (2., 2.-bias, -bias))
            self.assertEqual(data["preserve"], 2.)
        del both[12, 0]
        with self.assertRaises(ValueError):
            signals.summarize(both, 0)

    def test_within_group_direction_and_ties(self):
        rows = [dict(score=z, word=w, strong=v) for z, w, v in
                [(1, "oak", True), (2, "oak", False), (1, "oak", False), (4, "fir", True)]]
        grouped = signals.rank(rows, "score", ["word"])
        self.assertEqual(grouped["concordance"], .25)
        self.assertEqual(grouped["with_contrast"], 1)
        self.assertGreater(signals.rank(rows, "score")["concordance"], .5)
        self.assertIsNone(signals.rank(rows[:1], "score")["concordance"])

    def test_paired_assignments_and_positions(self):
        case = dict(mask=3, menu="example")
        outcomes = {}
        for m, k in product(q.MASKS, q.SHIFTS):
            fail = (2, 0) if reader.kind(3, m, 2) == "touch" else None
            ballots = [example(m, d, 2, fail=fail) for d in p.ORDERS]
            outcomes[m, k] = u.score(ballots, reader.rows(m), 2)
        key = "test", 0, 2
        report, rows = reader.describe({key: case}, {key: outcomes})
        self.assertEqual((len(rows), sum(row["complete"] for row in rows)), (24, 16))
        self.assertEqual(report["paired"]["avoid_to_touch"]["all"]["target"]["loss"], 8)
        self.assertEqual(report["by_type"]["touch"]["slot.2"]["protected"], 2)
        self.assertEqual(report["by_type"]["touch"]["slot.0"]["ties"], 4)
        self.assertEqual(report["by_type"]["touch"]["all"]["greedy_complete"], 8)

    def test_historical_counts_include_failures(self):
        history = read(q.HERE/"history.json")
        self.assertEqual(history["overall"], dict(n=384, aligned=137, common=172, both=46,
                                                 strong=27, written=2, top=24))
        self.assertEqual(sum(v["n"] for v in history["groups"]["starts_changed_four"].values()), 384)
        self.assertEqual(history["groups"]["starts_changed_four"]["0"]["strong"], 12)
        self.assertEqual(history["groups"]["starts_changed_four"]["3"]["n"], 4)
        self.assertEqual(history["older"]["default"]["last"]["qualified_pairs"], 361)
