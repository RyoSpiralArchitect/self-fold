"""Reversal, retention, report scoring and complementary witnesses on controlled inputs."""

from itertools import product
import unittest

from experiments.relay_distillation import role_sources_panel as p, role_sources_reports as reports
from experiments.relay_distillation import role_sources_units as u, role_sources_score_b as scoring


def votes(rows, j, *, defaults=(0, 1), damage=()):
    pairs = []
    for d in (0, 1):
        donor = []
        for k, order in product(range(4), p.ORDERS):
            answer = (defaults[d] if k == j else rows[k]) ^ order ^ int(k in damage)
            donor.append([float(1-answer), float(answer), u.LABELS[answer]])
        pairs.append(donor)
    return pairs


class Decisions(unittest.TestCase):
    def test_one_target_tie_or_one_protected_error_fails(self):
        for mask in (3, 5, 6, 9, 10, 12):
            rows = [(mask >> k) & 1 for k in range(4)]
            for i, j in p.MOVES:
                data = votes(rows, j)
                first = u.score(data, rows, j, i)
                self.assertTrue(first.complete and first.restored and first.remaining)
                self.assertEqual((first.target_hits, first.protected_hits, first.greedy_hits), (4, 12, 16))
                data[1][2*j+1][0:2] = [1., 1.]
                tied = u.score(data, rows, j, i)
                self.assertFalse(tied.complete)
                self.assertEqual((tied.target_hits, tied.ties, tied.greedy_hits), (3, 1, 16))
                broken = u.score(votes(rows, j, damage=[i]), rows, j, i)
                self.assertTrue(broken.target and broken.remaining and not broken.restored)
                self.assertFalse(broken.complete)

    def test_exact_patterns(self):
        rows = [1, 1, 0, 0]
        self.assertEqual([u.score(votes(rows, 1, defaults=pair), rows, 1).pattern()
                          for pair in ((0, 1), (1, 0), (1, 1), (0, 0))],
                         ["owner", "inverse", "unchanged", "opposite_initial"])

    def test_aggregate_can_hide_lost_support(self):
        keys = [(f"topic-{word}-03", c, 0) for word in u.NOUNS for c in p.ORDERS]
        rows = [0, 1, 1, 0]
        correct = u.score(votes(rows, 1), rows, 1)
        missed = u.score(votes(rows, 1, defaults=(0, 0)), rows, 1)
        base = dict.fromkeys(keys, missed)
        joint = dict.fromkeys(keys, correct)
        self.assertTrue(u.gate(joint, base, base, keys)["passed"])
        self.assertEqual(u.three_way(joint, base, base, keys)["100"], len(keys))
        narrow = {k: (correct if u.noun(k) == u.NOUNS[0] else missed) for k in keys}
        gate = u.gate(narrow, base, base, keys)
        self.assertTrue(gate["groups"]["all"]["passed"])
        self.assertFalse(gate["passed"])
        joint[keys[0]] = u.score(votes(rows, 1, damage=[3]), rows, 1)
        self.assertFalse(u.gate(joint, base, base, keys)["passed"])

    def test_crossed_pair_requires_both_tables(self):
        twins = {(f"topic-hammers-{mask:02}", c, 0): (f"topic-hammers-{15-mask:02}", c, 0)
                 for mask, c in product((3, 12), p.ORDERS)}
        valid = {k[:2]: True for k in twins}
        rows = [1, 1, 0, 0]
        success = u.score(votes(rows, 0), rows, 0)
        failure = u.score(votes(rows, 0, defaults=(0, 0)), rows, 0)
        joint, cross = dict.fromkeys(twins, success), dict.fromkeys(twins, success)
        single = dict.fromkeys(twins, failure)

        def outcome():
            return scoring.witness(joint, cross, single, single, single, valid, twins)
        self.assertEqual(outcome()["crossed_both_orders"], 1)
        cross[next(iter(twins))] = failure
        self.assertEqual(outcome()["crossed_both_orders"], 0)
        self.assertEqual(outcome()["crossed"]["total"], 1)
        valid["topic-hammers-12", 1] = False
        self.assertEqual(outcome()["crossed"]["total"], 0)
        self.assertEqual(outcome()["joint_only"]["total"], 3)

    def test_canonical_rows_and_extra_content(self):
        case = p.read(p.HERE / "reed/candidates.json")["cases"][0]
        text = p.rows_only(case)
        self.assertTrue(reports.exact_rows(text + "\n", case))
        self.assertFalse(reports.exact_rows(text + "\n\n", case))
        self.assertFalse(reports.exact_rows(case["text"], case))
        self.assertFalse(reports.exact_rows(text.upper(), case))
        parsed = reports.fields(case["text"], case["options"])
        self.assertEqual(parsed["default"], case["donor"])
        self.assertEqual([parsed[w] for w in p.WORLDS], case["rows"])
        self.assertIsNone(reports.fields(case["text"]+"\n"+case["text"], case["options"])["default"])

    def test_eligibility_from_physical_actions(self):
        intact, eligible = u.qualification(u.r.banks())
        self.assertEqual((len(eligible), sum(k[1] for k in eligible)), (114, 114))
        self.assertEqual(len(intact), 768)
        self.assertEqual(sum(r.complete for r in intact.values()), 109)
