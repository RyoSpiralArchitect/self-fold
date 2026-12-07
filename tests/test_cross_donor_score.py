from copy import deepcopy
import unittest

from experiments.relay_distillation.cross_donor_score import check_sham, classify_target, summarize


class CrossDonorScoreTests(unittest.TestCase):
    def test_crossing_uses_physical_identity_for_each_donor_and_order(self):
        for original in (0, 1):
            self.assertEqual(classify_target(((0, 0), (1, 1)), original), "edit_default")
            self.assertEqual(classify_target(((1, 1), (0, 0)), original), "query_default")
            self.assertEqual(classify_target(((original, original),) * 2, original), "both_initial_action")
            other = 1 - original
            self.assertEqual(classify_target(((other, other),) * 2, original), "both_other_action")
            self.assertEqual(classify_target(((1, 0), (1, 1)), original), "answer_order_split")
            self.assertEqual(classify_target(((1, 0), (None, 1)), original), "target_tie")

    def test_retention_must_hold_within_each_pair(self):
        units = [dict(category="edit_default", retained=False, untouched_hits=11),
                 dict(category="query_default", retained=True, untouched_hits=12)]
        result = summarize(units)
        self.assertEqual(result["by_target"]["edit_default"], 1)
        self.assertEqual(result["by_target_with_retention"]["edit_default"], 0)
        self.assertEqual(result["by_target_with_retention"]["query_default"], 1)
        self.assertEqual(result["untouched_hits"], 23)

    def test_changed_logits_or_greedy_fail_even_if_ab_decision_is_identical(self):
        route = dict(updated_sha256={}, physical={}, next_position={},
                     judgments=[dict(op="set0", row=0, order=0, a=2., b=1., margin=1., greedy=7)])
        check_sham(route, route, "test")
        for field in ("a", "b", "greedy"):
            changed = deepcopy(route)
            changed["judgments"][0][field] += 1
            with self.assertRaisesRegex(ValueError, "Sham native decisions differ"):
                check_sham(changed, route, "test")
