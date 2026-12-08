import unittest

from experiments.relay_distillation.instruction_word_score import MASKS, arm_totals, score_votes


class InstructionWordScoreTests(unittest.TestCase):
    def test_discriminating_orders_are_not_pooled_into_a_full_transfer(self):
        initial = [0, 1, 1, 0]
        votes = [[[donor if row == 1 else val] * 2 for row, val in enumerate(initial)]
                 for donor in (0, 1)]
        votes[0][1] = [0, None]
        unit = {"arms": {arm: score_votes(initial, 0, 1, votes) for arm in MASKS}}
        score = arm_totals([unit])["address_row"]
        self.assertEqual(score["answer_order"]["new_row"],
                         [{"source": 1, "recipient": 0, "tie": 0}, {"source": 0, "recipient": 0, "tie": 1}])
        self.assertEqual(score["old_address_4"], 1)
        self.assertEqual(score["new_address_4"], 0)
        self.assertEqual(score["strict_16"]["source"], 0)
