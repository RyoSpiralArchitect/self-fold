import unittest

from experiments.relay_distillation.edit_tail_score import paired_score, summarize


def behavior(rows, edits):
    return [[[donor if row in edits else value] * 2 for row, value in enumerate(rows)] for donor in range(2)]


class EditTailTests(unittest.TestCase):
    def test_both_donors_distinguish_source_recipient_initial_and_two_edits(self):
        for rows in ([0, 1, 0, 1], [1, 1, 0, 0]):
            for edits, category in (
                ([1], "source"),
                ([0], "recipient"),
                ([], "initial"),
                ([0, 1], "both_edits"),
            ):
                v = paired_score(rows, 0, 1, behavior(rows, edits))
                self.assertEqual((v["category"], v["diagnostic_category"]), (category, category))
                self.assertEqual(v["other_two_hits"], 8)
                self.assertEqual(v["diagnostic_source_hits"] + v["diagnostic_recipient_hits"], 4)

    def test_collateral_error_blocks_full_transfer(self):
        rows = [1, 0, 1, 0]
        votes = behavior(rows, [1])
        votes[0][2][1] = 0
        v = paired_score(rows, 0, 1, votes)
        self.assertEqual((v["category"], v["diagnostic_category"]), ("other", "source"))
        s = summarize([v])
        self.assertEqual((s["new_address_4"], s["other_three_12"], s["strict_16"]["source"]), (1, 0, 0))

    def test_order_disagreement_or_tie_never_counts_as_reversal(self):
        rows = [0, 0, 1, 1]
        for answer in (0, None):
            votes = behavior(rows, [1])
            votes[1][1][0] = answer
            v = paired_score(rows, 0, 1, votes)
            self.assertEqual((v["category"], v["diagnostic_category"]), ("other", "other"))
            self.assertEqual(v["diagnostic_ties"], int(answer is None))


if __name__ == "__main__":
    unittest.main()
