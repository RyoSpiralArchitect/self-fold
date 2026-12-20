import unittest

from experiments.relay_distillation.address_token_score import (
    compare_arms,
    signed_outcomes,
    summarize_arm,
)


class AddressTokenTests(unittest.TestCase):
    def test_discriminating_donor_depends_on_the_original_row(self):
        rows = [0, 1, 1, 0]
        votes = [
            [[d if r == 1 else original] * 2 for r, original in enumerate(rows)]
            for d in (0, 1)
        ]
        votes[0][1][0] = None
        result = signed_outcomes(rows, 0, 1, votes)
        self.assertEqual(result["old_row"], {"source": 2, "recipient": 0, "ties": 0})
        self.assertEqual(result["new_row"], {"source": 1, "recipient": 0, "ties": 1})
        self.assertEqual(result["other_two_hits"], 8)
        self.assertEqual(summarize_arm([result])["strict_16"]["source"], 0)

    def test_pair_gains_and_losses_keep_unit_identity(self):
        rows = [0, 1, 1, 0]

        def model(edit):
            votes = [
                [[d if r == edit else original] * 2 for r, original in enumerate(rows)]
                for d in (0, 1)
            ]
            return signed_outcomes(rows, 0, 1, votes)

        old, new = model(0), model(1)
        units = [
            dict(arms=dict(a=a, b=b))
            for a, b in [(new, old), (old, new), (old, new), (new, new)]
        ]
        pairs = compare_arms(units, "a", "b")
        self.assertEqual(pairs["source_16"], dict(both=1, gained=2, lost=1, neither=0))
        self.assertEqual(pairs["unaffected_two_8"]["both"], 4)
