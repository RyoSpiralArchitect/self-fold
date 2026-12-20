import unittest

from experiments.relay_distillation.word_transfer_score import (
    OPS, coverage, endpoint_panel, margins, summarize_group,
)


class WordTransferScoringTests(unittest.TestCase):
    def test_one_missed_choice_excludes_an_endpoint_in_both_directions(self):
        pair = (("table", 1, 0), [{"id": "d0"}, {"id": "d1"}])
        decoded = {(rid, 0): {op: dict(addressed_hits=2, other_hits=6) for op in OPS} for rid in ("d0", "d1")}
        decoded["d1", 0]["set2"]["other_hits"] = 5
        endpoints, units = endpoint_panel([pair], decoded)
        self.assertEqual([e["eligible"] for e in endpoints], [True, True, False, True])
        self.assertEqual({(u["recipient_op"], u["source_op"]) for u in units},
                         {("set1", "set0"), ("set1", "set3"), ("set0", "set3"), ("set3", "set0")})
        counts = coverage(endpoints, units)
        self.assertEqual(counts["overall"]["candidate_directions"], 9)
        self.assertEqual(counts["overall"]["qualified_directions"], 4)
        self.assertEqual(counts["by_destination"]["set2"]["qualified_directions"], 0)
        self.assertEqual(counts["by_destination"]["set2"]["candidate_directions"], 3)

    def test_oriented_native_margin_uses_changed_donor_and_display_order(self):
        pair = [{"judgments": [dict(row=i, order=j, margin=i + 1 + 10*donor)
                               for i in range(4) for j in range(2)]} for donor in (0, 1)]
        self.assertEqual(margins(pair, [0, 1, 0, 1], 0, 3),
                         {"old_row": [11, -11], "new_row": [4, -4]})

    def test_empty_destination_preserves_denominators(self):
        g = summarize_group([])
        self.assertEqual(g["arms"]["address_default"]["n"], 0)
        delta = g["paired"]["address2_to_address_row"]["new_row_oriented_logit_delta"]
        self.assertEqual(delta["judgments"], 0)
        self.assertIsNone(delta["mean"])


if __name__ == "__main__":
    unittest.main()
