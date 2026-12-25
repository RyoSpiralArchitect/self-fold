"""Guard against interpreting the recipient's gold label as the transfer goal."""

from pathlib import Path
import unittest

from audit_transfer_labels import audit, read, records, score_case

STUDY = Path(__file__).resolve().parents[1] / "provenance/early_allocation_20261221"


class TransferLabels(unittest.TestCase):
    def test_archived_field(self):
        self.assertEqual(audit(STUDY), dict(judgments=203840, different_labels=50960,
                                            direction_fit_pairs=12740))

    def test_two_answer_orders_and_a_tie(self):
        rows = records(STUDY / "evaluate")
        try:
            record = next(rows)
        finally:
            rows.close()
        bank = read(STUDY / record["bank"] / "candidates.json")
        case = next(c for c in bank["cases"] if c["id"] == record["id"])
        self.assertEqual((case["rows"], case["donor"]), ([1, 1, 0, 0], 0))
        self.assertEqual((record["recipient_op"], record["source_op"]), ("set1", "set2"))
        cell = record["cells"]["copy"]
        # For this donor set2 is already satisfied. Only row 1 must be restored.
        for q in cell["judgments"]:
            q["a"] = float(q["order"] == case["rows"][q["row"]])
            q["b"] = 1.0 - q["a"]
        self.assertEqual(score_case(case, record, cell), ([2, 2, 2, 2], 2))
        q = next(q for q in cell["judgments"] if q["row"] == 1 and q["order"] == 1)
        q["a"] = q["b"]
        self.assertEqual(score_case(case, record, cell), ([2, 1, 2, 2], 2))
        q["gold"] = "A"
        with self.assertRaises(ValueError):
            score_case(case, record, cell)
