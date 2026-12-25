"""Check the post-review reconstruction separately from the archived decision."""

from collections import Counter
from pathlib import Path
import unittest

from audit_transfer_labels import audit_reciprocal
from provenance.reciprocal_loss_20261224.matched_controls import controls


class ReciprocalControls(unittest.TestCase):
    def test_fresh_transfer_targets(self):
        study = Path(__file__).resolve().parents[1] / "provenance/reciprocal_loss_20261224"
        self.assertEqual(audit_reciprocal(study), dict(
            judgments=1405536, different_labels=351384, direction_fit_pairs=87846))

    def test_matched_substitutions(self):
        rows = list(controls())
        self.assertEqual(len({row["fit"] for row in rows}), 16)
        self.assertEqual(Counter(row["eligible_reports"] for row in rows), {4: 3, 5: 6, 6: 7})
        self.assertEqual(sum(row["one_per_mask"] == 0 for row in rows), 4)
