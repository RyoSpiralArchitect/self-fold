"""An invariant contrast can flag disagreement without knowing which answer is right."""
from collections import Counter
from itertools import product
import unittest

from experiments.relay_distillation import stored_start_panel as plan
from provenance.stored_start_20261227 import candidates


def answers(j, mask, change=True, reverse=False):
    return "".join(str((owner ^ reverse ^ (flip and change)) if h == j else
                       ((mask >> h) & 1) ^ origin ^ flip)
                   for origin, flip, owner, h, _ in product(range(2), range(2), range(2), range(4), range(2)))


class Selection(unittest.TestCase):
    def test_detector_has_no_orientation(self):
        for j, mask in product(range(4), (3, 5, 6, 9, 10, 12)):
            for reverse in (True, False):
                changed = answers(j, mask, reverse=reverse)
                self.assertTrue(candidates.candidate(True, changed, j))
                self.assertFalse(candidates.candidate(False, changed, j))
                self.assertFalse(candidates.candidate(True, answers(j, mask, False, reverse), j))
                self.assertTrue(candidates.candidate(True, changed.translate(str.maketrans("01", "10")), j))

    def test_tie_is_a_failure_at_either_stage(self):
        text = answers(0, 3, False)
        self.assertTrue(candidates.candidate(True, text[:16]+"?"+text[17:], 0))
        self.assertFalse(candidates.candidate(True, "?"+text[1:], 0))
        self.assertFalse(candidates.candidate(True, text[:2]+"?"+text[3:], 0))

    def test_previous_ids_and_errors(self):
        picked = candidates.select()
        previous = {k for k, flags in plan.cohorts().items() if flags["own"]}
        detected = {k for (k, s, r), flag in picked.items() if s == r == "0" and k.endswith("-j2") and flag}
        self.assertEqual(len(previous), 42)
        self.assertEqual(detected, previous)
        errors = Counter()
        for row in candidates.read("pairs.csv"):
            if row["kind"] != "written":
                continue
            gold = all(row[x] == "1" for x in ("kept", "target_own", "exact")) and row["target_opposite"] == "0"
            hit = picked[row["key"], row["s"], row["r"]]
            if gold:
                self.assertTrue(hit)
            if hit and not gold:
                self.assertEqual(row["exact"], "1")
                errors[row["choices"][::2], row["choices"][1::2], row["kept_hits"]] += 1
        self.assertEqual(sum(picked.values()), 1307)
        self.assertEqual(errors, {("11001100", "00110011", "48"): 27, ("00110011", "11110000", "32"): 3})
