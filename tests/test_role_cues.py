"""Check the two conditional rules before and after intact-edit selection."""

import unittest

from audit_role_cues import PANELS, ROOT, compare, panel, read


class RoleCues(unittest.TestCase):
    def test_against_observed_support(self):
        observed = [panel(*args) for args in PANELS]
        self.assertEqual([(r["tables"], r["eligible"] // 2) for r in observed],
                         [(17, 46), (53, 260), (46, 188), (49, 214),
                          (72, 274), (90, 320), (91, 336), (95, 390)])
        self.assertEqual(sum(r["offered"] for r in observed), 80640)
        for r in observed:
            self.assertEqual(r["role_offered"], r["offered"])
            self.assertEqual(r["first_offered"] * 2, r["offered"])
            self.assertEqual(r["role_eligible"], r["eligible"])
        self.assertEqual(sum(r["eligible"] for r in observed), 4056)
        self.assertEqual([r["first_eligible"] for r in observed],
                         [92, 520, 372, 428, 548, 640, 672, 772])

    def test_role_and_position_come_apart(self):
        study, _, prefix, _ = PANELS[0]
        cases = read(ROOT / study / (prefix + "1") / "candidates.json")["cases"]
        lookup = {case["id"]: case for case in cases}
        for own in cases:
            for j in range(4):
                self.assertEqual(compare(own, lookup[own["partner_id"]], j), (True, own["clause"] == 1))
                self.assertEqual(compare(own, own, j), (False, own["clause"] == 0))
