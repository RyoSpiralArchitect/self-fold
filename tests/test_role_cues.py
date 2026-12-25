"""The opposed report identifies a possible answer, conditional on the destination."""

import unittest

from audit_role_cues import PANELS, ROOT, compare, panel, read


class RoleCues(unittest.TestCase):
    def test_against_observed_support(self):
        observed = [panel(*args) for args in PANELS]
        self.assertEqual([(t, n) for t, n, _, _ in observed],
                         [(17, 46), (53, 260), (46, 188), (49, 214),
                          (72, 274), (90, 320), (91, 336), (95, 390)])
        self.assertTrue(all(equal == inputs == 2 * moves for _, moves, equal, inputs in observed))
        self.assertEqual(sum(row[3] for row in observed), 4056)

    def test_visible_default_and_alternative_come_apart(self):
        study, _, prefix, _ = PANELS[0]
        cases = read(ROOT / study / (prefix + "1") / "candidates.json")["cases"]
        lookup = {case["id"]: case for case in cases}
        for own in cases[:2]:
            for j in range(4):
                self.assertTrue(compare(own, lookup[own["partner_id"]], j))
                self.assertFalse(compare(own, own, j))
