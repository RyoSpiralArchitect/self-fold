"""Check the two conditional rules before and after intact-edit selection."""

import unittest

from audit_role_cues import PANELS, ROOT, compare, panel, read
from provenance.active_edit_20261217.audit import outcome, records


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

    def test_unit_copy_on_both_orders_of_the_exceptions(self):
        """Only two panels retain any default-first moves. Compare matched copies."""
        trials = {}
        for study, stage in (("six_updates_20261222", "evaluate"),
                             ("reciprocal_loss_20261224", "reef")):
            banks = {}
            pairs = {}
            for row in records(ROOT / study / stage):
                bank = row["bank"]
                if bank not in banks:
                    cases = read(ROOT / study / bank / "candidates.json")["cases"]
                    banks[bank] = {c["id"]: c for c in cases}
                case = banks[bank][row["id"]]
                i, j = (int(row[k].removeprefix("set")) for k in ("recipient_op", "source_op"))
                key = case["table"], i, j, case["clause"]
                pair = pairs.setdefault(key, {})
                self.assertNotIn(case["donor"], pair)
                pair[case["donor"]] = case, row["cells"]["copy"]
            for (table, i, j, clause), pair in pairs.items():
                if clause:
                    continue
                counts = []
                for order in (0, 1):
                    two = pairs[table, i, j, order]
                    cases, cells = zip(two[0], two[1], strict=True)
                    self.assertEqual(cases[0]["partner_id"], cases[1]["id"])
                    self.assertEqual(cases[0]["rows"], pair[0][0]["rows"])
                    self.assertEqual(cases[0]["options"], pair[0][0]["options"])
                    counts.append(outcome(cases, cells, i, j)["correct"])
                self.assertNotIn((table, i, j), trials)
                trials[table, i, j] = tuple(counts)

        self.assertEqual(len(trials), 6)
        self.assertEqual(len({t for t, i, j in trials}), 3)
        self.assertEqual({(i, j) for t, i, j in trials}, {(1, 2), (2, 1)})
        self.assertEqual([sum(h[k] == 16 for h in trials.values()) for k in (0, 1)], [1, 4])
        self.assertEqual(trials["word-transfer-pathways-09", 2, 1], (16, 16))
