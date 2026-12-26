"""Known-answer controls for changes of supplier, display and starting row."""

from itertools import product
import unittest

from provenance.role_sources_20261226 import audit, reversal, start_rows


def switches(ordered_pair):
    """Both suppliers have identical visible rows. Names alternate with the supplier."""
    record = {"j": 1, "i": 0, "table": "word-transfer-boxes-03", "moves": {}}
    for owner, source in product((0, 1), repeat=2):
        votes = {}
        for visible, mask in (("rows", 3), ("opposite_rows", 12), ("c1d0", 3), ("c1d1", 3)):
            answers = []
            for row, order in product(range(4), (0, 1)):
                action = ordered_pair(owner, source) if row == 1 else mask >> row & 1
                token = action ^ order
                answers.append([float(1-token), float(token), (235280, 235305)[token]])
            votes[visible] = answers
        record["moves"][f"c1d{owner}-c1d{source}"] = {"arms": {"copy": {"answers": votes}}}
    return record


def outcome(ok):
    return reversal.Switch(ok, True, ok, False, False)


class SwitchControls(unittest.TestCase):
    def compare(self, record, name):
        result = reversal.switch(record, "copy", 1, [1, 1, 0, 0], name)
        independent = audit.switch_flags(record["moves"], 1, "copy", 3, 1, name)
        self.assertEqual(independent, (result.target, result.protected, result.top))
        return result

    def test_owner_and_supplier_are_distinguishable_with_roles_omitted(self):
        for name in reversal.ROUTES:
            supplier = self.compare(switches(lambda owner, source: source), name)
            editor = self.compare(switches(lambda owner, source: owner), name)
            self.assertTrue(supplier.complete and supplier.top)
            self.assertTrue(editor.protected)
            self.assertFalse(editor.target or editor.top or editor.complete)

    def test_an_error_on_one_menu_order_or_a_tie_blocks_the_switch(self):
        record = switches(lambda owner, source: source)
        prefix = record["moves"]["c1d0-c1d1"]["arms"]["copy"]["answers"]
        prefix["rows"][3][0:2] = [-0.0, 0.0]
        tied = self.compare(record, "rows")
        self.assertTrue(tied.tie and tied.top and tied.protected)
        self.assertFalse(tied.target or tied.complete)
        prefix["opposite_rows"][0] = [0.0, 1.0, 777]
        wrong = self.compare(record, "complement")
        self.assertTrue(wrong.target and wrong.greedy_other)
        self.assertFalse(wrong.protected or wrong.complete or wrong.top)

    def test_matched_orders_keep_the_same_start_and_both_table_reads(self):
        table = "word-transfer-boxes-03"
        keys = [(table, c, 3) for c in (0, 1)]
        original = dict.fromkeys(keys, outcome(True))
        switched = {k: outcome(k[1] == 0) for k in keys}
        before = {"S4.late": original, "S4.cross.visible": switched}
        # Two passing starts at each order. Only i=2 is common to both.
        moves = {(table, c, i, 3): outcome(i != c) for c, i in product((0, 1), range(3))}
        all_orders = start_rows.starts(before, moves, keys, "both_tables", "complete", False)
        self.assertEqual(all_orders["by_starts"], [0, 0, 2, 0])
        self.assertEqual(all_orders["b_pass"], [0, 0, 1, 0])
        for condition, where in (("rows", "b_pass"), ("both_tables", "b_fail")):
            matched = start_rows.starts(before, moves, keys, condition, "complete", True)
            self.assertEqual(matched["n"], 1)
            self.assertEqual(matched[where], [0, 1, 0, 0])
            self.assertFalse(matched["all_three_ids"])
        for k in moves:
            moves[k] = outcome(True)
        passing = start_rows.starts(before, moves, keys, "both_tables", "complete", True)
        self.assertEqual(passing["all_three_ids"], [[table, 3, False]])
