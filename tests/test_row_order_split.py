"""Matched order interventions, including deliberately malformed reports and stale joins."""
from copy import deepcopy
from itertools import product
import unittest

from experiments.relay_distillation import role_sources_panel as p, role_sources_receipts as r
from experiments.relay_distillation import role_sources_views as v
from experiments.relay_distillation import row_order_panel as q, row_order_views as plan
from experiments.relay_distillation import row_order_writer_scores as write


class RowSplit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panels = r.banks()
        cls.case = cls.panels["reed"]["cases"][0]

    def test_orders_do_not_change_labels(self):
        for case in self.panels["reed"]["cases"]:
            self.assertEqual(q.request(case, 0, 0), p.request(case["options"]))
            self.assertEqual(q.source(case, 0), case["text"])
            self.assertEqual(set(plan.strings(case).values()), {
                q.visible(case, m, k) for m in q.MASKS for k in q.SHIFTS})
            for k in q.SHIFTS:
                self.assertEqual(q.source(case, k).splitlines()[4:], case["text"].splitlines()[4:])
                self.assertEqual(sorted(q.source(case, k).splitlines()), sorted(case["text"].splitlines()))
            for arm, (_, o, menu) in q.ARMS.items():
                target = q.visible(case, case["mask"], o)
                request = q.request(case, o, menu)
                for name in case["options"]:
                    target = target.replace(name, "[NAME]")
                self.assertEqual(target.splitlines(), request.splitlines()[1:])
                self.assertNotIn("default", request)
                self.assertLess(request.index(case["options"][menu]), request.index(case["options"][1-menu]))
                self.assertTrue(self.inspect(case, arm, q.visible(case, case["mask"], o))["exact"])

    def test_read_panel_has_two_swaps_of_each_kind_per_edit(self):
        self.assertEqual(plan.COUNTS["judgments"] + plan.COUNTS["reused_judgments"], 294912)
        for mask, j, k in product(q.MASKS, q.SHIFTS, q.SHIFTS):
            changes = [m ^ mask for m, shift in plan.VIEWS.values() if shift == k]
            partial = [x for x in changes if x.bit_count() == 2]
            self.assertEqual((len(changes), len(partial), sum(x >> j & 1 for x in partial)), (6, 4, 2))
            self.assertEqual({q.rotation(s)[j] for s in q.SHIFTS}, set(range(4)))

    @staticmethod
    def inspect(case, arm, text):
        return write.diagnose(case, arm, dict(text=text, stop="eos"))

    def test_malformed_is_not_a_rotation(self):
        case = self.case
        text = p.rows_only(case)
        first = text.splitlines()[0]
        data = self.inspect(case, "output1", text)
        self.assertTrue(data["order_only"] and data["four"] and not data["exact"])
        dup = self.inspect(case, "original", text+"\n"+first)
        self.assertEqual((dup["unresolved"], dup["duplicates"], dup["error2"]), (1, 1, True))
        missing = self.inspect(case, "original", text.replace(first, "bad"))
        self.assertEqual((missing["extra_lines"], missing["omissions"], missing["error2"]), (1, 1, True))
        extra = self.inspect(case, "original", text+"\n"+case["text"].splitlines()[-1])
        self.assertTrue(extra["four"] and not extra["exact"] and not extra["format_ok"])
        self.assertFalse(write.common(extra, extra))
        self.assertFalse(write.common(data, data))

    def test_parity_and_tail_bindings(self):
        case = self.case
        old = next(r.records(p.HERE/"read", "reed"))
        names = plan.strings(case)
        caps = {k: dict(physical=47, next_position=392, sha256=r.sha(s.encode())) for k, s in names.items()}
        for k, tag in plan.archived(case).items():
            caps[k] = old["captures"][tag]
        edits = {}
        for op in p.OPS:
            cells = {key: dict(physical=cap["physical"]+22, next_position=414, sha256=r.sha((key+op).encode()),
                               votes=[[1., 0., 1]]*8) for key, cap in caps.items()}
            cells.update(deepcopy(plan.previous(case, old, op)))
            edits[op] = dict(tail=deepcopy(old["edits"][op]["tails"]["P"]), cells=cells)
        row = dict(id=case["id"], runtime_sha256="test", questions=v.prompt_hashes(case),
                   source=old["captures"]["P"], prefix=caps,
                   text_sha256={k: r.sha(s.encode()) for k, s in names.items()}, edits=edits)
        checked = plan.verify(row, case, old, "test", True, {})
        self.assertEqual(len(checked["set0"]), 24)
        with self.assertRaises(ValueError):
            plan.verify(row, case, old, "test", False, {})
        edits["set1"]["cells"]["03.0"]["votes"][0][0] += 1
        with self.assertRaises(ValueError):
            plan.verify(row, case, old, "test", True, {})
        for edit in edits.values():
            for key in plan.archived(case):
                del edit["cells"][key]
        self.assertEqual(plan.verify(row, case, old, "test", False, {})["set3"]["03.0"],
                         old["edits"]["set3"]["cells"]["S4.late"])
        edits["set2"]["tail"]["sha256"] = "0"*64
        with self.assertRaises(ValueError):
            plan.verify(row, case, old, "test", False, {})
