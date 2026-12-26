"""Saved-report checks from raw choices, without the 9B checkpoint."""

import unittest

from experiments.relay_distillation import role_sources_panel as p, role_sources_receipts as r
from experiments.relay_distillation import role_sources_reports as reports, role_sources_routes as routes
from experiments.relay_distillation import role_sources_score_b as scoring
from provenance.role_sources_20261226 import audit, boundaries, crossed_reports, writer_errors, writing


class ClosedReads(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panels = r.banks()
        cls.written = r.written(cls.panels)
        cls.raw = routes.verified(cls.panels, cls.written)
        cls.data = scoring.outcomes(cls.panels, cls.written, cls.raw)

    def test_entire_report_census(self):
        self.assertEqual(reports.audit(self.panels, self.written), p.read(p.HERE / "reports.json"))
        measured = writing.describe(self.panels, self.written)
        self.assertEqual(measured, p.read(p.HERE / "writing.json"))
        self.assertEqual(measured["P"]["ceilings"]["paired_commands"], 172)
        self.assertEqual(measured["Z"]["ceilings"]["paired_commands"], 0)

    def test_frozen_joint_test_and_ablation_controls(self):
        scores, twins, same = self.data
        tests = scoring.compare_controls(scores, twins, same)
        self.assertEqual(tests, p.read(p.HERE / "readout.json")["cooperation"])
        self.assertFalse(tests["P4.late"]["gate"]["passed"])
        self.assertEqual(tests["P4.late"]["witness"]["joint_only"]["total"], 287)
        self.assertEqual(tests["P4.late"]["witness"]["crossed"]["total"], 2)
        self.assertEqual(tests["S4.late"]["witness"]["crossed"]["total"], 27)
        self.assertEqual(tests["Z4.late"]["witness"]["crossed"]["total"], 0)
        self.assertEqual(scores["L"], scores["S6.cut"])
        self.assertEqual(sum(m.complete for m in scores["L"].values()), 0)
        self.assertFalse(boundaries.compare_timing(scores, twins, same)["P4.late"]["gate_passed"])

    def test_matched_swaps_and_first_token_check(self):
        scores, twins, same = self.data
        saved = p.read(p.HERE / "crossed_reports.json")
        for mode in routes.FOUR:
            self.assertEqual(crossed_reports.matched(mode, scores, twins, same), saved[mode])
        cases = crossed_reports.examples(saved["P4"]["signed_strict_ids"], twins, self.raw)
        self.assertEqual(cases, saved["examples"])
        self.assertEqual(len({case["tail"] for case in cases}), 8)
        self.assertEqual(sum(len(x["other"]) for x in cases), 1)
        self.assertEqual(saved["P4"]["top_crossed"], 1)
        self.assertEqual(saved["P4"]["scored_against_visible"]["protected_hits"], 1103)

    def test_exploratory_visible_changes(self):
        analysis = writer_errors.summarize(self.panels, self.written, self.raw)
        self.assertEqual(analysis, p.read(p.HERE / "writer_errors.json"))
        group = analysis["changed_row_count"]["2"]
        self.assertEqual(group["row2"]["changed"]["read"]["emitted"]["target"], 0)
        self.assertEqual(group["row2"]["changed"]["read"]["correct"]["target"], 30)
        self.assertEqual(group["all"]["changed"]["read"]["emitted"]["protected"], 86)
        self.assertEqual(group["all"]["unchanged"]["read"]["emitted"]["protected"], 86)

    def test_independent_margin_recount(self):
        _, intact = audit.check_screen()
        self.assertEqual(audit.check_readout(intact), 150)
