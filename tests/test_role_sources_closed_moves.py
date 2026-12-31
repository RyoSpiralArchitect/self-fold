"""Integration checks from frozen A and B records, without loading model weights."""

import unittest

from experiments.relay_distillation import role_sources_cross as cross, role_sources_factors as f
from experiments.relay_distillation import role_sources_panel as p, role_sources_receipts as r
from experiments.relay_distillation import role_sources_routes as routes, role_sources_score_b as scoring
from experiments.relay_distillation import role_sources_units as u
from provenance.role_sources_20261226 import attribution, audit, overlap, reversal, start_rows
from provenance.role_sources_review_20261231 import audit as review


class ClosedMoves(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panels = r.banks()
        cls.eligible = u.qualification(cls.panels)[1]
        cls.exchange = p.read(p.HERE / "exchange.json")
        cls.switches = p.read(p.HERE / "reversal.json")
        cls.sources = p.read(p.HERE / "attribution.json")

    def test_native_recount_by_absolute_identity(self):
        eligible, intact = audit.check_screen()
        self.assertEqual(self.eligible, eligible)
        self.assertEqual(audit.check_exchanges(eligible, intact), 290)
        self.assertEqual(audit.check_switches(eligible), 104)
        self.assertEqual(self.exchange["qualified"]["both_orders"], 0)

    def test_donors_in_the_original_condition(self):
        result = f.score_moves(self.panels)
        for group, keys in (("all", set(result["copy"]["0010"])), ("qualified", self.eligible)):
            saved = self.sources[group]
            for arm in p.GAINS:
                info = attribution.on_previous_success(result[arm], keys)
                self.assertEqual(info, saved["on_success"][arm])
                self.assertEqual(info["n"], self.exchange[group][arm]["routes"]["0010"]["all"]["complete"])
                self.assertEqual(f.patterns(result[arm], keys), self.exchange[group][arm]["patterns"])
            self.assertEqual(saved["historical_transitions"], attribution.rescued(result, keys))
        changed = self.sources["all"]["on_success"]["four"]["perturbations"]
        self.assertEqual([changed[s]["patterns"].get("both_reversed", 0)
                          for s in ("editor", "supplier", "visible")], [4, 259, 0])
        self.assertEqual(changed["supplier"]["protected"]["both_reversed"], 231)
        self.assertFalse(self.exchange["all"]["four"]["cooperation"]["gate"]["passed"])

    def test_reversal_and_retention_are_different_endpoints(self):
        values = reversal.units(cross.verified(self.panels))
        counts = reversal.summarize(values, self.eligible)
        reversal.verify(counts, self.exchange, self.sources)
        self.assertEqual(counts, self.switches)
        cells = list(review.noun_counts(values, self.switches))
        self.assertEqual(len(cells), 6 * 16)
        self.assertEqual(review.render(cells), (review.HERE / "nouns.csv").read_text())
        joint = [r for r in cells if r["condition"] == "both_tables"]
        self.assertEqual(sum(r["four_complete"] > 0 for r in joint), 7)
        self.assertEqual(sum(r["four_matched_orders"] > 0 for r in joint), 6)
        all_rows = counts["rows"]["all"]
        self.assertEqual(all_rows["paired"]["complete"]["net"], 885)
        self.assertEqual(all_rows["paired"]["protected"]["net"], -39)
        self.assertEqual(counts["both_tables"]["all"]["four"]["matched_orders"], 33)
        writer = r.written(self.panels)
        raw = routes.verified(self.panels, writer)
        original = scoring.outcomes(self.panels, writer, raw)[0]
        self.assertEqual(start_rows.compare(original, values, counts), p.read(p.HERE / "start_rows.json"))

    def test_overlap_with_unpatched_reports(self):
        raw = routes.verified(self.panels, r.written(self.panels))
        stats = overlap.summarize(overlap.moves(self.panels, raw), raw, p.read(p.HERE / "crossed_reports.json"))
        self.assertEqual(stats, p.read(p.HERE / "overlap.json"))
        self.assertEqual(stats["full_reports"]["ids"]["four"]["signed"],
                         [["word-transfer-radios-10", 2, 3]])
        comparisons = stats["P4"]["by_rule"]
        self.assertEqual(comparisons["signed"]["four"]["both"], 2)
        self.assertEqual(comparisons["top"]["four"]["ids"], [["word-transfer-flashlights-05", 1, 3]])
        self.assertEqual(comparisons["top"]["four"]["both_orders"], 0)
        self.assertEqual(stats["S4"]["by_rule"]["signed"]["four"]["both_orders"], 1)
