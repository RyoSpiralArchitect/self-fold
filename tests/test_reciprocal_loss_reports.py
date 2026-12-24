"""Check that the independent diagnostics agree with observed units and preserve time and roles."""

from itertools import product
from unittest import TestCase

from experiments.relay_distillation import reciprocal_loss_score as score
from provenance.reciprocal_loss_20261224 import audit, transitions


def trial(code, uniform, paired, first=1, second=3, table="table"):
    def encode(bit):
        return "4444" if bit == "1" else "4344"
    return tuple(score.Move("cove", "left_122401_uniform", f"{table}:0:set{i}:set{j}",
                            table, 1, i, j, "4444", encode(code[d]),
                            encode(uniform[0][d]), encode(paired[0][d]),
                            encode(uniform[1][d]), encode(paired[1][d]))
                 for d, (i, j) in enumerate(((first, second), (second, first))))


class Diagnostics(TestCase):
    def test_all_endpoint_transitions(self):
        cases = []
        for initial, u, p in product(("00", "10", "01", "11"), repeat=3):
            cases.append(trial(initial, [u, u], [p, p]))
            audit.verify(cases, score.compare(cases))
        self.assertEqual(len(cases), 64)

    def test_regained_and_maintained(self):
        data = [trial("10", ["01", "11"], ["11", "11"]),
                trial("01", ["00", "11"], ["01", "11"]),
                trial("11", ["01", "11"], ["10", "00"])]
        control, weighted = list(transitions.transition_paths(data))
        self.assertEqual(control["both8"], weighted["both8"])
        self.assertEqual(control["both8_after_loss"], 2)
        self.assertEqual(weighted["both8_with_original_at6"], 2)
        self.assertEqual(weighted["both6_and_8"], 1)
        self.assertEqual(control["both6_and_8"], 0)
        self.assertEqual(transitions.cross(data, "8")["both_to_both"], 2)
        self.assertEqual(transitions.cross(data, "6")["reverse_only_to_both"], 1)

    def test_uneven_tables_have_equal_weights(self):
        data = [trial("11", ["00"]*2, ["11"]*2, table="small")]
        for i, j in ((0, 1), (1, 3), (0, 3)):
            data.append(trial("10", ["11"]*2, ["10"]*2, first=i, second=j, table="big"))
        metrics = transitions.measures(data, "uniform8")
        self.assertEqual(metrics["fit_tables"], 2)
        self.assertEqual(metrics["both"], 3)
        self.assertEqual(metrics["table_direction_fraction"], "1/2")
        self.assertEqual(metrics["table_roundtrip_fraction"], "1/2")
        self.assertEqual(metrics["tables_all"], 1)
        self.assertEqual(transitions.measures(data, "paired8")["table_direction_fraction"], "3/4")

    def test_correction_can_hide_a_new_failure(self):
        pair = trial("01", ["10"]*2, ["01"]*2)
        labels = audit.cells(pair[1].fit)
        old = dict(donor=0, row=1, order=1, slot="destination", role="keep", tie=1)
        new = dict(donor=1, row=1, order=0, slot="destination", role="change", tie=0)
        wrong = {(pair[1].uid, labels["uniform8"]): [old], (pair[1].uid, labels["paired8"]): [new]}
        group = list(audit.matched_answers("cove", [pair], wrong))
        self.assertEqual(sum(r["judgments"] for r in group), 64)
        self.assertEqual(sum(r["fixed_by_paired"]-r["lost_by_paired"] for r in group), 0)
        keep, change = [r for r in group if r["test"] == "keep" and r["fixed_by_paired"]] + [
            r for r in group if r["test"] == "change" and r["lost_by_paired"]]
        self.assertEqual(keep["uniform_ties"], 1)
        self.assertEqual(change["cohort"], "original")
        self.assertEqual(change["paired_ties"], 0)

    def test_duplicate_answer_cannot_cancel(self):
        p = trial("01", ["10"]*2, ["01"]*2)
        old = dict(donor=0, row=1, order=1, slot="destination", role="keep", tie=1)
        with self.assertRaises(ValueError):
            list(audit.matched_answers("cove", [p], {(p[1].uid, audit.cells(p[1].fit)["uniform8"]): [old, old]}))

    def test_historical_scope_restored_on_failure(self):
        from provenance.reciprocal_loss_20261224 import historical
        from experiments.relay_distillation import reciprocal_loss_evidence as ev

        old = ev.matched
        with self.assertRaisesRegex(RuntimeError, "interruption"):
            with historical.historical_index():
                self.assertIsNot(ev.matched, old)
                self.assertEqual(ev.matched.METADATA, old.HERE / "roundtrip_pairs.csv")
                raise RuntimeError("interruption")
        self.assertIs(ev.matched, old)
        self.assertFalse(hasattr(old, "METADATA"))

    def test_same_destination_requires_both_missing_on_the_same_case(self):
        from provenance.reciprocal_loss_20261224 import origins
        a = trial("01", ["01", "11"], ["10", "01"], 1, 2)
        b = trial("10", ["11", "10"], ["10", "11"], 2, 3)
        c = trial("10", ["11", "10"], ["10", "11"], 2, 3, table="other")
        exposure = {a[0].fit: ("example", 0)}
        rows = list(origins.same_destination([a, c, b], exposure))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["table"], "table")
        counts = origins.summarize(rows, "example", "all", "8")
        self.assertEqual((counts["lost_12"], counts["gained_32"], counts["opposite_changes"]), (1, 1, 1))
        self.assertEqual(list(origins.same_destination([a, c], exposure)), [])

    def test_observed_repairs_and_original_recoveries(self):
        from provenance.reciprocal_loss_20261224 import turns
        pairs = [trial("10", ["10", "11"], ["11", "10"]), trial("01", ["10", "11"], ["11", "11"])]
        initial, treatment = (turns.observed(pairs, arm) for arm in ("uniform", "paired"))
        self.assertEqual(initial["newly_repaired"], 1)
        self.assertEqual(initial["both_after_losing_original"], 1)
        self.assertEqual(initial["both_with_original_at_6"], 1)
        self.assertEqual(treatment["repair_lost"], 1)
        self.assertEqual(treatment["both_after_losing_original"], 0)
