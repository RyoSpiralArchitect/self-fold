"""Checks for disagreements, previously unanimous errors, and subsequent improvement."""

from copy import deepcopy
from fractions import Fraction as Q
import unittest

from provenance.inspection_timing_20261222 import agreement, bounds, detection, forecast
from experiments.relay_distillation.timing_score import compare, serialize
from experiments.relay_distillation.timing_choice import choose, checkpoint


def votes():
    return [[["x"]*2, ["y"]*2, [d]*2, ["x"]*2] for d in ("x", "y")]


class TimingDiagnostics(unittest.TestCase):
    def test_pair_direction_for_each_type_of_outcome(self):
        for x, y in (((0, 3), (2, 1)), ((3, 0), (1, 2))):
            self.assertEqual(agreement.compare(x, y, False), "agrees")
            self.assertEqual(agreement.compare(x, y, True), "disagrees")
            self.assertEqual(agreement.compare(x, (0, 0), True), "outcome_tie")
            self.assertEqual(agreement.compare((1, 1), y, True), "signal_tie")
            self.assertEqual(agreement.compare((1, 1), (0, 0), False), "signal_tie")

    def test_silent_joint_shift_and_tie(self):
        base, shifted = votes(), votes()
        for donor in shifted:
            donor[1] = ["x"]*2
        # The two donors still agree where they should agree.
        self.assertEqual(detection.flags(base, shifted, 2), dict(
            flag=False, split=False, onset=False, drift=True))
        shifted[0][1][0] = None
        self.assertEqual(detection.flags(base, shifted, 2), dict(
            flag=True, split=True, onset=True, drift=True))
        self.assertEqual(detection.flags(shifted, base, 2), dict(
            flag=False, split=False, onset=False, drift=False))

    def test_target_is_never_a_protected_change(self):
        base = votes()
        other = deepcopy(base)
        other[0][2] = other[1][2]
        self.assertEqual(detection.flags(base, other, 2), dict(
            flag=True, split=False, onset=False, drift=False))

    def test_common_risk_set_ignores_starting_destination(self):
        failed = dict(full=0, kept=0)
        safe = dict(full=0, kept=1)
        full = dict(full=1, kept=1)
        x = forecast.transition(safe, safe, failed, safe)
        self.assertEqual((x["at_risk"], x["fresh_losses"], x["regressions"]), (1, 1, 0))
        for before in ((failed, safe, failed, safe), (safe, safe, failed, failed), (safe, failed, failed, safe)):
            self.assertFalse(forecast.transition(*before)["at_risk"])
        y = forecast.transition(safe, safe, full, safe)
        self.assertEqual((y["both_failed"], y["repaired_both_failed"], y["gain"]), (1, 1, 1))
        z = forecast.transition(safe, full, safe, full)
        self.assertEqual((z["spoiled_both_passed"], z["gain"], z["fresh_losses"]), (1, -1, 0))

    def test_no_pick_and_true_outcome_tie_are_distinct(self):
        candidates = [
            dict(seed=s, flags1=0, flags2=f, start=0, end=f, gain=f, fresh_losses=f,
                 repaired_both_failed=f, spoiled_both_passed=0)
            for s in forecast.SEEDS for f in (0, 1)]
        results = {(r["step"], r["metric"]): r for r in forecast.outcomes(candidates)}
        self.assertEqual(results[1, "end"]["no_pick"], 12)
        self.assertEqual(results[2, "start"]["outcome_tied"], 12)
        self.assertEqual(results[2, "end"]["wrong"], 12)
        self.assertEqual(results[2, "fresh_losses"]["correct"], 12)

    def test_relations_no_key_and_expected_outcomes(self):
        universe = forecast.SEEDS
        fits = [f"{p}_{s}_uniform" for s in universe for p in forecast.POOLS]
        first = choose(dict.fromkeys(fits, 0), 1)
        second = choose({m: int(i % 2 != (i//2) % 2) for i, m in enumerate(fits)}, 1)
        bank = {"example": {"copy": dict(full=0, kept=1)}}
        values = {}
        for m in fits:
            wins = m in {r["fit"] for r in second.values()}
            for step in (1, 2, 6, 8):
                value = int(wins and step == 6)
                label = checkpoint(m, step)
                bank["example"][label] = dict(full=value, kept=1)
                values[label] = dict(full=value, target=value, losses=0, table=Q(value))
        scores = serialize(compare(values, first, second))
        scores["candidates"] = values
        choices, draws, margins = forecast.summarize(bank, scores, first, second)
        self.assertEqual(len(choices), 24)
        self.assertEqual(len(draws), 60)
        self.assertTrue(all(x["gain"] == Q(1, 2) for x in margins if x["contrast"] == "late6-early6"))
        self.assertTrue(scores["primary"]["joint"])
        result = bounds.analyze(scores, second)
        self.assertEqual(result["unrestricted"]["assignments"], 4096)
        self.assertGreater(result["unrestricted"]["joint"], 0)
        self.assertEqual(result["tie_choices"]["joint"], 1)

    def test_if_selection_matches_a_pool_it_cannot_beat_its_mix(self):
        self.assertEqual(forecast.classify({"a": 1, "b": 0}, {"a": 0, "b": 1}), "reversal")
        mixed = {"a": Q(1, 2), "b": Q(1, 2)}
        self.assertEqual(forecast.classify(mixed, mixed), "both_tied")
        self.assertEqual(forecast.classify(mixed, {"a": 1, "b": 0}), "tie_resolved")
        self.assertEqual(forecast.classify({"a": 1, "b": 0}, mixed), "tie_created")
        self.assertFalse(bounds.gate((8, 1, 8, 0), (8, 1, 8, 0)))
