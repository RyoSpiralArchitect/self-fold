"""CPU checks for the crossed design and matched diagnostic summaries."""

from itertools import product
from pathlib import Path
import runpy
import unittest


RUNNER = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/diagnose_paired_row_order.py"))
COORDS = RUNNER["COORDS"]
MODES = RUNNER["MODES"]
NAMES = ("ridge", "river")
VALUES = dict(zip(COORDS, ("ridge", "ridge", "river", "river"), strict=True))


def row(donor, display, mode, *, wrong=(), emitted_order=None, stop="native_eos"):
    requested = RUNNER["requested_order"](mode)
    opposite = {"ridge": "river", "river": "ridge"}
    values = VALUES | {coord: opposite[VALUES[coord]] for coord in wrong}
    lines = [f"{coord} = {values[coord]}" for coord in emitted_order or requested]
    if len(requested) == len(COORDS):
        lines.append(f"default = {NAMES[donor]}")
    outcome = dict(id=f"0/12/{donor}/{display}", menu=0, pattern=12, default=donor,
                   rotation=display, split="fresh")
    record = dict(text="\n".join(lines), stop=stop, prompt_sha256="synthetic")
    return RUNNER["score_record"](record, mode, outcome, NAMES)


def panel(overrides):
    return [row(*key, **overrides.get(key, {})) for key in product((0, 1), range(4), MODES)]


class PairedRowOrderRunnerTest(unittest.TestCase):
    def test_all_output_requests_cross_all_input_displays(self):
        suffixes = {mode: set() for mode in MODES}
        for display in range(4):
            input_order = COORDS[display:] + COORDS[:display]
            prefix = "\n".join(f"{coord} : {VALUES[coord]}" for coord in input_order)
            prefix += "\nThe action currently at off/off has the default role.\n"
            legacy = prefix + RUNNER["LEGACY_REQUEST"]
            for mode in MODES:
                with self.subTest(display=display, mode=mode):
                    prompt = RUNNER["diagnostic_prompt"](legacy, mode)
                    self.assertTrue(prompt.startswith(prefix))
                    suffixes[mode].add(prompt[len(prefix):])
                    if mode.startswith("report_"):
                        offset = int(mode[-1])
                        expected = COORDS[offset:] + COORDS[:offset]
                        self.assertIn(", ".join((*expected, "default")) + ".", prompt[len(prefix):])
                        if display != offset:
                            self.assertNotIn(", ".join((*input_order, "default")) + ".", prompt[len(prefix):])
                    elif mode.startswith("single_"):
                        self.assertIn(f"exactly one line for {COORDS[int(mode[-1])]}", prompt[len(prefix):])
                    else:
                        self.assertEqual(prompt, legacy)
        self.assertTrue(all(len(texts) == 1 for texts in suffixes.values()))
        self.assertEqual(len(set().union(*suffixes.values())), len(MODES))

    def test_donor_pair_and_report_transition_preserve_stop_and_order(self):
        scored = panel({
            (0, 1, "report_0"): dict(wrong=("off/on",)),
            (0, 1, "report_1"): dict(emitted_order=COORDS),
            (1, 1, "report_1"): dict(stop="token_cap"),
        })
        summary = RUNNER["summarize"](scored)["fresh"]
        cells = summary["cells"]["1"]
        self.assertEqual(cells["report_0"]["reports"], 2)
        self.assertEqual(cells["report_0"]["pairs"], 1)
        self.assertEqual(cells["report_0"]["counts"]["normalized_rows_ok"], 1)
        self.assertEqual(cells["report_0"]["both_donors_normalized_rows_ok"], 0)
        self.assertEqual(cells["report_1"]["counts"]["normalized_rows_ok"], 1)
        self.assertEqual(cells["report_1"]["counts"]["rows_rescued_by_normalization"], 1)
        self.assertEqual(cells["report_1"]["counts"]["requested_rows_ok"], 0)
        self.assertEqual(cells["report_1"]["classes"], {"order_only": 1, "token_cap": 1})
        self.assertEqual(cells["single_1"]["both_donors_normalized_rows_ok"], 1)
        self.assertIsNone(cells["single_1"]["counts"]["default_ok"])
        matched = summary["paired_report_transitions"]["canonical_to_matching_output_1"]
        self.assertEqual(matched["normalized_rows_ok"], dict(n=2, gained=1, lost=1, both_pass=0, both_fail=0))
        self.assertEqual(summary["focal_coordinates"]["by_report_1_row_order"]["other_order"],
                         {"correct__correct": 1})

    def test_interaction_subtracts_output_only_change_within_donors(self):
        scored = panel({
            (0, 0, "report_0"): dict(wrong=("off/on",)),
            (0, 1, "report_0"): dict(wrong=("off/on",)),
            (1, 1, "report_0"): dict(wrong=("off/on",)),
            (1, 1, "report_1"): dict(emitted_order=COORDS),
        })
        result = RUNNER["summarize"](scored)["fresh"]["order_interaction_01"]
        self.assertEqual(result["normalized_rows_ok"], {"reports_by_delta": {0: 1, 1: 1}, "pairs_by_delta": {0: 1}})
        self.assertEqual(result["requested_rows_ok"], {"reports_by_delta": {0: 2}, "pairs_by_delta": {-1: 1}})

    def test_focal_uses_same_donor_and_coordinate_and_requires_controls(self):
        scored = panel({
            (0, 1, "report_0"): dict(wrong=("off/on", "on/off")),
            (0, 1, "single_2"): dict(stop="token_cap"),
            (1, 1, "report_0"): dict(wrong=("off/on", "on/on")),
            (1, 1, "report_1"): dict(wrong=("off/on",)),
            (1, 1, "single_1"): dict(wrong=("off/on",)),
            (1, 0, "single_3"): dict(wrong=("on/on",)),
        })
        summary = RUNNER["summarize"](scored)["fresh"]["focal_coordinates"]
        self.assertEqual(summary["n"], 3)
        self.assertEqual(summary["categories_matching_report_then_single"], {
            "correct__correct": 1, "correct__unreadable_or_incomplete": 1, "wrong__wrong": 1,
        })
        self.assertEqual(summary["by_coordinate"]["off/on"], {"correct__correct": 1, "wrong__wrong": 1})
        self.assertEqual(summary["by_coordinate"]["on/on"], {})
        self.assertEqual(summary["by_report_1_row_order"]["complied"], summary["categories_matching_report_then_single"])

    def test_duplicate_report_id_and_missing_donor_are_rejected(self):
        scored = panel({})
        with self.assertRaisesRegex(ValueError, "Duplicate diagnostic result"):
            RUNNER["summarize"](scored + [scored[0]])
        with self.assertRaisesRegex(ValueError, "Missing or duplicate donors"):
            RUNNER["summarize"](scored[1:])


if __name__ == "__main__":
    unittest.main()
