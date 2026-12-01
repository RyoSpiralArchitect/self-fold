"""Synthetic CPU-only checks of the diagnostic's strict label/value split."""

from itertools import product
import unittest

from selffold.row_order_diagnostic import COORDS, score_report


TRUTH = dict(zip(COORDS, ("ridge", "ridge", "river", "river"), strict=True))
ROTATED = (*COORDS[1:], COORDS[0])


def report(order=COORDS, values=TRUTH, default="river"):
    lines = [f"{label} = {values[label]}" for label in order]
    if default is not None:
        lines.append(f"default = {default}")
    return "\n".join(lines)


class RowOrderDiagnosticTest(unittest.TestCase):
    def test_label_preserving_reordering_is_the_only_rescue(self):
        for requested, emitted in product((COORDS, ROTATED), repeat=2):
            with self.subTest(requested=requested, emitted=emitted):
                score = score_report(report(emitted), TRUTH, requested, expected_default="river")
                self.assertTrue(score["format_ok"])
                self.assertTrue(score["values_ok"])
                self.assertTrue(score["normalized_rows_ok"])
                self.assertEqual(score["order_ok"], requested == emitted)
                self.assertEqual(score["raw_report_ok"], requested == emitted)
                self.assertEqual(score["rescued_by_normalization"], requested != emitted)
                self.assertEqual(score["classification"], "correct" if requested == emitted else "order_only")
                self.assertEqual(score["normalized_text"], report())

    def test_equal_value_multiset_cannot_recover_wrong_coordinate_binding(self):
        wrong = dict(zip(COORDS, ("ridge", "river", "ridge", "river"), strict=True))
        for emitted, category in ((COORDS, "coordinate_value"), (ROTATED, "order_and_coordinate_value")):
            with self.subTest(emitted=emitted):
                score = score_report(report(emitted, wrong), TRUTH, COORDS, expected_default="river")
                self.assertTrue(score["format_ok"])
                self.assertEqual(score["classification"], category)
                self.assertEqual(score["coordinates"]["off/on"]["value"], "river")
                self.assertEqual(score["coordinates"]["off/on"]["state"], "wrong")
                self.assertFalse(score["normalized_rows_ok"])
                self.assertFalse(score["rescued_by_normalization"])
                self.assertEqual(score["normalized_text"], report(values=wrong))

    def test_pr44_row_error_survives_reserialization(self):
        wrong = {**TRUTH, "off/on": "river"}
        score = score_report(report(values=wrong), TRUTH, COORDS, expected_default="river")
        self.assertTrue(score["order_ok"])
        self.assertTrue(score["default_ok"])
        self.assertEqual(score["classification"], "coordinate_value")
        self.assertFalse(score["normalized_report_ok"])

    def test_duplicate_even_with_same_value_is_ambiguous(self):
        duplicate = report() + "\noff/on = ridge"
        score = score_report(duplicate, TRUTH, COORDS, expected_default="river")
        self.assertFalse(score["format_ok"])
        self.assertEqual(score["coordinates"]["off/on"]["state"], "ambiguous")
        self.assertEqual(score["format_errors"]["duplicate_fields"], ["off/on"])
        self.assertIsNone(score["normalized_text"])

    def test_structural_failure_can_still_retain_evidence_of_wrong_values(self):
        incomplete = "Sure!\noff/off = ridge\noff/on = river\non/off = river or ridge\ndefault = river"
        score = score_report(incomplete, TRUTH, COORDS, expected_default="river")
        self.assertEqual(score["classification"], "structural")
        self.assertEqual(score["coordinates"]["off/on"]["state"], "wrong")
        self.assertEqual(score["coordinates"]["on/off"]["state"], "unrecognized")
        self.assertEqual(score["coordinates"]["on/on"]["state"], "missing")
        self.assertEqual(score["format_errors"]["unparsed_lines"], [1])
        self.assertIsNone(score["normalized_text"])

    def test_defaults_have_separate_outcomes(self):
        examples = (
            report(default="ridge"),
            report(default=None),
            report() + "\ndefault = river",
            report(default=None) + "\ndefault: river",
        )
        for text in examples:
            with self.subTest(text=text):
                score = score_report(text, TRUTH, COORDS, expected_default="river")
                self.assertEqual(score["classification"], "correct")
                self.assertTrue(score["normalized_rows_ok"])
                self.assertFalse(score["default_ok"])
                self.assertFalse(score["normalized_report_ok"])
        default_first = "default = river\n" + report(default=None)
        score = score_report(default_first, TRUTH, COORDS, expected_default="river")
        self.assertTrue(score["row_order_ok"])
        self.assertFalse(score["order_ok"])
        self.assertTrue(score["rescued_by_normalization"])
        self.assertFalse(score["rows_rescued_by_normalization"])

    def test_single_probe_requires_the_requested_label_and_whole_action_name(self):
        expected = {**TRUTH, "off/on": "the Earliest Reports"}
        score = score_report("\n OFF/ON = THE EARLIEST REPORTS \n", expected, ("off/on",))
        self.assertTrue(score["raw_report_ok"])
        self.assertIsNone(score["default_ok"])
        self.assertEqual(score["normalized_text"], "off/on = the Earliest Reports")
        score = score_report("off/off = the Earliest Reports", expected, ("off/on",))
        self.assertEqual(score["format_errors"]["unexpected_fields"], ["off/off"])
        self.assertEqual(score["coordinates"]["off/on"]["state"], "missing")
        self.assertFalse(score["normalized_rows_ok"])

    def test_known_off_menu_action_is_a_value_error(self):
        score = score_report("off/on = blue", TRUTH, ("off/on",), action_names=("ridge", "river", "blue"))
        self.assertTrue(score["format_ok"])
        self.assertEqual(score["coordinates"]["off/on"]["value"], "blue")
        self.assertEqual(score["classification"], "coordinate_value")

    def test_probe_extra_rows_invalidate_format_without_erasing_requested_value(self):
        score = score_report(report(default=None), TRUTH, ("off/on",))
        self.assertTrue(score["values_ok"])
        self.assertFalse(score["format_ok"])
        self.assertFalse(score["normalized_rows_ok"])

    def test_extra_default_contaminates_single_probe(self):
        for extra in ("default = ridge", "default: ridge"):
            with self.subTest(extra=extra):
                score = score_report(f"off/on = ridge\n{extra}", TRUTH, ("off/on",))
                self.assertEqual(score["classification"], "structural")
                self.assertTrue(score["values_ok"])
                self.assertFalse(score["normalized_rows_ok"])
                self.assertIsNone(score["default_ok"])

    def test_invalid_requested_coordinates_are_a_configuration_error(self):
        for order in ((), ("off/off", "off/off"), ("x/y",)):
            with self.subTest(order=order), self.assertRaises(ValueError):
                score_report(report(), TRUTH, order, expected_default="river")


if __name__ == "__main__":
    unittest.main()
