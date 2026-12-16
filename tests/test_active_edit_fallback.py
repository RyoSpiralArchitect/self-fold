"""Check the retrospective routing totals independently, directly from answer-letter margins."""

from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import unittest

from provenance.active_edit_20261217.fallback import alert

HERE = Path(__file__).resolve().parents[1] / "provenance/active_edit_20261217"


def margins(cell):
    values = {(q["row"], q["order"]): q["a"] - q["b"] for q in cell["judgments"]}
    return [(values[r, 0], values[r, 1]) for r in range(4)]


def perfect(donors, initial, j):
    def signed(d, row):
        first, second = donors[d][row]
        target = d if row == j else initial[row]
        return first > 0 > second if target == 0 else first < 0 < second
    return {r for r in range(4) if signed(0, r) and signed(1, r)}


class FallbackAudit(unittest.TestCase):
    def test_ties_and_disagreement_trigger_even_if_first_answer_would_be_correct(self):
        self.assertTrue(alert([["thin", "thin"], ["thick", "thin"]]))
        self.assertTrue(alert([["thin", None]]))
        self.assertTrue(alert([[None, None]]))
        self.assertFalse(alert([["thick", "thick"], ["thin", "thin"]]))

    def test_reconstruct_every_whole_donor_switch_using_logit_products(self):
        expected = json.loads((HERE / "fallback.json").read_bytes())
        for stage in ("replicate", "evaluate"):
            paired = defaultdict(dict)
            with gzip.open(HERE / stage / "records.jsonl.gz", "rt") as file:
                for record in map(json.loads, file):
                    table, donor = record["id"].rsplit("-d", 1)
                    tag = table, int(record["recipient_op"][-1]), int(record["source_op"][-1])
                    paired[tag][int(donor)] = {k: margins(v) for k, v in record["cells"].items()}
            counts = defaultdict(Counter)
            for (table, i, j), pair in paired.items():
                mask = int(table.split("-")[-2])
                initial = [(mask >> r) & 1 for r in range(4)]
                protected = set(range(4)) - {j}
                copy = [pair[d]["copy"] for d in (0, 1)]
                original = perfect(copy, initial, j)
                for model in pair[0].keys() - {"copy"}:
                    learned = [pair[d][model] for d in (0, 1)]
                    before = perfect(learned, initial, j)
                    for rule, query in {"old": {i}, "destination": {j}, "protected": protected,
                                        "untouched": protected - {i}}.items():
                        # The letters must differ across orders to represent one decisive action.
                        take_copy = [any(data[r][0]*data[r][1] >= 0 for r in query) for data in learned]
                        selected = [copy[d] if take_copy[d] else learned[d] for d in (0, 1)]
                        after = perfect(selected, initial, j)
                        if len(before) == 4:
                            self.assertEqual(after, before)
                        counts[model, rule].update(
                            substitutions=sum(take_copy), directions=1, full=int(len(after) == 4),
                            three_lost=int(protected <= original and not protected <= after),
                            protected_rows_lost=len((protected & original) - after),
                            unprobed_rows_rescued=len((protected & original & after) - before - query),
                            correct_destination_lost=int(j in before and j not in after),
                            wrong_destination_repaired=int(j not in before and j in after),
                        )
            self.assertEqual(set(counts), {(m, k) for m, obj in expected[stage].items() for k in obj})
            for (model, rule), tally in counts.items():
                self.assertEqual(dict(tally), {k: expected[stage][model][rule][k] for k in tally})


if __name__ == "__main__":
    unittest.main()
