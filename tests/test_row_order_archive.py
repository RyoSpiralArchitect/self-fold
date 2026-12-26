"""Falsifiable claims about the archived contrasts, without a model or network."""
from collections import Counter
import csv
from itertools import product
import json
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parents[1] / "provenance/row_order_20261226"


def summary(name):
    return json.loads((HERE / f"{name}.json").read_bytes())


def rows(name):
    with (HERE / f"{name}.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


class ArchivedOrders(unittest.TestCase):
    def test_follow_the_same_fifty_eight(self):
        data = rows("writer")
        self.assertEqual(len(data), 4224)
        failures = {s["id"] for s in data if s["arm"] == "original" and s["exact"] == "0"}
        self.assertEqual(len(failures), 58)
        errors, seen = Counter(), Counter()
        for row in data:
            if row["arm"] not in ("original", "both1", "both2", "both3"):
                continue
            j = int(row["first_input"])
            self.assertEqual(row["first_requested"], str(j))
            given, required = row["emitted"], row["expected"]
            if row["exact"] == "0":
                self.assertNotEqual(given[j], required[j])
                errors[j] += 1
            if row["id"] in failures and j != 2:
                self.assertEqual(given[2], required[2])
                seen[required[2] == required[j], given[j] != required[j]] += 1
        self.assertEqual(errors, {0: 50, 1: 39, 2: 58, 3: 56})
        self.assertEqual(seen, {(True, True): 40, (True, False): 18, (False, False): 116})

    def test_same_writing_two_displays(self):
        data = rows("order_pairs")
        index = {(s["table"], s["clause"], s["j"], s["shift"]): s for s in data}
        self.assertEqual(len(index), len(data))
        self.assertEqual(len(index), 384*4)
        totals = Counter()
        for (t, c, j, k), row in index.items():
            stored = index[t, c, j, "0"]
            exact = row["exact"] == "1"
            self.assertEqual(row["written"] == "1", exact and row["supplied"] == "1")
            self.assertEqual(row["reset"] == "1", exact and stored["supplied"] == "1")
            if k == "1":
                totals[stored["written"], row["written"], row["reset"]] += 1
        self.assertEqual(sum(n for (o, _, _), n in totals.items() if o == "1"), 2)
        self.assertEqual(sum(n for (_, w, _), n in totals.items() if w == "1"), 9)
        self.assertEqual(sum(n for (_, _, r), n in totals.items() if r == "1"), 26)
        self.assertEqual(sum(n for (o, w, _), n in totals.items() if o == w == "1"), 0)

    def test_witness_all_answers_by_address(self):
        report = summary("read_witness")
        self.assertEqual(report["counts"]["n"], 192)
        self.assertEqual(report["counts"]["reset"], 1)
        example, = report["passing"]
        answers = example["answers"]
        self.assertEqual((example["noun"], example["mask"], example["command"]), ("tablets", 3, 1))
        self.assertEqual(len(answers), 192)
        for k in range(4):
            observed = Counter()
            for a, b, clause, d in product((3, 12), (3, 5, 6, 9, 10, 12), range(2), range(2)):
                values = answers[f"{a}.{clause}.{b}.{k}.{d}"]
                self.assertEqual(len(values), 8)
                for pos, response in enumerate(values):
                    address = pos//2
                    goal = d if address == 1 else (b >> address) & 1
                    observed["target" if address == 1 else "protected"] += response == str(goal)
            for name in ("target", "protected"):
                self.assertEqual(observed[name], example["by_order"][k][name])
            self.assertEqual(sum(observed.values()), (384, 380, 373, 338)[k])
