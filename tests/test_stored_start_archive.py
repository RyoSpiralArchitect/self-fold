"""Verify the frozen report cohorts and paired counts directly from exported rows."""
from collections import Counter, defaultdict
import csv
from itertools import product
import json
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parents[1]/"provenance/stored_start_20261227"
FOUR = range(4)
TWO = range(2)
CYCLE = (2, 0, 1, 3)


def table(name):
    with (HERE/(name+".csv")).open(newline="") as file:
        yield from csv.DictReader(file)


def load(name):
    return json.loads((HERE/(name+".json")).read_bytes())


class ArchivedWriting(unittest.TestCase):
    def test_denominators(self):
        data = list(table("writing"))
        self.assertEqual(len(data), 4608)
        self.assertEqual(len({(x["id"], x["s"]) for x in data}), 4608)
        self.assertEqual(sum(int(x["archived"]) for x in data), 1536)
        for k in FOUR:
            selected = [x for x in data if int(x["s"]) == k]
            self.assertEqual(len(selected), 1152)
            self.assertEqual({int(x["requested"]) for x in selected}, {(k+1)%4})
            self.assertEqual({int(x["requested_first"]) for x in selected}, {CYCLE[(k+1)%4]})
            self.assertEqual({int(x["source_first"]) for x in selected}, {CYCLE[k]})
            self.assertEqual(Counter(x["equal_first"] for x in selected), {"1": 384, "0": 768})
            for x in selected:
                self.assertEqual(x["target"], format(int(x["mask"]), "04b")[::-1])
                self.assertEqual(sum(a != b for a, b in zip(x["target"], x["emitted"], strict=True)),
                                 int(x["wrong"])+int(x["missing"]))
            by_start = load("writing")["by_start"][str(k)]
            for name in ("exact", "eos", "tokens", "missing", "wrong", "requested_error", "stored_error"):
                self.assertEqual(sum(int(x[name]) for x in selected), by_start["all"][name])

    def test_grouping(self):
        groups = defaultdict(list)
        for row in table("writing"):
            mask = int(row["mask"])
            groups[row["noun"], row["names"], min(mask, 15-mask), row["clause"], row["s"]].append(row)
        self.assertEqual(len(groups), 1152)
        quartets = list(table("quartets"))
        self.assertEqual(len(quartets), 288)
        for item, k in product(quartets, FOUR):
            records = groups.pop((item["noun"], item["names"], int(item["mask"]), item["clause"], str(k)))
            self.assertEqual(len(records), 4)
            self.assertEqual(len({(x["donor"], x["mask"]) for x in records}), 4)
            self.assertEqual(int(item[str(k)]), int(all(x["exact"] == "1" for x in records)))
        patterns = Counter("".join(item[str(k)] for k in FOUR) for item in quartets)
        self.assertEqual(patterns, load("writing")["exact_patterns"])
        self.assertEqual(patterns["1111"], load("writing")["all_starts_exact"])

    def test_first_requested_action_and_donor(self):
        counts, misses = Counter(), Counter()
        for row in table("writing"):
            j = int(row["requested_first"])
            truth = row["target"][j]
            key = int(row["s"]), (truth != row["donor"], truth != "0")
            counts[key] += 1
            misses[key] += row["emitted"][j] != truth
            self.assertEqual(row["target"].count("1"), row["emitted"].count("1"))
            self.assertEqual(int(row["wrong"]), 2*(1-int(row["exact"])))
        self.assertEqual(len(counts), 16)
        self.assertEqual(set(counts.values()), {288})
        labels = [(True, True), (True, False), (False, True), (False, False)]
        self.assertEqual([[misses[i, mode] for mode in labels] for i in FOUR],
                         [[6, 8, 0, 0], [39, 0, 1, 0], [25, 0, 4, 0], [190, 6, 9, 0]])
