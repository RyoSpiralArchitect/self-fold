"""Choice-only diagnostics can miss stable mistakes. Never score a tie as a pass."""
from collections import Counter
import csv
from itertools import product
import json
import unittest

from provenance.row_order_20261226 import stability as s


def rows(name):
    with (s.HERE / f"{name}.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


class DisplayStability(unittest.TestCase):
    def test_blind_to_simultaneous_reversal(self):
        target = {k: (str(k[1]),)*2 for k in s.ALL}
        inverted = {k: (str(1-k[1]),)*2 for k in s.ALL}
        constant = dict.fromkeys(s.ALL, ("0", "0"))
        for keys in s.SCREENS.values():
            self.assertEqual(s.screen(target, keys), (True, True))
            self.assertEqual(s.screen(inverted, keys), (True, True))
            self.assertFalse(s.target_ok(inverted, keys))
            self.assertEqual(s.screen(constant, keys), (True, False))
        for failure in (("x", "x"), ("x", "0"), ("0", "1")):
            self.assertEqual(s.screen({**target, s.ALL[-1]: failure}, s.ALL), (False, False))
        self.assertEqual(s.screen({**target, s.ALL[-1]: ("0", "0")}, s.ALL), (True, False))

    def test_either_order_scores_physical_name(self):
        votes = [[4, 3, 10], [3, 4, 11], [3, 3, 11], [3, 3, 10]]
        self.assertEqual([s.physical(votes, i, o) for i in (0, 1) for o in (0, 1)], ["0", "0", "x", "x"])
        with self.assertRaises(ValueError):
            s.physical([[0, float("nan"), 1]], 0, 0)

    def test_independent_recount_on_both_panels(self):
        # Flat choices use owner blocks of length four, with own and
        # opposed display alternating. Do not call screen or target_ok.
        observed = rows("stability")
        regimes = Counter(row["route"] for row in observed)
        self.assertEqual(regimes, {**dict.fromkeys(s.NEW, 1152), **dict.fromkeys(s.DEV, 384)})
        self.assertEqual(len(observed), len({(r["route"], r["table"], r["clause"], r["j"]) for r in observed}))
        checks = Counter()
        reset = Counter()
        for row in observed:
            k, a = row["route"], row["choices"]
            self.assertEqual(len(a), 16)
            self.assertLessEqual(set(a), set("01x"))
            stable = a[::2] == a[1::2] and "x" not in a
            correct = a == "00001111"*2
            consistent = correct or a == "11110000"*2
            self.assertEqual(row["target"] == "1", correct)
            checks[k, "correct"] += correct
            checks[k, "stable"] += stable
            checks[k, "consistent"] += consistent
            if k != "reset":
                continue
            protected = row["kept"] == "48"
            reset[correct, protected] += 1
            if protected:
                self.assertEqual(row["exact"], "1")
                mask, j = int(row["mask"]), int(row["j"])
                for pos in range(0, 16, 2):
                    initial = ((mask >> j) & 1) ^ (pos//8)
                    pair = a[pos:pos+2]
                    if "x" in pair:
                        reset["tie"] += 1
                    elif pair[0] != pair[1]:
                        reset["follows" if int(pair[0]) == initial else "opposes"] += 1
                    else:
                        reset["correct" if int(pair[0]) == pos//4 % 2 else "wrong"] += 1
        self.assertEqual([reset[x] for x in product((False, True), repeat=2)], [170, 868, 16, 98])
        summary = json.loads((s.HERE / "stability_motion.json").read_bytes())
        for key in ("tie", "correct", "wrong", "follows", "opposes"):
            self.assertEqual(summary["all"][key], reset[key])
            self.assertEqual(sum(summary[str(j)][key] for j in range(4)), reset[key])
        self.assertEqual(summary["2"]["any_follow"], 252)
        self.assertEqual(summary["2"]["pairs"], 252)
        self.assertEqual(summary["2"]["crossed_target"], 0)
        self.assertEqual(summary["all"]["only_follow_errors"], 599)
        for row in rows("stability_units"):
            if row["unit"] == "both_origins":
                for metric in ("correct", "stable", "consistent"):
                    self.assertEqual(checks[row["route"], metric], int(row[metric]))
                self.assertEqual(row["correct"], row["consistent"])
        self.assertEqual(checks["original", "stable"] - checks["original", "correct"], 2)

    def test_subset_costs_and_wrong_destinations(self):
        checks = rows("stability_screens")
        self.assertEqual(len(checks), 9*7*2)
        misses = {}
        for row in checks:
            if row["route"] == "reset" and row["check"] == "consistent":
                misses[row["subset"]] = int(row["destination_miss"])
                self.assertEqual(int(row["pass_count"])-int(row["endpoint_miss"]), 98)
                self.assertEqual(int(row["pass_count"])-int(row["destination_miss"]), 114)
        self.assertEqual(misses, {"origin0.order0": 112, "origin0.order1": 191, "origin1.order0": 210,
                                  "origin1.order1": 116, "both.order0": 70, "both.order1": 40, "all": 0})

    def test_matches_every_earlier_cell(self):
        def index(data, tag):
            return {(r["table"], r["clause"], r["j"], tag(r)):
                    (int(r["target_hits"]), int(r["protected_hits"])) for r in data}
        fresh = index(rows("fresh_decisions"), lambda r: r["route"])
        dev = index(rows("reader"), lambda r: (r["visible"], r["shift"]))
        for row in rows("stability"):
            table, c, j, route = (row[k] for k in ("table", "clause", "j", "route"))
            mask, choices, protected = int(row["mask"]), row["choices"], 0
            for origin, flip in product((0, 1), repeat=2):
                start = 15-mask if origin else mask
                visible = 15-start if flip else start
                name = f"{table.rsplit('-', 1)[0]}-{start:02}"
                if route.startswith("dev"):
                    hits, kept = dev[name, c, j, (str(visible), route[-1])]
                else:
                    hits, kept = fresh[name, c, j, route+(".opposite" if flip else ".own")]
                actual = choices[origin*8+flip:origin*8+8:2]
                self.assertEqual(hits, sum(a == b for a, b in zip(actual, "0011", strict=True)))
                protected += kept
            self.assertEqual(protected, int(row["kept"]))
