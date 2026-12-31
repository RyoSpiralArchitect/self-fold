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


def endpoints(rows, metric):
    states = Counter((int(a[metric]), int(b[metric])) for a, b in rows)
    both, gain, loss, neither = [states[ab] for ab in [(1, 1), (0, 1), (1, 0), (0, 0)]]
    return dict(n=sum(states.values()), old=both+loss, new=both+gain, both=both,
                gain=gain, loss=loss, net=gain-loss, neither=neither)


class ArchivedRead(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid = defaultdict(dict)
        for x in table("pairs"):
            cell = cls.grid[x["kind"], int(x["s"]), int(x["r"])]
            if x["key"] in cell:
                raise ValueError("Duplicate observation")
            cell[x["key"]] = x

    @classmethod
    def tearDownClass(cls):
        cls.grid.clear()

    def test_support(self):
        self.assertEqual(set(self.grid), set(product(("written", "given"), FOUR, FOUR)))
        previous = self.grid["written", 0, 0]
        self.assertEqual(len(previous), 1152)
        for cell in self.grid.values():
            self.assertEqual(cell.keys(), previous.keys())
        self.assertEqual(sum(int(x["passed"]) for x in previous.values()), 98)
        focus = {k for k, x in previous.items() if x["j"] == "2" and x["exact"] == x["kept"] == "1"}
        self.assertEqual(len(focus), 252)
        self.assertEqual(sum(int(previous[k]["target_own"]) for k in focus), 42)
        self.assertTrue(all(previous[k]["any_follow"] == "1" for k in focus))

    def test_follow_requires_both_tables(self):
        counts = defaultdict(Counter)
        for s, r in product(FOUR, repeat=2):
            for x in self.grid["given", s, r].values():
                j = int(x["j"])
                group = counts[CYCLE[r] == j]
                for index in range(8):
                    # The first four comparisons use the initial assignment,
                    # the last four use its complement as the internal origin.
                    original = ((int(x["mask"]) >> j) & 1) ^ (index // 4)
                    a, b = x["choices"][2*index:2*index+2]
                    group["n"] += 1
                    group["follow"] += a == str(original) and b == str(1-original)
                    group["replacement_only"] += b == str(1-original)
        self.assertEqual(counts[True], dict(n=36864, follow=25840, replacement_only=31475))
        self.assertEqual(counts[False], dict(n=110592, follow=51531, replacement_only=75552))

    def test_keep_the_original_and_recover_the_opposite(self):
        # Within each origin the two owners have defaults 0 and 1,
        # each tested in both answer orders. Alternate the two displays.
        def passes(row, flip):
            return row["choices"][flip::2] == "00110011"

        before = self.grid["written", 0, 0]
        after = self.grid["written", 0, 3]
        keys = [k for k, x in before.items() if x["j"] == "2" and x["exact"] == x["kept"] == "1"
                and passes(x, 0)]
        self.assertEqual(len(keys), 42)
        self.assertFalse(any(passes(before[k], 1) for k in keys))
        self.assertTrue(all(after[k]["kept"] == "1" for k in keys))
        joint = Counter((passes(after[k], 0), passes(after[k], 1)) for k in keys)
        self.assertEqual(joint, {(True, True): 5, (True, False): 9,
                                 (False, True): 13, (False, False): 15})
        self.assertEqual(sum(int(after[k]["passed"]) for k in keys), 5)

    def test_operational_at_same_stored_input(self):
        result = load("decisions")
        pairs = [(old, self.grid["written", s, s][k])
                 for s in (1, 2, 3) for k, old in self.grid["written", s, 0].items()]
        targeted = [(old, self.grid["written", 0, 3][k])
                    for k, old in self.grid["written", 0, 0].items() if old["j"] == "2"]
        for data, values in ((pairs, result["match"]["pooled"]), (targeted, result["preceding"]["on_off"])):
            for field in ("passed", "target", "kept"):
                self.assertEqual(endpoints(data, field), values["all"][field])
                for c in ("0", "1"):
                    self.assertEqual(endpoints((ab for ab in data if ab[0]["clause"] == c), field),
                                     values["by_clause"][c][field])
        self.assertEqual(len(pairs), 3456)
        self.assertEqual(len(targeted), 288)

    def test_position_contrasts_by_marginal_totals(self):
        results = load("effects")
        for kind in ("given", "written"):
            totals = defaultdict(Counter)
            for s, r in product(FOUR, repeat=2):
                for x in self.grid[kind, s, r].values():
                    j = int(x["j"])
                    n = x["motion"].count("F")
                    for effect, label in (("visible", CYCLE[r] == j),
                                          ("stored", CYCLE[s] == j), ("address", j == 2),
                                          ("matching", s == r)):
                        totals[effect][label] += n
            for effect, tally in totals.items():
                k = results[kind][effect]
                change = k["follow_events"] if effect == "matching" else k["all"]
                self.assertEqual(change["n"], 110592)
                self.assertEqual(change["new"], 3*tally[True])
                self.assertEqual(change["old"], tally[False])
                self.assertEqual(change["net"], change["gain"]-change["loss"])

    def test_reuse_search_without_the_evaluated_clause(self):
        actual = list(table("reuse"))
        self.assertEqual(len({(p["s"], p["key"]) for p in actual}), 4608)
        self.assertEqual(len(actual), 4608)
        reference, selected, evaluations = [], [], 0
        for p in actual:
            s = int(p["s"])
            old = self.grid["written", s, s][p["key"]]
            ref = p["key"].rsplit("-c", 1)[0]+f"-c{1-int(old['clause'])}-j{old['j']}"
            self.assertEqual(p["inspect"], ref)
            winner = s
            found = False
            for step, delta in enumerate((0, 3, 1, 2), 1):
                r = (s+delta)%4
                answers = self.grid["written", s, r][ref]["choices"]
                evaluations += 16
                if answers in ("00001111"*2, "11110000"*2):
                    winner, found = r, True
                    break
            self.assertEqual((winner, int(found), step*16), (int(p["r"]), int(p["found"]), int(p["queries"])))
            reference.append(old)
            selected.append(self.grid["written", s, winner][p["key"]])
        totals = load("reuse")["all.all"]
        self.assertEqual(evaluations, totals["cost"])
        for field in ("passed", "target", "kept"):
            self.assertEqual(endpoints(zip(reference, selected, strict=True), field),
                             totals["match_to_choice"][field])
