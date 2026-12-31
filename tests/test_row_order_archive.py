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

    def test_preserve_the_failed_choice_and_the_retrospective_ceiling(self):
        outcome = summary("fresh_selected_writing")
        self.assertFalse(outcome["passed"])
        self.assertEqual(outcome["quartet"]["all"],
                         dict(n=288, original=90, reset=275, syntax=275, mirror=281, cue=277))
        later = summary("disagreement")
        main = later["primary"]
        counts = Counter()
        for cell, group in main["disagreement"].items():
            counts.update(group)
            if cell == "01":
                self.assertEqual(group, {"only_original": 9})
            else:
                self.assertNotIn("only_original", group)
        self.assertEqual(counts, {"both": 934, "only_shifted": 204, "only_original": 9, "neither": 5})
        self.assertEqual(main["cases"]["picked"], 1152-counts["neither"])
        self.assertEqual(later["development_2"]["cases"]["lost_available"], 60)
        # A later analysis must not change any original decision.
        frozen = summary("fresh_choices")["predictions"]
        self.assertEqual(len(frozen), 1152)
        self.assertEqual(sum(p["cue"] == 0 for p in frozen.values()), 2)
        self.assertEqual(sum(p["mirror"] == 0 for p in frozen.values()), 7)

    def test_new_words_and_secondary_source_start(self):
        quartets = rows("fresh_quartets")
        cells = Counter((s["noun"], s["adjectives"]) for s in quartets)
        self.assertEqual(len(cells), 8*6)
        self.assertEqual(set(cells.values()), {6})
        self.assertEqual(Counter((s["original"], s["next"]) for s in quartets),
                         {("True", "True"): 88, ("True", "False"): 2, ("False", "True"): 187,
                          ("False", "False"): 11})
        auxiliary = rows("fresh_aux")
        self.assertEqual(len(auxiliary), 192)
        for word in ("large small", "green yellow"):
            pair = [s for s in auxiliary if s["adjectives"] == word]
            self.assertEqual(len(pair), 96)
            for control in ("matched", "fixed"):
                self.assertGreater(sum(x["advance"] == "True" for x in pair),
                                   sum(x[control] == "True" for x in pair))
        stops = summary("fresh_writer")["stops"].values()
        self.assertEqual(sum(x["eos"] for x in stops), 3456)
        self.assertFalse(any(x["length"] for x in stops))

    def test_repair_uses_the_same_people_commands_and_presentations(self):
        # Reconstruct the signed A/B answers directly from the archived triples.
        # Neither the writer's exactness check nor the normal scoring modules enter.
        import gzip

        def load_stage(stage, bank):
            with gzip.open(HERE/stage/(bank+".jsonl.gz")) as stream:
                return {x["id"]: x for x in map(json.loads, stream)}

        def score(ids, route, visible, j):
            hit = [True]*4
            for person, rid in enumerate(ids):
                trial = answers[rid]
                cell = trial["edits"]["set"+str(j)]["cells"][trial["aliases"][route]]
                for pos, (a, b, _) in enumerate(cell["votes"]):
                    row, order = divmod(pos, 2)
                    goal = person if row == j else (visible >> row) & 1
                    hit[row] &= (a > b if order == goal else b > a)
            return hit[j], all(hit[:j]+hit[j+1:])

        chosen = {(x["table"], int(x["clause"]), int(x["j"])): x for x in rows("tradeoff")}
        audit = Counter()
        addresses = ("OFF/OFF", "OFF/ON", "ON/OFF", "ON/ON")
        for bank in ("reed", "fern", "moss", "pine"):
            answers = load_stage("evaluate", bank)
            text = load_stage("transfer", bank)
            cases = summary(f"fresh/{bank}")["cases"]
            for case in cases:
                m = case["mask"]
                if m >= 8 or case["donor"]:
                    continue
                table, clause = case["table"], case["clause"]
                prefix = table.rsplit("-", 1)[0]
                ids = {x: [f"{prefix}-{x:02}-c{clause}-d{p}" for p in (0, 1)] for x in (m, 15-m)}
                for j in range(4):
                    saved = chosen.pop((table, clause, j))
                    reports_work = False
                    for x, rr in ids.items():
                        before = score(rr, "original.text", x, j)
                        reports_work |= before[0]
                        showed = [f"{case['options'][p]} applies at {addresses[j]}."
                                  in text[rid]["reports"]["original"]["text"].splitlines()
                                  for p, rid in enumerate(rr)]
                        if all(showed):
                            audit["writes_defaults"] += 1
                            audit["report_reverses"] += before[0]
                            audit["report_complete"] += all(before)
                            audit["after_reverses"] += score(rr, "reset.text", x, j)[0]
                    steps = []
                    for label, route in (("old", "original"), ("new", "reset")):
                        checks = [score(ids[a], route+(".own" if a == b else ".opposite"), b, j)
                                  for a, b in product(ids, repeat=2)]
                        result = tuple(all(items) for items in zip(*checks, strict=True))
                        self.assertEqual(result, tuple(saved[label+"_"+k] == "True" for k in ("target", "kept")))
                        self.assertEqual(all(result), saved[label+"_joint"] == "True")
                        steps.append(result)
                    before, after = steps
                    if not all(before) and all(after):
                        audit["repairs"] += 1
                        audit["target_already_correct"] += before[0]
                        audit["one_or_more_text_targets"] += reports_work
        self.assertFalse(chosen)
        self.assertEqual(dict(audit), dict(writes_defaults=207, report_reverses=207, report_complete=31,
                                          after_reverses=1, repairs=87, target_already_correct=77,
                                          one_or_more_text_targets=0))
