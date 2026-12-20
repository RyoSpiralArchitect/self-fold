"""Replay the four-table intact-teacher calibration from its sealed raw observations."""

import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

from pilot_panel import OPERATIONS, families, gold, questions, render, tables


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    return sha256(value).hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def counts(rows):
    return {
        "total": len(rows),
        "correct": sum(row["correct"] for row in rows),
        "greedy_correct": sum(row["greedy_correct"] for row in rows),
        "ties": sum(row["margin"] == 0 for row in rows),
    }


def verify(directory):
    closure = read_json(directory / "closed.json")
    check(set(closure) == {"host.json", "protocol.json", "parity.json", "states.jsonl",
                           "predictions.jsonl", "result.json"}, "Unexpected closure inventory")
    for name, checksum in closure.items():
        check(digest((directory / name).read_bytes()) == checksum, f"Hash mismatch: {name}")

    spec = read_json(directory / "protocol.json")
    panel = tables("dev")
    forms = families("dev")
    ops = ("pre", *OPERATIONS)
    check(spec["tables"] == panel and spec["forms"] == list(forms)
          and spec["operations"] == OPERATIONS and spec["expected_count"] == 1536,
          "Protocol differs from the development panel")
    check(spec["commit"] == "85d0494153cd11ddf293a2d8ba35620c1c97d769"
          and spec["checkpoint"] == "11c9b309abf73637e4b6f9a3fa1e92e615547819"
          and spec["paired_writer"] == "e40d37936a338f16814e643fdb8a5d55e31da4d6b9bef11482c8f631aeaac534"
          and spec["width"] == 384, "Unexpected source or model identity")
    check(spec["labels"] == [235280, 235305], "Unexpected A/B vocabulary IDs")
    parity = read_json(directory / "parity.json")
    check(set(parity) == {"pre", "set0"} and all(v["verified"] == 8 for v in parity.values()),
          "Incomplete historical-host comparison")

    expected = {(t["id"], form, d, c): t for t in panel for form in forms
                for d in (0, 1) for c in (0, 1)}

    def identity(row):
        return row["table"], row["form"], row["donor"], row["clause"]

    snapshots = [json.loads(line) for line in (directory / "states.jsonl").read_text().splitlines()]
    check(len(snapshots) == len(expected) and {identity(s) for s in snapshots} == expected.keys(),
          "Missing or repeated snapshot")
    for snapshot in snapshots:
        table = expected[identity(snapshot)]
        text = render(table, snapshot["form"], snapshot["donor"], snapshot["clause"])
        check(snapshot["text_sha256"] == digest(text.encode()), "Source/report digest differs")
        states = snapshot["states"]
        check(set(states) == set(ops), "Unexpected state operations")
        check(states["pre"]["next_position"] == spec["width"] + 8, "Unexpected initial rotary position")
        for op, state in states.items():
            check(len(bytes.fromhex(state["sha256"])) == 32 and state["physical"] > 8,
                  "Invalid full-state receipt")
            if op != "pre":
                check(state["physical"] > states["pre"]["physical"] and
                      state["physical"] - states["pre"]["physical"] ==
                      state["next_position"] - states["pre"]["next_position"],
                      "Edit did not extend the full state")

    prompts = {t["id"]: {(q["row"], q["order"]): digest(q["text"].encode())
                         for q in questions(t)} for t in panel}
    predictions = [json.loads(line) for line in (directory / "predictions.jsonl").read_text().splitlines()]
    keys = {(*identity(r), r["op"], r["row"], r["order"]) for r in predictions}
    grid = {(*key, op, i, j) for key in expected for op in ops for i in range(4) for j in (0, 1)}
    check(len(predictions) == 1536 and keys == grid, "Missing, repeated or stray observation")
    for row in predictions:
        table = expected[identity(row)]
        label = gold(table, row["donor"], row["op"], row["row"], row["order"])
        margin = row["a"] - row["b"]
        check(row["gold"] == label and row["prompt_sha256"] == prompts[table["id"]][row["row"], row["order"]],
              "Formal answer or prompt differs")
        check(isfinite(margin) and row["margin"] == margin and
              row["correct"] == (margin * (1 if label == "A" else -1) > 0) and
              row["greedy_correct"] == (row["greedy"] == spec["labels"][0 if label == "A" else 1]),
              "Raw logit or token score differs")

    result = read_json(directory / "result.json")
    check(result["predictions_sha256"] == closure["predictions.jsonl"] and not result["final_opened"] and
          result["counts"] == {"tables": 4, "renderings_per_table": 8, "decisions_per_rendering": 48,
                               "decisions": len(predictions)}, "Reported panel dimensions differ")
    strict_sets = []
    qualified = []
    for form in forms:
        group = [r for r in predictions if r["form"] == form]
        reported = result["form"][form]
        check(reported["all"] == counts(group), "Overall counts differ")
        parts = {
            "pre": [r for r in group if r["op"] == "pre"],
            "noop": [r for r in group if r["op"] == "noop"],
            "target": [r for r in group if r["op"] == f"set{r['row']}"],
            "preserved": [r for r in group if r["op"].startswith("set") and r["op"] != f"set{r['row']}"],
        }
        check(reported["parts"] == {p: counts(rs) for p, rs in parts.items()}, "Stage counts differ")
        strict = set()
        reversals = {f"set{i}": 0 for i in range(4)}
        for tab in panel:
            block = [r for r in group if r["table"] == tab["id"]]
            stages = {op: all(r["correct"] for r in block if r["op"] == op) for op in ops}
            opposed = {f"set{i}": all(r["correct"] for r in block if r["op"] == f"set{i}" and r["row"] == i)
                       for i in range(4)}
            complete = all(stages.values())
            check(reported["tables"][tab["id"]] == dict(all_checks=complete, stages=stages,
                  opposed_reversals=opposed, correct=sum(r["correct"] for r in block)),
                  "Per-table results differ")
            if complete:
                strict.add(tab["id"])
            for op, value in opposed.items():
                reversals[op] += value
        passed = len(strict) >= 3 and min(reversals.values()) >= 3
        check(reported["strict"] == sorted(strict) and reported["opposed_target_tables"] == reversals
              and reported["passes"] == passed, "Per-form qualification differs")
        strict_sets.append(strict)
        qualified.append(passed)
    joint = sorted(set.intersection(*strict_sets))
    check(result["jointly_strict"] == joint and result["calibrated"] == (all(qualified) and len(joint) >= 3),
          "Joint qualification differs")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory containing closed.json and its raw artifacts")
    summary = verify(parser.parse_args().directory)
    print(f"Replayed {summary['counts']['decisions']} native choices. Calibrated = {summary['calibrated']}")
