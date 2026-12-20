"""Compare donor ordering, single-state decisions, and transitions on the same tables."""

import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import median

DISPLAYS = ("fitted", "reversed")
EDITS = tuple(f"set{i}" for i in range(4))
OPERATIONS = ("pre", "noop", *EDITS)


def paired_outcome(scores):
    """One unit has two donor scores for each of two clause orders."""
    if set(scores) != {(clause, donor) for clause in (0, 1) for donor in (0, 1)}:
        raise ValueError("Incomplete matched unit")
    halves = [(scores[c, 1] - scores[c, 0]) / 2 for c in (0, 1)]
    midpoints = [(scores[c, 1] + scores[c, 0]) / 2 for c in (0, 1)]
    absolute = all(scores[c, 0] < 0 < scores[c, 1] for c in (0, 1))
    if absolute != all(d > abs(m) for d, m in zip(halves, midpoints, strict=True)):
        raise ValueError("Threshold and midpoint disagree")
    return dict(
        ordered=all(d > 0 for d in halves),
        absolute=absolute,
        halfgaps=halves,
        abs_midpoints=list(map(abs, midpoints)),
    )


def load(path):
    cases = defaultdict(lambda: defaultdict(dict))
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            r = json.loads(line)
            if r["method"] != "stage" or r["split"] != "test":
                continue
            key = (r["table"], r["form"])
            if r["table"] != r["held_table"] or r["display"] not in DISPLAYS or r["op"] not in OPERATIONS:
                raise ValueError("Unexpected evaluation context")
            unit = cases[r["display"], r["op"]][key]
            cell = (r["clause"], r["donor"])
            if cell in unit or not isfinite(r["score"]):
                raise ValueError("Repeated or nonfinite observation")
            unit[cell] = r["score"]
    if set(cases) != {(disp, op) for disp in DISPLAYS for op in OPERATIONS}:
        raise ValueError("Missing operation or display")
    contexts = set(cases["fitted", "pre"])
    if len(contexts) != 32 or any(set(group) != contexts for group in cases.values()):
        raise ValueError("Expected matching 32 physical table/form contexts at all operations")
    return {
        group: {key: paired_outcome(scores) for key, scores in unit.items()}
        for group, unit in cases.items()
    }


def summarize(values):
    return {
        "units": len(values),
        "ordered": sum(v["ordered"] for v in values),
        "absolute": sum(v["absolute"] for v in values),
        "ordered_only": sum(v["ordered"] and not v["absolute"] for v in values),
        "median_halfgap": median(d for v in values for d in v["halfgaps"]),
        "median_absolute_midpoint": median(m for v in values for m in v["abs_midpoints"]),
    }


def transitions(first, second):
    if first.keys() != second.keys():
        raise ValueError("Different matched contexts")
    return dict(
        total=len(first),
        both=sum(first[k] and second[k] for k in first),
        lost=sum(first[k] and not second[k] for k in first),
        gained=sum(not first[k] and second[k] for k in first),
        neither=sum(not first[k] and not second[k] for k in first),
    )


def assess(path):
    cases = load(path)
    output = {"prediction_sha256": sha256(path.read_bytes()).hexdigest(), "displays": {}}
    for display in DISPLAYS:
        groups = {op: cases[display, op] for op in OPERATIONS}
        stages = {op: summarize(list(group.values())) for op, group in groups.items()}
        stages["set"] = summarize([v for op in EDITS for v in groups[op].values()])
        changes = {}
        for metric in ("absolute", "ordered"):
            matched = {op: {k: v[metric] for k, v in g.items()} for op, g in groups.items()}
            matched["all4"] = {k: all(matched[op][k] for op in EDITS) for k in matched["pre"]}
            pairs = [("pre", "noop"), ("pre", "all4"), ("noop", "all4")]
            pairs.extend(("pre", op) for op in EDITS)
            changes[metric] = {f"{a}_to_{b}": transitions(matched[a], matched[b]) for a, b in pairs}
        output["displays"][display] = {"stages": stages, "transitions": changes}
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    payload = json.dumps(assess(args.predictions), ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.output.exists() and args.output.read_text() != payload:
        raise ValueError("Existing score differs")
    if not args.output.exists():
        args.output.write_text(payload)
