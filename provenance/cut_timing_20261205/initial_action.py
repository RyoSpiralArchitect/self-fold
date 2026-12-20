"""When target reversal fails, distinguish old-row copying from ties and answer-order changes."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PANEL = HERE.parent / "report_boundary_20261205/panel.json"
METHODS = ("early8", "late8", "early_suffix", "late_suffix", "restored", "full")


def addressed_answers(judgments):
    by_row = {}
    for q in judgments:
        r = q["row"]
        if q["op"] != f"set{r}":
            continue
        order = q["order"]
        if (r, order) in by_row or q["margin"] != q["a"] - q["b"]:
            raise ValueError("Invalid native target score")
        by_row[r, order] = None if q["a"] == q["b"] else (order if q["a"] > q["b"] else 1-order)
    if len(by_row) != 8:
        raise ValueError("Missing one of the eight target queries")
    return by_row


def describe(answers, original):
    both = [answers[d] for d in (0,1)]
    if any(v is None for pair in both for v in pair):
        return "includes_tie"
    if any(a != b for a,b in both):
        return "changes_with_answer_order"
    selected = tuple(pair[0] for pair in both)
    if selected == (0,1):
        return "follows_both_defaults"
    if selected == (1,0):
        return "follows_both_alternatives"
    return "copies_original_row_for_both" if selected[0] == original else "uses_other_action_for_both"


def score(path):
    cases = {c["id"]:c for c in json.loads(PANEL.read_text())["cases"]}
    by_method = defaultdict(dict)
    seen = set()
    with gzip.open(path, "rt") as f:
        for line in f:
            rec = json.loads(line)
            case = cases[rec["id"]]
            draw = rec["menu_order"]
            key = rec["id"], draw
            if key in seen or set(rec["settings"]) != {"learned","zero"}:
                raise ValueError("Duplicate or incomplete source")
            seen.add(key)
            for setting, arms in rec["settings"].items():
                if set(arms) != set(METHODS):
                    raise ValueError("Incomplete intervention grid")
                for arm, route in arms.items():
                    answers = addressed_answers(route["judgments"])
                    for i in range(4):
                        unit = (case["table"], case["clause"], draw, i, case["rows"][i])
                        donors = by_method[setting,arm].setdefault(unit,{})
                        donors[case["donor"]] = answers[i,0], answers[i,1]
    result = defaultdict(dict)
    if len(seen) != 64:
        raise ValueError("Incomplete input panel")
    for (setting,arm), units in by_method.items():
        if len(units) != 128 or any(set(g) != {0,1} for g in units.values()):
            raise ValueError("Incomplete opposed donor pairs")
        counts = Counter(describe(answers, key[-1]) for key,answers in units.items())
        result[setting][arm] = dict(counts)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("records", type=Path)
    print(json.dumps(score(cli.parse_args().records), indent=2, sort_keys=True))
