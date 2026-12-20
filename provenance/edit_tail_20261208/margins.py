"""Compare the four choices separating two edit addresses with their exact diagonal shams."""

from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median


def summarize(observations):
    deltas = [after - before for before, after in observations]
    return dict(n=len(deltas), increased=sum(x > 0 for x in deltas),
                decreased=sum(x < 0 for x in deltas), unchanged=deltas.count(0),
                median_change=median(deltas), median_sham=median(x for x, _ in observations),
                median_swapped=median(y for _, y in observations),
                sham_source_choices=sum(x > 0 for x, _ in observations),
                swapped_source_choices=sum(y > 0 for _, y in observations))


def replay(directory):
    previous = directory.parent / "cross_donor_20261208"
    source = json.loads((previous / "panel.json").read_bytes())
    cases = {(r["id"], r["menu_order"]): r for r in source["cases"]}
    earlier = json.loads((previous / "result.json").read_bytes())
    qualified = {(u["table"], u["clause"], u["menu_order"], u["op"]) for u in earlier["units"]
                 if u["category"] == "edit_default" and u["retained"]}
    observations = defaultdict(lambda: defaultdict(list))
    raw = directory / "native/records.jsonl.gz"
    if hashlib.sha256(raw.read_bytes()).hexdigest() != json.loads((directory / "native/closed.json").read_bytes())["records_sha256"]:
        raise ValueError("Wrong native judgments")
    with gzip.open(raw, "rt") as stream:
        for record in map(json.loads, stream):
            case = cases[record["id"], record["menu_order"]]
            group = case["table"], case["clause"], case["menu_order"]
            for i in range(4):
                ri = f"set{i}"
                cells = record["cells"][ri]
                sham = {(x["row"], x["order"]): x for x in cells[ri]["judgments"]}
                for j in range(4):
                    if j == i:
                        continue
                    sj = f"set{j}"
                    cohorts = ["all"]
                    if (*group, ri) in qualified:
                        cohorts.append("primary")
                        if (*group, sj) in qualified:
                            cohorts.append("both_qualified")
                    for q in cells[sj]["judgments"]:
                        row, order = q["row"], q["order"]
                        recipient_action = case["donor"] if row == i else case["rows"][row]
                        source_action = case["donor"] if row == j else case["rows"][row]
                        if source_action == recipient_action:
                            continue
                        diag = sham[row, order]
                        if diag["prompt_sha256"] != q["prompt_sha256"]:
                            raise ValueError("Sham and exchange received different questions")
                        sign = 1 if source_action == order else -1
                        pair = (sign * (diag["a"] - diag["b"]), sign * (q["a"] - q["b"]))
                        for cohort in cohorts:
                            observations[cohort]["source_row" if row == j else "recipient_row"].append(pair)
    out = {}
    for cohort, n in (("all", 324), ("primary", 63), ("both_qualified", 16)):
        values = observations[cohort]
        if [len(values[k]) for k in ("source_row", "recipient_row")] != [2 * n, 2 * n]:
            raise ValueError(f"Unexpected discriminating cells for {cohort}")
        out[cohort] = {name: summarize(items) for name, items in values.items()}
        out[cohort]["both_rows"] = summarize(values["source_row"] + values["recipient_row"])
    return out


if __name__ == "__main__":
    print(json.dumps(replay(Path(__file__).resolve().parent), indent=2, sort_keys=True))
