"""Descriptive replay with one vote per exact pair of report texts, table and edited row."""

from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path


def summarize(units, labels):
    outcomes = Counter(u["category"] for u in units)
    retained = Counter(u["category"] for u in units if u["retained"])
    return dict(n=len(units), by_target={label: outcomes[label] for label in labels},
                by_target_with_retention={label: retained[label] for label in labels},
                retained=sum(retained.values()))


def audit(directory):
    panel_path, raw_path = directory / "panel.json", directory / "native/records.jsonl.gz"
    result = json.loads((directory / "result.json").read_bytes())
    for name, path in (("panel_sha256", panel_path), ("records_sha256", raw_path)):
        if hashlib.sha256(path.read_bytes()).hexdigest() != result["provenance"][name]:
            raise ValueError(f"Result is from a different {path.name}")
    panel = json.loads(panel_path.read_bytes())
    cases = {(c["id"], c["menu_order"]): c for c in panel["cases"]}
    with gzip.open(raw_path, "rt") as f:
        raw = {(r["id"], r["menu_order"]): r for r in map(json.loads, f)}

    grouped = {}
    expected = {(tuple(u["donor_ids"]), u["menu_order"], u["op"]) for u in panel["units"]}
    for u in result["units"]:
        op = u["op"]
        expected.remove((tuple(u["donor_ids"]), u["menu_order"], op))
        donors = [(rid, u["menu_order"]) for rid in u["donor_ids"]]
        if [cases[d]["donor"] for d in donors] != [0, 1]:
            raise ValueError("Donor ordering differs")
        key = (u["table"], tuple(cases[d]["text"] for d in donors), op)
        # Preserve both donor directions, both branches, all rows and both answer orders.
        # Compare the logits and greedy token in addition to question identity and truth.
        native = []
        for donor in donors:
            for arm in ("sham", "crossed"):
                votes = sorted((j["row"], j["order"], j["prompt_sha256"], j["gold"],
                                j["a"], j["b"], j["margin"], j["greedy"])
                               for j in raw[donor]["routes"][arm]["judgments"] if j["op"] == op)
                if [(v[0], v[1]) for v in votes] != [(r, o) for r in range(4) for o in range(2)]:
                    raise ValueError("Incomplete donor/branch/row/answer-order cells")
                native.append(votes)
        fields = {k: u[k] for k in ("baseline_target", "baseline_retained", "baseline_joint", "category",
                                     "target_choices", "retained", "untouched_hits", "initial_target_action")}
        if key in grouped and grouped[key] != (fields, native):
            raise ValueError(f"Conflicting native judgments or scores on repeated {u['table']} {op}")
        grouped[key] = fields, native
    if expected:
        raise ValueError("Incomplete scored panel")

    labels = sorted(result["cohorts"]["all"]["by_target"])
    unique = [fields for fields, _ in grouped.values()]
    cohorts = {"all": unique, "baseline_joint": [u for u in unique if u["baseline_joint"]]}
    return {name: dict(presentations=result["cohorts"][name]["n"], **summarize(units, labels))
            for name, units in cohorts.items()}


if __name__ == "__main__":
    print(json.dumps(audit(Path(__file__).resolve().parent), indent=2, sort_keys=True))
