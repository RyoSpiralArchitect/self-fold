"""Examine whether a changed last table entry accompanies a changed name readout."""

from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.relay_distillation.pilot_panel import tables


def inspect(path):
    digest = sha256(path.read_bytes()).hexdigest()
    fit_record = json.loads((path.parent / "fit-receipt.json").read_bytes())
    if digest != fit_record["predictions_sha256"]:
        raise ValueError("Predictions differ from the closed fit")
    bank = {t["id"]: t for t in tables("train")}
    paired = defaultdict(dict)
    aligned = defaultdict(Counter)
    with gzip.open(path, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            table, display = bank[row["table"]], row["display"]
            order = table["display"] if display == "fitted" else table["display"][::-1]
            table_end = table["rows"][order[-1]]
            name = row["donor"] if row["clause"] == 1 else 1 - row["donor"]
            stage = "set" if row["op"].startswith("set") else row["op"]
            pred = None if row["last_name"] == 0 else int(row["last_name"] > 0)
            key = tuple(row[k] for k in ("table", "form", "op", "clause", "donor"))
            if display in paired[stage, key]:
                raise ValueError("Repeated display")
            paired[stage, key][display] = (table_end, name, pred)
            condition = "same" if table_end == name else "different"
            tally = aligned[stage, display, condition]
            tally["correct"] += pred == name
            tally["states"] += 1
    if len(paired) != 768 or any(set(v) != {"fitted", "reversed"} for v in paired.values()):
        raise ValueError("Unmatched display pairs")
    flips = defaultdict(Counter)
    table_groups = defaultdict(set)
    for (stage, context), views in paired.items():
        (a, n, p), (b, m, q) = views["fitted"], views["reversed"]
        if n != m:
            raise ValueError("The role sentences should retain the same last name")
        condition = "changed" if a != b else "same"
        table_groups[condition].add(context[0])
        t = flips[stage, condition]
        t["pairs"] += 1
        t["predicted_name_changed"] += p != q
        t["correct_on_both"] += p == q == n
        t["correct_only_on_fitted"] += p == n and q != m
        t["correct_only_on_reverse"] += p != n and q == m
    return {
        "raw_scores": path.name,
        "predictions_sha256": digest,
        "physical_tables_by_last_entry_change": {k: sorted(v) for k, v in table_groups.items()},
        "units": "single donor and fixed clause order, form, physical table and operation",
        "name_accuracy_by_agreement_with_last_table_row": {"/".join(k): v for k, v in sorted(aligned.items())},
        "name_prediction_under_row_reversal": {"/".join(k): v for k, v in sorted(flips.items())},
    }


if __name__ == "__main__":
    print(json.dumps(inspect(Path(sys.argv[1])), indent=2, sort_keys=True))
