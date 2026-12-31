"""Persist the public two-report choice before scoring it or collecting fresh reads."""
import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from experiments.relay_distillation import role_sources_receipts as r, row_order_crossing as design
from experiments.relay_distillation import row_order_panel as q, row_order_fresh as f, row_order_selector as rule
from experiments.relay_distillation.active_edit_panel import file_hash, read, require, save_once


def predict(banks, outputs, shifted):
    result = {}
    for bank in banks.values():
        for case in bank["cases"]:
            rid = case["id"]
            texts = outputs[rid]
            first, second = texts["original"]["text"], texts[shifted]["text"]
            names = tuple(case["options"])
            value = rule.decide(names, first, second)
            result[rid] = dict(input_sha256=r.sha(r.canonical([names, first, second])), **asdict(value))
    return result


def freeze(banks, writer, cohort):
    condition = "output1" if cohort == "development" else "next"
    source = "write" if cohort == "development" else "transfer"
    outputs = writer if cohort == "development" else {key: row["reports"] for key, row in writer.items()}
    predictions = predict(banks, outputs, condition)
    require(len(predictions) == (384 if cohort == "development" else 1152), "Missing decisions")
    declaration = dict(writer_sha256=file_hash(q.HERE/source/"closed.json"),
                       revision=read(q.HERE/source/"runtime.json")["seal"],
                       rule_sha256=file_hash(Path(rule.__file__)), plan_sha256=file_hash(q.HERE/"SELECTION.md"),
                       driver_sha256=file_hash(Path(__file__)), predictions=predictions)
    if cohort == "development":
        declaration["original_sha256"] = file_hash(q.p.HERE/"write/closed.json")
    save_once(q.HERE/(cohort+"_choices.json"), declaration)
    return predictions


def development():
    panels = r.banks()
    writer = q.writers(panels, r.written(panels))
    choices = freeze(panels, writer, "development")
    counts, reasons = Counter(), Counter()
    for bank in panels.values():
        for case in bank["cases"]:
            rid = case["id"]
            texts = writer[rid]
            options = texts["original"]["text"], design.reset(texts["output1"]["text"])
            target = q.visible(case, case["mask"], 0)
            for name in ("syntax", "cue", "mirror"):
                counts[name] += options[choices[rid][name]] == target
            reasons[choices[rid]["reasons"]] += 1
    print("Development", counts, reasons)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cohort", choices=("development", "fresh"))
    args = cli.parse_args()
    if args.cohort == "development":
        development()
    else:
        banks = f.panels()
        predictions = freeze(banks, f.written(banks), "fresh")
        print(len(predictions), "frozen decisions", Counter(x["reasons"] for x in predictions.values()))
