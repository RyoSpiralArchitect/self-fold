"""Descriptive follow-up to the matched name-order and role interventions."""
from collections import Counter

from experiments.relay_distillation import row_order_fresh as f
from experiments.relay_distillation import row_order_panel as q, row_order_writer_scores as w
from experiments.relay_distillation.active_edit_panel import require, save_once


def analyses(banks, reports):
    result = {}
    mapped = {"original": "original", "next": "output1"}
    for bank in banks.values():
        for case in bank["cases"]:
            truth = case["rows"]
            record = reports[case["id"]]["reports"]
            d = case["donor"]
            for name, arm in mapped.items():
                flags = w.diagnose(case, arm, record[name])
                first = q.rotation(q.ARMS[arm][1])[0]
                value = truth[first]
                for label in ("all", case["pair"], case["menu"]):
                    facts = result.setdefault(label, {}).setdefault(name, {})
                    cues = f"menu{value}_owner{value ^ d}"
                    facts.setdefault(cues, Counter()).update(
                        dict(n=1, first_error=flags["first_requested"], any_failure=not flags["exact"]))
                    for j in q.SHIFTS:
                        facts.setdefault(f"row{j}", Counter()).update(dict(n=1, wrong=flags[f"error{j}"]))
                        if truth[j] != d and truth[j] == 1:
                            facts.setdefault(f"double{j}", Counter()).update(dict(n=1, wrong=flags[f"error{j}"]))
    for label in result:
        for name in mapped:
            group = result[label][name]
            counts = {x["n"] for key, x in group.items() if key.startswith(("menu", "double"))}
            require(len(counts) == 1 and group["row0"]["n"] == 4*counts.pop(), "Unbalanced cue levels")
    return result


if __name__ == "__main__":
    banks = f.panels()
    report = analyses(banks, f.written(banks))
    save_once(q.HERE/"cue_transfer.json", report)
    for name, stats in report["all"].items():
        print(name, {k: v["first_error"] for k, v in stats.items() if k.startswith("menu")})
