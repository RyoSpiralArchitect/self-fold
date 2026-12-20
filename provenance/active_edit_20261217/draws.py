"""Human-readable one-row-per-fit comparisons, from verified study summaries."""

import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_bytes())


def rows():
    selection = read("selection.json")["fits"]
    acquisition = read("screen/result.json")["selection"]
    evidence = read("evaluate/audit.json")["arms"]
    test = read("evaluate/result.json")
    traces = read("fit/traces.json")
    for model, chosen in sorted(selection.items()):
        pool, seed, method = model.split("_")
        active = f"{pool}_{seed}_active"
        initial = acquisition[pool]["draws"][model]
        data = test["arms"][model]
        second = evidence[model]
        stable = second["repaired"]["stable_donor_error"]
        delta = len(test["arms"][active]["retention_losses"]) - len(data["retention_losses"])
        yield dict(
            pool=pool, seed=seed, arm=method,
            selected=initial["n"], selected_tables=initial["tables"],
            overlaps_active=len(set(chosen) & set(selection[active])),
            selected_flips=initial["reversals"], selected_copy_failures=initial["copy_failed"],
            pre_update_1_loss=traces[model][0]["loss_before"],
            pre_update_4_loss=traces[model][3]["loss_before"],
            test_directions=data["n"], test_tables=test["tables"],
            strict=data["full"], gained=data["gain"], lost=data["loss"],
            restored=data["old"], new_default=data["target"], untouched=data["others"],
            non_target_retained=data["retained"], retention_losses=len(data["retention_losses"]),
            full_tables=len(data["complete_tables"]), table_mean=data["table_mean"],
            passes_copy_criterion=int(data["criterion"]),
            flip_repairs=second["repaired"]["order_flip"],
            stable_donor_repairs=stable, tied_repairs=second["repaired"]["tie_only"],
            active_minus_arm_full=test["arms"][active]["full"]-data["full"],
            active_minus_arm_table_mean=test["arms"][active]["table_mean"]-data["table_mean"],
            active_minus_arm_retention_losses=delta,
        )


if __name__ == "__main__":
    data = list(rows())
    if data:
        writer = csv.DictWriter(sys.stdout, fieldnames=data[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
