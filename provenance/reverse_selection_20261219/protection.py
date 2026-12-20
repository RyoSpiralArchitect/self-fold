"""Descriptive within-draw protection checks, separate from the six primary comparisons."""

from collections import Counter, defaultdict
import csv
from fractions import Fraction
from statistics import mean

from experiments.relay_distillation.active_edit_panel import model_id, require
from experiments.relay_distillation.reverse_selection_panel import HERE, METHODS, POOLS, SEEDS
from provenance.donor_selection_20261217.summaries import export


def sets(rows):
    """Sets of complete directions, preserved directions and all observed directions for each fit."""
    full, kept, seen = (defaultdict(set) for _ in range(3))
    for row in rows:
        key = tuple(row[k] for k in ("table", "clause", "from", "to"))
        label = row["arm"]
        require(key not in seen[label], "Repeated direction")
        seen[label].add(key)
        if int(row["old_of_4"]) == 4 and int(row["untouched_of_8"]) == 8:
            kept[label].add(key)
        require(int(row["full"]) == (key in kept[label] and int(row["target_of_4"]) == 4),
                "Incorrect conjunction")
        if int(row["full"]):
            full[label].add(key)
    require(all(v == seen["copy"] for v in seen.values()), "Unmatched evaluation panel")
    for label in seen:
        full.setdefault(label, set())
        kept.setdefault(label, set())
    return full, kept, seen["copy"]


def draw(full, kept, total):
    """Reverse must beat each control separately in a *single* draw. Use exact table means."""
    n = Counter(k[0] for k in total)
    values = {}
    for method in METHODS:
        counts = Counter(k[0] for k in full[method])
        values[method] = mean(Fraction(counts[t], n[t]) for t in n)
    risk = kept["copy"]
    lost = {k: risk - kept[k] for k in METHODS}
    details = {}
    wins = []
    for other in ("random", "either"):
        gap = len(full["reverse"]) - len(full[other])
        delta = values["reverse"] - values[other]
        wins.append(gap > 0 and delta > 0)
        details.update({other+"_delta": gap, other+"_table_delta": float(delta),
                        other+"_reverse_only_loss": len(lost["reverse"] - lost[other]),
                        other+"_control_only_loss": len(lost[other] - lost["reverse"]),
                        other+"_common_loss": len(lost[other] & lost["reverse"])})
    ahead = all(wins)
    no_new = not lost["reverse"]
    all_kept = kept["reverse"] == total
    return dict(**details, at_risk=len(risk), newly_lost=len(lost["reverse"]),
                already_lost=len(total-risk), restored=len(kept["reverse"] - risk),
                wins_both=int(ahead), no_new=int(no_new), all_kept=int(all_kept),
                wins_no_new=int(ahead and no_new), wins_all_kept=int(ahead and all_kept))


def summarize():
    with (HERE / "evaluate/directions.csv").open(newline="") as stream:
        full, kept, total = sets(csv.DictReader(stream))
    with (HERE / "paired.csv").open(newline="") as stream:
        pairs = {(r["pool"], int(r["seed"]), r["contrast"]): r for r in csv.DictReader(stream)}
    out = []
    for pool in POOLS:
        for seed in SEEDS:
            labels = {m: model_id(pool, seed, m) for m in METHODS}
            if not total or all(v not in full for v in labels.values()):
                continue
            require(all(v in full for v in labels.values()), "Missing fit")
            row = draw({m: full[v] for m, v in labels.items()},
                       {"copy": kept["copy"], **{m: kept[v] for m, v in labels.items()}}, total)
            for m in ("either", "random"):
                check = pairs.get((pool, seed, "reverse_vs_"+m))
                if check:
                    require(int(check["full"]) == row[m+"_delta"] and
                            float(check["table_mean"]) == row[m+"_table_delta"] and
                            int(check["retention_losses"]) ==
                            row[m+"_reverse_only_loss"] - row[m+"_control_only_loss"],
                            "Protection ledger disagrees with paired scores")
            out.append(dict(pool=pool, seed=seed, **row))
    export(HERE / "protection.csv", out)


if __name__ == "__main__":
    summarize()
