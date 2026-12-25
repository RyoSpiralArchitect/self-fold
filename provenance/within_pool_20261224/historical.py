"""Descriptive re-pairing of the December 22 trajectories. No new outcomes."""

import csv
from collections import Counter, defaultdict
from fractions import Fraction as Q
from io import StringIO
from itertools import combinations
from pathlib import Path

from experiments.relay_distillation import timing_panel as previous, timing_evidence as prior
from experiments.relay_distillation.active_edit_panel import require, save_once, file_hash
from experiments.relay_distillation.active_edit_score import passes
from experiments.relay_distillation.allocation_choice import checkpoint
from experiments.relay_distillation.allocation_score import protected, serialize

HERE = Path(__file__).resolve().parent
OLD = previous.HERE


def export(name, data):
    text = StringIO()
    writer = csv.DictWriter(text, fieldnames=list(data[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
    path = HERE / (name + ".csv")
    if path.exists():
        require(path.read_bytes() == text.getvalue().encode(), f"Changed {name}")
    else:
        path.write_bytes(text.getvalue().encode())


def differences(fits, check, full, retained, risk):
    """Advantage of lower violations over the alternative. Tied choices give zero in expectation."""
    a, b = fits
    dv = check[b] - check[a]
    sign = (dv > 0) - (dv < 0)

    def signed(va, vb):
        return sign * (len(va) - len(vb))

    early, late = (signed(full[a, step], full[b, step]) for step in (2, 6))
    was_bad = risk["all"] - (full[a, 2] | full[b, 2])
    was_good = full[a, 2] & full[b, 2]
    safe = risk["kept"] & retained[a, 2] & retained[b, 2]
    repair = signed(was_bad & full[a, 6], was_bad & full[b, 6])
    spoil = signed(was_good - full[a, 6], was_good - full[b, 6])
    fresh = signed(safe - retained[a, 6], safe - retained[b, 6])
    one = full[a, 2] ^ full[b, 2]
    split = signed(one & full[a, 6], one & full[b, 6])
    require(late == repair - spoil + split, "Unreconciled old panel")
    return dict(flags_a=check[a], flags_b=check[b], flag_tie=int(not dv),
                gap=abs(dv), start=early, end=late, gain=late-early,
                common_fail=len(was_bad), repair=repair, common_pass=len(was_good),
                spoil=spoil, separate=len(one), split=split, protected=len(safe), fresh=fresh)


def aggregate(rows):
    if not rows:
        return dict(pairs=0)
    out = dict(pairs=len(rows), fits=len({r[k] for r in rows for k in ("fit_a", "fit_b")}),
               all_overlap=sum(r["shared"] == 6 for r in rows), no_overlap=sum(r["shared"] == 0 for r in rows),
               ties=sum(r["flag_tie"] for r in rows))
    for k in ("start", "end", "gain", "repair", "spoil", "fresh"):
        values = [r[k] for r in rows if not r["flag_tie"]]
        out[k+"_greater"] = sum(x > 0 for x in values)
        out[k+"_same"] = sum(x == 0 for x in values)
        out[k+"_less"] = sum(x < 0 for x in values)
        out[k+"_vs_uniform"] = Q(sum(values), 2*len(rows))
    return out


def reconstruct():
    # Raw reports, intact and transferred endpoints. All records predate the present protocol.
    batches = prior.selection()
    flags = {n: {previous.fit_id(pool, seed): choice["alerts"][pool]
                 for seed, choice in prior.decision(f"look{n}")["choices"].items()
                 for pool in previous.POOLS} for n in (1, 2)}
    units = prior.measurements("evaluate")
    require(len(units) == 274 and len(batches) == 24, "Wrong prior panel")
    copies = {u["id"] for u in units if protected(u, "copy")}
    require(len(copies) == 270, "Wrong copy support")
    risk = dict(all={u["id"] for u in units}, kept=copies)
    full, retained = defaultdict(set), defaultdict(set)
    for u in units:
        for name in batches:
            for n in (2, 6):
                label = checkpoint(name, n)
                if passes(u, label):
                    full[name, n].add(u["id"])
                if protected(u, label):
                    retained[name, n].add(u["id"])
    by_id = {c["id"]: c for block in previous.ACQUISITION
             for c in previous.read(OLD / block / "candidates.json")["cases"]}
    layouts, names, moves = {}, {}, {}
    for model, chosen in batches.items():
        parsed = [x.split(":") for x in chosen]
        names[model] = {by_id[r]["menu"] for r, _, _, _ in parsed}
        layouts[model] = Counter((by_id[r]["mask"], by_id[r]["clause"], i, j) for r, _, i, j in parsed)
        moves[model] = Counter((by_id[r]["clause"], i, j) for r, _, i, j in parsed)
    data = []
    for pool in previous.POOLS:
        fits = [previous.fit_id(pool, seed) for seed in previous.SEEDS]
        for a, b in combinations(fits, 2):
            for step in (1, 2):
                data.append(dict(pool=pool, step=step, fit_a=a, fit_b=b,
                                 shared=len(names[a] & names[b]),
                                 same_move=int(moves[a] == moves[b]),
                                 same_joint=int(layouts[a] == layouts[b]),
                                 **differences((a, b), flags[step], full, retained, risk)))
    return data


def main():
    data = reconstruct()
    export("historical_pairs", data)
    summary = {}
    for pool in ("all", *previous.POOLS):
        for step in (1, 2):
            rows = [r for r in data if r["step"] == step and pool in ("all", r["pool"])]
            for restriction, included in (
                ("within", rows), ("moves", [r for r in rows if r["same_move"]]),
                ("joint", [r for r in rows if r["same_joint"]]),
                ("disjoint_joint", [r for r in rows if r["same_joint"] and not r["shared"]]),
            ):
                label = f"{pool}_{step}_{restriction}"
                summary[label] = aggregate(included)
                if pool == "all" or restriction == "joint":
                    print(label, summary[label])
    for step in (1, 2):
        require(summary[f"all_{step}_joint"]["pairs"] == 13 and not summary[f"all_{step}_disjoint_joint"]["pairs"],
                "Unexpected number of old matches")
    save_once(HERE / "historical.json", serialize(dict(
        source=str(OLD.name), records=file_hash(OLD / "evaluate/records.jsonl.gz"),
        panels=summary, new_fits=0, new_judgments=0)))


if __name__ == "__main__":
    main()
