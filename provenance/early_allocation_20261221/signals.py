"""Audit what the inspector saw without opening Field or reselecting a policy."""

from collections import Counter
import json

from experiments.relay_distillation.active_edit_panel import require, rows
from experiments.relay_distillation.allocation_choice import project, select, violation
from experiments.relay_distillation.allocation_panel import HERE, SEEDS, POOLS, fit_id
from .tables import export


def stripped(record, swap=False):
    """Exchange donors, discard magnitudes and labels, and optionally swap display indices."""
    prefix, donor = record["id"].rsplit("-d", 1)
    cells = {"copy": {}}
    for model, result in record["cells"].items():
        if model == "copy":
            continue
        tests = []
        for q in reversed(result["judgments"]):
            sign = int(q["a"] > q["b"]) - int(q["a"] < q["b"])
            if swap:
                sign = -sign
            tests.append(dict(row=q["row"], order=q["order"] ^ int(swap), a=sign, b=-sign))
        cells[model] = dict(judgments=tests)
    out = {k: record[k] for k in ("recipient_op", "source_op", "menu_order", "bank")}
    return dict(**out, id=f"{prefix}-d{1-int(donor)}", cells=cells)


REASONS = ("tie", "order", "same_at_destination", "split_elsewhere")


def explain(j, donors):
    issues = set()
    for r in range(4):
        pairs = [set(d[2*r:2*r+2]) for d in donors]
        if any(-1 in p for p in pairs):
            issues.add("tie")
        if any(p == {0, 1} for p in pairs):
            issues.add("order")
        if all(len(p) == 1 and -1 not in p for p in pairs):
            if r == j and pairs[0] == pairs[1]:
                issues.add("same_at_destination")
            if r != j and pairs[0] != pairs[1]:
                issues.add("split_elsewhere")
    require(bool(issues) == violation(j, donors), "Reason coverage")
    return issues


def audit(step):
    folder = HERE / f"look{step}"
    evidence = folder / "records.jsonl.gz"
    expected = {(r["id"].rsplit("-d", 1)[0], r["recipient_op"], r["source_op"]): r["bank"]
                for r in rows(evidence)}
    sanitized = (stripped(r) for r in rows(evidence))
    inputs = list(project(sanitized, expected, step))
    decision = json.loads((folder / "decision.json").read_bytes())
    for key, result in select(inputs).items():
        require(result == decision[key], "Selection changed after stripping records")
    # An unstable answer or a tie can change position in the anonymous array.
    # The violation counts and choices must still agree after exchanging displays.
    exchanged = (stripped(r, swap=True) for r in rows(evidence))
    swapped = select(list(project(exchanged, expected, step)))
    require(swapped["choices"] == decision["choices"] and swapped["directions"] == len(inputs),
            "Selection changed after exchanging A/B displays")
    for seed in SEEDS:
        plan = decision["choices"][str(seed)]
        for pool in POOLS:
            model = fit_id(pool, seed)
            sets = [explain(j, votes[model]) for j, votes in inputs]
            counts = Counter(name for names in sets for name in names)
            single = {"only_" + k: sum(names == {k} for names in sets) for k in REASONS}
            multiple = sum(len(names) > 1 for names in sets)
            n = sum(single.values()) + multiple
            require(n == plan["alerts"][pool], "Inspection count mismatch")
            yield dict(step=step, seed=seed, pool=pool, selected=int(pool == plan["winner"]),
                       directions=len(sets), flagged=n, **{k: counts[k] for k in REASONS},
                       **single, multiple=multiple)


def location(j, donors):
    """Report where the alarm occurred. Never use these counts to rank candidates."""
    stable = [len(set(d[2*j:2*j+2])) == 1 and -1 not in d[2*j:2*j+2] for d in donors]
    target = not all(stable) or donors[0][2*j] == donors[1][2*j]
    other = False
    for r in range(4):
        if r != j:
            choices = {v for d in donors for v in d[2*r:2*r+2]}
            other |= -1 in choices or len(choices) > 1
    require((target or other) == violation(j, donors), "Disjoint row classification")
    if target:
        return "both" if other else "destination_only"
    return "protected_only" if other else "clean"


def split_by_row(step):
    path = HERE / f"look{step}" / "records.jsonl.gz"
    labels = {(r["id"].rsplit("-d", 1)[0], r["recipient_op"], r["source_op"]): r["bank"]
              for r in rows(path)}
    inputs = list(project((stripped(r) for r in rows(path)), labels, step))
    early, late = [{x["fit"] for x in json.loads(
        (HERE / f"look{k}" / "decision.json").read_bytes())["choices"].values()} for k in (1, 4)]
    for seed in SEEDS:
        for pool in POOLS:
            model = fit_id(pool, seed)
            counts = Counter(location(j, votes[model]) for j, votes in inputs)
            yield dict(step=step, seed=seed, pool=pool, early=int(model in early), late=int(model in late),
                       clean=counts["clean"], destination_only=counts["destination_only"],
                       protected_only=counts["protected_only"], both=counts["both"])


if __name__ == "__main__":
    data = [record for step in (1, 4) for record in audit(step)]
    export("signals", data)
    locations = [record for step in (1, 4) for record in split_by_row(step)]
    for loc, issue in zip(locations, data, strict=True):
        require(all(loc[k] == issue[k] for k in ("step", "seed", "pool")) and
                loc["clean"] + issue["flagged"] == issue["directions"], "Incomplete row coverage")
    export("inspection_rows", locations)
    for step in (1, 4):
        print(step, {k: sum(q[k] for q in data if q["step"] == step)
                     for k in ("directions", "flagged", *REASONS, "multiple")})
