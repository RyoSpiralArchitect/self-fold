"""Audit what the inspector saw without opening Field or reselecting a policy."""

from collections import Counter
import json

from experiments.relay_distillation.active_edit_panel import require, rows
from experiments.relay_distillation.allocation_choice import project, select
from experiments.relay_distillation.eight_panel import HERE, SEEDS, POOLS, fit_id
from provenance.early_allocation_20261221.signals import REASONS, explain, location, stripped
from .tables import export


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
            yield dict(step=step, seed=seed, pool=pool, fixed=int(pool == plan["winner"]),
                       minimum=int(pool in plan["tied"]),
                       directions=len(sets), flagged=n, **{k: counts[k] for k in REASONS},
                       **single, multiple=multiple)


def split_by_row(step):
    path = HERE / f"look{step}" / "records.jsonl.gz"
    labels = {(r["id"].rsplit("-d", 1)[0], r["recipient_op"], r["source_op"]): r["bank"]
              for r in rows(path)}
    inputs = list(project((stripped(r) for r in rows(path)), labels, step))
    selected = {v["fit"] for v in json.loads(
        (HERE / "look1/decision.json").read_bytes())["choices"].values()}
    for seed in SEEDS:
        for pool in POOLS:
            model = fit_id(pool, seed)
            counts = Counter(location(j, votes[model]) for j, votes in inputs)
            yield dict(step=step, seed=seed, pool=pool, fixed=int(model in selected),
                       clean=counts["clean"], destination_only=counts["destination_only"],
                       protected_only=counts["protected_only"], both=counts["both"])


if __name__ == "__main__":
    data = list(audit(1))
    export("signals", data)
    locations = list(split_by_row(1))
    for loc, issue in zip(locations, data, strict=True):
        require(all(loc[k] == issue[k] for k in ("step", "seed", "pool")) and
                loc["clean"] + issue["flagged"] == issue["directions"], "Incomplete row coverage")
    export("inspection_rows", locations)
    print({k: sum(q[k] for q in data) for k in ("directions", "flagged", *REASONS, "multiple")})
