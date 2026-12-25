"""Audit which first-step flags differed. Only use the inspection panel."""

from collections import Counter, defaultdict

from experiments.relay_distillation.active_edit_panel import require, rows
from experiments.relay_distillation.allocation_choice import actions, checkpoint, project, violation
from experiments.relay_distillation.eight_panel import HERE, SEEDS, POOLS, fit_id
from .signals import location
from .tables import export


def inspect():
    grouped = defaultdict(list)
    for row in rows(HERE / "look1/records.jsonl.gz"):
        key = row["id"].rsplit("-d", 1)[0], row["recipient_op"], row["source_op"]
        grouped[key].append(row)
    summary, examples = [], []
    for key, records in sorted(grouped.items()):
        (j, patterns), = project(records, {key: records[0]["bank"]}, 1)
        flags = Counter(location(j, pair) for pair in patterns.values())
        differing = []
        for seed in SEEDS:
            labels = {p: fit_id(p, seed) for p in POOLS}
            alarms = {p: violation(j, patterns[f]) for p, f in labels.items()}
            if len(set(alarms.values())) > 1:
                differing.append(seed)
                for pool, fit in labels.items():
                    pair = sorted(records, key=lambda x: x["id"])
                    choices = [actions(r["cells"][checkpoint(fit, 1)]["judgments"]) for r in pair]
                    require(sorted(choices) == patterns[fit], key)
                    examples.append(dict(group=key[0], origin=key[1], destination=key[2],
                                         seed=seed, pool=pool, flag=int(alarms[pool]),
                                         **{f"d{d}_order{o}": seq[2*j+o] for d, seq in enumerate(choices)
                                            for o in range(2)}))
        summary.append(dict(group=key[0], origin=key[1], destination=key[2], different_draws=len(differing),
                            **{k: flags[k] for k in ("clean", "destination_only", "protected_only", "both")}))
    return summary, examples


if __name__ == "__main__":
    summary, examples = inspect()
    export("separation", summary)
    if examples:
        export("differing_flags", examples)
    print(Counter((z["clean"] == 24, z["clean"] == 0) for z in summary))
    print(sum(z["different_draws"] for z in summary), "within-draw differences")
