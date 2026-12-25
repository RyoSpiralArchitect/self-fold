"""Where did a violation arise? A descriptive audit after seeing the first inspection.

Only inspect archived predictions. No correctness labels enter this
decomposition. These counts cannot feed back into the fixed decisions.
"""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from experiments.relay_distillation.active_edit_panel import rows
from experiments.relay_distillation.allocation_choice import actions, checkpoint, violation
from provenance.eight_updates_20261222.copy_drift import agreement, alerts
from .audit import HERE, SEEDS, POOLS, check, read
from .tables import export


def split(pair, j):
    """The target should differ by donor. Each other row should be unanimous."""
    target = [v[2*j:2*j+2] for v in pair]
    bad_target = any(-1 in t or t[0] != t[1] for t in target) or target[0] == target[1]
    other = tuple(tuple(a for v in pair for a in v[2*r:2*r+2]) for r in range(4) if j != r)
    return bad_target, other


def group(stage):
    pairs = defaultdict(list)
    for row in rows(HERE / stage / "records.jsonl.gz"):
        key = (row["id"].rsplit("-d", 1)[0], row["recipient_op"], row["source_op"])
        pairs[key].append({label: actions(cell["judgments"]) for label, cell in row["cells"].items()})
    return pairs


def check_fit(pairs, fit):
    counts, changes = Counter(), []
    for key, donors in pairs.items():
        check(len(donors) == 2, key)
        j = int(key[-1][-1])
        _, baseline = split([d["copy"] for d in donors], j)
        pair = [d[fit] for d in donors]
        wrong, other = split(pair, j)
        discord = not agreement(other)
        onset, drift = alerts(baseline, other)
        check((wrong or discord) == violation(j, pair), key)
        counts.update(target_only=wrong and not discord, protected_only=discord and not wrong,
                      both=discord and wrong, neither=not (discord or wrong),
                      target=wrong, protected=discord, any_flag=discord or wrong,
                      clean=agreement(baseline), onset=onset, drift=drift)
        if drift:
            changes.append(dict(fit=fit, case=key[0], origin=key[1], destination=key[2],
                                disagreement=int(onset)))
    return counts, changes


def audit(stage):
    decision = read(HERE / stage / "decision.json")
    pairs = group(stage)
    check(len(pairs) == decision["directions"], stage)
    all_counts, events, differences = [], [], []
    for seed in SEEDS:
        per_fit = []
        for pool in POOLS:
            model = f"{pool}_{seed}_uniform"
            fit = checkpoint(model, decision["step"])
            data, changes = check_fit(pairs, fit)
            check(data["any_flag"] == decision["choices"][str(seed)]["alerts"][pool], fit)
            check(data["any_flag"] + data["neither"] == len(pairs), fit)
            per_fit.append(data)
            all_counts.append(dict(seed=seed, pool=pool, **data))
            events.extend(changes)
        a, b = per_fit
        diffs = {k: a[k]-b[k] for k in a}
        check(diffs["target"]+diffs["protected_only"] == diffs["any_flag"], "Flag decomposition")
        differences.append(dict(seed=seed, **diffs))
    export(stage+"_flag_counts", all_counts)
    export(stage+"_flag_differences", differences)
    if events:
        export(stage+"_drift_events", events)
    return {k: sum(row[k] for row in all_counts) for k in all_counts[0] if k not in ("seed", "pool")}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("look1", "look2"))
    print(audit(cli.parse_args().stage))
