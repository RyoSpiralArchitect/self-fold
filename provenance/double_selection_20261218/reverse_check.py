"""Feasibility only, using the sealed candidate copy signals. Never trains or opens evaluation."""

from collections import Counter

from experiments.relay_distillation.active_edit_panel import model_id, ranking, read, require
from experiments.relay_distillation.double_selection_panel import ACQUISITION, HERE, POOLS, SEEDS
from experiments.relay_distillation.reciprocal_selection_panel import pairs
from provenance.donor_selection_20261217.summaries import export
from provenance.reciprocal_selection_20261218.double_priority import pattern


def diagnose(signals, layouts, baseline, seed):
    groups = pairs(signals)
    order = sorted(groups, key=lambda uid: ranking(seed, "pair/"+uid))
    lookup = {s["id"]: s for s in signals}

    def signature(k):
        v = tuple(lookup[u]["stable_collapse"] for u in groups[k]["ids"])
        return v, layouts[k.split(":")[0]]

    def clean_reverse(k):
        if sum(signature(k)[0]) != 1:
            return False
        for uid in groups[k]["ids"]:
            s = lookup[uid]
            if s["flips"] or s["tied_pairs"] or s["stable_other_split"]:
                return False
        return True

    current = list(baseline)
    original_pattern = pattern(current, groups)
    changed = []
    for i, old in enumerate(baseline):
        if sum(signature(old)[0]) != 1 or clean_reverse(old):
            continue
        for k in order:
            if k in current or groups[k]["stratum"] != groups[old]["stratum"]:
                continue
            if signature(k) != signature(old) or not clean_reverse(k):
                continue
            attempt = current[:i]+[k]+current[i+1:]
            if pattern(attempt, groups) == original_pattern:
                current = attempt
                changed.append(i+1)
                break
    require(pattern(current, groups) == original_pattern and
            list(map(signature, current)) == list(map(signature, baseline)), "Changed exposure")
    require(len(set(current)) == len(current) and len(set(current)-set(baseline)) == len(changed),
            "Inconsistent substitution count")
    return dict(pairs=len(current), single=sum(sum(signature(k)[0]) == 1 for k in current),
                stable_before=sum(map(clean_reverse, baseline)), stable_after=sum(map(clean_reverse, current)),
                changed=len(changed), slots="|".join(map(str, changed)), before="|".join(baseline),
                after="|".join(current))


def main():
    selection = read(HERE / "selection.json")
    layouts = {c["id"]: tuple(c["rows"]) for block in ACQUISITION
               for c in read(HERE / block / "candidates.json")["cases"]}
    draws = []
    for pool in POOLS:
        signals = selection["signals"][pool]
        for seed in SEEDS:
            base = selection["draws"][model_id(pool, seed, "either")]["slots"]
            draws.append(dict(pool=pool, seed=seed, **diagnose(signals, layouts, base, seed)))
        panel = [r for r in draws if r["pool"] == pool]
        print(pool, [sum(r[f] for r in panel) for f in ("single", "stable_before", "stable_after", "changed")],
              dict(Counter(r["changed"] for r in panel)))
    export(HERE / "reverse_check.csv", draws)


if __name__ == "__main__":
    main()
