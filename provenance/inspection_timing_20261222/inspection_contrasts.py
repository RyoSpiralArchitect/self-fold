"""Describe the sealed Brook flag differences without changing the selections.

This breakdown was added after the all-Cedar result at step two. It uses
no Field outputs, no answer keys, and no fit outcomes. A negative signed
difference means fewer flags in Cedar.
"""

from collections import Counter

from experiments.relay_distillation.allocation_choice import checkpoint, violation
from experiments.relay_distillation.timing_panel import INSPECTION, fit_id
from .audit import HERE, SEEDS, POOLS, check, read
from .flag_sources import group
from .tables import export


def summary(counts, n, cut, level, seed, step):
    a, b = counts[True, False], counts[False, True]
    check(sum(counts.values()) == n, "Inspection coverage")
    return dict(step=step, seed=seed, cut=cut, group=level, directions=n,
                cedar_only=a, birch_only=b, both=counts[True, True], neither=counts[False, False],
                gap=a-b)


def breakdown(step):
    stage = f"look{step}"
    pairs = group(stage)
    plan = read(HERE / stage / "decision.json")
    labels = {c["id"].rsplit("-d", 1)[0]: (c["menu"], "1-6" if block in INSPECTION[:6] else "7-12")
              for block in INSPECTION for c in read(HERE / block / "candidates.json")["cases"]}
    for seed in SEEDS:
        cuts = {}
        for (rid, _, dest), donors in pairs.items():
            noun, half = labels[rid]
            flags = tuple(violation(int(dest[-1]), [d[checkpoint(fit_id(p, seed), step)] for d in donors])
                          for p in POOLS)
            for key in (("overall", "all"), ("noun", noun), ("half", half), ("destination", dest)):
                cuts.setdefault(key, Counter())[flags] += 1
        total = cuts["overall", "all"]
        original = plan["choices"][str(seed)]["alerts"]
        for i, p in enumerate(POOLS):
            check(sum(n for k, n in total.items() if k[i]) == original[p], (seed, step, p))
        for (cut, level), counts in sorted(cuts.items()):
            n = sum(counts.values())
            yield summary(counts, n, cut, level, seed, step)
            if cut == "noun":
                yield summary(total-counts, len(pairs)-n, "omit_noun", level, seed, step)


if __name__ == "__main__":
    data = [v for step in (1, 2) for v in breakdown(step)]
    export("inspection_contrasts", data)
    for step in (1, 2):
        for cut in ("overall", "half", "destination", "omit_noun"):
            groups = Counter()
            for row in data:
                if row["step"] == step and row["cut"] == cut:
                    label = row["group"] if cut != "omit_noun" else "all"
                    groups[label, (row["gap"] > 0) - (row["gap"] < 0)] += 1
            print(step, cut, dict(groups))
