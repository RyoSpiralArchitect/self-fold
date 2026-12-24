"""Check what changed at the motivating row pair, including ties and repeated tables."""

from collections import defaultdict
from fractions import Fraction

from .tables import FRESH, FULL, export, groups, noun, paired_rows, read_csv, require
from .transitions import original


def differences(data):
    by_move = defaultdict(list)
    for err in read_csv("lost_choices.csv"):
        if err["panel"] in FRESH:
            by_move[err["fit"], err["direction"], err["time"]].append(err)
    for p in data:
        m = original(p)
        if not m or m.row_pair != "1-3":
            continue
        a, b = (all(getattr(z, k) == FULL for z in p) for k in ("uniform8", "paired8"))
        if a == b:
            continue
        failed = "paired8" if a else "uniform8"
        wrong = by_move[m.fit, m.uid, failed]
        # If these are all reversals, both learners got the missing direction right.
        other = p[1] if m == p[0] else p[0]
        require(other.uniform8 == other.paired8 == FULL and wrong and
                all(r["slot"] == "destination" for r in wrong), "Source of a discordant outcome changed")
        yield dict(panel=m.panel, fit=m.fit, uid=m.uid, noun=noun(m.table), table=m.table,
                   only_success="uniform" if a else "paired", affected=" ".join(sorted({r["role"] for r in wrong})),
                   questions=len(wrong), ties=sum(int(r["tie"]) for r in wrong),
                   tie_only=int(all(int(r["tie"]) for r in wrong)),
                   worst_signed_margin=min(float(r["signed_margin"]) for r in wrong),
                   original_uniform6=int(m.uniform6 == FULL), original_paired6=int(m.paired6 == FULL))


def weighting(data):
    for key, ps in (("all", data), ("1-3", [p for p in data if p[0].row_pair == "1-3"])):
        cases = [p for p in ps if original(p)]
        for arm in ("uniform", "paired"):
            for n in ("6", "8"):
                score = arm+n

                def rate(g):
                    return Fraction(sum(all(getattr(m, score) == FULL for m in p) for p in g), len(g))

                pooled = rate(cases)
                means = [rate(g) for k, g in groups(cases, lambda p: p[0].table)]
                yield dict(group=key, step=n, arm=arm, initial_one=len(cases), tables=len(means),
                           nouns=len({noun(p[0].table) for p in cases}),
                           success_per_observation=f"{float(pooled):.8f}",
                           equal_table_mean=f"{float(sum(means)/len(means)):.8f}",
                           directions_with_other_row_error=sum(not m.protects(score) for p in ps for m in p))


def run():
    data = [p for panel in FRESH for p in paired_rows(panel)]
    export("focus_differences.csv", differences(data))
    export("one_way_weighting.csv", weighting(data))


if __name__ == "__main__":
    run()
