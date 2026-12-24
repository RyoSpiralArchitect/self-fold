"""Outcome-informed comparison of two origins for the same ON/OFF destination.

This diagnostic was chosen after the fresh endpoints were read. It is not
a third arm, a new split or a selector. The mixed/unmixed batches predate
this analysis. Exposure was not assigned independently of the other features.
"""

from collections import Counter

from .audit import read, rollup
from .tables import HERE, FRESH, FULL, export, groups, paired_rows, require, noun
from .transitions import DRAWS, original


def design():
    fits = read(HERE / "selection.json")["fits"]
    result = {}
    for fit, moves in fits.items():
        kinds = Counter((int(a[-1]), int(b[-1])) for _, a, b in (u.rsplit(":", 2) for u in moves))
        mixed = kinds[3, 2]
        require(mixed in (0, 2) and kinds == Counter({(3, 2): mixed, (2, 3): mixed, (1, 3): 6-mixed,
                                                     (3, 1): 6-mixed}), "Unexpected row exposure")
        pool = DRAWS[fit.split("_")[1]]["pool"]
        result[fit] = (pool, mixed)
    return result


def same_destination(rows, exposure):
    indexed = {}
    for p in rows:
        old = original(p)
        if not old or old.i != 2 or old.j not in (1, 3):
            continue
        m = p[0] if p[0] != old else p[1]
        require(m.i == old.j and m.j == 2 and m.start != FULL, "Expected a missing move to ON/OFF")
        key = (m.fit, m.uid.rsplit(":", 2)[0], m.i)
        require(key not in indexed, "Duplicate question")
        indexed[key] = m
    for (fit, case, i), m in sorted(indexed.items()):
        if i != 1 or (fit, case, 3) not in indexed:
            continue
        v = indexed[fit, case, 3]
        require((m.table, m.panel, m.clause) == (v.table, v.panel, v.clause), "Mismatched baseline")
        pool, number = exposure[fit]
        yield dict(panel=m.panel, fit=fit, pool=pool, trained_pairs_23=number, case=case,
                   table=m.table, noun=noun(m.table), clause=m.clause, direction_12=m.uid, direction_32=v.uid,
                   **{f"{arm}{step}_{q.i}2": int(getattr(q, arm+step) == FULL)
                      for arm in ("uniform", "paired") for step in ("6", "8") for q in (m, v)})


def summarize(rows, kind, key, step):
    counts = Counter()
    for row in rows:
        changes = []
        for origin in ("1", "3"):
            suffix = f"{step}_{origin}2"
            a, b = row["uniform"+suffix], row["paired"+suffix]
            counts[f"uniform_{origin}2"] += a
            counts[f"paired_{origin}2"] += b
            counts[f"gained_{origin}2"] += b > a
            counts[f"lost_{origin}2"] += a > b
            changes.append(b-a)
        counts["both_changed"] += all(changes)
        counts["opposite_changes"] += changes[0]*changes[1] < 0
    return dict(group=kind, key=key, step=step, observations=len(rows),
                tables=len({r["table"] for r in rows}), fits=len({r["fit"] for r in rows}), **counts)


def by_batch(rows, exposure):
    for mode, key in [
        ("training_pairs_23", lambda p: exposure[p[0].fit][1]),
        ("pool_and_count", lambda p: "-".join(map(str, exposure[p[0].fit]))),
        ("draw", lambda p: p[0].fit.split("_")[1]),
    ]:
        for label, part in groups(rows, key):
            fits = {p[0].fit for p in part}
            for arm in ("uniform", "paired"):
                for step in ("6", "8"):
                    stats = rollup(part, arm+step)
                    yield dict(group=mode, key=label, step=step, arm=arm, fits=len(fits),
                               pairs=stats["pairs"], start_one=stats["start_one"], both_one=stats["one"]["both"],
                               reverse_only=stats["one"]["reverse_only"], repaired=stats["repairs"],
                               original_lost=stats["original_lost"], both_all=stats["both"],
                               lost_from_both=stats["both_lost"], directions=stats["directions"],
                               destinations=stats["destinations"], copy_lost=stats["new_losses"],
                               copy_protected=stats["copy_protected"])


def run():
    data = [p for panel in FRESH for p in paired_rows(panel)]
    exposure = design()
    pairs = list(same_destination(data, exposure))
    summary = []
    for kind in ("all", "panel", "pool", "trained_pairs_23", "fit", "table"):
        for value, subset in groups(pairs, lambda r: r.get(kind, "all")):
            for step in ("6", "8"):
                summary.append(summarize(subset, kind, value, step))
    export("same_destination.csv", pairs)
    export("origin_changes.csv", summary)
    export("exposure_diagnostic.csv", by_batch(data, exposure))
    print("Exploratory origin comparison", len(pairs), "matches")


if __name__ == "__main__":
    run()
