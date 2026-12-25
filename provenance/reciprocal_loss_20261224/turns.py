"""Secondary decomposition of losses, recoveries and acquisitions at the two observations."""

from collections import Counter
from itertools import product

from .tables import HERE, FRESH, FULL, export, paired_rows, groups, require, noun
from .transitions import ARMS, DRAWS, ROWS, original
from .audit import read, verdict, rollup


def outcome_path(pair, arm):
    # Orient the entire history by the direction that worked after two updates.
    a, b = pair if pair[0].start == FULL else pair[::-1]
    require(a.start == FULL and b.start != FULL, "Requires exactly one initial success")
    return tuple((getattr(a, arm+s) == FULL, getattr(b, arm+s) == FULL) for s in ("6", "8"))


def observed(rows, arm):
    a, b = (rollup(rows, arm+k) for k in ("6", "8"))
    pairs = [p for p in rows if original(p)]
    paths = Counter(outcome_path(p, arm) for p in pairs)
    n = Counter()
    for ((kept6, fixed6), (kept8, fixed8)), size in paths.items():
        n["gained"] += size*(not fixed6 and fixed8)
        n["lost"] += size*(fixed6 and not fixed8)
        n["both_retained"] += size*(kept6 and kept8 and fixed8)
        n["both_regained"] += size*(not kept6 and kept8 and fixed8)
        n["both_at_both"] += size*(kept6 and fixed6 and kept8 and fixed8)
        n["original_kept"] += size*(kept6 and kept8)
    require(a["repairs"]+n["gained"]-n["lost"] == b["repairs"], "Repair path")
    require(n["both_retained"]+n["both_regained"] == b["one"]["both"], "Retention path")
    return dict(arm=arm, pairs=len(rows), initial_one=len(pairs), repaired6=a["repairs"],
                newly_repaired=n["gained"], repair_lost=n["lost"], repaired8=b["repairs"],
                original_passed_6_and_8=n["original_kept"],
                both_at_8=b["one"]["both"], both_with_original_at_6=n["both_retained"],
                both_after_losing_original=n["both_regained"], both_at_6_and_8=n["both_at_both"])


def flow(pairs, source):
    for key, subset in [("all", pairs), *((r, [p for p in pairs if p[0].row_pair == r])
                                          for r in ROWS if source == "fresh" or r == "1-3")]:
        for origin in ("both_origins", "smaller", "larger"):
            eligible = [p for p in subset if origin == "both_origins" or (original(p) and
                        (original(p) == p[0]) == (origin == "smaller"))]
            for arm in ARMS:
                yield dict(source=source, row_pair=key, starting_from=origin, **observed(eligible, arm))


def moved(pairs):
    for kind, subset in [("all", pairs), ("1-3", [p for p in pairs if p[0].row_pair == "1-3"]),
                         ("other", [p for p in pairs if p[0].row_pair != "1-3"])]:
        for n in ("6", "8"):
            protected = [m for p in subset for m in p if m.protects("copy")]
            footprints = Counter((m.protects("uniform"+n), m.protects("paired"+n)) for m in protected)
            yield dict(group=kind, step=n, copy_protected=len(protected),
                       lost_by_both=footprints[False, False], lost_only_by_uniform=footprints[False, True],
                       lost_only_by_paired=footprints[True, False], kept_by_both=footprints[True, True])


def matched(pairs, source):
    for p in pairs:
        m = original(p)
        if not m:
            continue
        side, seed, _ = m.fit.split("_")
        codes = {}
        for arm in ARMS:
            for step, flags in zip(("6", "8"), outcome_path(p, arm), strict=True):
                codes[arm+step] = ("both" if all(flags) else "neither" if not any(flags)
                                   else "original" if flags[0] else "reverse")
        yield dict(source=source, panel=m.panel, pool=DRAWS[seed]["pool"], side=side, draw=seed,
                   fit=m.fit, noun=noun(m.table), table=m.table, pair=m.row_pair, initial_direction=m.uid,
                   missing_from=m.j, missing_to=m.i, **codes)


def factor_breakdown(data):
    for mode in ("panel", "draw", "pool", "fit", "noun", "table", "missing_from"):
        for key, group in groups(data, lambda z: z[mode]):
            for step in ("6", "8"):
                joint = Counter((r["uniform"+step], r["paired"+step]) for r in group)
                vals = ("both", "reverse", "original", "neither")
                gained = sum(joint[i, "both"] for i in vals[1:])
                sacrificed = sum(joint["both", i] for i in vals[1:])
                yield dict(group=mode, key=key, step=step, units=len(group), only_uniform=sacrificed,
                           only_paired=gained, both_arms=joint["both", "both"],
                           neither_arm=sum(joint[i, j] for i, j in product(vals[1:], repeat=2)),
                           difference=gained-sacrificed)


def temporal_screen(pairs):
    """Apply the inequalities descriptively to six as well. Never replace the endpoint."""
    for label, data in [("pooled", pairs), *((k, [p for p in pairs if p[0].panel == k]) for k in FRESH)]:
        for step in ("6", "8"):
            totals = {a+step: rollup(data, a+step) for a in ARMS}
            decision = verdict(totals, step)
            if step == "8":
                registered = (read(HERE / "primary.json")["pooled"] if label == "pooled"
                              else read(HERE / f"{label}_results.json"))
                require(decision == registered["step8"], "Endpoint changed")
            for arm in ARMS:
                yield dict(panel=label, step=step, arm=arm, primary=int(label == "pooled" and step == "8"),
                           **decision[arm])


def run():
    data = [p for panel in FRESH for p in paired_rows(panel)]
    old = paired_rows("legacy")
    records = list(matched(data, "fresh"))
    export("observed_paths.csv", records+list(matched(old, "legacy")))
    export("last_two_updates.csv", [*flow(data, "fresh"), *flow(old, "legacy")])
    export("protected_changes.csv", moved(data))
    export("focus_changes.csv", factor_breakdown([r for r in records if r["pair"] == "1-3"]))
    export("checkpoint_diagnostic.csv", temporal_screen(data))


if __name__ == "__main__":
    run()
