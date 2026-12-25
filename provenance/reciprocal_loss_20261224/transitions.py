"""Keep the two observed checkpoints, the common origin and the table weights distinct."""

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations, product

from experiments.relay_distillation.reciprocal_loss_panel import matched
from experiments.relay_distillation.reciprocal_loss_score import bits, tally, gates, outcome
from provenance.active_edit_20261217.audit import read
from .tables import FRESH, FULL, export, fraction, groups, noun, paired_rows, read_csv

ARMS = ("uniform", "paired")
OUTCOMES = ("original_only", "both", "reverse_only", "neither")
ROWS = tuple(f"{a}-{b}" for a, b in combinations(range(4), 2))
DRAWS = read(matched.HERE / "selection.json")["draws"]


def original(p):
    x, y = p
    if (x.start == FULL) == (y.start == FULL):
        return None
    return x if x.start == FULL else y


def start_orientation(p):
    old = original(p)
    return f"{old.i}>{old.j}" if old else ""


def measures(rows, stage):
    v = tally(rows, stage)
    tables = defaultdict(list)
    for p in rows:
        tables[p[0].fit, p[0].table].append(bits(p, stage).count("1"))
    units = list(tables.values())
    return dict(answers=v["correct"], questions=v["judgments"], directions=v["directions"],
                both=v["both"], pairs=v["pairs"], fit_tables=len(units), tables_all=sum(
                    all(k == 2 for k in u) for u in units),
                table_direction_fraction=fraction(sum(Fraction(sum(t), 2*len(t)) for t in units), len(units)),
                table_roundtrip_fraction=fraction(sum(Fraction(t.count(2), len(t)) for t in units), len(units)),
                only_one_start=v["start_one"], two_start=v["start_both"], lost_either=v["both_lost"],
                repairs=v["repairs"], lost_original=v["original_lost"],
                copy_protected=v["copy_protected"], copy_lost=v["new_losses"], targets=v["destinations"],
                **{f"one_{k}": n for k, n in v["one"].items()})


def strata(rows, historical):
    yield "all", "all", rows
    if historical:
        return
    for level, key in [
        ("panel", lambda p: p[0].panel),
        ("pool", lambda p: DRAWS[p[0].fit.split("_")[1]]["pool"]),
        ("side", lambda p: p[0].fit.split("_")[0]),
        ("draw", lambda p: p[0].fit.split("_")[1]),
        ("fit", lambda p: p[0].fit),
        ("noun", lambda p: noun(p[0].table)),
        ("mask", lambda p: p[0].table.split("-")[-1]),
        ("clause", lambda p: p[0].clause),
        ("start", lambda p: bits(p, "start").count("1")),
        ("initial_direction", start_orientation),
    ]:
        for label, data in groups(rows, key):
            if label != "":
                yield level, label, data
    for label in ROWS:
        yield "rows", label, [p for p in rows if p[0].row_pair == label]
    yield "rows", "other", [p for p in rows if p[0].row_pair != "1-3"]


def transition_paths(data):
    """Orient by the actual direction that worked at step two, not by low row index."""
    cases = [(p, bits(p, "start")) for p in data if original(p)]
    for arm in ARMS:
        paths = Counter((outcome(a, bits(p, arm+"6")), outcome(a, bits(p, arm+"8"))) for p, a in cases)
        interrupted = sum(paths[first, "both"] for first in ("reverse_only", "neither"))
        total_both = sum(paths[first, "both"] for first in OUTCOMES)
        yield dict(arm=arm, start_one=len(cases), both8=total_both,
                   both8_after_loss=interrupted, both8_with_original_at6=total_both-interrupted,
                   both6_and_8=paths["both", "both"],
                   **{f"{i}_to_{j}": paths[i, j] for i, j in product(OUTCOMES, repeat=2)})


def cross(data, step):
    pairs = Counter()
    for p in data:
        if not original(p):
            continue
        start = bits(p, "start")
        pairs[tuple(outcome(start, bits(p, arm+step)) for arm in ARMS)] += 1
    return dict(step=step, start_one=sum(pairs.values()),
                **{f"{i}_to_{j}": pairs[i, j] for i, j in product(OUTCOMES, repeat=2)})


def omission(rows):
    for kind, key in [("draw", lambda p: p[0].fit.split("_")[1]), ("noun", lambda p: noun(p[0].table))]:
        for excluded in sorted(set(map(key, rows))):
            kept = [p for p in rows if key(p) != excluded]
            u, a = (tally(kept, arm+"8") for arm in ARMS)
            other = [p for p in kept if p[0].row_pair != "1-3"]
            focus = [p for p in kept if p[0].row_pair == "1-3"]
            x, y = (tally(other, arm+"8") for arm in ARMS)
            f, g = (tally(focus, arm+"8") for arm in ARMS)
            yield dict(group=kind, excluded=excluded, pairs=len(kept), start_one=u["start_one"],
                       both_one=a["one"]["both"]-u["one"]["both"],
                       reverse_only=a["one"]["reverse_only"]-u["one"]["reverse_only"],
                       repairs=a["repairs"]-u["repairs"], lost_original=a["original_lost"]-u["original_lost"],
                       all_both=a["both"]-u["both"], directions=a["directions"]-u["directions"],
                       lost_either=a["both_lost"]-u["both_lost"], copy_lost=a["new_losses"]-u["new_losses"],
                       destinations=a["destinations"]-u["destinations"], other_both=y["both"]-x["both"],
                       focus_both=g["one"]["both"]-f["one"]["both"],
                       other_copy_lost=y["new_losses"]-x["new_losses"],
                       **{f"{arm}_{k}": v for arm, r in (("paired", gates(a, u)), ("uniform", gates(u, a)))
                          for k, v in r.items()})


def failures():
    events = read_csv("lost_choices.csv")
    rows = []
    for selection, group in (("fresh", [r for r in events if r["panel"] in FRESH]),
                             ("legacy", [r for r in events if r["panel"] == "legacy"])):
        for cohort in ("all", "1-3", "other"):
            if selection == "legacy" and cohort != "all":
                continue
            for end in ("uniform6", "paired6", "uniform8", "paired8"):
                selected = [r for r in group if r["time"] == end and (cohort == "all" or
                            (r["pair"] == "1-3") == (cohort == "1-3"))]
                for kind in ("all", "reverse_only", "neither"):
                    matches = [r for r in selected if kind == "all" or
                               (r["other_complete"] == "1") == (kind == "reverse_only")]
                    losses = [g for k, g in groups(matches, lambda r: (r["fit"], r["direction"]))]
                    destination = [r for r in matches if r["slot"] == "destination"]
                    rows.append(dict(selection=selection, cohort=cohort, time=end, kind=kind, moves=len(losses),
                        moves_destination_only=sum(all(x["slot"] == "destination" for x in g) for g in losses),
                        moves_unchanged_destination_only=sum(all(x["slot"] == "destination" and x["role"] == "keep"
                                                        for x in g) for g in losses),
                        moves_one_order=sum(len({x["order"] for x in g}) == 1 for g in losses),
                        moves_both_orders=sum(len({x["order"] for x in g}) == 2 for g in losses),
                        answers=len(matches), ties=sum(int(r["tie"]) for r in matches),
                        dest_keep=sum(r["role"] == "keep" for r in destination),
                        dest_change=sum(r["role"] == "change" for r in destination),
                        old_row=sum(r["slot"] == "restored" for r in matches),
                        untouched=sum(r["slot"] == "untouched" for r in matches),
                        order0=sum(r["order"] == "0" for r in matches),
                        order1=sum(r["order"] == "1" for r in matches)))
    return rows


def run():
    rows = [p for panel in FRESH for p in paired_rows(panel)]
    reports, paths, cross_tabs = [], [], []
    for source, pairs in (("fresh", rows), ("legacy", paired_rows("legacy"))):
        for level, name, subset in strata(pairs, source == "legacy"):
            ids = dict(source=source, group=level, key=name, tables=len({p[0].table for p in subset}),
                       distinct_pairs=len({p[0].uid for p in subset}), fits=len({p[0].fit for p in subset}))
            for stage in ("copy", "start", "uniform6", "paired6", "uniform8", "paired8"):
                reports.append(dict(**ids, stage=stage, **measures(subset, stage)))
            paths.extend(dict(**ids, **r) for r in transition_paths(subset))
            cross_tabs.extend(dict(**ids, **cross(subset, step)) for step in ("6", "8"))
    export("metrics.csv", reports)
    export("paths.csv", paths)
    export("paired_outcomes.csv", cross_tabs)
    export("omit_one.csv", omission(rows))
    export("error_groups.csv", failures())
    for r in paths:
        if r["group"] == "all":
            print(r["source"], r["arm"], "both at 8", r["both8"], "original already correct at 6",
                  r["both8_with_original_at6"], "regained after loss", r["both8_after_loss"])


if __name__ == "__main__":
    run()
