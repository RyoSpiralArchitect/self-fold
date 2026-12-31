"""Predeclared first-order and alternating-layout diagnostics on recorded choices."""
import argparse
from collections import defaultdict

from experiments.relay_distillation import role_sources_panel as p, role_sources_units as u
from experiments.relay_distillation import row_order_crossing as x, row_order_fresh as f, row_order_panel as q
from experiments.relay_distillation import row_order_reader_scores as reader, row_order_test_scores as scoring
from experiments.relay_distillation import row_order_views as plan
from experiments.relay_distillation.active_edit_panel import require, save_once


def move_names(mask, k):
    """The address at each visible slot receives the old action for that slot."""
    return sum(((mask >> old) & 1) << new for old, new in zip(q.DISPLAY, q.rotation(k), strict=True))


def serial_comparison(cases, values):
    groups = defaultdict(list)
    for key, case in cases.items():
        a = case["mask"]
        for k in q.SHIFTS[1:]:
            b = move_names(a, k)
            require(b in q.MASKS, "Not a permutation of the visible names")
            if a == b:
                continue
            for group in ("all", f"shift{k}", f"destination{key[-1]}",
                          f"shape{min(a,15-a)}", reader.kind(a, b, key[-1])):
                groups[group].append((values[key][a, k], values[key][b, k]))
    stats = {}
    for label, rows in groups.items():
        left, right = zip(*rows, strict=True)
        stats[label] = dict(address=u.total(left), serial=u.total(right), paired=reader.compare(left, right))
    return stats


def factorial(cases, values):
    groups = defaultdict(list)
    for key, case in cases.items():
        a = case["mask"]
        observation = {f"{m}.{k}": values[key][b, k] for k in (0, 1)
                       for m, b in (("own", a), ("opposite", 15-a))}
        shape = min(a, 15-a)
        for label in ("all", f"shape{shape}", f"shape{shape}.address{key[-1]}",
                      f"shape{shape}.clause{key[1]}", f"shape{shape}.noun.{case['menu']}"):
            groups[label].append(observation)
    results = {}
    for label, items in groups.items():
        cells = {key: [obs[key] for obs in items] for key in items[0]}
        comparisons = [reader.compare(cells["opposite.0"], cells["own.0"]),
                       reader.compare(cells["own.1"], cells["opposite.1"])]
        contrasts = {}
        for field in reader.MEASURES:
            a, b = [delta[field]["gain"]-delta[field]["loss"] for delta in comparisons]
            contrasts[field] = dict(same_at_zero=a, opposite_at_one=b, diagonal=a+b, both=a > 0 and b > 0)
        results[label] = dict(n=len(items), totals={k: u.total(v) for k, v in cells.items()},
                              changes=comparisons, contrasts=contrasts)
    return results


def earlier(cases, values):
    by_panel = {}
    seen = set(p.NOUNS["reed"].split())
    for name in ("first", "remaining", "all"):
        data = {k: case for k, case in cases.items() if name == "all" or
                (case["menu"] in seen) == (name == "first")}
        by_panel[name] = dict(position=serial_comparison(data, values), contrasts=factorial(data, values))
    return by_panel


def prospective(cases, scores):
    values = {}
    for key, case in cases.items():
        a = case["mask"]
        values[key] = {(m, k): scores[f"{name}.{part}"][key] for k, name in enumerate(("supplied", "supplied_next"))
                       for part, m in (("own", a), ("opposite", 15-a))}
    return dict(fresh=dict(contrasts=factorial(cases, values)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("read", "evaluate"))
    stage = cli.parse_args().stage
    if stage == "read":
        panels = plan.r.banks()
        data = plan.verified(panels, plan.old_readouts(panels))
        report = earlier(*reader.visible_grid(panels, data))
    else:
        panels = f.panels()
        records = x.verified(panels, f.written(panels))
        cases, scores, _ = scoring.collect(panels, records)
        report = prospective(cases, scores)
    save_once(q.HERE/f"{stage}_serial.json", report)
    for key, section in report.items():
        print(key, section["contrasts"]["shape6"]["contrasts"])
