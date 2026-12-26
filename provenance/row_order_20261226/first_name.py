"""Two matching positions on each side, scored on the same edit and visible order."""
import argparse
from collections import defaultdict

from experiments.relay_distillation import role_sources_panel as p, role_sources_receipts as r
from experiments.relay_distillation import row_order_crossing as design, row_order_fresh as f, row_order_panel as q
from experiments.relay_distillation import row_order_reader_scores as reader, row_order_views as plan
from experiments.relay_distillation import row_order_test_scores as scoring
from experiments.relay_distillation.active_edit_panel import require, save_once


def agreements(a, b, k):
    return [((a >> h) & 1) == ((b >> i) & 1) for h, i in zip(q.DISPLAY, q.rotation(k), strict=True)]


def compare_pairs(pairs):
    weaker, stronger = zip(*pairs, strict=True)
    stats = reader.compare(weaker, stronger)
    for result in stats.values():
        result.update(net=result["gain"]-result["loss"], old=result["both"]+result["loss"],
                      new=result["both"]+result["gain"])
    return stats


def position_test(cases, values):
    groups = defaultdict(lambda: defaultdict(list))
    detail = defaultdict(list)
    for key, case in cases.items():
        a = case["mask"]
        for shift in q.SHIFTS:
            eligible = [b for b in (3, 5, 6) if sum(agreements(a, b, shift)) == 2]
            require(len(eligible) == 2, "Two contrasts per edit and order")
            for b in eligible:
                flags = agreements(a, b, shift)
                labels = ["all", f"shift{shift}"]
                if shift:
                    labels.append("rotated")
                if (a ^ b).bit_count() == 2:
                    labels.append("matched")
                    if shift:
                        labels.append("rotated_matched")
                for i, good in enumerate(flags):
                    keep = b if good else 15-b
                    contrast = (values[key][15-keep, shift], values[key][keep, shift])
                    for label in labels:
                        groups[label][i].append(contrast)
                    if i == 0:
                        equal = agreements(a, keep, shift)
                        other = equal.index(True, 1)
                        same_target = ((a >> key[-1]) & 1) == ((keep >> key[-1]) & 1)
                        detail[f"partner_{other}"].append(contrast)
                        detail[f"same_target_{int(same_target)}"].append(contrast)
                        detail[f"destination_{key[-1]}"].append(contrast)
                        detail[f"shape_{min(a,15-a)}"].append(contrast)
    results = {}
    for key, by_slot in groups.items():
        stats = [compare_pairs(by_slot[i]) for i in q.SHIFTS]
        nets = [s["target"]["net"] for s in stats]
        require(sum(nets) == 0 and len({s["target"]["n"] for s in stats}) == 1, "Unmatched totals")
        results[key] = dict(by_slot=stats, first_largest=nets[0] > max(0, *nets[1:]))
    return dict(passed=results["all"]["first_largest"] and results["matched"]["first_largest"],
                rotated=results["rotated"]["first_largest"] and results["rotated_matched"]["first_largest"],
                contrasts=results, details={k: compare_pairs(v) for k, v in detail.items()})


def two_positions(cases, values):
    pairs = defaultdict(list)
    for key, case in cases.items():
        a = case["mask"]
        shape = min(a, 15-a)
        if shape == 6:
            continue
        b = a if shape == 5 else 15-a
        require(agreements(a, b, 1) == [True, False, True, False], "Unmatched comparison")
        pair = (values[key][15-b, 1], values[key][b, 1])
        for label in ("all", f"shape{shape}", f"shape{shape}.address{key[-1]}"):
            pairs[label].append(pair)
    result = {k: compare_pairs(rows) for k, rows in pairs.items()}
    return dict(both_positive=all(result[f"shape{s}"]["target"]["net"] > 0 for s in (3, 5)), counts=result)


def earlier(cases, values):
    inspected = {word for block in ("reed", "fern") for word in p.NOUNS[block].split()}
    result = {}
    for label, seen in (("first8", True), ("last8", False)):
        sub = {k: case for k, case in cases.items() if (case["menu"] in inspected) == seen}
        require(len(sub) == 384, "Missing edit")
        result[label] = dict(position=position_test(sub, values), paired=two_positions(sub, values))
    return result


def fresh():
    from provenance.row_order_20261226 import selection_scores as select
    banks = f.panels()
    writer = f.written(banks)
    chosen = select.decisions(banks, writer, "fresh")
    entries, _ = select.reports(banks, writer, chosen, True)
    subsets = {str(m): [e for e in entries if e["mask"] == m] for m in q.MASKS}
    subsets["same"] = subsets["5"]+subsets["10"]
    subsets["different"] = [e for e in entries if e["mask"] not in (5, 10)]
    writing = {k: dict(totals=scoring.subset_counts(items, select.POLICIES),
                       requested=scoring.matched(items, "original", "reset"),
                       checked=scoring.matched(items, "reset", "cue")) for k, items in subsets.items()}
    cases, scores, _ = scoring.collect(banks, design.verified(banks, writer))
    values = {key: {(case["mask"], 1): scores["supplied_next.own"][key],
                    (15-case["mask"], 1): scores["supplied_next.opposite"][key]} for key, case in cases.items()}
    return {"fresh": dict(paired=two_positions(cases, values), writing=writing)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("read", "evaluate"))
    stage = cli.parse_args().stage
    if stage == "read":
        panels = r.banks()
        data = plan.verified(panels, plan.old_readouts(panels))
        report = earlier(*reader.visible_grid(panels, data))
    else:
        report = fresh()
    save_once(q.HERE/f"{stage}_first_name.json", report)
    for label, record in report.items():
        if "position" in record:
            for tag in ("all", "matched", "rotated", "rotated_matched"):
                item = record["position"]["contrasts"][tag]
                print(label, tag, [x["target"]["net"] for x in item["by_slot"]])
        print(label, record["paired"]["both_positive"], record["paired"]["counts"]["all"]["target"])
