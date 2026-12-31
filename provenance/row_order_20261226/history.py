"""Reconstruct prior opportunities as well as successes before testing fresh names."""
from collections import Counter
from itertools import product

from experiments.relay_distillation import role_sources_cross as cross, role_sources_panel as p
from experiments.relay_distillation import role_sources_receipts as r, role_sources_routes as routes
from experiments.relay_distillation import role_sources_score_b as scoring
from experiments.relay_distillation import row_order_panel as q, row_order_signals as signals
from experiments.relay_distillation.active_edit_panel import require, save_once
from experiments.relay_distillation.row_order_writer_scores import write_csv
from provenance.reciprocal_loss_20261224 import eligibility as old
from provenance.role_sources_20261226 import crossed_reports as check, reversal


def before():
    groups = {}
    for panel in old.FRESH:
        for i in range(1, 13):
            data, bank, _ = old.reconstruct(old.HERE/f"{panel}{i}")
            for item in data:
                options = bank[item["table"]+"-c0-d0"]["options"]
                adj = " ".join(name.split()[0] for name in options)
                shape = str(min(item["mask"], 15-item["mask"]))
                for kind, label in (("pair", adj), ("shape", shape), ("default", item["default"]),
                                    ("panel", panel)):
                    calls = groups.setdefault(kind, {}).setdefault(label, Counter())
                    calls.update(dict(tables_by_clause=1, eligible_endpoints=item["eligible"], endpoints=4,
                                      qualified_pairs=item["pairs"], possible_pairs=6))
    require(sum(s["qualified_pairs"] for s in groups["panel"].values()) == 363, "Old panel changed")
    return groups



def opportunities(panels, old, written, switches):
    scores, twins, exact = scoring.outcomes(panels, written, old)
    checked = p.read(p.HERE/"crossed_reports.json")
    for mode in ("S4", "P4"):
        require(checked[mode] == check.matched(mode, scores, twins, exact), "Prior cross count changed")
    by_table = {t: grid for panel in panels.values() for t, grid in p.tables(panel).items()}
    strong, generated = ({tuple(k) for k in checked[name]["signed_strict_ids"]} for name in ("S4", "P4"))
    top = {tuple(k) for k in checked["S4"]["top_crossed_ids"]}
    rows = []
    for key in sorted(twins):
        if key > twins[key]:
            continue
        t, c, j = key
        sides = (key, twins[key])
        ex = by_table[t][c, 0]
        record = dict(noun=ex["menu"], adjectives=" ".join(x.split()[0] for x in ex["options"]),
                      mask=ex["mask"], clause=c, j=j, aligned=all(scores["S4.late"][h].complete for h in sides),
                      common=all(exact["P4"][h[:2]] for h in sides), strong=key in strong,
                      written=key in generated, top=key in top)
        for condition, names in (("visible", "rows"), ("changed", "both_tables")):
            for arm in p.GAINS:
                vals = switches[names][arm]
                count = sum(all(vals[table, c, i, j].complete for table, _, _ in sides)
                            for i in q.SHIFTS if i != j)
                record[f"starts_{condition}_{arm}"] = count
        for route, prefix in (("S4.late", ""), ("P.none", "internal_"), ("intact", "intact_"),
                              ("S6.cut", "cut_"), ("S4.text", "text_")):
            inputs = {}
            for h, donor in product(sides, p.ORDERS):
                case = by_table[h[0]][c, donor]
                cells = old[case["id"]]["edits"][p.OPS[j]]["cells"]
                inputs[case["mask"], donor] = cells[route]["votes"]
            record.update({prefix+k: value for k, value in signals.summarize(inputs, j).items()})
        require(record["aligned"] == (record["floor"] > 0 and record["preserve"] > 0),
                "Aligned margins disagree with A/B scorer")
        require(record["written"] == (record["strong"] and record["common"]), "Unexpected writer advantage")
        rows.append(record)
    return rows


def main():
    panels = r.banks()
    writer = r.written(panels)
    raw = routes.verified(panels, writer)
    moves = reversal.units(cross.verified(panels))
    rows = opportunities(panels, raw, writer, moves)
    result = dict(older=before(), overall=signals.cross_counts(rows),
                  groups=signals.groups(rows, ["noun", "adjectives", "mask", "clause", "j",
                                               "starts_visible_four", "starts_visible_copy",
                                               "starts_changed_four", "starts_changed_copy"]),
                  scores={route or "aligned": signals.comparisons(rows, route)
                          for route in ("", "internal_", "intact_", "cut_", "text_")})
    write_csv("history.csv", rows)
    save_once(q.HERE/"history.json", result)
    print(result["overall"])
    print(result["groups"]["adjectives"])
    for route, test in result["scores"].items():
        print(route, {key: values["gap"]["concordance"] for key, values in test.items()})


if __name__ == "__main__":
    main()
