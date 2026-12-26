"""After seeing the scores, account for the original-to-Reset changes on the same commands."""
from collections import Counter, defaultdict
import csv

from experiments.relay_distillation import role_sources_panel as p, row_order_panel as q, row_order_fresh as f, row_order_selector as rule
from experiments.relay_distillation.active_edit_panel import require, save_once
from experiments.relay_distillation.role_sources_routes import complementary
from experiments.relay_distillation.row_order_reader_scores import get_id
from experiments.relay_distillation.row_order_writer_scores import write_csv


def native_choices():
    with (q.HERE/"fresh_decisions.csv").open(newline="") as stream:
        data = {(x["table"], int(x["clause"]), int(x["j"]), x["route"]):
                tuple(bool(int(x[k])) for k in ("target", "kept", "complete")) for x in csv.DictReader(stream)}
    require(len(data) == 2304*17, "Incomplete observations")
    return data


def properties(case, writer, c, j, name):
    """What do the two emitted reports say at this address, before a command?"""
    words = [writer[get_id(case["table"], c, d)]["reports"][name]["text"] for d in (0, 1)]
    shift = int(name == "next")
    parsed = [rule.parse(case["options"], text, shift) for text in words]
    require(all(x is not None for x in parsed), "Classify malformed reports before reusing this diagnostic")
    values = tuple(x[p.WORLDS[j]] for x in parsed)
    row = "default" if values == (0, 1) else "other" if values == (1, 0) else "same"
    identical = words[0] == words[1]
    exact = identical and words[0] == q.visible(case, case["mask"], shift)
    return dict(status="exact" if exact else "shared_error" if identical else "distinct", row=row)


def record(out, tags, before, now):
    for tag in tags:
        totals = out[tag]
        totals["n"] += 1
        for field, a, b in zip(("target", "kept", "joint"), before, now, strict=True):
            totals[field+"_before"] += a
            totals[field+"_after"] += b
            totals[field+"_gain"] += b and not a
            totals[field+"_loss"] += a and not b


def compare():
    panels = f.panels()
    writer = f.written(panels)
    inputs = native_choices()
    by_id = {x["id"]: x for bank in panels.values() for x in bank["cases"]}
    outcomes = defaultdict(Counter)
    changes, serial = [], Counter()
    seen = set()
    for panel in panels.values():
        for case in panel["cases"]:
            if case["donor"] or case["mask"] > 7:
                continue
            c, mask = case["clause"], case["mask"]
            t = case["table"]
            tables = t, complementary(case)
            for j in q.SHIFTS:
                episodes = defaultdict(list)
                for table in tables:
                    source = by_id[get_id(table, c, 0)]
                    before = properties(source, writer, c, j, "original")
                    after = properties(source, writer, c, j, "next")
                    status = before["status"]+"."+after["status"]
                    for pos, origin in (("own", table), ("opposite", tables[1] if table == t else tables[0])):
                        old, new = (inputs[origin, c, j, route+"."+pos] for route in ("original", "reset"))
                        if before["status"] == after["status"] == "exact":
                            require(old == new, "Identical surfaces produced different decisions")
                        episodes["old"].append(old)
                        episodes["new"].append(new)
                        record(outcomes, ["all", pos, f"source.{status}", f"row.{before['row']}",
                                          f"status.{before['status']}", f"destination.{j}",
                                          f"{pos}.row.{before['row']}", f"{pos}.source.{status}"], old, new)
                    record(outcomes, ["text", f"text.row.{before['row']}", f"text.status.{before['status']}"],
                           inputs[table, c, j, "original.text"], inputs[table, c, j, "reset.text"])
                    seen.add((table, c, before["status"], after["status"]))
                z = {step: tuple(all(values) for values in zip(*v, strict=True)) for step, v in episodes.items()}
                record(outcomes, ["cross"], z["old"], z["new"])
                changes.append(dict(table=t, noun=case["menu"], adjectives=case["pair"], clause=c, j=j, mask=mask,
                                    **{label+"_"+field: value for label, obs in z.items()
                                       for field, value in zip(("target", "kept", "joint"), obs, strict=True)}))
                if z["new"][2] and not z["old"][2]:
                    serial["kept_only" if z["old"][0] else "target_only" if z["old"][1] else "both"] += 1
    require(len(changes) == 1152 and len(seen) == 576 and outcomes["all"]["n"] == 4608, "Unexpected support")
    with (q.HERE/"fresh_pairs.csv").open(newline="") as stream:
        archived = {(x["noun"], x["adjectives"], int(x["clause"]), int(x["mask"]), int(x["j"])): x
                    for x in csv.DictReader(stream)}
    for row in changes:
        reference = archived[row["noun"], row["adjectives"], row["clause"], row["mask"], row["j"]]
        for stage, name in (("old", "original"), ("new", "reset")):
            require(row[stage+"_joint"] == (reference[name] == "True"), "All-answer and registered counts differ")
    return dict(outcomes=outcomes, repaired=serial,
                reports=Counter(x+"."+y for _, _, x, y in seen)), changes


if __name__ == "__main__":
    result, pairs = compare()
    save_once(q.HERE/"tradeoff.json", result)
    write_csv("tradeoff.csv", pairs)
    print(result["repaired"], result["reports"])
    print(result["outcomes"]["cross"])
