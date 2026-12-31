"""Count original emissions before any line permutation and trace previous failures."""

from collections import Counter
import csv
from io import StringIO

from experiments.relay_distillation import role_sources_panel as p, role_sources_reports as reports
from experiments.relay_distillation import row_order_panel as q, stored_start_panel as plan
from experiments.relay_distillation.active_edit_panel import require, save_once
from experiments.relay_distillation.row_order_writer_scores import bits, paired


def export(name, data):
    buffer = StringIO()
    table = csv.DictWriter(buffer, fieldnames=tuple(data[0]), lineterminator="\n")
    table.writeheader()
    table.writerows(data)
    written = buffer.getvalue().encode()
    path = plan.HERE / name
    if path.exists():
        require(path.read_bytes() == written, f"Existing records differ in {name}")
    else:
        path.write_bytes(written)


def one(case, s, row):
    t = plan.start_after(s)
    item = row["reports"][str(s)]
    text = item["text"]
    literal = q.visible(case, case["mask"], t)
    parsed = reports.fields(text, case["options"])
    actual = [parsed.get(w) for w in p.WORLDS]
    errors = [k for k in plan.STARTS if actual[k] != case["rows"][k]]
    a, b = q.rotation(s)[:2]
    require(text != literal or not errors, "Expected values differed")
    return dict(id=case["id"], noun=case["menu"], names=case["pair"], clause=case["clause"],
                donor=case["donor"], mask=case["mask"], s=s, requested=t, source_first=a, requested_first=b,
                archived=int(s in plan.archives(case)), eos=int(item["stop"] == "eos"),
                tokens=len(item["token_ids"]) + int(item["stop"] == "eos"),
                target=bits(case["rows"]), emitted=bits(actual), exact=int(text == literal),
                format_only=int(not errors and text != literal), missing=actual.count(None),
                wrong=sum(actual[k] is not None for k in errors),
                balanced=int(actual.count(0) == actual.count(1) == 2),
                equal_first=int(case["rows"][a] == case["rows"][b]),
                stored_error=int(a in errors), requested_error=int(b in errors),
                requested_default=int(b in errors and actual[b] == case["donor"]),
                requested_menu=int(b in errors and actual[b] == 0))


def count(items):
    metrics = ("exact", "format_only", "eos", "tokens", "missing", "wrong", "stored_error", "requested_error",
               "requested_default", "requested_menu", "archived")
    stats = {k: sum(x[k] for x in items) for k in metrics}
    return dict(n=len(items), **stats, balanced_miss=sum(x["balanced"] and not x["exact"] for x in items))


def summarize(items):
    return dict(all=count(items), shape={str(eq): count([x for x in items if x["equal_first"] == eq])
                                        for eq in p.ORDERS},
                clause={str(c): count([x for x in items if x["clause"] == c]) for c in p.ORDERS},
                by_pair={k: count([x for x in items if x["names"] == k]) for k in plan.f.PAIR_NAMES})


def tabulate(banks, records):
    cases = [case for bank in banks.values() for case in bank["cases"]]
    require(len(cases) == 1152, "Wrong number of people")
    rows = [one(case, s, records[case["id"]]) for case in cases for s in plan.STARTS]
    by_start = {s: [x for x in rows if x["s"] == s] for s in plan.STARTS}
    table = []
    for case in cases:
        if case["mask"] > 7 or case["donor"]:
            continue
        scores = {str(s): int(plan.quartet(case, s, records)) for s in plan.STARTS}
        table.append(dict(table=case["table"], mask=case["mask"], clause=case["clause"],
                          noun=case["menu"], names=case["pair"], **scores))
    require(len(table) == 288, "Wrong number of quartets")
    summary = {}
    for s, items in by_start.items():
        raw = summarize(items)
        raw["paired"] = paired((bool(x["exact"]) for x in by_start[0]), (bool(x["exact"]) for x in items))
        raw["quartets"] = dict(exact=sum(x[str(s)] for x in table),
                               paired=paired((bool(x["0"]) for x in table), (bool(x[str(s)]) for x in table)))
        raw["previous_misses"] = summarize([y for x, y in zip(by_start[0], items, strict=True) if not x["exact"]])
        summary[str(s)] = raw
    overall = dict(by_start=summary, all_starts_exact=sum(all(x[str(s)] for s in plan.STARTS) for x in table),
                   exact_patterns=dict(Counter("".join(str(x[str(s)]) for s in plan.STARTS) for x in table)))
    return overall, rows, table


def main():
    banks = plan.panels()
    data = plan.written(banks)
    result, rows, table = tabulate(banks, data)
    baseline = result["by_start"]["0"]
    require(baseline["all"]["exact"] == 1138 and baseline["quartets"]["exact"] == 275,
            "Previous start changed")
    for start, summary in result["by_start"].items():
        print(start, summary["all"], summary["quartets"])
    save_once(plan.HERE/"writing.json", result)
    export("writing.csv", rows)
    export("quartets.csv", table)
    print("All four starts", result["all_starts_exact"])


if __name__ == "__main__":
    main()
