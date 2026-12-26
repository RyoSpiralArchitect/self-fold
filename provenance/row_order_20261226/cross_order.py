"""Descriptive crossing of display schedules, keeping coordination out of the main result."""
import argparse
from itertools import product

from experiments.relay_distillation import role_sources_panel as p, role_sources_receipts as r
from experiments.relay_distillation import row_order_crossing as design, row_order_fresh as f
from experiments.relay_distillation import row_order_panel as q, row_order_reader_scores as reader
from experiments.relay_distillation import row_order_test_scores as scoring, row_order_views as plan
from experiments.relay_distillation.active_edit_panel import require, save_once
from experiments.relay_distillation.role_sources_routes import complementary
from experiments.relay_distillation.row_order_writer_scores import write_csv

from provenance.row_order_20261226 import compatibility

PREFIXES = ("fixed0", "fixed1", "rotate_exchange", "rotate_own", "visible", "reverse_visible")


def shift(mode, a, b):
    """a is the hidden assignment. b is visible. No owner or destination is available."""
    if mode.startswith("fixed"):
        return int(mode[-1])
    if mode in ("rotate_exchange", "rotate_own"):
        return int((a == b) == (mode == "rotate_own"))
    require(mode in ("visible", "reverse_visible"), "Unknown display")
    return ((b >> 2) & 1) ^ int(mode == "reverse_visible")


def analyze(cases, values, controls, quartets):
    lookup = {(row["table"], row["clause"]): row for row in quartets}
    records, protection = [], []
    for key, case in cases.items():
        a = case["mask"]
        t, c, j = key
        protection.append({name+"_"+side: values[key][b, shift(name, a, b)].protected
                           for name in PREFIXES for side, b in (("own", a), ("opposite", 15-a))})
        if a >= 8:
            continue
        indices = (key, (complementary(case), c, j))
        masks = (a, 15-a)
        result = dict(table=t, noun=case["menu"], clause=c, j=j, mask=a,
                      adjectives=" ".join(w.split()[0] for w in case["options"]))
        for mode in PREFIXES:
            cells = [values[idx][b, shift(mode, cases[idx]["mask"], b)] for idx, b in product(indices, masks)]
            result[mode] = all(x.complete for x in cells) and all(controls[idx] for idx in indices)
            result[mode+"_cue"] = result[mode] and lookup[t, c]["cue"]
            result[mode+"_next"] = result[mode] and lookup[t, c]["reset"]
        result["both_fixed"] = result["fixed0"] and result["fixed1"]
        records.append(result)
    report = dict(support=scoring.groups(records, (*PREFIXES, "both_fixed"), ("mask", "clause", "j", "noun")),
                  changes={})
    for mode in PREFIXES:
        baseline = "fixed0"
        shifts = {k: scoring.matched(protection, baseline+"_"+k, mode+"_"+k)
                  for k in ("own", "opposite")}
        signed = {"all": scoring.matched(records, baseline, mode),
                  **{str(c): scoring.matched([x for x in records if x["clause"] == c], baseline, mode)
                     for c in p.ORDERS}}
        report["changes"][mode] = dict(by_clause=signed, retention=shifts,
                                        positive=all(v["gain"] > v["loss"] for v in signed.values()),
                                        kept=all(v["gain"] >= v["loss"] for v in shifts.values()))
    for suffix in ("_next", "_cue"):
        report[suffix[1:]] = scoring.groups(records, [name+suffix for name in PREFIXES], ("clause", "noun"))
    return report, records


def preexisting():
    from provenance.row_order_20261226 import selection_scores as stats
    banks = r.banks()
    writer = q.writers(banks, r.written(banks))
    choices = stats.decisions(banks, writer, "development")
    _, quartets = stats.reports(banks, writer, choices, False)
    raw = plan.old_readouts(banks)
    complete = plan.verified(banks, raw)
    cases, values = reader.visible_grid(banks, complete)
    controls = {k: reader.aligned_control(raw, k, (s["mask"], 15-s["mask"])) for k, s in cases.items()}
    ceilings = {str(n): compatibility.summary(cases, values, controls, range(n)) for n in (2, 4)}
    require(ceilings["2"]["pairs"]["original"] == ceilings["4"]["pairs"]["original"] == 27,
            "Original paired support changed")
    save_once(q.HERE/"read_compatibility.json", ceilings)
    inspected = set(p.NOUNS["reed"].split())
    reports = {}
    records = []
    for label, earlier in (("first", True), ("remaining", False)):
        subset = {k: s for k, s in cases.items() if (s["menu"] in inspected) == earlier}
        reports[label], rows = analyze(subset, values, controls, quartets)
        records.extend(rows)
    require(len(records) == 384 and sum(row["fixed0"] for row in records) == 27, "Different old anchor")
    return reports, records


def prospective():
    from provenance.row_order_20261226 import selection_scores as stats
    banks = f.panels()
    writer = f.written(banks)
    choices = stats.decisions(banks, writer, "fresh")
    _, quartets = stats.reports(banks, writer, choices, True)
    cases, scores, _ = scoring.collect(banks, design.verified(banks, writer))
    values, hidden = {}, {}
    for key, case in cases.items():
        a = case["mask"]
        values[key] = {(b, k): scores[f"{fmt}.{pos}"][key] for k, fmt in enumerate(("supplied", "supplied_next"))
                       for b, pos in ((a, "own"), (15-a, "opposite"))}
        hidden[key] = not scores["hidden"][key].complete and not scores["hidden.opposite"][key].complete
    report, records = analyze(cases, values, hidden, quartets)
    ceilings = compatibility.summary(cases, values, hidden, range(2))
    require(ceilings["pairs"]["original"] == sum(row["fixed0"] for row in records),
            "Original paired support changed")
    save_once(q.HERE/"evaluate_compatibility.json", {"2": ceilings})
    require(len(records) == 1152, "Incomplete fresh evaluation")
    return {"fresh": report}, records


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("read", "evaluate"))
    task = cli.parse_args().stage
    results, details = preexisting() if task == "read" else prospective()
    save_once(q.HERE/f"{task}_exchange_orders.json", results)
    write_csv(f"{task}_exchange_orders.csv", details)
    for name, result in results.items():
        print(name, result["support"]["all"], result["changes"]["rotate_exchange"])
