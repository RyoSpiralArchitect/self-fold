"""Descriptive interactions from the frozen display interventions, without filtering errors."""
from collections import Counter, defaultdict
from itertools import product

from experiments.relay_distillation import role_sources_panel as p, role_sources_receipts as r
from experiments.relay_distillation import row_order_panel as q, row_order_writer_scores as w
from experiments.relay_distillation.active_edit_panel import require, save_once


def patterns(cases, values):
    arms = tuple(q.ARMS)
    counts, matched, changes = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    for case in cases:
        rid, donor, clause = (case[k] for k in ("id", "donor", "clause"))
        original = values[rid]["original"]
        first = q.DISPLAY[0]
        for arm in arms:
            i, o, menu = q.ARMS[arm]
            data = values[rid][arm]
            start = q.rotation(o)[0]
            truth = case["rows"][start]
            bad = data["first_requested"]
            double = (int(menu != truth), int(donor != truth))
            cue = f"menu{double[0]}_owner{double[1]}"
            stats = dict(n=1, first_error=bad, wrong_report=not data["exact"],
                         unknown=data["top"] is None, only_first=bad and data["errors"] == 1,
                         two_with_first=bad and data["errors"] == 2,
                         any_later=data["errors"] > int(bad), first_to_menu=data["first_to_menu"],
                         first_to_owner=data["first_to_owner"], address_error=data["error2"],
                         noncanonical=not data["format_ok"])
            for key in ("all", cue, f"owner{donor}", f"clause{clause}"):
                counts[arm, key].update(stats)
            if arm in ("original", "menu"):
                for key in ("all", f"clause{clause}", f"row_name{truth}"):
                    counts["factorial_"+key, cue].update(stats)
            if i == o and not menu:
                counts["co_rotate", cue].update(stats)
                # Compare the first line with the other three appearances of this named row.
                for slot, pos in enumerate(q.rotation(o)):
                    key = "first" if slot == 0 else "later"
                    value = case["rows"][pos]
                    record = dict(n=1, error=data[f"error{pos}"], unknown=data["actual"][pos] is None)
                    for tag in ("all", f"row{pos}", f"menu{int(value!=menu)}_owner{int(value!=donor)}"):
                        matched[tag, key].update(record)
            if arm.startswith("both"):
                keep = "same" if truth == case["rows"][first] else "changed"
                for condition in (keep, "all"):
                    changes["rotation", condition].update(dict(
                        n=1, prior_wrong=not original["exact"], first_wrong=bad,
                        both_bad=not original["exact"] and bad,
                        same_address_error=not original["exact"] and data["error2"],
                        new_first_only=not original["exact"] and bad and not data["error2"]))
            if arm != "original":
                changes["original_58" if not original["exact"] else "original_326", arm].update(
                    dict(n=1, exact=data["exact"], first_error=bad, address_error=data["error2"],
                         neither_error=not bad and not data["error2"], syntax_error=not data["format_ok"]))
    result = {}
    for group, source in (("orders", counts), ("repeated_row", matched), ("transitions", changes)):
        result[group] = {}
        for (outer, inner), cell in source.items():
            result[group].setdefault(outer, {})[inner] = dict(cell)
    return result


def signatures(panels, values):
    """For the exact same rows and role order, all four cue combinations are observed."""
    bit_order = ("00", "01", "10", "11")  # menu and owner point to the wrong action
    patterns = Counter()
    evidence = []
    for panel in panels.values():
        for table, grid in p.tables(panel).items():
            for c in p.ORDERS:
                expected = grid[c, 0]["rows"][q.DISPLAY[0]]
                result = {}
                for d, menu in product(p.ORDERS, repeat=2):
                    rid = grid[c, d]["id"]
                    arm = "menu" if menu else "original"
                    value = values[rid][arm]["top"]
                    result[f"{menu ^ expected}{d ^ expected}"] = "?" if value is None else str(value != expected)[0]
                signature = "".join(result[b] for b in bit_order)
                patterns[signature] += 1
                evidence.append(dict(table=table, clause=c, intended=expected, errors=signature))
    require(len(evidence) == 192 and all(len(row["errors"]) == 4 for row in evidence),
            "Missing cue combination")
    return dict(order=list(bit_order), patterns=dict(patterns)), evidence


def main():
    panels = r.banks()
    writer = q.writers(panels, r.written(panels))
    cases = [case for bank in panels.values() for case in bank["cases"]]
    values = {case["id"]: {arm: w.diagnose(case, arm, writer[case["id"]][arm]) for arm in q.ARMS}
              for case in cases}
    result = patterns(cases, values)
    factorial, data = signatures(panels, values)
    result["factorial"] = factorial
    w.write_csv("cue_cases.csv", data)
    save_once(q.HERE/"first_line.json", result)
    print("First errors", {k: v["first_error"] for k, v in result["orders"]["factorial_all"].items()})
    print(factorial)
    print(result["repeated_row"]["all"])


if __name__ == "__main__":
    main()
