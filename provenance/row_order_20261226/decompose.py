"""Cross two reporting orders and two display orders on exactly the same pairs."""
import argparse
from collections import Counter, defaultdict
import csv

from experiments.relay_distillation import row_order_panel as q
from experiments.relay_distillation.active_edit_panel import read, require, save_once
from experiments.relay_distillation.row_order_writer_scores import paired

ROUTES = ("original", "shift_after", "reset", "next")
EDGES = (("original", "shift_after"), ("original", "reset"), ("shift_after", "next"),
         ("reset", "next"), ("original", "next"))


def development():
    rows = {}
    with (q.HERE/"order_pairs.csv").open(newline="") as stream:
        for record in csv.DictReader(stream):
            if record["shift"] not in ("0", "1"):
                continue
            t, c, j = record["table"], int(record["clause"]), int(record["j"])
            key = t.rsplit("-", 2)[1], int(t[-2:]), c, j
            row = rows.setdefault(key, dict(noun=key[0], mask=key[1], clause=c, j=j))
            k = int(record["shift"])
            row["Q"+str(k)] = bool(int(record["exact"]))
            row["S"+str(k)] = bool(int(record["supplied"]))
    return list(rows.values())


def prospective():
    def bit(val):
        require(val in ("True", "False"), "Missing indicator")
        return val == "True"
    with (q.HERE/"fresh_pairs.csv").open(newline="") as stream:
        for item in csv.DictReader(stream):
            value = dict(noun=item["noun"], adjectives=item["adjectives"], mask=int(item["mask"]),
                         clause=int(item["clause"]), j=int(item["j"]),
                         Q0=bit(item["original_exact"]), Q1=bit(item["next_exact"]),
                         S0=bit(item["supplied"]), S1=bit(item["supplied_next"]))
            require(all(matrix(value)[key] == bit(item[key]) for key in ("original", "next", "reset")),
                    "Generated result differs from the witnessed combination")
            yield value


def matrix(row):
    return dict(original=row["Q0"] and row["S0"], shift_after=row["Q0"] and row["S1"],
                reset=row["Q1"] and row["S0"], next=row["Q1"] and row["S1"])


def counts(group):
    scores = [matrix(row) for row in group]
    steps = {a+"_to_"+b: paired([rec[a] for rec in scores], [rec[b] for rec in scores]) for a, b in EDGES}
    # Each newly successful Next case is counted once.
    classification = Counter()
    for rec in scores:
        if rec["next"] and not rec["original"]:
            require(not (rec["shift_after"] and rec["reset"]), "Impossible with the exact report rule")
            key = "write_sufficient" if rec["reset"] else "display_sufficient" if rec["shift_after"] else "both_needed"
            classification[key] += 1
    require(sum(classification.values()) == steps["original_to_next"]["gain"], "New passes missing")
    return dict(n=len(group), totals={k: sum(row[k] for row in scores) for k in ROUTES},
                steps=steps, gained=dict(classification))


def summary(items):
    quartets, pairs = {}, {}
    for row in items:
        task = row["noun"], row.get("adjectives"), row["mask"]
        key = (*task, row["clause"])
        report_flags = row["Q0"], row["Q1"]
        require(quartets.setdefault(key, report_flags) == report_flags, "Writing depends on a later command")
        combined = pairs.setdefault((*task, row["j"]), {})
        require(row["clause"] not in combined, "Duplicate task")
        combined[row["clause"]] = matrix(row)
    require(len(items) == 4*len(quartets) == 2*len(pairs), "Incomplete task set")
    both = {k: sum(answers[0][k] and answers[1][k] for answers in pairs.values()) for k in ROUTES}
    qkeys = [k for k in quartets if k[-1] == 0]
    qboth = {name: sum(quartets[k][i] and quartets[(*k[:-1], 1)][i] for k in qkeys)
             for i, name in enumerate(("original", "next"))}
    result = dict(all=counts(items), n_both_clauses=len(pairs), both_clauses=both,
                  n_quartets_both_clauses=len(qkeys), quartets_both_clauses=qboth)
    for attr in ("noun", "j", "mask", "clause", "adjectives"):
        by_group = defaultdict(list)
        for row in items:
            if attr in row:
                by_group[str(row[attr])].append(row)
        if by_group:
            result[attr] = {k: counts(v) for k, v in by_group.items()}
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("read", "evaluate"))
    current = cli.parse_args().stage
    if current == "read":
        dataset = development()
        expected = read(q.HERE/"intersection.json")["join"]
        data = summary(dataset)
        require(data["all"]["totals"] == dict(zip(ROUTES, [expected[arm]["display"][k]["complete"]
                for arm in ("original", "output1") for k in ("0", "1")], strict=True)), "Join mismatch")
    else:
        data = summary(list(prospective()))
    save_once(q.HERE/f"{current}_orders.json", data)
    print(current, data["all"], data["both_clauses"])
