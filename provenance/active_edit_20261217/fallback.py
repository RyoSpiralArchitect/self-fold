"""Post hoc whole-donor rollback on existing comparisons. Never consult gold during routing."""

from collections import Counter, defaultdict
import json

if __package__:
    from .audit import ROOT, ROWS, STAGES, actions, check, policy, read, records
else:
    from audit import ROOT, ROWS, STAGES, actions, check, policy, read, records


def probes(i, j):
    return {"destination": [j], "old": [i], "untouched": [r for r in ROWS if r not in (i, j)],
            "protected": [r for r in ROWS if r != j]}


def alert(pairs):
    return any(None in pair or pair[0] != pair[1] for pair in pairs)


def correct_rows(pair, cases, j):
    goals = []
    for c in cases:
        initial, default = policy(c)
        goals.append([default if r == j else initial[r] for r in ROWS])
    return {r for r in ROWS if all(pair[d][r] == [goals[d][r]]*2 for d in (0, 1))}


def score(cases, cells, i, j):
    result = {}
    copy = [actions(c, x["copy"]) for c, x in zip(cases, cells, strict=True)]
    reference = correct_rows(copy, cases, j)
    protected = set(ROWS) - {j}
    for model in cells[0]:
        if model == "copy":
            continue
        learned = [actions(c, x[model]) for c, x in zip(cases, cells, strict=True)]
        before = correct_rows(learned, cases, j)
        result[model] = {}
        for key, query in probes(i, j).items():
            flags = [alert([donor[r] for r in query]) for donor in learned]
            output = [copy[d] if flags[d] else learned[d] for d in (0, 1)]
            after = correct_rows(output, cases, j)
            check(len(before) < 4 or (not any(flags) and len(after) == 4), "rollback on a complete donor")
            lost = (reference & protected) - after
            rescued = ((reference & protected) - before) & after
            result[model][key] = dict(
                directions=1, substitutions=sum(flags), pre_full=int(len(before) == 4),
                full=int(len(after) == 4), gain_vs_copy=int(len(after) == 4 and len(reference) < 4),
                loss_vs_copy=int(len(after) < 4 and len(reference) == 4),
                three_lost=int(reference >= protected and not after >= protected),
                protected_rows_lost=len(lost), unprobed_rows_lost=len(lost.difference(query)),
                protected_rows_rescued=len(rescued), unprobed_rows_rescued=len(rescued.difference(query)),
                correct_destination_lost=int(j in before and j not in after),
                wrong_destination_repaired=int(j not in before and j in after),
                inherited_copy_failure=int(any(flags) and len(after) < 4 and any(
                    flags[d] and len(correct_rows([copy[d], copy[d]], [cases[d], cases[d]], j)) < 4
                    for d in (0, 1))),
                retained=int(after >= protected), destination=int(j in after),
            )
    return result


def summarize(stage):
    prefix, count = STAGES[stage]
    cases = {c["id"]: c for n in range(1, count+1)
             for c in read(ROOT / f"{prefix}{n}/candidates.json")["cases"]}
    by_key = defaultdict(dict)
    for r in records(ROOT / stage):
        case = cases[r["id"]]
        tag = case["table"], case["clause"], int(r["recipient_op"][-1]), int(r["source_op"][-1])
        check(case["donor"] not in by_key[tag], tag)
        by_key[tag][case["donor"]] = (case, r["cells"])
    prior = read(ROOT / stage / "result.json")
    check(len(by_key) == prior["directions"], "directions")
    totals, gains = defaultdict(Counter), defaultdict(set)
    for (table, clause, i, j), pair in by_key.items():
        check(set(pair) == {0, 1}, table)
        by_arm = score(*zip(pair[0], pair[1], strict=True), i, j)
        for label, rules in by_arm.items():
            for key, counts in rules.items():
                totals[label, key].update(counts)
                if counts["gain_vs_copy"]:
                    gains[label, key].add(table)
    output = defaultdict(dict)
    for (model, key), c in totals.items():
        n = len(gains[model, key])
        check(c["pre_full"] == prior["arms"][model]["full"] and c["directions"] == len(by_key),
              "raw and fallback counts differ")
        output[model][key] = dict(**c, gain_tables=n, descriptive_criterion=bool(
            c["gain_vs_copy"] > c["loss_vs_copy"] and n >= 2 and not c["three_lost"]))
    return output


if __name__ == "__main__":
    print(json.dumps({s: summarize(s) for s in ("replicate", "evaluate")}, sort_keys=True, indent=2))
