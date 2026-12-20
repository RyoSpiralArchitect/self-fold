"""Descriptive readback after scoring. No model selection, interventions or refitting."""

from collections import Counter, defaultdict
import csv
from statistics import median

from provenance.active_edit_20261217.audit import WORLDS, actions, check, policy, read, records
from provenance.donor_selection_20261217.summaries import export
from provenance.double_selection_20261218.audit import HERE, METHODS, outcome, read_bank, tag


def is_flagged(x):
    return not x["flips"] and not x["tied"] and x["collapse"]


def bucket(copy, reverse):
    # Split the one-flag pairs into their two directions, retaining initially correct reverses.
    flags = int(is_flagged(copy)) + int(is_flagged(reverse))
    if flags == 2:
        return "two_flags"
    if flags == 1:
        if is_flagged(copy):
            return "one_flag_marked"
        return "one_flag_reverse_correct" if copy["full"] else "one_flag_reverse_failed"
    return "no_flags"


def direction_counts(bank, labels, report):
    base = {key: outcome(pair, "copy", *key[-2:]) for key, pair in bank.items()}
    blocks = defaultdict(list)
    for (t, c, i, j), row in base.items():
        blocks[bucket(row, base[t, c, j, i])].append((t, c, i, j))
    totals = Counter()
    for part, keys in sorted(blocks.items()):
        for method, runs in labels.items():
            n = Counter()
            for key in keys:
                cases = bank[key]
                i, j = key[-2:]
                for run in runs:
                    v = outcome(cases, run, i, j)
                    n.update(dict(full=v["full"], protected=v["retained"], target=v["target"] == 4,
                                  gains=v["full"] and not base[key]["full"],
                                  losses=base[key]["full"] and not v["full"]))
                    for case, record in cases:
                        initial, default = policy(case)
                        answer = actions(case, record["cells"][run])[j]
                        side = "stay" if initial[j] == default else "switch"
                        n[side] += answer == [default, default]
            totals[method] += n["full"]
            yield dict(group=part, method=method, directions=len(keys), fits=len(runs), **n)
    for m, runs in labels.items():
        check(totals[m] == sum(report["arms"][run]["full"] for run in runs), m)


def margins(case, record, row, name, order):
    """Signed score for the original action, positive when it is preferred in this presentation."""
    initial, _ = policy(case)
    options = case["options"][::1 if order == 0 else -1]
    cell = record["cells"][name]
    q, = [v for v in cell["judgments"] if v["order"] == order and v["row"] == row]
    gap = (q["a"] - q["b"])*(1 if options[0] == initial[row] else -1)
    check((gap > 0) == (actions(case, cell)[row][order] == initial[row]), "Action margin")
    return gap


def damaged(bank, labels):
    with (HERE / "protected.csv").open(newline="") as stream:
        active = [r for r in csv.DictReader(stream) if any(int(r[m]) for m in METHODS)]
    for v in active:
        key = (v["table"], int(v["clause"]), WORLDS.index(v["source"]), WORLDS.index(v["destination"]))
        pair, row = bank[key], WORLDS.index(v["row"])
        for method in METHODS:
            runs = labels[method]
            broken = set()
            for case, record in pair:
                initial, default = policy(case)
                for order in range(2):
                    before = margins(case, record, row, "copy", order)
                    check(before > 0, "Originally protected")
                    gaps = {run: margins(case, record, row, run, order) for run in runs}
                    broken.update(k for k, x in gaps.items() if x <= 0)
                    yield dict(table=key[0], clause=key[1], source=v["source"], destination=v["destination"],
                               row=v["row"], method=method, donor=case["donor"], order=order,
                               default=default, required=initial[row], first_option=case["options"][order],
                               before=before, fits=len(runs), wrong=sum(x < 0 for x in gaps.values()),
                               ties=sum(x == 0 for x in gaps.values()), median=median(gaps.values()),
                               smallest=min(gaps.values()), largest=max(gaps.values()))
            check(len(broken) == int(v[method]), (key, method))


def ceilings(report):
    """Count complete transfers attainable with every destination answer held fixed."""
    with (HERE / "evaluate/directions.csv").open(newline="") as stream:
        lines = list(csv.DictReader(stream))

    def direction(row):
        return tuple(row[k] for k in ("table", "clause", "from", "to"))

    def protected(row):
        return int(row["old_of_4"]) + int(row["untouched_of_8"]) == 12

    baseline = {direction(r) for r in lines if r["arm"] == "copy" and protected(r)}
    ledger = defaultdict(Counter)
    for row in lines:
        arm = row["arm"]
        if arm == "copy":
            continue
        block = ledger[arm]
        prev, kept = direction(row) in baseline, protected(row)
        target = int(row["target_of_4"]) == 4
        block.update(dict(total=1, complete=int(row["full"]), target=target, new_loss=prev and not kept,
                          recovered_if_no_new_loss=target and prev and not kept,
                          recovered_if_preexisting_fixed=target and not prev and not kept))
    for arm, v in sorted(ledger.items()):
        score = report["arms"][arm]
        check((v["total"], v["complete"], v["target"], v["new_loss"]) ==
              (score["n"], score["full"], score["target"], len(score["retention_losses"])), arm)
        bound = v["complete"] + v["recovered_if_no_new_loss"]
        check(bound + v["recovered_if_preexisting_fixed"] == v["target"], arm)
        pool, seed, method = arm.split("_")
        yield dict(pool=pool, seed=seed, method=method, **v, no_new_loss_ceiling=bound,
                   perfect_non_target_ceiling=v["target"])


def layout_coverage():
    """Compare the two row IDs, four initial action indices and clause order across pools."""
    cases = {}
    for path in sorted(HERE.glob("*/candidates.json")):
        for c in read(path)["cases"]:
            layout = tuple(c["rows"])
            check(layout == cases.setdefault(c["table"], layout), c["table"])

    def kind(table, clause, i, j):
        return clause, min(i, j), max(i, j), cases[table]

    candidates, draws = Counter(), defaultdict(Counter)
    with (HERE / "screen/pairs.csv").open(newline="") as stream:
        for r in csv.DictReader(stream):
            table = r["key"].split(":")[0].rsplit("-c", 1)[0]
            key = kind(table, *(int(s[-1]) for s in r["kind"].split("/")))
            candidates[key] += 1
            draws[key].update({m: int(r[m]) for m in METHODS})
    with (HERE / "by_pair.csv").open(newline="") as stream:
        for r in csv.DictReader(stream):
            if r["method"] != "copy":
                continue
            table, c = r["table"], int(r["clause"])
            key = kind(table, c, WORLDS.index(r["low"]), WORLDS.index(r["high"]))
            yield dict(table=table, clause=c, low=r["low"], high=r["high"],
                       layout="".join(map(str, key[3])), candidates=candidates[key],
                       **{m: draws[key][m] for m in METHODS})


def main():
    report = read(HERE / "evaluate/result.json")
    labels = {"copy": ["copy"], **{m: [r for r in report["arms"] if r.endswith("_"+m)] for m in METHODS}}
    check(sum(map(len, labels.values())) == len(report["arms"]), "Labels")
    cases, _, expected, _ = read_bank("evaluate")
    members = defaultdict(dict)
    for record in records(HERE / "evaluate"):
        case = cases[record["id"]]
        key = tag(case, record)
        check(case["donor"] not in members[key], key)
        members[key][case["donor"]] = case, record
    check(members.keys() == expected.keys(), "Fresh directions")
    bank = {k: (v[0], v[1]) for k, v in members.items()}
    export(HERE / "by_side.csv", list(direction_counts(bank, labels, report)))
    export(HERE / "lost_margins.csv", list(damaged(bank, labels)))
    export(HERE / "ceilings.csv", list(ceilings(report)))
    layout = list(layout_coverage())
    check(len(layout) == report["pairs"], "Pair count")
    export(HERE / "layout_coverage.csv", layout)


if __name__ == "__main__":
    main()
