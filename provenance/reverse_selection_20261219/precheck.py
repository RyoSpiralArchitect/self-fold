"""Check the frozen probability-range priority against historically observed rows of damage."""

from collections import Counter, defaultdict
from fractions import Fraction
from statistics import mean

from provenance.active_edit_20261217.audit import WORLDS, actions, check, policy, read, records
from provenance.donor_selection_20261217.audit import tag
from provenance.donor_selection_20261217.summaries import export
from provenance.reverse_selection_20261219.audit import HERE
from provenance.reverse_selection_20261219.exceptions import SKIP_BANKS, STUDIES
from provenance.reverse_selection_20261219.priority_check import weights


def priority(cells, j):
    gaps = defaultdict(list)
    for cell in cells:
        for q in cell["judgments"]:
            if q["row"] != j:
                gaps[q["row"]].append((q["a"]-q["b"])*(1-2*q["order"]))
    w = weights(gaps, j)
    votes = {r: Fraction(w[r]-.5)/Fraction(3, 2) for r in gaps}
    check(sum(votes.values()) == 1, "one vote per direction")
    return votes


def history(path):
    report = read(path / "evaluate/result.json")
    labels = sorted(set(report["arms"]) - {"copy", "layerwise_4"})
    by_report = {c["id"]: c for p in path.glob("*/candidates.json") for c in read(p)["cases"]}
    by_key = defaultdict(dict)
    for row in records(path / "evaluate"):
        if row["bank"] in SKIP_BANKS:
            continue
        case = by_report[row["id"]]
        key = tag(case, row)
        check(case["donor"] not in by_key[key], key)
        by_key[key][case["donor"]] = case, row["cells"]
    check(len(by_key) == report["directions"], path)
    votes, groups, names = {}, defaultdict(list), {}
    losses = Counter()
    observed = defaultdict(set)
    for key, donors in by_key.items():
        t, clause, i, j = key
        cases, cells = zip(donors[0], donors[1], strict=True)
        initial, defaults = zip(*(policy(c) for c in cases), strict=True)
        check(initial[0] == initial[1] and defaults[0] != defaults[1], t)
        vote = priority([cell["copy"] for cell in cells], j)

        def missed(arm):
            a, b = [actions(case, record[arm]) for case, record in zip(cases, cells, strict=True)]
            return [r for r in vote if a[r]+b[r] != [initial[0][r]]*4]

        if missed("copy"):
            continue
        votes[key] = vote
        groups[clause, i, j, tuple(cases[0]["rows"])].append(key)
        names[key] = tuple(cases[0]["options"])
        for arm in labels:
            for r in missed(arm):
                losses[key, r] += 1
                observed[arm].add((t, clause, f"set{i}", f"set{j}"))
    for name in labels:
        check(observed[name] == set(map(tuple, report["arms"][name]["retention_losses"])), name)
    check(len(votes) == report["arms"]["copy"]["retained"], path)
    details = []
    for (clause, i, j, layout), keys in groups.items():
        for key in keys:
            others = [k for k in keys if names[k] != names[key]]
            for r in votes[key]:
                if (key, r) not in losses:
                    continue
                control = mean(votes[k][r] for k in others) if others else None
                details.append(dict(archive=path.name, table=key[0], clause=clause,
                                    initial="".join(map(str, layout)), source=WORLDS[i], destination=WORLDS[j],
                                    row=WORLDS[r], repetitions=losses[key, r], votes=votes[key][r],
                                    old=int(r == i), matches=len(others), control=control))
    check(sum(v["repetitions"] for v in details) == sum(losses.values()), path)
    return details


def summary(archive, cases, repeated):
    entries = [v for v in cases for _ in range(v["repetitions"] if repeated else 1)]
    matched = [v for v in entries if v["matches"]]
    return dict(archive=archive, unit="repeated" if repeated else "distinct", cases=len(entries),
                priority=sum(v["votes"] for v in entries), old=sum(v["old"] for v in entries),
                matched=len(matched), unsupported=len(entries)-len(matched),
                matched_priority=sum(v["votes"] for v in matched), matched_old=sum(v["old"] for v in matched),
                expected_credit=sum(v["control"] for v in matched))


def main():
    details, totals = [], []
    for archive in STUDIES:
        cases = history(HERE.parent / archive)
        details.extend(cases)
        totals.extend(summary(archive, cases, repeat) for repeat in (False, True))
    totals.extend(summary("pooled", details, repeat) for repeat in (False, True))
    export(HERE / "precheck.csv", totals)
    export(HERE / "precheck_rows.csv", details)


if __name__ == "__main__":
    main()
