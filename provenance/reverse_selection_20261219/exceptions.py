"""Look for exceptions to the frozen onset test, using historical fresh panels and archived answers."""

from collections import Counter, defaultdict
import csv

from provenance.active_edit_20261217.audit import actions, check, policy, read, records
from provenance.donor_selection_20261217.audit import tag
from provenance.donor_selection_20261217.summaries import export
from provenance.reverse_selection_20261219.audit import HERE, OLD
from provenance.reverse_selection_20261219.onset import inspect_pair

STUDIES = ("active_edit_20261217", "donor_selection_20261217", "reciprocal_selection_20261218", OLD.name, HERE.name)
SKIP_BANKS = {"boards", "recurrence", "fish", "brushes"}


def evaluate(path):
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
    counts, decisions, exceptions = Counter(), defaultdict(set), []
    for (t, clause, i, j), pair in by_key.items():
        (c0, first), (c1, second) = pair[0], pair[1]
        check(c0["options"] == c1["options"] and first.keys() == second.keys() == report["arms"].keys(), t)
        initial, defaults = zip(policy(c0), policy(c1), strict=True)
        check(initial[0] == initial[1] and defaults[0] != defaults[1], t)
        direction = (t, clause, f"set{i}", f"set{j}")

        def status(arm):
            alerted = bool(inspect_pair(first[arm], second[arm], j))
            a, b = actions(c0, first[arm]), actions(c1, second[arm])
            # Independently check unanimity of all four physical answers, using no assignment.
            consistent = all(None not in a[r]+b[r] and len(set(a[r]+b[r])) == 1 for r in range(4) if r != j)
            check(consistent != alerted, "margins versus choices")
            wrong = [r for r in range(4) if r != j and a[r]+b[r] != [initial[0][r]]*4]
            check(not alerted or wrong, "contradiction on a correct row")
            if consistent and wrong:
                exceptions.append(dict(archive=path.name, table=t, clause=clause, source=i, destination=j, arm=arm,
                                       wrong_rows="|".join(map(str, wrong))))
            return alerted, bool(wrong)

        before, wrong_before = status("copy")
        counts["copy_consistent_wrong"] += wrong_before and not before
        for arm in labels:
            after, wrong_after = status(arm)
            actual = wrong_after and not wrong_before
            detected = after and not before
            if actual:
                decisions[arm].add(direction)
            counts.update(dict(fit_directions=1, after_wrong=wrong_after, after_consistent_wrong=wrong_after and not after,
                               new_loss=actual, hit=actual and detected, missed=actual and not detected,
                               false_alarm=detected and not actual, true_negative=not actual and not detected))
    for label in labels:
        check(decisions[label] == set(map(tuple, report["arms"][label]["retention_losses"])), label)
    observed = set().union(*decisions.values())
    check(counts["fit_directions"] == len(by_key)*len(labels), path)
    return dict(archive=path.name, directions=len(by_key), fits=len(labels), distinct_loss=len(observed),
                **counts), exceptions


def main():
    summaries, exceptions = [], []
    for archive in STUDIES:
        summary, details = evaluate(HERE.parent / archive)
        summaries.append(summary)
        exceptions.extend(details)
    with (HERE / "onset.csv").open(newline="") as stream:
        initial = list(csv.DictReader(stream))
    for where, data in zip(("previous", "fresh"), summaries[-2:], strict=True):
        for metric in ("hit", "missed", "false_alarm", "true_negative"):
            check(data[metric] == sum(int(r[metric]) for r in initial if r["panel"] == where), metric)
    export(HERE / "exception_search.csv", summaries)
    export(HERE / "consistent_errors.csv", exceptions)


if __name__ == "__main__":
    main()
