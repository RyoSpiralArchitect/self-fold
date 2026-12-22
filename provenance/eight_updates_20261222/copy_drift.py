"""Post hoc retention checks on archived answers. No training, ranking or new inference.

The two alarms see only the three protected rows of physical choices at
copy and after fitting. Outcomes are independently checked against each
archive's saved losses. No label from the score enters either alarm.
"""

from collections import Counter
from pathlib import Path

from provenance.active_edit_20261217.audit import actions, check, policy, read, records
from provenance.donor_selection_20261217.audit import tag, unit_id
from provenance.row_priority_20261220.relations import PANELS, SKIP_BANKS
from .tables import export

HERE = Path(__file__).resolve().parent
RECENT = ("early_allocation_20261221", "six_updates_20261222", HERE.name)


def agreement(rows):
    if len(rows) != 3 or any(len(row) != 4 for row in rows):
        raise ValueError("Expected three protected rows of four choices each")
    return all(None not in row and len(set(row)) == 1 for row in rows)


def alerts(before, after):
    """Check for a new disagreement or any change to a unanimous baseline."""
    eligible, consistent = agreement(before), agreement(after)
    return eligible and not consistent, eligible and before != after


def groups(path, stage):
    cases = {c["id"]: c for p in path.glob("*/candidates.json") for c in read(p)["cases"]}
    pending, done = {}, set()
    for row in records(path / stage):
        if path.name in PANELS and row["bank"] in SKIP_BANKS:
            continue
        c = cases[row["id"]]
        key, donor = tag(c, row), c["donor"]
        pair = pending.setdefault(key, {})
        check(key not in done and donor in (0, 1) and donor not in pair, key)
        pair[donor] = c, row["cells"]
        if len(pair) == 2:
            done.add(key)
            pending.pop(key)
            yield key, pair
    check(not pending and done, "Unpaired record")


def reference(path, stage):
    if stage == "look1":
        decision = read(path / stage / "decision.json")
        labels = {f"{p}_{s}_uniform_s1" for s, d in decision["choices"].items() for p in d["alerts"]}
        return labels | {"copy"}, labels, decision["directions"], None
    if path.name in PANELS:
        report = read(path / stage / "result.json")
        inventory = set(report["arms"])
        labels = inventory - {"copy", "layerwise_4"}
        losses = {(m, unit_id((table, clause, int(i[-1]), int(j[-1]))))
                  for m in labels for table, clause, i, j in report["arms"][m]["retention_losses"]}
        return inventory, labels, report["directions"], losses
    report = read(path / "result.json")
    labels = set(report["candidates"])
    losses = {(x["fit"], x["direction"]) for x in report["events"]}
    check(len(losses) == report["audit"]["counts"]["new_loss"], path)
    return labels | {"copy"}, labels, report["coverage"]["test"]["directions"], losses


def measure(path, stage="evaluate"):
    inventory, labels, n, reference_losses = reference(path, stage)
    counts, actual, extra = Counter(), set(), []
    for key, pair in groups(path, stage):
        j = key[-1]
        cases, cells = zip(pair[0], pair[1], strict=True)
        check(cases[0]["options"] == cases[1]["options"] and all(c.keys() == inventory for c in cells), key)

        def protected(label):
            a, b = [actions(c, x[label]) for c, x in zip(cases, cells, strict=True)]
            return tuple(tuple(a[r]+b[r]) for r in range(4) if r != j)

        # The key is opened only for retrospective accuracy measurements.
        left, right = map(policy, cases)
        check(left[0] == right[0] and left[1] != right[1], key)
        truth = tuple((left[0][r],)*4 for r in range(4) if r != j)
        base = protected("copy")
        counts.update(directions=1, copy_clean=agreement(base), copy_held=base == truth,
                      common_copy_error=agreement(base) and base != truth)
        for label in sorted(labels):
            after = protected(label)
            onset, drift = alerts(base, after)
            check(not onset or drift, "A disagreement requires a change at a clean baseline")
            loss = base == truth and after != truth
            if loss:
                actual.add((label, unit_id(key)))
            counts.update(observations=1, losses=loss, onset_hits=onset and loss, onset_false=onset and not loss,
                          onset_misses=loss and not onset, drift_hits=drift and loss,
                          drift_false=drift and not loss, drift_misses=loss and not drift)
            if drift and not onset:
                for r, a, b in zip([i for i in range(4) if i != j], base, after, strict=True):
                    if a != b:
                        extra.append(dict(archive=path.name, stage=stage, direction=unit_id(key), fit=label,
                                          row=r, before=a[0], after=b[0], actual_loss=int(loss)))
    check(counts["directions"] == n and counts["observations"] == n*len(labels), path)
    check(reference_losses is None or actual == reference_losses, "Historical retention events")
    return dict(archive=path.name, stage=stage, distinct_losses=len({q[1] for q in actual}), **counts), extra


if __name__ == "__main__":
    summary, changes = [], []
    for name in (*PANELS, *RECENT):
        row, cases = measure(HERE.parent / name)
        summary.append(row)
        changes.extend(cases)
        print(name, row["losses"], row["drift_hits"], row["drift_false"], flush=True)
    row, cases = measure(HERE, "look1")
    summary.append(row)
    changes.extend(cases)
    export("copy_drift", summary)
    if changes:
        export("unanimous_changes", changes)
