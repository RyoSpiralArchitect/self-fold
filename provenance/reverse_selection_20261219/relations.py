"""Post hoc error detection on fixed outputs. Never change which answers are scored."""

from collections import Counter, defaultdict

from provenance.active_edit_20261217.audit import ROWS, actions, check, policy, read, records
from provenance.donor_selection_20261217.audit import tag
from provenance.donor_selection_20261217.summaries import export
from provenance.reverse_selection_20261219.audit import HERE, KNOWN, OLD


def alert(pair, inspected):
    """Only physical decisions, with None for ties. Never pass a reference to this function."""
    def difference(x, y):
        return x is None or y is None or x != y

    first, second = [any(difference(pair[0][r][o], pair[1][r][o]) for r in inspected) for o in (0, 1)]
    unstable = any(difference(*donor[r]) for donor in pair for r in inspected)
    return dict(order0=first, order1=second, across_donors=first or second,
                within_donor=unstable, combined=first or second or unstable)


def panel(where):
    here = OLD if where == "previous" else HERE
    cases = {c["id"]: c for p in (OLD, HERE) for file in sorted(p.glob("*/candidates.json"))
             for c in read(file)["cases"]}
    by_key = defaultdict(dict)
    for row in records(here / "evaluate"):
        case = cases[row["id"]]
        key = tag(case, row)
        if here == HERE and (key in KNOWN) != (where == "exposed"):
            continue
        check(case["donor"] not in by_key[key], key)
        by_key[key][case["donor"]] = case, row["cells"]
    report = read(here / "evaluate/result.json")
    if where == "exposed":
        report = report["known"]
        check(by_key.keys() == KNOWN.keys(), where)
    check(len(by_key) == report["directions"], where)
    return by_key, report


def analyze(where):
    bank, report = panel(where)
    totals, distinct, measured = defaultdict(Counter), defaultdict(set), defaultdict(set)
    for key, donors in bank.items():
        table, clause, i, j = key
        cases, cells = zip(donors[0], donors[1], strict=True)
        initial, defaults = zip(*(policy(case) for case in cases), strict=True)
        check(initial[0] == initial[1] and defaults[0] != defaults[1], key)
        protected = [r for r in ROWS if r != j]
        scopes = dict(old=[i], untouched=[r for r in protected if r != i], protected=protected)

        def answers(name):
            return [actions(c, v[name]) for c, v in zip(cases, cells, strict=True)]

        def losses(pair):
            return [any(d[r][o] != initial[0][r] for d in pair for r in protected) for o in (0, 1)]

        at_risk = not any(losses(answers("copy")))
        for arm in report["arms"]:
            if arm == "copy":
                continue
            method = arm.split("_")[-1]
            pair = answers(arm)
            flags = {s: alert(pair, rows) for s, rows in scopes.items()}
            wrong = losses(pair)
            target = all(d[j] == [default]*2 for d, default in zip(pair, defaults, strict=True))
            lost = at_risk and any(wrong)
            if lost:
                measured[arm].add((table, clause, f"set{i}", f"set{j}"))
            for scope, tests in flags.items():
                for test, warned in tests.items():
                    index = method, scope, test
                    check(not warned or any(wrong), "alert on three correct rows")
                    totals[index].update(dict(scored=1, at_risk=at_risk, all_losses=any(wrong), alerts=warned,
                                              new_losses=lost, caught=warned and lost, missed=lost and not warned,
                                              target_ok_when_caught=warned and lost and target))
                    if lost:
                        distinct[index, "all"].add(key)
                        distinct[index, "caught" if warned else "missed"].add(key)
                    if test in ("order0", "order1"):
                        held_out_loss = at_risk and wrong[1-int(test[-1])]
                        totals[index].update(dict(unseen_loss=held_out_loss,
                                                  unseen_caught=held_out_loss and warned))
    for arm, desc in report["arms"].items():
        check(measured[arm] == set(map(tuple, desc["retention_losses"])), arm)
    for (method, scope, test), values in sorted(totals.items()):
        index = method, scope, test
        seen_orders = 1 if test in ("order0", "order1") else 2
        n = {"old": 1, "untouched": 2, "protected": 3}[scope]
        check(values["new_losses"] == values["caught"]+values["missed"], index)
        yield dict(panel=where, method=method, scope=scope, test=test, choices=2*n*seen_orders,
                   **{k: int(v) for k, v in values.items() if not k.startswith("unseen")},
                   unseen_loss=values.get("unseen_loss"), unseen_caught=values.get("unseen_caught"),
                   **{"distinct_"+kind: len(distinct[index, kind]) for kind in ("all", "caught", "missed")})


if __name__ == "__main__":
    export(HERE / "relations.csv", [row for where in ("fresh", "exposed", "previous") for row in analyze(where)])
