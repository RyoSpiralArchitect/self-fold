"""Audit the two previously exposed failures independently of the fresh panel."""

from collections import Counter, defaultdict

from provenance.active_edit_20261217.audit import WORLDS, actions, check, policy, read, records
from provenance.donor_selection_20261217.summaries import export
from provenance.reverse_selection_20261219.audit import HERE, KNOWN, OLD, outcome, tag

WATCH = {"fish": 1, "brushes": 2}


def captures(archive, cases):
    result = defaultdict(dict)
    for row in records(archive / "evaluate"):
        case = cases.get(row["id"])
        if case is None:
            continue
        key = tag(case, row)
        if key in KNOWN:
            check(case["donor"] not in result[key], key)
            result[key][case["donor"]] = case, row
    check(result.keys() == KNOWN.keys() and all(set(b) == {0, 1} for b in result.values()), archive)
    return {k: (v[0], v[1]) for k, v in result.items()}


def summarize():
    cases = {c["id"]: c for block in ("south4", "north3")
             for c in read(OLD / block / "candidates.json")["cases"] if c["table"] in {k[0] for k in KNOWN}}
    previous = captures(OLD, cases)
    current = captures(HERE, cases)
    ledger = read(HERE / "evaluate/result.json")["known"]
    counts = defaultdict(Counter)
    details = []
    for key, name in KNOWN.items():
        t, c, i, j = key
        watch = WATCH[name]
        check(watch not in (i, j), key)
        for period, bank in (("original", previous), ("current", current)):
            pair = bank[key]
            for arm in sorted(pair[0][1]["cells"]):
                v = outcome(pair, arm, i, j)
                missing = [WORLDS[r] for r in range(4) if r != j and v["hits"][r] != 4]
                if period == "current":
                    check(((t, c, f"set{i}", f"set{j}") in map(tuple, ledger["arms"][arm]["retention_losses"]))
                          == bool(missing), (key, arm))
                method = arm.split("_")[-1]
                kind = Counter()
                signed = []
                for case, record in pair:
                    initial, default = policy(case)
                    cell = record["cells"][arm]
                    for answer in actions(case, cell)[watch]:
                        if answer != initial[watch]:
                            kind["tie" if answer is None else "default" if answer == default else "alternative"] += 1
                    for q in cell["judgments"]:
                        if q["row"] == watch:
                            sign = 1 if case["options"][q["order"]] == initial[watch] else -1
                            signed.append(sign * (q["a"] - q["b"]))
                check(len(signed) == 4 and len(missing) == sum(r != j and v["hits"][r] < 4 for r in range(4))
                      and sum(x <= 0 for x in signed) == sum(kind.values()) == 4-v["hits"][watch], arm)
                if arm == "copy":
                    check(not missing and all(a[1]["cells"]["copy"] == b[1]["cells"]["copy"]
                                              for a, b in zip(previous[key], current[key], strict=True)), name)
                row = dict(fits=1, correct_target=int(v["target"] == 4), full=int(v["full"]),
                           failed_retention=int(bool(missing)), lost_watch=int(v["hits"][watch] != 4),
                           only_watch=int(missing == [WORLDS[watch]]),
                           chose_default=kind["default"], chose_alternative=kind["alternative"], tied=kind["tie"])
                counts[name, period, method].update(row)
                details.append(dict(table=t, clause=c, source=WORLDS[i], destination=WORLDS[j],
                                    row=WORLDS[watch], period=period, arm=arm, method=method, **row,
                                    failed_rows="|".join(missing),
                                    **{f"margin_d{d}_order{o}": signed[2*d+o] for d in range(2) for o in range(2)}))
    export(HERE / "known_draws.csv", details)
    export(HERE / "known_summary.csv", [dict(case=name, period=period, method=method, **row)
                                        for (name, period, method), row in counts.items()])


if __name__ == "__main__":
    summarize()
