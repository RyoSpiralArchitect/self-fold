"""Post-result check. Did a repair preserve the already working reverse direction?

Restrict each draw to reciprocal pairs for which BOTH candidates passed
the SAME single direction at step two. Retain the original early and late
choices. Score each such pair once. Decode physical answers from scratch
and cross-check the public direction-level tables before aggregation.
"""

from collections import Counter, defaultdict
from csv import DictReader
from fractions import Fraction as Q

from provenance.inspection_timing_20261222 import audit as previous
from . import audit
from .audit import actions, check, flip, policy, read, unit_id
from .tables import export

OUTCOMES = ("both", "same_only", "reverse_only", "neither")


def classify(before, after):
    """Both before paths use the same fixed orientation for the two directions."""
    check(len(before) == 2 and all(len(b) == 2 for b in (*before, after)) and
          all(v in (0, 1) for b in (*before, after) for v in b), "two candidates and a binary pair")
    a, b = before
    if a != b or sum(a) != 1:
        return None
    h = a.index(1)
    return {(1, 1): "both", (1, 0): "same_only", (0, 1): "reverse_only",
            (0, 0): "neither"}[after[h], after[1-h]]


def decoded(study):
    """Read both orders and both donors, with no row inferred from the reverse edit."""
    truth, bank = {}, {}
    labels = ["copy", *(f"{m}_s{k}" for m in study.FITS for k in (1, 2, 6, 8))]
    for key, pair, _ in study.paired("evaluate", labels):
        _, _, _, j = key
        source = [policy(c) for c, _ in pair]
        check(source[0][0] == source[1][0] and source[0][1] != source[1][1], key)
        bank[key] = {}
        for label in labels:
            out = [actions(c, row["cells"][label]) for c, row in pair]
            hits = tuple(sum(out[d][r].count(role if r == j else initial[r])
                             for d, (initial, role) in enumerate(source)) for r in range(4))
            truth[unit_id(key), label] = hits
            bank[key][label] = int(sum(hits) == 16)
    with (study.HERE / "directions.csv").open(newline="") as stream:
        for row in DictReader(stream):
            hits = truth.pop((row["direction"], row["fit"]))
            check(hits == tuple(int(row[f"row{i}"]) for i in range(4)) and
                  (sum(hits) == 16) == int(row["full"]), "direction replay")
    check(not truth and all(flip(k) in bank for k in bank), "incomplete answers")
    return bank


def records(study):
    scores = decoded(study)
    selections = [read(study.HERE / f"look{step}/decision.json")["tickets"] for step in (1, 2)]
    for seed in study.SEEDS:
        early, late = [sel[str(seed)] for sel in selections]
        sides = sorted(late)
        check(len(sides) == 2 and set(early) == set(late) and sum(early.values()) == sum(late.values()) == 2, seed)
        for key in sorted(scores):
            if key[2] >= key[3]:
                continue

            def state(side, t):
                return tuple(scores[u][f"{side}_{seed}_uniform_s{t}"] for u in (key, flip(key)))

            before = [state(s, 2) for s in sides]
            for side in sides:
                outcome = classify(before, state(side, 6))
                if outcome is None:
                    continue
                kept = key if before[0][0] else flip(key)
                yield dict(seed=seed, side=side, table=key[0], clause=key[1], pair=f"{key[2]}-{key[3]}",
                           passed_at_two=unit_id(kept), missed_at_two=unit_id(flip(kept)),
                           early6=Q(early[side], 2), late6=Q(late[side], 2), blind6=Q(1, 2),
                           outcome=outcome)


def results(rows):
    counts = defaultdict(Counter)
    paired = Counter()
    for r in rows:
        for rule in ("early6", "late6", "blind6"):
            paired[rule, r["seed"], r["passed_at_two"]] += r[rule]
            for cut, name in (("all", "all"), ("pair", r["pair"]), ("seed", str(r["seed"]))):
                counts[rule, cut, name][r["outcome"]] += r[rule]
    check(paired and all(n == 1 for n in paired.values()), "whole-candidate choices")
    for (rule, cut, name), count in sorted(counts.items()):
        n = sum(count.values())
        check(n == sum(count[k] for k in OUTCOMES) and n.denominator == 1, name)
        yield dict(rule=rule, cut=cut, group=name, n=n, **{k: count[k] for k in OUTCOMES},
                   repaired=count["both"]+count["reverse_only"],
                   spoiled=count["neither"]+count["reverse_only"],
                   gain=count["both"]-count["neither"])


def error_kind(initial, default, destination, question):
    if question != destination:
        return "other_row"
    return "already_default" if initial[destination] == default else "needs_change"


def error_cells(study, rows):
    """Inspect every missed choice on a direction lost while gaining its reverse."""
    wanted = defaultdict(list)
    for r in rows:
        if r["outcome"] == "reverse_only":
            wanted[r["passed_at_two"]].append(r)
    labels = ["copy", *(f"{m}_s{k}" for m in study.FITS for k in (1, 2, 6, 8))]
    after = {}
    detail = []
    for key, pair, _ in study.paired("evaluate", labels):
        uid, j = unit_id(key), key[-1]
        for r in wanted.get(uid, []) + wanted.get(unit_id(flip(key)), []):
            fit = f"{r['side']}_{r['seed']}_uniform"
            errors = 0
            ok8 = True
            for c, row in pair:
                initial, default = policy(c)
                votes = {n: actions(c, row["cells"][f"{fit}_s{n}"]) for n in (2, 6, 8)}
                for q in range(4):
                    gold = default if q == j else initial[q]
                    for order in range(2):
                        v2, v6, v8 = (votes[n][q][order] for n in (2, 6, 8))
                        ok8 &= v8 == gold
                        if uid == r["passed_at_two"]:
                            check(v2 == gold, "early direction")
                            if v6 != gold:
                                errors += 1
                                options = c["options"][::1 if order == 0 else -1]
                                detail.append(dict(fit=fit, pair=r["pair"], passed_at_two=uid,
                                                   missed_at_two=r["missed_at_two"], late6=r["late6"],
                                                   donor=c["donor"], question=q, order=order,
                                                   kind=error_kind(initial, default, j, q), gold=gold,
                                                   answer=v6 if v6 is not None else "TIE",
                                                   label="TIE" if v6 is None else "AB"[options.index(v6)]))
                        else:
                            check(v6 == gold, "reverse direction")
            check(bool(errors) == (uid == r["passed_at_two"]), "lost direction")
            after[fit, uid] = ok8
    for row in detail:
        yield dict(**row, original_ok8=int(after[row["fit"], row["passed_at_two"]]),
                   reverse_ok8=int(after[row["fit"], row["missed_at_two"]]))


def main():
    for study, prefix in ((previous, "previous_"), (audit, "")):
        units = list(records(study))
        report = list(results(units))
        if study is audit:
            # The two paired-start conditions are each subsets of the primary support.
            totals = read(audit.HERE / "result.json")["future"]["totals"]
            for row in report:
                if row["cut"] == "all":
                    check(all(row[k] <= Q(totals[row["rule"]][k]) for k in ("repaired", "spoiled")), row)
        export(prefix+"roundtrips", report)
        export(prefix+"roundtrip_pairs", units)
        export(prefix+"roundtrip_errors", error_cells(study, units))
        for row in report:
            if row["cut"] == "all":
                print(prefix or "current", row["rule"], *(row[k] for k in ("n", *OUTCOMES)))


if __name__ == "__main__":
    main()
