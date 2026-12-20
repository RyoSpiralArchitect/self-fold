"""Audit the compatibility of the two fixed fitting criteria from closed receipts."""

import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path

from experiments.relay_distillation import fit_evaluate as primary


def outcome(row):
    signed = row["margin"] * (1 if row["gold"] == "A" else -1)
    return "correct" if signed > 0 else "wrong" if signed < 0 else "tie"


def compatibility(table_ids, teacher_counts):
    """Use counts of correct, wrong and tied teacher margins per table and input type."""
    combinations_checked = []
    for triple in combinations(table_ids, 3):
        by_type = {}
        for kind in primary.TYPES:
            counts = teacher_counts[kind]
            eligible = sum(v["wrong"] + v["correct"] for v in counts.values())
            # On a gold-strict table every non-tied teacher error forces a disagreement.
            # Elsewhere the hypothetical reader can exactly copy the non-tied teacher.
            forced = sum(counts[t]["wrong"] for t in triple)
            budget = eligible // 20
            by_type[kind] = dict(non_tied=eligible, teacher_ties=sum(v["tie"] for v in counts.values()),
                                 allowed_disagreements=budget, forced_disagreements=forced,
                                 maximum_agreements=eligible-forced,
                                 feasible=eligible>0 and forced<=budget)
        combinations_checked.append(dict(tables=list(triple), types=by_type,
            feasible=all(v["feasible"] for v in by_type.values())))
    return dict(triples=combinations_checked,
                ideal_independent_signs_can_pass=any(t["feasible"] for t in combinations_checked))


def load_closed(directory, route):
    path = directory/route
    digest_file = path/"closed.json"
    raw = digest_file.read_bytes()
    seal = json.loads(raw)
    rows = {}
    for table, form, donor, clause in primary.forks():
        name = primary.name_of(table, form, donor, clause)
        if primary.sha((path/name).read_bytes()) != seal.get(name):
            raise ValueError(f"Inconsistent closed receipt {name} for {route}")
        for r in primary.verified_rows(path/name, route, table, form, donor, clause):
            key = tuple(r[k] for k in ("table", "form", "donor", "clause", "op", "row", "order"))
            if key in rows:
                raise ValueError(f"Duplicated {route} decision")
            rows[key] = r
    if len(seal) != 32 or len(rows) != 1536:
        raise ValueError(f"Incomplete {route} fitting panel")
    return rows, primary.sha(raw)


def audit(directory):
    directory = Path(directory)
    teacher, teacher_sha = load_closed(directory, "teacher")
    ids = sorted({r["table"] for r in teacher.values()})
    teacher_counts = {kind:{t:Counter() for t in ids} for kind in primary.TYPES}
    for r in teacher.values():
        teacher_counts[r["form"].split("_")[0]][r["table"]][outcome(r)] += 1
    result = dict(scope="Post-hoc feasibility bound for the fixed fitting screen",
        assumption="Each individual decision may choose its own sign independently of every other decision.",
        rule="A strict-table triple forces disagreement on its non-tied teacher errors. On all other decisions the ideal reader can match every non-tied teacher sign. Ties in the teacher have no sign-agreement cost.",
        teacher_closed_sha256=teacher_sha, **compatibility(ids, teacher_counts))
    result["teacher_by_type_and_table"] = {
        kind:{t:{s:counts[s] for s in ("wrong", "tie", "correct")} for t,counts in group.items()}
        for kind,group in teacher_counts.items()}
    if (directory/"trained"/"closed.json").exists():
        trained, trained_sha = load_closed(directory, "trained")
        if set(teacher) != set(trained):
            raise ValueError("Teacher and trained decisions differ")
        outcomes = ("wrong", "tie", "correct")
        transition = {k:{a:{b:0 for b in outcomes} for a in outcomes} for k in primary.TYPES}
        for key, r in teacher.items():
            other = trained[key]
            if r["gold"] != other["gold"]:
                raise ValueError("Formal gold changed across routes")
            transition[r["form"].split("_")[0]][outcome(r)][outcome(other)] += 1
        result["trained_closed_sha256"] = trained_sha
        result["teacher_to_trained_against_gold"] = transition
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evaluation", type=Path, required=True)
    p.add_argument("--out", type=Path, help="Write once to a new file (default stdout).")
    args = p.parse_args()
    result = json.dumps(audit(args.evaluation), indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.out:
        with args.out.open("x") as stream:
            stream.write(result)
    else:
        print(result, end="")


if __name__ == "__main__":
    main()
