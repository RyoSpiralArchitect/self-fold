"""Paired counts for each display, all failures retained (Python standard library)."""

import csv
from itertools import product

from experiments.relay_distillation import row_order_panel as q, stored_start_panel as plan
from experiments.relay_distillation import stored_start_views as design, stored_start_score as score
from experiments.relay_distillation.active_edit_panel import require, save_once
from experiments.relay_distillation.stored_start_writing import export

NUMBERS = "clause mask j s r source_slot visible_slot target_hits kept_hits follow oppose wrong ties tie_pairs".split()
FLAGS = ("passed", "target", "kept", "any_follow", "aligned", "exchanged", "target_own", "target_opposite",
         "stable", "coherent", "greedy", "exact", "controls")
SPECIAL = ("follow_events", "kept_own_cells", "kept_opposite_cells", "target_own_cells", "target_opposite_cells")
COUNTS = ("follow", "wrong", "oppose", "tie_pairs", "target_hits", "kept_hits", "ties")
K = plan.STARTS
NOUNS = tuple(w for names in plan.f.NOUNS.values() for w in names)


def from_disk():
    grid = {k: {} for k in product(design.KINDS, K, K)}
    cohorts = plan.cohorts()
    with (plan.HERE/"pairs.csv").open(newline="") as stream:
        for record in csv.DictReader(stream):
            for field in [*NUMBERS, *FLAGS]:
                record[field] = int(record[field])
            h, s, r, j = (record[k] for k in ("kind", "s", "r", "j"))
            key = record["key"]
            require(key in cohorts and key not in grid[h, s, r], "Repeated or unknown pair")
            require(record["visible_slot"] == q.rotation(r).index(j)
                    and record["source_slot"] == q.rotation(s).index(j)
                    and len(record["answers"]) == 64 and len(record["motion"]) == 8,
                    "Bad read or position")
            require(record["motion"] == score.compare_choices(record["choices"], record["mask"], j)
                    and record["follow"] == record["motion"].count("F"), "Movement changed")
            require((record["stable"], record["coherent"]) == score.relation(record["choices"]),
                    "Stability changed")
            require(all(record[k] in (0, 1) for k in FLAGS)
                    and record["passed"] == int(all(record[k] for k in ("target", "kept", "exact", "controls"))),
                    "Bad endpoints")
            record["follow_events"] = int(record["motion"].replace("F", "1").translate(
                str.maketrans("CWO?", "0000")), 2)
            for name in ("target", "kept"):
                for f, label in enumerate(("own", "opposite")):
                    record[f"{name}_{label}_cells"] = int(record[name+"_cells"][f::2], 2)
            grid[h, s, r][key] = record
    require(all(set(items) == set(cohorts) for items in grid.values()), "Cell membership changed")
    return grid


def counts(rows):
    items = list(rows)
    out = {k: sum(x[k] for x in items) for k in (*FLAGS, *COUNTS)}
    return dict(n=len(items), **out,
                target_only=sum(x["target"] and not x["kept"] for x in items),
                kept_only=sum(x["kept"] and not x["target"] for x in items),
                full_answers=sum(x["kept"] and x["target"] for x in items),
                pure_follow=sum("F" in x["motion"] and set(x["motion"]) <= {"F", "C"} for x in items),
                all_follow=sum(x["follow"] == 8 for x in items),
                stable_wrong=out["stable"]-out["target"], coherent_wrong=out["coherent"]-out["target"],
                flagged_correct_target=sum(x["target"] and not x["coherent"] for x in items),
                coherent_losses=sum(x["coherent"] and not x["kept"] for x in items),
                coherent_bad_report=sum(x["coherent"] and not x["exact"] for x in items),
                kept_dir_own=sum(x["kept_own_cells"].bit_count() for x in items),
                kept_dir_opposite=sum(x["kept_opposite_cells"].bit_count() for x in items))


def joint_clauses(items):
    data = {}
    for x in items:
        pair = data.setdefault((x["noun"], x["names"], x["mask"], x["j"]), {})
        require(x["clause"] not in pair, "Repeated role order")
        pair[x["clause"]] = x
    require(all(set(pair) == {0, 1} for pair in data.values()), "Role order missing")
    return {f"both_{name}": sum(a[0][name] and a[1][name] for a in data.values())
            for name in ("passed", "kept", "target", "greedy")}


def groups(row, cohorts):
    yield "all"
    for k in ("clause", "j", "noun", "names", "source_slot", "visible_slot"):
        yield k+"."+str(row[k])
    for key, value in cohorts[row["key"]].items():
        if value:
            yield key


def bit_rows(name):
    if name == "follow_events":
        return 8
    return 2 if name in SPECIAL else 1


def compare(rows, fields=(*FLAGS, *SPECIAL)):
    """Count gains and losses at identical IDs. Bit masks keep separate subunits."""
    delta = {name: [0, 0, 0] for name in fields}
    n = 0
    for old, new in rows:
        n += 1
        for metric, tally in delta.items():
            a, b = old[metric], new[metric]
            tally[0] += (a & b).bit_count()
            tally[1] += (b & ~a).bit_count()
            tally[2] += (a & ~b).bit_count()
    result = {}
    for k, (both, gain, loss) in delta.items():
        size = n*bit_rows(k)
        require(both+gain+loss <= size, "Malformed contrast")
        result[k] = dict(n=size, old=both+loss, new=both+gain, both=both,
                         gain=gain, loss=loss, net=gain-loss, neither=size-both-gain-loss)
    return result


def joint_cell(items):
    return dict(**counts(items), **joint_clauses(items))


def tables(grid):
    cohorts = plan.cohorts()
    cells, change = [], []
    for (name, s, r), data in grid.items():
        subsets = {}
        for record in data.values():
            for group in groups(record, cohorts):
                subsets.setdefault(group, []).append(record)
        for group, records in subsets.items():
            stats = counts(records)
            if group == "all":
                stats.update(joint_clauses(records))
            else:
                stats.update({f"both_{k}": "" for k in ("passed", "kept", "target", "greedy")})
            cells.append(dict(kind=name, s=s, r=r, group=group, **stats))
            if group in ("all", "focus", "own", "success") or group.startswith("j."):
                old = grid[name, 0, 0]
                diffs = compare((old[x["key"]], x) for x in records)
                change.extend(dict(kind=name, s=s, r=r, group=group, metric=metric, **counts)
                              for metric, counts in diffs.items())
    return cells, change


def operational(grid):
    def contrast(s, r):
        original = grid["written", s, 0]
        treated = grid["written", s, r]
        return [(a, treated[key]) for key, a in original.items()]

    def strata(records):
        all_rows = compare(records)
        clauses = {str(c): compare((a, b) for a, b in records if a["clause"] == c) for c in (0, 1)}
        nouns = {w: compare(((a, b) for a, b in records if a["noun"] == w),
                            ("passed", "kept", "target", "kept_own_cells", "kept_opposite_cells")) for w in NOUNS}
        return dict(all=all_rows, by_clause=clauses, by_noun=nouns,
                    leave_one_out={w: all_rows["passed"]["net"]-d["passed"]["net"] for w, d in nouns.items()})

    restoring = {str(k): contrast(k, k) for k in (1, 2, 3)}
    pooled = strata([v for values in restoring.values() for v in values])
    require(pooled["all"]["passed"]["n"] == 3456, "Missing nonzero start")
    checks = dict(net=pooled["all"]["passed"]["net"] > 0,
                  clauses=all(g["passed"]["net"] > 0 for g in pooled["by_clause"].values()),
                  omissions=min(pooled["leave_one_out"].values()) > 0,
                  protected=pooled["all"]["kept"]["net"] >= 0)
    match = dict(pooled=pooled, per_start={k: strata(values) for k, values in restoring.items()},
                 checks=checks, passed=all(checks.values()))
    first = q.DISPLAY[0]
    shifted = [(a, b if a["j"] == first else a) for a, b in contrast(0, 3)]
    localized = strata([(a, b) for a, b in shifted if a["j"] == first])
    require(localized["all"]["passed"]["n"] == 288, "Wrong policy scope")
    clauses = all(v["passed"]["net"] > 0 for v in localized["by_clause"].values())
    protect = localized["all"]["kept"]["net"] >= 0
    prior = plan.cohorts()
    policy = dict(all_pairs=strata(shifted), on_off=localized,
                  cohorts={k: compare((a, b) for a, b in shifted if prior[a["key"]][k]) for k in ("focus", "own")},
                  checks=dict(clauses=clauses, protected=protect), passed=clauses and protect)
    return dict(match=match, preceding=policy)


def main():
    grid = from_disk()
    cells, changes = tables(grid)
    decisions = operational(grid)
    export("cells.csv", cells)
    export("changes.csv", changes)
    save_once(plan.HERE/"decisions.json", decisions)
    for k, result in decisions.items():
        print(k, result["checks"], result["passed"])
    for row in cells:
        if row["group"] == "all":
            print(*(row[k] for k in ("kind", "s", "r", "target", "kept", "passed", "coherent_wrong")))


if __name__ == "__main__":
    main()
