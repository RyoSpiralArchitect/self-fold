"""Retrospective audit of necessary answer relations on each original evaluation panel."""

from collections import Counter, defaultdict
from math import isfinite

from provenance.active_edit_20261217.audit import KINDS, actions, check, outcome, policy, read, records
from provenance.donor_selection_20261217.audit import check_scores, tag
from provenance.donor_selection_20261217.summaries import export
from provenance.reverse_selection_20261219.exceptions import SKIP_BANKS, STUDIES
from provenance.row_priority_20261220.audit import HERE, METHODS

PANELS = (*STUDIES, HERE.name)
KINDS_AT_TARGET = ("tie", "unstable", "same", "opposite")


def align(cell):
    """Retain physical choice indices only. Ties are distinct from either choice."""
    picked = {}
    for q in cell["judgments"]:
        r, o = q["row"], q["order"]
        check(r in range(4) and o in (0, 1) and (r, o) not in picked, "duplicate or unexpected question")
        z = (q["a"]-q["b"])*(1-2*o)
        check(isfinite(z), "nonfinite margin")
        picked[r, o] = 0 if z > 0 else 1 if z < 0 else None
    check(len(picked) == 8, "missing question")
    return tuple((picked[r, 0], picked[r, 1]) for r in range(4))


def inspect(a, b, j):
    """No answer key, donor orientation, score magnitude or model identity."""
    check(j in range(4) and len(a) == len(b) == 4, "incomplete row inventory")
    protected = any(None in a[r]+b[r] or len(set(a[r]+b[r])) != 1 for r in range(4) if r != j)
    if None in a[j]+b[j]:
        kind = "tie"
    elif a[j][0] != a[j][1] or b[j][0] != b[j][1]:
        kind = "unstable"
    elif a[j][0] == b[j][0]:
        kind = "same"
    else:
        kind = "opposite"
    return kind, protected


def load(path):
    report = read(path/"evaluate/result.json")
    cases = {c["id"]: c for p in path.glob("*/candidates.json") for c in read(p)["cases"]}
    entries, blocks = defaultdict(dict), {}
    for row in records(path/"evaluate"):
        if row["bank"] in SKIP_BANKS:
            continue
        case = cases[row["id"]]
        key, donor = tag(case, row), case["donor"]
        check(donor not in entries[key] and blocks.setdefault(key, row["bank"]) == row["bank"], "duplicate donor")
        check(row["cells"].keys() == report["arms"].keys(), "missing response")
        entries[key][donor] = case, row["cells"]
    check(len(entries) == report["directions"], "panel mismatch")
    fits = sorted(set(report["arms"])-{"copy", "layerwise_4"})
    flags, gold = {}, {}
    for key, donors in entries.items():
        (_, _, i, j) = key
        cases, cells = zip(donors[0], donors[1], strict=True)
        check(cases[0]["options"] == cases[1]["options"], "different action pairs")
        flags[key] = {m: inspect(*(align(d[m]) for d in cells), j) for m in report["arms"]}
        original, defaults = zip(*(policy(c) for c in cases), strict=True)
        switch = 1 - defaults.index(original[0][j])
        gold[key] = {}
        for m, (kind, conflict) in flags[key].items():
            answers = [d[m] for d in cells]
            truth = outcome(cases, answers, i, j)
            check((truth["kind"] == KINDS[3]) == (kind == "opposite" and not conflict), "physical replay")
            check((truth["target"] != 4 or kind == "opposite")
                  and (not conflict or not truth["retained"]), "false alarm")
            switch_ok, stay_ok = (actions(cases[d], answers[d])[j] == [defaults[d]]*2 for d in (switch, 1-switch))
            check((switch_ok and stay_ok) == (truth["target"] == 4), "donor roles")
            gold[key][m] = dict(truth, switch=switch_ok, stay=stay_ok)
    check_scores(gold, report)
    return report, fits, blocks, flags, gold


def audit(archive, tag_name, labels, flags, gold):
    totals, distinct, misses = Counter(), defaultdict(set), []
    for key, values in flags.items():
        for m in labels:
            x = gold[key][m]
            kind, conflict = values[m]
            target, kept = x["target"] == 4, x["retained"]
            silent_target = kind == "opposite" and not target
            silent_kept = not conflict and not kept
            alarm = kind != "opposite" or conflict
            missed = not alarm and not x["full"]
            if missed:
                misses.append(dict(archive=archive, table=key[0], clause=key[1], source=key[2],
                                   destination=key[3], arm=m, swapped=int(silent_target), shared=int(silent_kept)))
            facts = dict(failed=not x["full"], detected=alarm, missed=missed,
                         false_alarm=alarm and x["full"], target_bad=not target, kept_bad=not kept,
                         target_only=kept and not target, kept_only=target and not kept,
                         neither=not kept and not target, swapped=silent_target, shared=silent_kept,
                         both_silent=silent_kept and silent_target,
                         missed_swap=missed and silent_target, missed_shared=missed and silent_kept,
                         switch_only=not x["switch"] and x["stay"], stay_only=x["switch"] and not x["stay"],
                         both_bad=not x["stay"] and not x["switch"],
                         new=gold[key]["copy"]["retained"] and not kept)
            for name in ("failed", "missed", "detected", "target_bad", "new"):
                if facts[name]:
                    distinct[name].add(key)
            totals.update(facts)
            totals[kind] += 1
    n = len(labels)*len(flags)
    check(totals["failed"] == totals["detected"] + totals["missed"]
          == totals["target_only"] + totals["kept_only"] + totals["neither"], "failure partition")
    check(totals["missed"] == totals["missed_swap"] + totals["missed_shared"] - totals["both_silent"],
          "exception partition")
    check(totals["target_bad"] == n - totals["opposite"] + totals["swapped"]
          == totals["switch_only"] + totals["stay_only"] + totals["both_bad"], "target partition")
    check(sum(totals[k] for k in KINDS_AT_TARGET) == n, "target categories")
    return dict(archive=archive, method=tag_name, readers=len(labels), directions=len(flags), observations=n,
                **{k: totals[k] for k in sorted(set(totals) | set(KINDS_AT_TARGET))},
                **{"distinct_"+k: len(distinct[k]) for k in ("failed", "detected", "missed", "target_bad", "new")}), misses


def main():
    rows, errors = [], []
    for archive in PANELS:
        _, fits, _, flags, gold = load(HERE.parent/archive)
        groups = {"copy": ["copy"], "trained": fits}
        if archive == HERE.name:
            groups.update({m: [k for k in fits if k.endswith("_"+m)] for m in METHODS})
        for method, labels in groups.items():
            row, exceptions = audit(archive, method, labels, flags, gold)
            if method in ("copy", "trained"):
                errors.extend(exceptions)
            rows.append(row)
            print(archive, method, row["detected"], "/", row["failed"], "missed", row["missed"])
    export(HERE/"relation_counts.csv", rows)
    export(HERE/"relation_misses.csv", errors)


if __name__ == "__main__":
    main()
