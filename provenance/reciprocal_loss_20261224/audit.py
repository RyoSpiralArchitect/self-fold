"""Re-read English policies and A/B outputs and trace errors back to named actions.

This check uses the raw reports and the independently reconstructed eligibility,
without using the primary decoder, row scorer or gain bank to derive any answer.
"""

from collections import Counter, defaultdict
from itertools import product

from provenance.active_edit_20261217.audit import actions, policy, read, records
from .eligibility import reconstruct
from .tables import HERE, FRESH, STAGES, FULL, paired_rows, require, export


OLD = HERE.parent / "within_pool_20261224"
END = STAGES[2:]
DETAILS = ("panel", "fit", "direction", "pair", "time", "other_complete", "donor", "slot",
           "role", "row", "order", "expected", "reported", "tie", "signed_margin")


def checkpoints():
    labels = {"copy"}
    fits = read(HERE / "selection.json")["fits"]
    require(len(fits) == 24 and fits == read(OLD / "selection.json")["fits"], "Fit manifest")
    for fit in fits:
        labels.update(cells(fit).values())
    require(len(labels) == 121, "Measured cells")
    return labels


def cells(fit):
    base = fit.removesuffix("_uniform")
    return dict(copy="copy", start=fit+"_s2", **{s: f"{base}_{s[:-1]}_s{s[-1]}" for s in END})


def raw_panel(panel):
    archive = panel == "legacy"
    path, bank = (OLD, "vale") if archive else (HERE, panel)
    controls, available, counts, wrong = {}, set(), {}, defaultdict(list)
    for z in range(1, 13):
        block = f"{bank}{z}"
        _, cases, valid = reconstruct(path / block)
        controls[block] = cases
        for t, c, i, j in valid:
            available.add((block, t, c, i, j))
    labels = checkpoints()
    donors, ties, hits = set(), 0, 0
    allowed = {row[k] for row in read(HERE / "legacy_cases.json")["pairs"] for k in ("before", "reverse")}
    for row in records(HERE / panel):
        block = row["bank"]
        case = controls[block][row["id"]]
        i, j = (int(row[k].removeprefix("set")) for k in ("recipient_op", "source_op"))
        u = (block, case["table"], case["clause"], i, j)
        initial, default = policy(case)
        rid = case["id"] if case["donor"] == 0 else case["partner_id"]
        uid = f"{rid}:0:set{i}:set{j}"
        token = uid, case["donor"]
        require(u in available and token not in donors and case["menu_order"] == row["menu_order"] == 0 and
                row["text_sha256"] == case["text_sha256"] and row["cells"].keys() == labels and
                (not archive or uid in allowed), token)
        donors.add(token)
        changes = initial[j] != default
        for label, value in row["cells"].items():
            actual = actions(case, value)
            qs = {(q["row"], q["order"]): q for q in value["judgments"]}
            tally = counts.setdefault(uid, {}).setdefault(label, [0]*4)
            for r, outcomes in enumerate(actual):
                expected = default if r == j else initial[r]
                for o, answer in enumerate(outcomes):
                    q = qs[r, o]
                    a_correct = case["options"][o] == expected
                    margin = (q["a"]-q["b"])*(1 if a_correct else -1)
                    require((margin > 0) == (answer == expected) and (answer is None) == (margin == 0),
                            "A/B rendering differs")
                    if answer == expected:
                        tally[r] += 1
                        hits += 1
                    else:
                        ties += int(answer is None)
                        wrong[uid, label].append(dict(donor=case["donor"],
                            slot="destination" if r == j else "restored" if r == i else "untouched",
                            role="change" if changes else "keep", row=r, order=o, expected=expected,
                            reported=answer or "", tie=int(answer is None), signed_margin=margin))
    directions = len(allowed) if archive else len(available)
    require(len(counts) == directions and len(donors) == 2*directions and
            all((uid, d) in donors for uid in counts for d in (0, 1)), "Raw coverage")
    questions = len(donors)*len(labels)*8
    require(hits + sum(map(len, wrong.values())) == questions == read(HERE / panel / "closed.json")["judgments"],
            "Raw answers")
    return counts, wrong, dict(panel=panel, directions=directions, donor_records=len(donors),
                               checkpoints=len(labels), questions=questions, hits=hits, ties=ties)


def rollup(pairs, stage):
    """Independent decomposition, identifying a direction by its original row."""
    counter, one = Counter(), Counter()
    matrix = {a+b: {c+d: 0 for c, d in product("01", repeat=2)} for a, b in product("01", repeat=2)}
    for p in pairs:
        counter["pairs"] += 1
        before = {m.i for m in p if m.start == FULL}
        after = set()
        for m in p:
            hits = list(map(int, getattr(m, stage)))
            if sum(hits) == 16:
                after.add(m.i)
            counter["directions"] += sum(hits) == 16
            counter["destinations"] += hits[m.j] == 4
            counter["correct"] += sum(hits)
            counter["judgments"] += 16
            if sum(int(v) for r, v in enumerate(m.copy) if r != m.j) == 12:
                counter["copy_protected"] += 1
                counter["new_losses"] += sum(hits)-hits[m.j] != 12
        a, b = ("".join(str(int(m.i in success)) for m in p) for success in (before, after))
        matrix[a][b] += 1
        counter["both"] += len(after) == 2
        counter["start_both"] += len(before) == 2
        counter["both_lost"] += len(before) == 2 and before != after
        if len(before) == 1:
            counter["start_one"] += 1
            counter["repairs"] += len(after-before)
            counter["original_lost"] += len(before-after)
            one["both"] += len(after) == 2
            one["neither"] += not after
            one["original_only"] += after == before
            one["reverse_only"] += len(after) == 1 and after != before
    fields = ("pairs", "start_one", "start_both", "repairs", "original_lost", "both", "directions",
              "both_lost", "copy_protected", "new_losses", "destinations", "correct", "judgments")
    return dict(**{k: counter[k] for k in fields}, transitions=matrix,
                one={k: one[k] for k in ("both", "neither", "original_only", "reverse_only")})


def verdict(arms, step="8"):
    results = {}
    for arm, other in (("paired", "uniform"), ("uniform", "paired")):
        x, y = arms[arm+step], arms[other+step]
        learn = safety = None
        if x["start_one"]:
            # The number of reversals also equals repairs minus retained repairs.
            cures = x["one"]["both"] - y["one"]["both"]
            repair = x["repairs"] - y["repairs"]
            learn = cures > repair >= 0 and x["original_lost"] <= y["original_lost"]
        if x["start_both"] and x["copy_protected"]:
            safety = x["both"] > y["both"] and min(x["directions"]-y["directions"],
                y["both_lost"]-x["both_lost"], y["new_losses"]-x["new_losses"],
                x["destinations"]-y["destinations"]) >= 0
        results[arm] = dict(learn_keep=learn, preserve=safety,
                            joint=None if None in (learn, safety) else all((learn, safety)))
    return results


def verify(pairs, result, decision=True):
    counted = {s: rollup(pairs, s) for s in STAGES}
    require(counted == result["counts"], "Transition totals")
    if decision:
        require(verdict(counted) == result["step8"], "Wrong decision")
    return counted


def matched_answers(panel, pairs, wrong):
    """Hold fit, direction, prompt and order fixed across the two training arms."""
    result = defaultdict(Counter)
    for p in pairs:
        for m, other in (p, p[::-1]):
            start = ((m.start == FULL), (other.start == FULL))
            cohort = {(True, True): "both", (False, False): "neither",
                      (True, False): "original", (False, True): "missing"}[start]
            for step in ("6", "8"):
                together = defaultdict(list)
                for arm in ("uniform", "paired"):
                    label = cells(m.fit)[arm+step]
                    events = wrong.get((m.uid, label), [])
                    for err in events:
                        event = (err["donor"], err["row"], err["order"])
                        kind = err["role"] if err["slot"] == "destination" else err["slot"]
                        together[kind, event].append((arm, err["tie"]))
                for kind, n in (("keep", 2), ("change", 2), ("restored", 4), ("untouched", 8)):
                    result[step, m.row_pair, cohort, kind]["judgments"] += n
                for (kind, _), issues in together.items():
                    total = result[step, m.row_pair, cohort, kind]
                    arms = {a for a, flag in issues}
                    require(len(arms) == len(issues), "Repeated prompt in arm")
                    bucket = "wrong_in_both" if len(arms) == 2 else (
                        "fixed_by_paired" if arms == {"uniform"} else "lost_by_paired")
                    total[bucket] += 1
                    for arm, tie in issues:
                        total[arm+"_ties"] += tie
    for (step, pair, cohort, kind), c in sorted(result.items()):
        n = c["judgments"]
        fixed, lost, both = c["fixed_by_paired"], c["lost_by_paired"], c["wrong_in_both"]
        require(fixed+lost+both <= n, "Answer changes exceed denominators")
        yield dict(panel=panel, step=step, pair=pair, cohort=cohort, test=kind, judgments=n,
                   fixed_by_paired=fixed, lost_by_paired=lost, wrong_in_both=both,
                   correct_in_both=n-fixed-lost-both, uniform_ties=c["uniform_ties"], paired_ties=c["paired_ties"])


def run():
    all_fresh, totals, details, changed = [], [], [], []
    for panel in (*FRESH, "legacy"):
        pairs = paired_rows(panel)
        counts, wrong, raw = raw_panel(panel)
        expected = {(r["model"], r["before"]) for r in read(HERE / "legacy_cases.json")["pairs"]}
        if panel == "legacy":
            require(expected == {(b.fit, b.uid) for a, b in pairs} and len(pairs) == 107, "Historical subset")
        else:
            require(len(pairs)*2 == len(counts)*24, "New pairs")
            all_fresh.extend(pairs)
        for p in pairs:
            for m, other in (p, p[::-1]):
                for kind, label in cells(m.fit).items():
                    require(list(map(int, getattr(m, kind))) == counts[m.uid][label], (panel, m.uid, label))
                    if kind not in END or m.start != FULL or other.start == FULL:
                        continue
                    for err in wrong.get((m.uid, label), []):
                        details.append(dict(panel=panel, fit=m.fit, direction=m.uid, pair=m.row_pair,
                                            time=kind, other_complete=int(getattr(other, kind) == FULL), **err))
        observed = verify(pairs, read(HERE / f"{panel}_results.json"), panel != "legacy")
        for k in END:
            lost = {(r["fit"], r["direction"]) for r in details if r["panel"] == panel and r["time"] == k}
            require(len(lost) == observed[k]["original_lost"], "Lost originals")
        changes = list(matched_answers(panel, pairs, wrong))
        for step in ("6", "8"):
            comp = [z for z in changes if z["step"] == step]
            require(sum(z["judgments"] for z in comp) == 32*len(pairs), "Paired questions")
            require(sum(z["fixed_by_paired"]-z["lost_by_paired"] for z in comp) ==
                    observed["paired"+step]["correct"] - observed["uniform"+step]["correct"], "Net hits")
        changed.extend(changes)
        totals.append(raw)
        print(raw)
    result = read(HERE / "primary.json")
    full = verify(all_fresh, result["pooled"])
    focus = verify([p for p in all_fresh if p[0].row_pair == "1-3"], result["off_on_to_on_on_and_back"])
    other = verify([p for p in all_fresh if p[0].row_pair != "1-3"], result["other_pairs"])
    for arm, control in (("paired", "uniform"), ("uniform", "paired")):
        x, y = other[arm+"8"], other[control+"8"]
        check = verdict(full)[arm]
        check["focus_learn_keep"] = verdict(focus)[arm]["learn_keep"]
        check["elsewhere"] = (x["both"] >= y["both"] and x["new_losses"] <= y["new_losses"]
                              if x["copy_protected"] else None)
        if not all(r["directions"] for r in totals[:2]):
            check = dict.fromkeys(check)
        require(check == result["verdict"][arm], f"Decision for {arm}")
    export("answer_audit.csv", totals)
    export("lost_choices.csv", details, DETAILS)
    export("answer_changes.csv", changed)


if __name__ == "__main__":
    run()
