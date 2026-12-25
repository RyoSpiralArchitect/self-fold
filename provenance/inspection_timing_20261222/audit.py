"""Independent replay from report text and raw A/B logits with no trial module imports."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction as Q
from hashlib import sha256
import json
from math import exp, log1p
from pathlib import Path
from statistics import mean

from provenance.active_edit_20261217.audit import actions, check, hashed, policy, read, records
from provenance.donor_selection_20261217.audit import tag, unit_id
from provenance.reciprocal_selection_20261218.audit import intake
from provenance.row_priority_20261220.audit import draw, priority


HERE = Path(__file__).resolve().parent
POOLS = ("cedar", "birch")
SEEDS = tuple(range(121711, 121723))
FITS = tuple(f"{p}_{s}_uniform" for p in POOLS for s in SEEDS)
PARTS = {"intake": POOLS, "inspect": ("brook",), "test": ("field",)}
ROUTES = {"screen": "intake", "look1": "inspect", "look2": "inspect", "evaluate": "test"}
K = ("full", "table", "target", "losses")


def bank(stage):
    cases, teachers, support, passed = {}, {}, {}, 0
    for p in PARTS[stage]:
        for n in range(1, 7 if p in POOLS else 13):
            part = f"{p}{n}"
            found, cells, eligible, count = intake(HERE / part)
            check(not cases.keys() & found.keys(), "shared case")
            cases.update(found)
            teachers.update(cells)
            support.update({key: part for key in eligible})
            passed += count
    return cases, teachers, support, passed


def paired(stage, names):
    cases, _, support, _ = bank(ROUTES[stage])
    found = defaultdict(dict)
    for row in records(HERE / stage):
        case = cases[row["id"]]
        key = tag(case, row)
        check(support[key] == row["bank"] and case["donor"] not in found[key] and
              set(row["cells"]) == set(names) and row["text_sha256"] == case["text_sha256"], key)
        found[key][case["donor"]] = case, row
    check(support.keys() == found.keys(), "transfer support")
    for key in sorted(found):
        check(set(found[key]) == {0, 1}, "missing donor")
        yield key, [found[key][0], found[key][1]], support[key]


def screen():
    values, names, layouts = defaultdict(dict), {}, {}
    for key, pair, part in paired("screen", ["copy"]):
        values[part.rstrip('0123456789')][key] = priority(pair, key[-1])
        case = pair[0][0]
        names[key[0]] = tuple(case["options"])
        layouts[key[0]] = tuple(names[key[0]].index(obj) for obj in policy(case)[0])
    sealed = read(HERE / "selection.json")
    fits = {}
    for pool in POOLS:
        for seed in SEEDS:
            n, slots, assignments = draw(values[pool], names, layouts, seed)
            label = f"{pool}_{seed}"
            r = sealed["draws"][label]
            check(r["options"] == n and r["slots"] == slots, label)
            if slots:
                fits[label + "_uniform"] = sorted(assignments["uniform"])
    check(fits == sealed["fits"] and sealed["eligible"] == (set(fits) == set(FITS)), "draws")
    return dict(batches=len(fits), distinct=len({tuple(v) for v in fits.values()}))


def fits_through(stage):
    cases, teachers, _, _ = bank("intake")
    objectives = defaultdict(list)
    for row in records(HERE / "screen"):
        rid = row["id"]
        key = tag(cases[rid], row)
        signs = {q["prompt_sha256"]: 1 if q["a"] > q["b"] else -1
                 for q in teachers[rid, key[-1]]["judgments"]}
        for q in row["cells"]["copy"]["judgments"]:
            signed = signs[q["prompt_sha256"]] * (q["a"] - q["b"])
            objectives[unit_id(key)].append(log1p(exp(1-signed)))
    batches = read(HERE / "selection.json")["fits"]
    history = defaultdict(list)
    stages = ("first", "second", "spend", "finish")
    for step in stages[:stages.index(stage)+1]:
        path = HERE / step
        proof = read(path / "closed.json")
        check(proof["traces_sha256"] == hashed(path / "traces.json"), step)
        trace = read(path / "traces.json")
        want = set(FITS) if step != "spend" else {
            t["fit"] for t in read(HERE / "look2/decision.json")["choices"].values()}
        check(set(trace) == want == set(proof["budgets"]), "trajectories")
        for model, extra in trace.items():
            n = len(history[model])
            last = history[model][-1] if n else None
            raw = (json.dumps(last, sort_keys=True, separators=(",", ":")) + "\n").encode()
            allowance = proof["budgets"][model]
            check(allowance["parent"] == sha256(raw).hexdigest() and allowance["start"] == n
                  and allowance["training_choices"] == 192*len(extra)
                  and allowance["updates"] == len(extra) and allowance["stop"] == n + len(extra)
                  and allowance["directions"] == 12 and allowance["copy_parity_choices"] == 192*(not n), "continuation")
            history[model].extend(extra)
            end = {"first": 1, "second": 2, "spend": 6, "finish": 8}[step]
            check([t["step"] for t in history[model]] == list(range(1, end+1)), model)
    errors = []
    for model, trial in history.items():
        terms = [z for key in batches[model] for z in objectives[key]]
        check(len(terms) == 192, model)
        errors.append(abs(mean(terms) - trial[0]["loss_before"]))
    n = sum(map(len, history.values()))
    check(max(errors) < 1e-5 and n == {"first": 24, "second": 48, "spend": 96, "finish": 192}[stage], stage)
    return dict(cumulative_updates=n, initial_objective_max_error=max(errors))


def check_relation(patterns, j):
    """For each row compare sets of action names, after checking donor stability."""
    stable = [all(None not in row and len(set(row)) == 1 for row in both)
              for both in zip(*patterns, strict=True)]
    differs = [r for r in range(4) if patterns[0][r] != patterns[1][r]]
    return not all(stable) or differs != [j]


def choices(stage):
    step = int(stage[-1])
    counts = dict.fromkeys(FITS, 0)
    n = 0
    for key, pair, _ in paired(stage, ["copy"] + [f"{k}_s{step}" for k in FITS]):
        n += 1
        for model in FITS:
            patterns = [actions(c, v["cells"][f"{model}_s{step}"]) for c, v in pair]
            counts[model] += check_relation(patterns, key[-1])
    result = read(HERE / stage / "decision.json")
    check(result["directions"] == n, "inspection count")
    chosen = {}
    for seed in SEEDS:
        alerts = {pool: counts[f"{pool}_{seed}_uniform"] for pool in POOLS}
        ranked = sorted(POOLS, key=lambda p: (
            alerts[p], sha256(f"allocation-v1/{seed}/{p}".encode()).hexdigest()))
        tied = [p for p in ranked if alerts[p] == min(alerts.values())]
        winner = ranked[0]
        check(result["choices"][str(seed)] == dict(
            fit=f"{winner}_{seed}_uniform", winner=winner, alerts=alerts, ranking=ranked, tied=tied), seed)
        tickets = result["tickets"][str(seed)]
        check(set(tickets) == set(POOLS) and sum(tickets.values()) == 2 and
              all(Q(tickets[p], 2) == Q(int(p in tied), len(tied)) for p in POOLS), "tie probabilities")
        chosen[seed] = winner
    return chosen


def evaluations():
    names = ["copy"] + [f"{f}_s{s}" for f in FITS for s in (1, 2, 6, 8)]
    scores = defaultdict(Counter)
    tables = defaultdict(lambda: defaultdict(list))
    counts = Counter()
    mistakes, losses = [], []
    initially_protected = 0
    for key, pair, _ in paired("evaluate", names):
        j = key[-1]
        baseline = initial_alarm = None
        for name in names:
            votes = [actions(c, row["cells"][name]) for c, row in pair]
            hits = [0]*4
            for (c, _), v in zip(pair, votes, strict=True):
                initial, default = policy(c)
                for r, values in enumerate(v):
                    hits[r] += values.count(default if r == j else initial[r])
            held = sum(hits) - hits[j] == 12
            full = held and hits[j] == 4
            alarm = any(None in a+b or len(set(a+b)) != 1
                        for r, (a, b) in enumerate(zip(*votes, strict=True)) if r != j)
            if name == "copy":
                baseline, initial_alarm = held, alarm
                initially_protected += int(held)
            else:
                fail = not full
                alert = check_relation(votes, j)
                onset = alarm and not initial_alarm
                lost = baseline and not held
                counts.update(observations=1, failed=fail, detected=alert, missed=fail and not alert,
                              false_alarm=alert and not fail, new_loss=lost, new_detected=lost and onset,
                              new_false=onset and not lost, new_missed=lost and not onset)
                if fail and not alert:
                    mistakes.append((unit_id(key), name, tuple(hits)))
                if lost:
                    losses.append((unit_id(key), name, tuple(r for r in range(4) if r != j and hits[r] < 4),
                                   hits[j] == 4))
            scores[name].update(full=full, target=hits[j] == 4, losses=baseline and not held)
            tables[name][key[0]].append(int(full))
    check(sum(len(v) for v in tables["copy"].values()) == len(bank("test")[2]), "incomplete field")
    for label in names:
        scores[label]["table"] = mean(Q(sum(v), len(v)) for v in tables[label].values())
    result = read(HERE / "result.json")
    check(set(scores) == {"copy", *result["candidates"]} and
          len(names) == 97 and len(scores) == 97, "Scored fits")
    check(result["initially_protected"] == initially_protected, "Protected denominator")
    check(dict(counts) == result["audit"]["counts"], "violations")
    check(sorted(mistakes) == sorted((v["direction"], v["fit"], tuple(v["hits"]))
                                    for v in result["audit"]["misses"]), "silent failures")
    check(sorted(losses) == sorted((v["direction"], v["fit"], tuple(v["failed"]), v["destination"])
                                  for v in result["events"]), "new losses")
    for label in names:
        official = result["copy"] if label == "copy" else result["candidates"][label]
        check(all(Q(official[k]) == scores[label][k] for k in K), label)
    return scores, result


def compare():
    winners = {k: choices("look"+str(k)) for k in (1, 2)}
    plan = {k: read(HERE / f"look{k}/decision.json")["choices"] for k in (1, 2)}
    metrics, result = evaluations()
    ties = {k: {seed: plan[k][str(seed)]["tied"] for seed in SEEDS} for k in (1, 2)}

    def values(seeds):
        # Construct two equally weighted tickets for every draw.
        mix = {k: [p for seed in seeds for p in ties[k][seed] for _ in range(2 // len(ties[k][seed]))]
               for k in (1, 2)}
        check(all(len(v) == len(seeds) * 2 for v in mix.values()), "tie support")
        rows = {}
        for seed in seeds:
            pools = {
                "early6": ties[1][seed], "late6": ties[2][seed], "blind6": POOLS, "blind8": POOLS,
                "mix1_6": mix[1], "mix2_6": mix[2],
                "early2": ties[1][seed], "late2": ties[2][seed], "blind2": POOLS,
                "mix1_2": mix[1], "mix2_2": mix[2],
                "early1": ties[1][seed], "blind1": POOLS, "mix1_1": mix[1],
                "fixed1_6": [winners[1][seed]], "fixed2_6": [winners[2][seed]],
            }
            rows[seed] = {method: {
                k: mean(Q(metrics[f"{name}_{seed}_uniform_s{method[-1]}"][k]) for name in selected)
                for k in K} for method, selected in pools.items()}
        return rows

    def audit_decision(seeds, omit=None):
        rows = values(seeds)
        if omit is None:
            for seed in seeds:
                check(rows[seed].keys() == result["paired"][str(seed)].keys(), seed)
                for arm, scores in rows[seed].items():
                    check(all(Q(result["paired"][str(seed)][arm][k]) == val for k, val in scores.items()), arm)
            for name, scores in result["means"].items():
                check(all(mean(v[name][k] for v in rows.values()) == Q(scores[k]) for k in K), name)
            for name, data in result["contrasts"].items():
                left, right = name.split("-")
                signs = Counter()
                for seed, row in rows.items():
                    diffs = {k: row[left][k] - row[right][k] for k in K}
                    check(all(diffs[k] == Q(data["differences"][str(seed)][k]) for k in K), name)
                    signs["wins" if diffs["full"] > 0 else "losses" if diffs["full"] < 0 else "ties"] += 1
                check(all(data[k] == signs[k] for k in ("wins", "ties", "losses")), name)
                changes = [mean(v[left][k] - v[right][k] for v in rows.values()) for k in K]
                check(changes == [Q(data["mean"][k]) for k in K], name)
                a, b, c, d = changes
                check(data["criterion"] == (a > 0 and b > 0 and c >= 0 and d <= 0), name)

            for name, data in result["growth"].items():
                a, b = name.split("-")
                for k in K:
                    gain = {seed: (v[a][k] - v[a[:-1]+"2"][k]) - (v[b][k] - v[b[:-1]+"2"][k])
                            for seed, v in rows.items()}
                    check(all(Q(data["differences"][str(seed)][k]) == val for seed, val in gain.items()), name)
                    check(mean(gain.values()) == Q(data["mean"][k]), name)

        def evaluate(arm, controls, proof):
            flags = {}
            for control in controls:
                diff = [mean(v[arm][k]-v[control][k] for v in rows.values()) for k in K]
                observed = (result["contrasts"][arm+"-"+control]["mean"] if omit is None
                            else result["omissions"][str(omit)]["deltas"][control])
                check(diff == [Q(observed[k]) for k in K], control)
                a, b, c, d = diff
                flags[control] = a > 0 and b > 0 and c >= 0 and d <= 0
            decision = "tradeoff"
            if flags["blind8"]:
                decision = "selection"
            elif a < 0 and b < 0 and c <= 0 and d >= 0:
                decision = "concentration"
            elif not any(diff):
                decision = "tie"
            check(dict(controls=flags, joint=all(flags.values()), against_focus=decision) == proof, arm)
            return proof

        if omit is None:
            evaluate("early6", ("blind6", "mix1_6", "blind8"), result["early_control"])
        receipt = result if omit is None else result["omissions"][str(omit)]
        return evaluate("late6", ("early6", "blind6", "mix2_6", "blind8"), receipt["primary"])

    for seed in SEEDS:
        audit_decision([s for s in SEEDS if s != seed], seed)
    return audit_decision(SEEDS)


def audit(stage):
    if stage in PARTS:
        cases, _, keys, n = bank(stage)
        return dict(tables=len(cases)//4, qualified=n, eligible_tables=len({k[0] for k in keys}),
                    directions=len(keys))
    if stage == "screen":
        return screen()
    if stage in ("first", "second", "spend", "finish"):
        return fits_through(stage)
    if stage in ("look1", "look2"):
        return choices(stage)
    check(stage == "evaluate", stage)
    return compare()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=(*PARTS, *ROUTES, "first", "second", "spend", "finish"))
    print(json.dumps(audit(cli.parse_args().stage), indent=2))
