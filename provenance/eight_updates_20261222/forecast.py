"""Separate early ranking from concurrent error detection. Never replace a chosen fit."""

from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import json

from experiments.relay_distillation.active_edit_panel import require, rows
from experiments.relay_distillation.allocation_choice import actions, violation
from experiments.relay_distillation.eight_panel import HERE, SEEDS, POOLS, fit_id, read, save_once


def flags(j, donors):
    """Return one whole-move alarm and the subset concerning the other three rows."""
    require(len(donors) == 2, "Two anonymous donors required")
    answers = ({v for d in donors for v in d[2*r:2*r+2]} for r in range(4) if r != j)
    protected = any(len(a) > 1 or -1 in a for a in answers)
    full = violation(j, donors)
    require(not protected or full, "Uncounted preservation flag")
    return full, protected


def alarms(path, labels):
    pairs = defaultdict(dict)
    for r in rows(path):
        prefix, donor = r["id"].rsplit("-d", 1)
        key = f"{prefix}-d0:0:{r['recipient_op']}:{r['source_op']}"
        require(set(r["cells"]) == set(labels), "Wrong model inventory")
        require(donor in ("0", "1") and donor not in pairs[key], "Duplicate donor")
        pairs[key][donor] = {name: actions(cell["judgments"]) for name, cell in r["cells"].items()}
    for key, pair in pairs.items():
        j = int(key[-1])
        yield key, {name: flags(j, [r[name] for r in pair.values()]) for name in labels}


def inspection(decision):
    fits = [fit_id(p, s) for p in POOLS for s in SEEDS]
    labels = ["copy"] + [m+"_s1" for m in fits]
    protected, new = defaultdict(set), defaultdict(set)
    totals = Counter()
    union, common = set(), None
    n = 0
    for key, row in alarms(HERE / "look1/records.jsonl.gz", labels):
        n += 1
        for model in fits:
            whole, other = row[model+"_s1"]
            totals[model] += whole
            if other:
                protected[model].add(key)
                if not row["copy"][1]:
                    new[model].add(key)
    require(n == decision["directions"], "Incomplete inspection")
    for s in SEEDS:
        for p in POOLS:
            model = fit_id(p, s)
            require(totals[model] == decision["choices"][str(s)]["alerts"][p], "Wrong early flags")
            union.update(protected[model])
            common = protected[model] if common is None else common & protected[model]
    return dict(total=dict(totals), protected={k: len(protected[k]) for k in fits},
                onset={k: len(new[k]) for k in fits}, different=len(union-common), all=len(common),
                any=len(union), new_distinct=len(set().union(*new.values())))


def rank(early, later):
    """No arbitrary direction on ties. Within a draw each unordered pair enters once."""
    counts = Counter(tied_early=0, concordant=0, tied_later=0, discordant=0)
    for s in SEEDS:
        for a, b in combinations([fit_id(p, s) for p in POOLS], 2):
            x, y = early[a]-early[b], later[a]-later[b]
            if not x:
                counts["tied_early"] += 1
            elif not y:
                counts["tied_later"] += 1
            else:
                counts["concordant" if x*y > 0 else "discordant"] += 1
    require(sum(counts.values()) == 24, "Three pairs per draw")
    return dict(counts)


def forecast(early, step, candidates):
    fits = list(early["total"])
    later = {m: candidates[f"{m}_s{step}"] for m in fits}
    failures = {m: -int(r["full"]) for m, r in later.items()}
    retention = {m: int(r["losses"]) for m, r in later.items()}
    return dict(total_to_incomplete=rank(early["total"], failures),
                total_to_loss=rank(early["total"], retention),
                protected_to_loss=rank(early["protected"], retention),
                onset_to_loss=rank(early["onset"], retention))


def concurrent(result):
    by_fit = result["candidates"]
    labels = ["copy", *by_fit]
    losses = {(r["fit"], r["direction"]): r for r in result["events"]}
    require(len(losses) == len(result["events"]), "Repeated event")
    data = defaultdict(Counter)
    distinct = defaultdict(set)
    keys = set()
    for key, row in alarms(HERE / "evaluate/records.jsonl.gz", labels):
        require(key not in keys, "Repeated direction")
        keys.add(key)
        for label in by_fit:
            k = label.rsplit("_s", 1)[1]
            alert, other = row[label]
            onset = other and not row["copy"][1]
            event = losses.get((label, key))
            lost = event is not None
            if lost:
                distinct[k].add(key)
            data[k].update(observations=1, flagged=alert, new_loss=lost, new_detected=lost and onset,
                           new_false=onset and not lost, new_missed=lost and not onset,
                           old_wrong=lost and int(key.split(":")[-2][-1]) in event["failed"],
                           target_right=lost and event["destination"])
    for k, counter in data.items():
        subset = [v for m, v in by_fit.items() if m.endswith("_s"+k)]
        require(len(subset) == 24 and len(keys) == result["coverage"]["test"]["directions"], "Missing outcomes")
        counter["distinct"] = len(distinct[k])
        counter["failed"] = counter["observations"] - sum(int(v["full"]) for v in subset)
        counter["silent"] = counter["failed"] - counter["flagged"]
        # A tie, order reversal or wrong inter-donor relation rules out a perfect answer.
        require(counter["silent"] >= 0 and sum(int(v["losses"]) for v in subset) == counter["new_loss"],
                "Inconsistent answers")
    reference = result["audit"]["counts"]
    for field in ("observations", "failed", "new_loss", "new_detected", "new_false", "new_missed"):
        require(sum(c[field] for c in data.values()) == reference[field], f"Wrong {field} count")
    require(sum(c["silent"] for c in data.values()) == reference["missed"], "Missed failures")
    return dict(steps={k: dict(c) for k, c in data.items()}, distinct=len(set().union(*distinct.values())))


def main():
    early = inspection(read(HERE / "look1/decision.json"))
    require(HERE == Path(__file__).resolve().parent, "Wrong archive")
    save_once(HERE / "early_flags.json", early)
    print("New protected alarms", early["new_distinct"], "differing protected flags", early["different"])
    if (HERE / "result.json").exists():
        result = read(HERE / "result.json")
        table = {str(k): forecast(early, k, result["candidates"]) for k in (4, 6, 8)}
        findings = dict(rank=table, concurrent=concurrent(result))
        save_once(HERE / "forecast.json", findings)
        print(json.dumps(findings, indent=2))


if __name__ == "__main__":
    main()
