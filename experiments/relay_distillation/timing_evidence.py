"""Input binding, sealed training history and label-free decision receipts."""

import argparse
from functools import lru_cache

from experiments.relay_distillation import active_edit_score as scoring
from experiments.relay_distillation.active_edit_panel import BUDGET, file_hash, identify, rows
from experiments.relay_distillation.timing_choice import checkpoint, project, select
from experiments.relay_distillation.allocation_evidence import verify_step
from experiments.relay_distillation.timing_panel import (
    ACQUISITION, HERE, INSPECTION, MEASURE, POOLS, PROTOCOL, ROOT, SEEDS,
    STAGES, TRAIN, collect, draw, fit_id, last, read, require, save_once,
)
from experiments.relay_distillation.edit_learning_score import digest, verify_replays

LOOK = {"look1": 1, "look2": 2}
READ_STEPS = (1, 2, 6, 8)
FINAL = 8
CONTINUED = FINAL - 2 * (len(POOLS) - 1)
SOURCES = ("experiments/relay_distillation/timing_native.py",
           "experiments/relay_distillation/timing_panel.py",
           "experiments/relay_distillation/timing_evidence.py",
           "experiments/relay_distillation/timing_score.py",
           "experiments/relay_distillation/allocation_native.py",
           "experiments/relay_distillation/edit_learning_native.py",
           "experiments/relay_distillation/allocation_choice.py",
           "experiments/relay_distillation/timing_choice.py",
           "provenance/six_updates_20261222/unit_copy.py")


def bindings(stage):
    """Include all prior locks, with no future answers even when replaying offline."""
    require(stage in TRAIN or stage in MEASURE, "Unknown stage")
    blocks = MEASURE.get(stage, ACQUISITION)
    paths = [HERE / block / name for block in blocks for name in
             ("candidates.json", "qualified.json", "qualification/records.jsonl.gz",
              "qualification/runtime.json", "qualification/closed.json")]
    paths += [ROOT / s for s in SOURCES]
    paths += [last.previous.HERE / "priority_check.py"]
    for earlier in STAGES[:STAGES.index(stage)]:
        if earlier in TRAIN or earlier in MEASURE:
            paths += [HERE / earlier / name for name in
                      ("closed.json", "runtime.json", "unit_copy.json", "traces.json" if earlier in TRAIN else "records.jsonl.gz")]
        if earlier == "screen":
            paths.append(HERE / "selection.json")
        if earlier in LOOK:
            paths.append(HERE / earlier / "decision.json")
    return {str(p.relative_to(ROOT)): file_hash(p) for p in paths}


def receipt(stage):
    folder = HERE / stage
    inputs = bindings(stage)
    closed = scoring.verify_receipt(stage, folder, PROTOCOL, inputs)
    expected = dict(stage=stage, seal=read(folder / "runtime.json")["seal"],
                    sources={k: inputs[k] for k in SOURCES})
    require(read(folder / "unit_copy.json") == expected, "Signed-zero copy or runner changed")
    return closed


def selection_from(units):
    signals = {
        pool: [dict(id=u["id"], stratum=f"{u['clause']}/{u['recipient_op']}/{u['source_op']}",
                    stable_collapse=u["signal"]["stable_collapse"], priority=u["signal"]["priority"])
               for u in units if u["block"] in blocks] for pool, blocks in POOLS.items()
    }
    require(sum(map(len, signals.values())) == len(units), "Unmatched training directions")
    layouts = {c["id"]: tuple(c["rows"]) for block in ACQUISITION
               for c in read(HERE / block / "candidates.json")["cases"]}
    return dict(screen_sha256=file_hash(HERE / "screen/closed.json"), signals=signals,
                **draw(signals, layouts))


@lru_cache(maxsize=1)
def selection():
    expected = selection_from(measurements("screen"))
    require(expected == read(HERE / "selection.json") and expected["eligible"],
            "No complete training draw or draw changed")
    return expected["fits"]


def schedule(stage, fits, first=None, second=None, choices=None, spent=None):
    """Map each candidate to (initial checkpoint or None, final step)."""
    expected = {fit_id(p, s) for p in POOLS for s in SEEDS}
    require(set(fits) == expected, "Need both fits for every seed")
    if stage == "first":
        return {k: (None, 1) for k in sorted(fits)}
    require(first.keys() == expected and all(len(t) == 1 and t[0]["step"] == 1 for t in first.values()),
            "Need exactly step one")
    if stage == "second":
        return {k: (first[k][-1], 2) for k in sorted(fits)}
    require(second.keys() == expected and all(len(t) == 1 and t[0]["step"] == 2 for t in second.values()),
            "Need exactly step two")
    require(set(choices) == set(map(str, SEEDS)), "Missing choice")
    winners = [choices[str(s)]["fit"] for s in SEEDS]
    require(all(k in {fit_id(p, s) for p in POOLS} for s, k in zip(SEEDS, winners, strict=True)),
            "Winner assigned to a different seed")
    if stage == "spend":
        return {k: (second[k][-1], CONTINUED) for k in sorted(winners)}
    require(stage == "finish" and set(spent) == set(winners), "Missing or unexpected spend")
    require(all([row["step"] for row in t] == list(range(3, CONTINUED+1)) for t in spent.values()),
            "Wrong spend steps")
    return {k: (spent[k][-1] if k in spent else second[k][-1], FINAL) for k in sorted(fits)}


def jobs(stage):
    fits = selection()
    if stage == "first":
        return schedule(stage, fits)
    first = checked("first")
    if stage == "second":
        decision("look1")  # seal the early policy without using it to allocate step two
        return schedule(stage, fits, first)
    return schedule(stage, fits, first, checked("second"), decision("look2")["choices"],
                    checked("spend") if stage == "finish" else None)


def budget(start, stop):
    n = 0 if start is None else start["step"]
    require(0 <= n < stop <= FINAL, "Invalid update interval")
    return dict(start=n, stop=stop, parent=digest(start), updates=stop-n, directions=BUDGET,
                training_choices=16*BUDGET*(stop-n), copy_parity_choices=16*BUDGET*int(n == 0))


@lru_cache(maxsize=4)
def checked(stage):
    proof = receipt(stage)
    folder = HERE / stage
    histories = read(folder / "traces.json")
    replays = read(folder / "replay.json")
    plan = jobs(stage)
    require(file_hash(folder / "traces.json") == proof["traces_sha256"]
            and histories.keys() == replays.keys() == proof["budgets"].keys() == plan.keys(),
            "Missing fits or altered training trajectory")
    units, _, cells = collect(ACQUISITION)
    by_id = {identify(u): u for u in units}
    total = 0
    for model, (start, stop) in plan.items():
        subset = scoring.inputs_for_fit(model, selection()[model], by_id)
        total += verify_replays(replays[model], subset, cells)
        b = budget(start, stop)
        require(len(subset) == BUDGET and proof["budgets"][model] == b, "Wrong continuation budget")
        for step, row in zip(range(b["start"]+1, stop+1), histories[model], strict=True):
            verify_step(row, step)
    require(total == proof["replay_judgments"], "Unexpected fit replays")
    return histories


def trajectories():
    first, second, spent, rest = (checked(stage) for stage in TRAIN)
    result, seen = {}, {}
    for model in selection():
        history = first[model] + second[model] + spent.get(model, []) + rest[model]
        require([v["step"] for v in history] == list(range(1, FINAL+1)), "Repeated or missing update")
        key = tuple(selection()[model])
        require(seen.setdefault(key, history) == history, "Same batch produced different traces")
        result[model] = history
    return result


def gains(stage):
    require(stage in MEASURE, "Expected a measurement stage")
    out = {"copy": [1.0]}
    if stage == "screen":
        return out
    if stage in LOOK:
        histories = checked("first" if stage == "look1" else "second")
        for name in sorted(histories):
            step = LOOK[stage]
            require(len(histories[name]) == 1 and histories[name][0]["step"] == step, "Mixed inspection steps")
            out[checkpoint(name, step)] = histories[name][0]["gain"]
    else:
        histories = trajectories()
        for name in sorted(histories):
            for step in READ_STEPS:
                out[checkpoint(name, step)] = histories[name][step-1]["gain"]
    return out


def measurements(stage):
    """Full gold scoring is used for acquisition, and for outcomes after the decisions."""
    return scoring.decode_measurements(HERE / stage, receipt(stage), gains(stage), MEASURE[stage],
                                       collect, last.copy_signal)


def make_decision(stage):
    require(stage in LOOK, "Lock only inspection decisions")
    proof = receipt(stage)
    source = HERE / stage / "records.jsonl.gz"
    labels = gains(stage)
    require(proof["records_sha256"] == file_hash(source) and proof["gains_sha256"] == digest(labels),
            "Wrong inspection records or gains")
    expected = {}
    replay = read(HERE / stage / "replay.json")
    require(set(replay) == set(INSPECTION), "Inspection panel mismatch")
    total = 0
    for block in INSPECTION:
        units, _, cells = collect((block,))
        total += verify_replays(replay[block], units, cells)
        for unit in units:
            rid = unit["donor_ids"][0].rsplit("-d", 1)[0]
            key = rid, unit["recipient_op"], unit["source_op"]
            require(key not in expected, "Duplicate inspection key")
            expected[key] = block
    require(total == proof["replay_judgments"] and len(expected)*2 == proof["donor_records"]
            and len(expected)*16*len(labels) == proof["judgments"], "Inspection budget mismatch")
    # select sees neither the qualification keys nor the scoring or training outcomes.
    anonymous = list(project(rows(source), expected, LOOK[stage]))
    decision = select(anonymous)
    # A draw commits both the complete set of minimum-count candidates and one
    # fixed realization. Record the exact probabilities before further training.
    copy_sha = digest([{**r, "cells": {"copy": r["cells"]["copy"]}} for r in rows(source)])
    if stage == "look2":
        require(copy_sha == read(HERE / "look1/decision.json")["copy_sha256"], "Inspection copy changed")
    tickets = {s: {pool: 2 // len(c["tied"]) if pool in c["tied"] else 0 for pool in POOLS}
               for s, c in decision["choices"].items()}
    require(all(sum(row.values()) == 2 for row in tickets.values()), "Invalid tie weights")
    return dict(step=LOOK[stage], records_sha256=proof["records_sha256"], tickets=tickets,
                copy_sha256=copy_sha, **decision)


@lru_cache(maxsize=2)
def decision(stage):
    result = make_decision(stage)
    require(result == read(HERE / stage / "decision.json"), "Choice changed since inspection")
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("screen", *LOOK, *TRAIN))
    stage = cli.parse_args().stage
    if stage == "screen":
        result = selection_from(measurements(stage))
        save_once(HERE / "selection.json", result)
        print(len(result["fits"]), "batches", {k: len(v) for k, v in result["signals"].items()})
        require(result["eligible"], "Acquisition shortfall, comparison unmeasured")
    elif stage in LOOK:
        record = make_decision(stage)
        save_once(HERE / stage / "decision.json", record)
        print(record["directions"], "inspection directions", [v["winner"] for v in record["choices"].values()])
    else:
        histories = checked(stage)
        print(stage, len(histories), "fits", sum(map(len, histories.values())), "updates")
        if stage == "finish":
            print(sum(map(len, trajectories().values())), "updates across the whole experiment")


if __name__ == "__main__":
    main()
