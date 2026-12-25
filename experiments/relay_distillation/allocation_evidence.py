"""Input binding, sealed training history and label-free decision receipts."""

import argparse
from functools import lru_cache
import math

from experiments.relay_distillation import active_edit_score as scoring
from experiments.relay_distillation.active_edit_panel import file_hash, identify, rows
from experiments.relay_distillation.allocation_choice import checkpoint, project, select
from experiments.relay_distillation.allocation_panel import (
    ACQUISITION, BUDGET, HERE, INSPECTION, MEASURE, POOLS, PROTOCOL, ROOT, SEEDS,
    STAGES, TRAIN, collect, draw, fit_id, last, read, require, save_once,
)
from experiments.relay_distillation.edit_learning_score import digest, verify_replays

LOOK = {"look1": 1, "look4": 4}


def bindings(stage):
    """Include all prior locks, with no future answers even when replaying offline."""
    require(stage in TRAIN or stage in MEASURE, "Unknown stage")
    blocks = MEASURE.get(stage, ACQUISITION)
    paths = [HERE / block / name for block in blocks for name in
             ("candidates.json", "qualified.json", "qualification/records.jsonl.gz",
              "qualification/runtime.json", "qualification/closed.json")]
    paths += [last.previous.HERE / "priority_check.py"]
    for earlier in STAGES[:STAGES.index(stage)]:
        if earlier in TRAIN or earlier in MEASURE:
            paths += [HERE / earlier / name for name in
                      ("closed.json", "runtime.json", "traces.json" if earlier in TRAIN else "records.jsonl.gz")]
        if earlier == "screen":
            paths.append(HERE / "selection.json")
        if earlier in LOOK:
            paths.append(HERE / earlier / "decision.json")
    return {str(p.relative_to(ROOT)): file_hash(p) for p in paths}


def receipt(stage):
    return scoring.verify_receipt(stage, HERE / stage, PROTOCOL, bindings(stage))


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


def schedule(stage, fits, first=None, choices=None, second=None):
    """Map each candidate to (initial checkpoint or None, final step)."""
    expected = {fit_id(p, s) for p in POOLS for s in SEEDS}
    require(set(fits) == expected, "Need all three fits for every seed")
    if stage == "first":
        return {k: (None, 1) for k in sorted(fits)}
    require(first.keys() == expected and set(choices) == set(map(str, SEEDS)), "Missing first step or choice")
    winners = [choices[str(s)]["fit"] for s in SEEDS]
    require(all(k in {fit_id(p, s) for p in POOLS} for s, k in zip(SEEDS, winners, strict=True)),
            "Winner assigned to a different seed")
    if stage == "spend":
        return {k: (first[k][-1], 2) for k in sorted(winners)}
    require(stage == "finish" and set(second) == set(winners), "Missing or unexpected spend")
    return {k: (second[k][-1] if k in second else first[k][-1], 4) for k in sorted(fits)}


def jobs(stage):
    fits = selection()
    if stage == "first":
        return schedule(stage, fits)
    return schedule(stage, fits, checked("first"), decision("look1")["choices"],
                    checked("spend") if stage == "finish" else None)


def valid_tensor(value, lo=-math.inf, hi=math.inf):
    return (len(value) == 42 and all(len(layer) == 2 and all(len(v) == 4 for v in layer)
            and all(math.isfinite(x) and lo <= x <= hi for v in layer for x in v) for layer in value))


def verify_step(row, step):
    require(row["step"] == step == row["adam_step"] and valid_tensor(row["gain"], 0, 3)
            and valid_tensor(row["grad"]) and valid_tensor(row["m"]) and valid_tensor(row["v"], 0)
            and math.isfinite(row["grad_norm"]) and math.isfinite(row["loss_before"])
            and (step > 1 or row["grad_norm"] > 0), "Invalid gain, gradient or Adam state")


def budget(start, stop):
    n = 0 if start is None else start["step"]
    require(0 <= n < stop <= 4, "Invalid update interval")
    return dict(start=n, stop=stop, parent=digest(start), updates=stop-n, directions=BUDGET,
                training_choices=16*BUDGET*(stop-n), copy_parity_choices=16*BUDGET*int(n == 0))


@lru_cache(maxsize=3)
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
    first, spent, rest = (checked(stage) for stage in TRAIN)
    result, seen = {}, {}
    for model in selection():
        history = first[model] + spent.get(model, []) + rest[model]
        require([v["step"] for v in history] == [1, 2, 3, 4], "Repeated or missing update")
        key = tuple(selection()[model])
        require(seen.setdefault(key, history) == history, "Same batch produced different traces")
        result[model] = history
    return result


def gains(stage):
    require(stage in MEASURE, "Expected a measurement stage")
    out = {"copy": [1.0]}
    if stage == "screen":
        return out
    if stage == "evaluate":
        decision("look4")
    histories = checked("first") if stage == "look1" else trajectories()
    steps = (LOOK[stage],) if stage in LOOK else (2, 4)
    for name in sorted(histories):
        for step in steps:
            out[checkpoint(name, step)] = histories[name][step-1]["gain"]
    return out


def measurements(stage):
    """Full gold scoring is used for acquisition, and for outcomes after the decisions."""
    return scoring.decode_measurements(HERE / stage, receipt(stage), gains(stage), MEASURE[stage],
                                       collect, last.copy_signal)


def make_decision(stage):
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
    return dict(step=LOOK[stage], records_sha256=proof["records_sha256"], **select(anonymous))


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
