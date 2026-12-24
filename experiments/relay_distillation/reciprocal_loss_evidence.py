"""Bound inputs, per-donor loss records and closed stages of the return-preservation comparison."""

import argparse
from base64 import b64decode
from functools import lru_cache
import math
import struct

from experiments.relay_distillation import active_edit_score as scoring, within_evidence as previous
from experiments.relay_distillation.active_edit_panel import BUDGET, file_hash, identify, rows
from experiments.relay_distillation.allocation_evidence import verify_step
from experiments.relay_distillation.edit_learning_score import digest, verify_replays
from experiments.relay_distillation.reciprocal_loss_panel import (
    ACQUISITION, HERE, MEASURE, PROTOCOL, ROOT, TRAIN, collect, matched, prior, read,
    require, specifications,
)
from experiments.relay_distillation.timing_evidence import budget

SOURCES = previous.SOURCES + tuple(f"experiments/relay_distillation/reciprocal_loss_{s}.py"
                                   for s in ("panel", "evidence", "native", "score"))
SOURCES += tuple(f"experiments/relay_distillation/{s}.py" for s in (
    "active_edit_panel", "active_edit_score", "edit_learning_score", "edit_learning_panel",
    "row_priority_native", "word_transfer_score", "word_transfer_panel", "word_transfer_native",
    "allocation_evidence", "report_reentry_native", "fit_evaluate",
)) + ("provenance/reciprocal_loss_20261224/optimizer_replay.py",)
TRAIN_FILES = ("runtime.json", "closed.json", "replay.json", "unit_copy.json",
               "traces.json", "parts.jsonl.gz")
BLOCK_FILES = ("candidates.json", "qualified.json", "qualification/runtime.json",
               "qualification/closed.json", "qualification/records.jsonl.gz")


def bindings(stage):
    require(stage in (*TRAIN, *MEASURE), stage)
    paths = [ROOT / k for k in SOURCES]
    paths += [HERE / "selection.json", matched.HERE / "selection.json", prior.HERE / "selection.json",
              prior.PROTOCOL, prior.last.previous.HERE / "priority_check.py"]
    paths += [prior.HERE / "screen" / f for f in (
        "records.jsonl.gz", "runtime.json", "closed.json", "replay.json", "unit_copy.json")]
    paths += [prior.HERE / b / f for b in ACQUISITION for f in BLOCK_FILES]
    # No old fitted answers or new scoring inputs are used in either training arm.
    if stage != "uniform":
        paths += [HERE / "uniform" / f for f in TRAIN_FILES]
    if stage in MEASURE:
        paths += [HERE / "paired" / f for f in TRAIN_FILES]
        paths += [HERE / "optimizer-replay.json"]
        base = matched.HERE if stage == "legacy" else HERE
        paths += [base / b / f for b in MEASURE[stage] for f in BLOCK_FILES]
        if stage == "legacy":
            paths += [HERE / "legacy_cases.json", matched.METADATA]
    return {str(p.relative_to(ROOT)): file_hash(p) for p in paths}


def receipt(stage):
    root = HERE / stage
    inputs = bindings(stage)
    closed = scoring.verify_receipt(stage, root, PROTOCOL, inputs)
    expected = dict(stage=stage, seal=read(root / "runtime.json")["seal"],
                    sources={k: inputs[k] for k in SOURCES})
    require(read(root / "unit_copy.json") == expected, "Copy correction or module changed")
    return closed


@lru_cache(maxsize=1)
def selection():
    expected = specifications()
    require(expected == read(HERE / "selection.json"), "Fit IDs or selection changed")
    return expected["fits"]


def check_order(ids):
    require(len(ids) == BUDGET and ids == sorted(set(ids)), "Batch coverage")
    for a, b in zip(ids[::2], ids[1::2], strict=True):
        left, i, j = a.rsplit(":", 2)
        require(i != j and b == f"{left}:{j}:{i}", "Directions must be exact reciprocals")


def multipliers(arm, losses):
    """One FP32 mean per direction. Use the midpoint subgradient for equal losses."""
    require(arm in TRAIN and len(losses) == BUDGET and
            all(math.isfinite(x) and x >= 0 for x in losses), "Direction loss")
    out = []
    for a, b in zip(losses[::2], losses[1::2], strict=True):
        w = 1.0 if arm == "uniform" or a == b else 1.5 if a > b else 0.5
        out.extend((w, 2.0-w))
    return out


def jobs(stage):
    require(stage in TRAIN, stage)
    prefix = checked("uniform") if stage == "paired" else None
    return {k: (None if prefix is None else prefix[k][1], 8) for k in sorted(selection())}


def unpack_grad(s):
    values = struct.unpack("<336f", b64decode(s, validate=True))
    require(all(map(math.isfinite, values)), "Nonfinite component")
    return values


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def verify_parts(record, expected, choices, cells, stage):
    """Independently recover signs, direction losses, weights and the weighted gradient."""
    donors = record["donors"]
    require(len(donors) == 24, "Missing donor")
    means = []
    for z, unit in enumerate(choices):
        for d, rid in enumerate(unit["donor_ids"]):
            item = donors[2*z+d]
            require(item["direction"] == identify(unit) and item["donor"] == rid, "Donor alignment")
            key = cells[(rid, unit["menu_order"]), unit["source_op"]]["judgments"]
            require(all(j["a"] != j["b"] for j in key), "Teacher tie")
            signs = [1 if j["a"] > j["b"] else -1 for j in key]
            require(item["signs"] == signs and len(item["logits"]) == len(key) == 8, "Teacher alignment")
            margins = [s*(a-b) for s, (a, b) in zip(signs, item["logits"], strict=True)]
            require(all(map(math.isfinite, margins)), "Nonfinite logit")
            avg = sum(max(1-v, 0) + math.log1p(math.exp(-abs(1-v))) for v in margins) / 8
            require(math.isclose(item["mean"], avg, rel_tol=2e-6, abs_tol=1e-7), "Donor loss mismatch")
            means.append(item["mean"])
    direction = [f32((a+b)/2) for a, b in zip(means[::2], means[1::2], strict=True)]
    weight = multipliers(stage, direction)
    require(direction == record["direction_loss"] and weight == record["weights"], "Pair weight mismatch")
    require(math.isclose(sum(x*w for x, w in zip(direction, weight, strict=True))/BUDGET,
                         expected["loss_before"], rel_tol=2e-6, abs_tol=1e-7), "Wrong objective")
    gradient = [0.0]*336
    for i, item in enumerate(donors):
        gradient = [f32(a+f32(weight[i//2]*v)) for a, v in
                    zip(gradient, unpack_grad(item["grad"]), strict=True)]
    require(gradient == [v for layer in expected["grad"] for row in layer for v in row],
            "Component gradients do not reconstruct the Adam input")


@lru_cache(maxsize=2)
def checked(stage):
    proof = receipt(stage)
    folder = HERE / stage
    replays, history = (read(folder / f"{n}.json") for n in ("replay", "traces"))
    source = folder / "parts.jsonl.gz"
    plan = jobs(stage)
    require(file_hash(folder / "traces.json") == proof["traces_sha256"]
            and file_hash(source) == proof["parts_sha256"]
            and history.keys() == replays.keys() == proof["budgets"].keys() == plan.keys(), "Fit coverage")
    parts = iter(rows(source))
    units, _, cells = collect(ACQUISITION)
    by_id = {identify(u): u for u in units}
    total = 0
    for name, (start, stop) in plan.items():
        ids = selection()[name]
        check_order(ids)
        chosen = scoring.inputs_for_fit(name, ids, by_id)
        total += verify_replays(replays[name], chosen, cells)
        b = budget(start, stop)
        require(proof["budgets"][name] == b, "Incorrect step budget")
        for n, item in zip(range(b["start"]+1, stop+1), history[name], strict=True):
            verify_step(item, n)
            rec = next(parts)
            require((rec["fit"], rec["step"]) == (name, n), "Part order or coverage")
            verify_parts(rec, item, chosen, cells, stage)
    require(next(parts, None) is None and total == proof["replay_judgments"], "Replay count or extra step")
    return history


def label(name, arm, step):
    require(name.endswith("_uniform"), name)
    return name.removesuffix("_uniform")+f"_{arm}_s{step}"


def gains():
    uniform, paired = (checked(k) for k in TRAIN)
    adam = read(HERE / "optimizer-replay.json")
    require(adam["device"] == "cuda" and adam["trace_digests"] == {a: digest(checked(a)) for a in TRAIN}
            and adam["model_forwards"] == 0 and adam["trajectories"] == 48 and adam["fits"] == 24
            and adam["replayed_steps"] == 384 and adam["distinct_steps"] == 336
            and adam["identical_fp32_entries"] == 387072, "Adam replay incomplete")
    values = {"copy": [1.0]}
    for name in sorted(selection()):
        values[label(name, "uniform", 2)] = uniform[name][1]["gain"]
        for step in (6, 8):
            values[label(name, "uniform", step)] = uniform[name][step-1]["gain"]
            values[label(name, "paired", step)] = paired[name][step-3]["gain"]
    require(len(values) == 121, "Incomplete state set")
    return values


def measurements(stage):
    return scoring.decode_measurements(HERE / stage, receipt(stage), gains(), MEASURE[stage],
                                       collect, prior.last.copy_signal)


def compare_archive():
    # This guard is used after uniform training and never in the native learner.
    old = previous.trajectories()
    current = checked("uniform")
    require(digest(old) == digest(current), "Uniform trajectory differs from the parent")
    return digest(current)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=TRAIN)
    stage = cli.parse_args().stage
    fits = checked(stage)
    print(stage, len(fits), sum(map(len, fits.values())), "updates")
    if stage == "uniform":
        print("exact parent match", compare_archive())
