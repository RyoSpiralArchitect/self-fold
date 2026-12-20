"""Replay the four fitting tables and audit the compatibility of the two fitting criteria."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from itertools import product
from pathlib import Path

from experiments.relay_distillation import fit_compatibility as compatibility
from experiments.relay_distillation import fit_evaluate as evaluator
from experiments.relay_distillation.pilot_panel import OPERATIONS, tables


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def query_exposure(raw, schedule):
    """Describe sampled versus unsampled row questions on these same fitting states."""
    sampled = {(step["table"], step["family"], donor, step["clause"], read["operation"], row, order)
               for step in schedule for read in step["reads"]
               for row, donor, order in product(read["rows"], (0, 1), (0, 1))}
    require(len(sampled) == 2560, "Unexpected number of sampled training questions")
    teacher = {(r["table"], r["form"], r["donor"], r["clause"], r["op"], r["row"], r["order"]): r
               for r in raw["teacher"]}
    require(len(sampled.intersection(teacher)) == 640, "Unexpected training overlap on four fitting tables")
    counts = {}
    for route, rows in raw.items():
        strata = {}
        for row in rows:
            key = tuple(row[k] for k in ("table", "form", "donor", "clause", "op", "row", "order"))
            kind = row["form"].split("_")[0]
            label = "sampled" if key in sampled else "unsampled"
            total = strata.setdefault(kind, {}).setdefault(label, dict(count=0, gold_correct=0,
                                      teacher_agreements=0, non_tied_teacher=0, stages={}))
            total["count"] += 1
            total["gold_correct"] += evaluator.correct(row)
            total["teacher_agreements"] += row["margin"] * teacher[key]["margin"] > 0
            total["non_tied_teacher"] += teacher[key]["margin"] != 0
            stage = total["stages"].setdefault(evaluator.stage(row), dict(count=0, gold_correct=0))
            stage["count"] += 1
            stage["gold_correct"] += evaluator.correct(row)
        counts[route] = strata
    return counts


def verify(directory, training_directory):
    protocol = read(directory / "protocol.json")
    require(protocol["physical_tables"] == tables("train")[:4]
            and protocol["operations"] == OPERATIONS and protocol["labels"] == [235280, 235305]
            and protocol["width"] == 384 and protocol["decisions_per_route"] == 1536,
            "Fitting panel, native labels or position origin changed")
    train_lock = read(training_directory / "lock.json")
    train_closed = read(training_directory / "closed.json")
    endpoint = training_directory / "offsets.pt"
    require(train_closed["updates"] == 64 and train_lock["parameter_count"] == 28672
            and not train_closed["final_opened"] and train_closed["lock"] == digest(training_directory / "lock.json")
            and train_closed["offsets_sha256"] == digest(endpoint), "Training endpoint changed")
    require(protocol["host"]["backbone"] == read(training_directory / "host.json")
            and protocol["host"]["paired_writer"] == "e40d37936a338f16814e643fdb8a5d55e31da4d6b9bef11482c8f631aeaac534",
            "Mismatched 9B backbone or attached paired writer")
    source = evaluator.HERE
    for file in (source / "fit_evaluate.py", source / "train_host.py", source / "pilot_panel.py",
                 source.parent / "kv_midpoint_20261202" / "kv_host.py"):
        require(protocol["code"][file.name] == digest(file), f"Evaluator source changed: {file.name}")

    tensor = evaluator.load_offsets(endpoint)
    require(tuple(tensor.shape) == (8, 3584), "Unexpected relay dimensions")
    trained_hash = sha256(tensor.numpy().tobytes()).hexdigest()
    expected_offsets = {
        "teacher": None,
        "zero": sha256(bytes(28672 * 4)).hexdigest(),
        "trained": trained_hash,
    }
    require(read(directory / "trained" / "checkpoint.json") == {
        "checkpoint_file_sha256": digest(endpoint), "float32_offsets_sha256": trained_hash,
    }, "Evaluated checkpoint differs from the final optimizer endpoint")

    raw = {}
    hashes = {}
    positions = {}
    for route in evaluator.ROUTES:
        require(read(directory / route / "identity.json") == {
            "route": route, "float32_offsets_sha256": expected_offsets[route],
        }, f"Unexpected {route} identity")
        by_key, hashes[route] = compatibility.load_closed(directory, route)
        snapshots = defaultdict(set)
        beginnings = defaultdict(set)
        positions[route] = {}
        for key, row in by_key.items():
            fork = key[:4]
            stage = (*fork, row["op"])
            snapshots[stage].add((row["state_sha256"], row["physical"], row["next_position"]))
            beginnings[fork].add(row["initial_sha256"])
        for stage, values in snapshots.items():
            require(len(values) == 1, f"Inconsistent {route} state for repeated row questions")
            state_hash, physical, rotary = next(iter(values))
            require(len(bytes.fromhex(state_hash)) == 32 and (physical > 8 if route == "teacher" else physical == 8),
                    f"Unexpected retained {route} state")
            if stage[-1] == "pre":
                require(rotary == 392 and beginnings[stage[:-1]] == {state_hash}, "Initial cut changed")
            else:
                require(rotary > 392, "Edited cut did not advance rotary coordinates")
            positions[route][stage] = rotary
        require(len(snapshots) == 32 * 6 and len(beginnings) == 32, f"Incomplete {route} state grid")
        raw[route] = list(by_key.values())
    require(positions["teacher"] == positions["zero"] == positions["trained"], "Route rotary coordinates differ")
    result = evaluator.reduction(raw, protocol["labels"])
    result.update(receipts_sha256=hashes, offset_sha256=expected_offsets)
    require(result == read(directory / "result.json"), "Raw judgments did not reproduce the stored evaluation")
    inputs = training_directory / "inputs.json"
    require(train_lock["inputs"] == digest(inputs), "Training examples changed")
    return result, compatibility.audit(directory), query_exposure(raw, read(inputs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Extracted fitting evaluation")
    parser.add_argument("training_directory", type=Path, help="Extracted sealed optimizer receipts including offsets.pt")
    parser.add_argument("--compatibility", type=Path, help="Optional independent-sign audit to compare")
    parser.add_argument("--query-exposure", type=Path, help="Optional fitting-question exposure counts to compare")
    args = parser.parse_args()
    result, audit, exposure = verify(args.directory, args.training_directory)
    if args.compatibility:
        require(read(args.compatibility) == audit, "Compatibility audit differs")
    if args.query_exposure:
        require(read(args.query_exposure) == exposure, "Training-question exposure counts differ")
    print(f"Replayed {3 * result['count_per_route']} judgments. Trained fitting gate = {result['trained_fitting_pass']}.")
    print(f"Independent decision signs could meet both criteria = {audit['ideal_independent_signs_can_pass']}.")
