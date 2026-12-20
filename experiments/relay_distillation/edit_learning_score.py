"""Verify native self-distillation evidence and score paired transfers at every checkpoint."""

from collections import Counter
from hashlib import sha256
import json
import math
from statistics import median

from experiments.relay_distillation.address_token_score import compare_arms, summarize_arm
from experiments.relay_distillation.cut_timing_score import rows
from experiments.relay_distillation.edit_learning_panel import (
    ARMS, CHECKPOINTS, DEV, HERE, OPS, POSITIONS, PRIOR_SHA, STEPS, file_hash,
    grouped, native_actions, read, require, split, summary, unit_key,
)
from experiments.relay_distillation.instruction_word_score import key, score_votes
from experiments.relay_distillation.word_transfer_score import margins


def digest(cell):
    data = json.dumps(cell, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    return sha256(data.encode()).hexdigest()


def verify_run(stage):
    folder = HERE / stage
    receipt = read(folder / "closed.json")
    run = read(folder / "runtime.json")
    require(run["stage"] == receipt["stage"] == stage
            and receipt["runtime_sha256"] == file_hash(folder / "runtime.json")
            and receipt["replay_sha256"] == file_hash(folder / "replay.json")
            and receipt["model_updates"] == receipt["generations"] == 0
            and receipt["calibration_judgments"] == 8 and receipt["final_opened"] is False
            and run["protocol_sha256"] == file_hash(HERE / "PROTOCOL.md")
            and run["initial_report_panel_sha256"] == PRIOR_SHA
            and run["model"] == read(DEV / "qualification/runtime.json")["model"]
            and run["archive_control_sha256"] == file_hash(DEV / "qualification/archive_control.json")
            and run["positions"] == list(POSITIONS) and run["relay_offsets"] == "zero",
            "Unexpected host, inputs, acquisition or resource budget")
    return receipt


def verify_replays(observed, units, cells):
    expected = {(rid, menu, op): digest(cells[(rid, menu), op])
                for (ids, menu), directions in grouped(units).items()
                for rid in ids for direction in directions for op in direction}
    require(len(observed) == len(expected) and
            {(x["id"], x["menu_order"], x["op"]): x["cell_sha256"] for x in observed} == expected,
            "Incomplete or mismatched teacher replays")
    return len(observed) * 8


def verify_training():
    folder = HERE / "fit"
    receipt = verify_run("fit")
    units, _, cells = split("fit")
    count = verify_replays(read(folder / "replay.json"), units, cells)
    require(receipt["traces_sha256"] == file_hash(folder / "traces.json") and count == receipt["replay_judgments"]
            and receipt["updates_per_arm"] == 16 and receipt["training_choices_per_arm"] == 3072
            and receipt["copy_parity_choices_per_arm"] == len(units) * 16 == 192,
            "Different training budget or traces")
    traces = read(folder / "traces.json")
    require(set(traces) == set(ARMS), "Missing training comparison")
    checkpoints = {}
    for arm, trace in traces.items():
        require([v["step"] for v in trace] == list(range(1, 17)) and trace[0]["grad_norm"] > 0,
                "Missing update or no initial gradient")
        checkpoints[arm] = {}
        for v in trace:
            g = v["gain"]
            if arm == "layerwise":
                require(len(g) == 42 and all(len(layer) == 2 and all(len(s) == 4 for s in layer)
                                            for layer in g), "Unexpected layerwise gain shape")
                g = [x for layer in g for kind in layer for x in kind]
            require(len(g) == (1 if arm == "shared" else 336)
                    and all(0 <= x <= 3 for x in g)
                    and all(math.isfinite(v[k]) for k in ("loss_before", "grad_norm")),
                    "Invalid updates or objective")
            if v["step"] in STEPS:
                checkpoints[arm][v["step"]] = dict(min_gain=min(g), median_gain=median(g), max_gain=max(g),
                                                   loss_before_update=v["loss_before"])
    require(traces["shared"][0]["loss_before"] == traces["layerwise"][0]["loss_before"],
            "Arms did not start from the same objective")
    return checkpoints


def change(units, before, after):
    counts = compare_arms(units, before, after)
    gained, lost, regression, collateral = [], [], [], []
    deltas = []
    for u in units:
        a, b = u["arms"][before], u["arms"][after]
        label = [u["table"], u["clause"], u["recipient_op"], u["source_op"]]
        if a["category"] != "source" and b["category"] == "source":
            gained.append(label)
        if a["category"] == "source" and b["category"] != "source":
            lost.append(label)
        if a["restored_old_address_hits"] + a["other_two_hits"] == 12:
            if b["restored_old_address_hits"] + b["other_two_hits"] < 12:
                regression.append(label)
        for row, hit in enumerate(u["row_hits"][before]):
            if OPS[row] != u["source_op"] and hit == 4 and u["row_hits"][after][row] < 4:
                collateral.append([*label, row])
        deltas.append(min(u["margins"][after]["new_row"]) - min(u["margins"][before]["new_row"]))
    tables = {x[0] for x in gained}
    return dict(counts=counts, gained=gained, lost=lost, lost_three_row_retention=regression,
                lost_perfect_non_target_rows=collateral, gain_tables=sorted(tables),
                gain_menus=sorted({tuple(u["options"]) for u in units if u["table"] in tables}),
                gain_destinations=dict(Counter(x[3] for x in gained)),
                weaker_order_delta_median=median(deltas) if deltas else None,
                criterion=(len(gained) > len(lost) and len(tables) >= 2 and not regression) if units else None)


def aggregate(units):
    arms = {}
    for label in CHECKPOINTS:
        scores = [u["arms"][label] for u in units]
        weak = [min(u["margins"][label]["new_row"]) for u in units]
        tables = {u["table"] for u in units}
        complete = sorted(t for t in tables if all(u["arms"][label]["category"] == "source"
                                                    for u in units if u["table"] == t))
        arms[label] = dict(**summarize_arm(scores), correct=sum(s["source_hits"] for s in scores),
                           complete_tables=complete, weaker_order_median=median(weak) if weak else None)
    return dict(**summary(units), arms=arms,
                vs_copy={label: change(units, "copy", label) for label in CHECKPOINTS[1:]},
                layerwise_vs_shared=change(units, "shared_16", "layerwise_16"))


def score_unit(name, u, cases, cells, raw, checkpoints=CHECKPOINTS):
    ids, cue, i, j = unit_key(u)
    a, b = OPS.index(i), OPS.index(j)
    pair = [cases[rid, cue] for rid in ids]
    initial = pair[0]["rows"]
    observed, stats, signed, hits = [], {}, {}, {}
    for case in pair:
        row = raw.pop((name, case["id"], cue, i, j))
        original = cells[(case["id"], cue), i]
        require(row["text_sha256"] == case["text_sha256"] and set(row["cells"]) == set(checkpoints)
                and row["positions"] == [original["physical"] - 414 + p for p in POSITIONS],
                "Report, patch or checkpoint changed")
        observed.append(row["cells"])
    for label in checkpoints:
        votes = []
        for case, record in zip(pair, observed, strict=True):
            ref = cells[(case["id"], cue), i]
            identity = dict(physical={i: ref["physical"]}, next_position={i: 414},
                            updated_sha256={i: ref["state_sha256"]})
            cell = record[label]
            identical = cell["state_sha256"] == ref["state_sha256"]
            votes.append(native_actions(cell, ref["judgments"], i, case, identity, identical))
        stats[label] = score_votes(initial, a, b, votes)
        signed[label] = margins([r[label] for r in observed], initial, a, b)
        hits[label] = [sum(x == (d if r == b else initial[r]) for d in range(2) for x in votes[d][r])
                       for r in range(4)]
        require(sum(hits[label]) == stats[label]["source_hits"], "Inconsistent source map")
    return dict(table=u["table"], options=pair[0]["options"], clause=u["clause"], recipient_op=i,
                source_op=j, arms=stats, margins=signed, row_hits=hits)


def score():
    training = verify_training()
    receipt = verify_run("evaluate")
    folder = HERE / "evaluate"
    require(receipt["records_sha256"] == file_hash(folder / "records.jsonl.gz")
            and receipt["fit_closed_sha256"] == file_hash(HERE / "fit/closed.json")
            and receipt["fresh_panel_sha256"] == file_hash(HERE / "qualified.json"),
            "Evaluation not bound to fit or panel")
    raw = {}
    for r in rows(folder / "records.jsonl.gz"):
        k = (r["bank"], *key(r))
        require(k not in raw, "Duplicate evaluation")
        raw[k] = r
    require(len(raw) == receipt["donor_records"] and len(raw) * 8 * len(CHECKPOINTS) == receipt["judgments"],
            "Incorrect native budget")
    replays = read(folder / "replay.json")
    results, names, total = {}, set(), 0
    for bank in ("fit", "dev", "fresh"):
        units, cases, cells = split(bank)
        actions = {a for case in cases.values() for a in case["options"]}
        require(not actions.intersection(names), "Menu leakage")
        names.update(actions)
        total += verify_replays(replays[bank], units, cells)
        scored = [score_unit(bank, u, cases, cells, raw) for u in units]
        results[bank] = dict(all=aggregate(scored), units=scored)
        if bank == "dev":
            results[bank]["forward"] = aggregate([u for u in scored if u["source_op"] != "set1"])
            results[bank]["reverse"] = aggregate([u for u in scored if u["source_op"] == "set1"])
    require(not raw and total == receipt["replay_judgments"], "Extra trials or incorrect calibration count")
    return dict(training=training, banks=results, primary=results["fresh"]["all"]["vs_copy"]["layerwise_16"],
                evaluation_closed_sha256=file_hash(folder / "closed.json"))


if __name__ == "__main__":
    print(json.dumps(score(), indent=2, sort_keys=True, allow_nan=False))
