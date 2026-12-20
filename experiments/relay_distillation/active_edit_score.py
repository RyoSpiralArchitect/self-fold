"""Rebuild acquisition decisions, verify every replay and decode physical transfers offline."""

import argparse
from collections import Counter
import csv
from io import StringIO
import math
from statistics import mean

from experiments.relay_distillation.active_edit_panel import (
    ACQUISITION, BUDGET, DEV, HERE, METHODS, OLD, OPS, PHASES, POOLS, PROTOCOL, REFERENCE, ROOT, SEEDS,
    UPDATES, collect, file_hash, identify, model_id, old_traces, order_signal, plan, read, require,
    rows, save_once, unit_key,
)
from experiments.relay_distillation.edit_learning_panel import POSITIONS
from experiments.relay_distillation.edit_learning_score import (
    change, digest, key, score_unit, verify_replays,
)


def bindings(stage):
    paths = [HERE / b / "qualified.json" for b in PHASES.get(stage, ACQUISITION)]
    if stage in ("replicate", "evaluate"):
        paths.extend(OLD / "fit" / name for name in ("closed.json", "traces.json"))
    if stage in ("fit", "evaluate"):
        paths.extend([HERE / "screen/closed.json", HERE / "selection.json"])
    if stage == "evaluate":
        paths.extend(HERE / "fit" / name for name in ("closed.json", "traces.json"))
    return {str(p.relative_to(ROOT)): file_hash(p) for p in paths}


def receipt(stage):
    return verify_receipt(stage, HERE / stage, PROTOCOL, bindings(stage))


def verify_receipt(stage, folder, protocol, inputs):
    runtime = read(folder / "runtime.json")
    closed = read(folder / "closed.json")
    require(runtime["stage"] == closed["stage"] == stage
            and runtime["protocol_sha256"] == file_hash(protocol)
            and runtime["input_sha256"] == inputs
            and runtime["model"] == read(DEV / "qualification/runtime.json")["model"]
            and runtime["relay_offsets"] == "zero" and runtime["positions"] == list(POSITIONS)
            and runtime["archive_control_sha256"] == file_hash(DEV / "qualification/archive_control.json")
            and closed["runtime_sha256"] == file_hash(folder / "runtime.json")
            and closed["replay_sha256"] == file_hash(folder / "replay.json")
            and closed["model_updates"] == closed["generations"] == 0
            and closed["final_opened"] is False and closed["calibration_judgments"] == 8,
            f"Wrong inputs, native model, replay or budget for {stage}")
    return closed


def inputs_for_fit(model, chosen, by_id):
    require(chosen and chosen == sorted(set(chosen)) and all(uid in by_id for uid in chosen),
            f"Invalid draw for {model}")
    return [by_id[uid] for uid in chosen]


def checked_selection():
    stored = read(HERE / "selection.json")
    expected = selection_from(measurements("screen"))
    require(expected == stored, "Acquisition differs from the native copy screen")
    return stored


def trained_gains():
    folder = HERE / "fit"
    proof = receipt("fit")
    return verify_histories(folder, proof, checked_selection(), collect(ACQUISITION))


def verify_histories(folder, proof, selection, bank):
    histories = read(folder / "traces.json")
    replays = read(folder / "replay.json")
    require(file_hash(folder / "traces.json") == proof["traces_sha256"]
            and histories.keys() == replays.keys() == proof["budgets"].keys() == selection["fits"].keys(),
            "Missing fits or altered training trajectory")
    units, _, cells = bank
    by_id = {identify(u): u for u in units}
    total = 0
    gains = {}
    seen = {}
    for model, chosen in sorted(selection["fits"].items()):
        history = histories[model]
        units = inputs_for_fit(model, chosen, by_id)
        total += verify_replays(replays[model], units, cells)
        n = len(chosen)
        require(proof["budgets"][model] == dict(directions=n, training_choices=16*n*UPDATES,
                                                copy_parity_choices=16*n, updates=UPDATES)
                and [x["step"] for x in history] == list(range(1, UPDATES+1))
                and history[0]["grad_norm"] > 0, "Training budget mismatch or no initial signal")
        for step in history:
            g = step["gain"]
            require(len(g) == 42 and all(len(layer) == 2 and all(len(v) == 4 for v in layer) for layer in g)
                    and all(0 <= z <= 3 for layer in g for v in layer for z in v)
                    and all(math.isfinite(step[x]) for x in ("grad_norm", "loss_before")),
                    "Invalid layerwise gains or update")
        require(seen.setdefault(tuple(chosen), history) == history, "Same full batch produced different traces")
        gains[model] = history[-1]["gain"]
    require(total == proof["replay_judgments"], "Training replay count differs")
    return gains


def gain_values(stage):
    gains = {"copy": [1.0]}
    if stage == "screen":
        return gains
    archive = old_traces()
    for name in REFERENCE[1:] if stage == "replicate" else ("layerwise_4",):
        kind, step = name.rsplit("_", 1)
        row = archive[kind][int(step)-1]
        require(row["step"] == int(step), "Old checkpoint shifted")
        gains[name] = row["gain"]
    if stage == "evaluate":
        gains.update(trained_gains())
    return gains


def measurements(stage):
    """Check all donor records and return one scored unit per eligible direction."""
    return decode_measurements(HERE / stage, receipt(stage), gain_values(stage), PHASES[stage],
                               collect, lambda pair, j: order_signal(pair))


def decode_measurements(folder, proof, gains, blocks, load, signal_fn):
    labels = tuple(gains)
    require(proof["records_sha256"] == file_hash(folder / "records.jsonl.gz")
            and proof["gains_sha256"] == digest(gains), "Different native records or gain vectors")
    replays = read(folder / "replay.json")
    raw = {}
    for r in rows(folder / "records.jsonl.gz"):
        tag = (r["bank"], *key(r))
        require(tag not in raw, "Duplicate donor record")
        raw[tag] = r
    require(len(raw) == proof["donor_records"] and 8*len(raw)*len(labels) == proof["judgments"]
            and set(replays) == set(blocks), "Wrong evaluation budget or replay bank")
    total = 0
    scored = []
    for block in blocks:
        units, cases, cells = load((block,))
        total += verify_replays(replays[block], units, cells)
        for u in units:
            ids, cue, i, j = unit_key(u)
            paired = [raw[block, rid, cue, i, j]["cells"]["copy"]["judgments"] for rid in ids]
            signal = signal_fn(paired, OPS.index(j))
            unit = score_unit(block, u, cases, cells, raw, checkpoints=labels)
            scored.append(dict(block=block, id=identify(u), signal=signal, **unit))
    require(not raw and len({u["id"] for u in scored}) == len(scored) and total == proof["replay_judgments"],
            "Unmatched native trial, repeated transfer or replay count mismatch")
    return scored


def selection_from(scored):
    signals = {
        pool: [dict(id=u["id"], stratum=f"{u['clause']}/{u['recipient_op']}/{u['source_op']}", **u["signal"])
               for u in scored if u["block"] in blocks]
        for pool, blocks in POOLS.items()
    }
    return dict(screen_sha256=file_hash(HERE / "screen/closed.json"), signals=signals, fits=plan(signals))


def passes(u, label):
    return u["arms"][label]["category"] == "source"


def subset(units, label):
    scores = [u["arms"][label] for u in units]
    return dict(n=len(units), full=sum(passes(u, label) for u in units),
                correct=sum(s["source_hits"] for s in scores),
                old=sum(s["restored_old_address_hits"] == 4 for s in scores),
                target=sum(s["new_address_hits"] == 4 for s in scores),
                others=sum(s["other_two_hits"] == 8 for s in scores),
                retained=sum(s["restored_old_address_hits"]+s["other_two_hits"] == 12 for s in scores))


def macro(units, label, field="table"):
    groups = {}
    for u in units:
        groups.setdefault(u[field], []).append(passes(u, label))
    return mean(mean(hits) for hits in groups.values()) if units else None


def arm_summary(units, label):
    tables = sorted({u["table"] for u in units})
    complete = [t for t in tables if all(passes(u, label) for u in units if u["table"] == t)]
    delta = change(units, "copy", label)
    return dict(**subset(units, label), complete_tables=complete, table_mean=macro(units, label),
                gain=len(delta["gained"]), loss=len(delta["lost"]), gain_tables=len(delta["gain_tables"]),
                retention_losses=delta["lost_three_row_retention"],
                individual_row_losses=delta["lost_perfect_non_target_rows"], criterion=delta["criterion"],
                by_target={op: subset([u for u in units if u["source_op"] == op], label) for op in OPS})


def coverage(blocks, here=HERE):
    endpoints = [e for b in blocks for e in read(here / b / "qualified.json")["endpoints"]]
    eligible = [e for e in endpoints if e["eligible"]]
    return dict(tables=len(endpoints)//8, endpoints=len(endpoints), qualified=len(eligible),
                by_op={op: sum(e["op"] == op for e in eligible) for op in OPS},
                by_clause=[sum(e["clause"] == clause for e in eligible) for clause in (0, 1)],
                candidate_directions=len(endpoints)*3, intact_choices=16*len(endpoints))


def signal_summary(units):
    def stats(sub):
        return dict(n=len(sub), copy_failed=sum(not passes(u, "copy") for u in sub))
    return dict(flips=stats([u for u in units if u["signal"]["flips"]]),
                tied_only=stats([u for u in units if not u["signal"]["flips"] and u["signal"]["tied_pairs"]]),
                stable=stats([u for u in units if not u["signal"]["flips"] and not u["signal"]["tied_pairs"]]),
                histogram={str(k): v for k, v in Counter(u["signal"]["flips"] for u in units).items()})


def fitted_sets(selection, units):
    by_id = {u["id"]: u for u in units}
    result = {}
    for pool, blocks in POOLS.items():
        subset_units = [u for u in units if u["block"] in blocks]
        draws = {}
        for label, chosen in selection["fits"].items():
            if label.startswith(pool + "_"):
                selected = [by_id[uid] for uid in chosen]
                draws[label] = dict(n=len(selected), reversals=sum(bool(u["signal"]["flips"]) for u in selected),
                                    copy_failed=sum(not passes(u, "copy") for u in selected),
                                    tables=len({u["table"] for u in selected}),
                                    targets=dict(Counter(u["source_op"] for u in selected)))
        result[pool] = dict(directions=len(subset_units), screen=signal_summary(subset_units), draws=draws)
    return result


def compare_draws(units, arms, selection, pool, control):
    """Average over fixed draws within a pool, without treating directions as independent."""
    if not units or len(selection["signals"][pool]) <= BUDGET:
        return None
    pairs = [(model_id(pool, seed, "active"), model_id(pool, seed, control)) for seed in SEEDS]
    diffs = []
    for a, b in pairs:
        x, y = arms[a], arms[b]
        counts = change(units, b, a)["counts"]["source_16"]
        diffs.append(dict(active=a, control=b, gain=counts["gained"], loss=counts["lost"],
                          full=x["full"]-y["full"], table_mean=x["table_mean"]-y["table_mean"],
                          retention_losses=len(x["retention_losses"])-len(y["retention_losses"])))
    delta = {k: mean(d[k] for d in diffs) for k in ("full", "table_mean", "retention_losses")}
    exclusions = {}
    for menu in sorted({tuple(u["options"]) for u in units}):
        rest = [u for u in units if tuple(u["options"]) != menu]
        if rest:
            exclusions[menu[0].split()[-1]] = mean(macro(rest, a) - macro(rest, b) for a, b in pairs)
    return dict(paired=diffs, differences=delta, wins=sum(d["full"] > 0 for d in diffs),
                losses=sum(d["full"] < 0 for d in diffs), ties=sum(d["full"] == 0 for d in diffs),
                omit_menu_table_delta=exclusions,
                criterion=delta["full"] > 0 and delta["table_mean"] > 0 and delta["retention_losses"] <= 0)


def compare_methods(units, arms):
    selection = read(HERE / "selection.json")
    pools = {}
    for pool in POOLS:
        fits = selection["fits"]
        groups = {}
        for method in METHODS:
            ids = [model_id(pool, seed, method) for seed in SEEDS if model_id(pool, seed, method) in fits]
            if units and ids:
                groups[method] = dict(
                    unique_samples=len({tuple(fits[k]) for k in ids}),
                    **{metric: mean(arms[k][metric] for k in ids)
                       for metric in ("full", "table_mean", "correct", "old", "target", "others", "retained")},
                    retention_losses=mean(len(arms[k]["retention_losses"]) for k in ids),
                    strict_passes=sum(arms[k]["criterion"] for k in ids))
        pools[pool] = dict(methods=groups, vs_random=compare_draws(units, arms, selection, pool, "random"),
                           vs_matched=compare_draws(units, arms, selection, pool, "matched"))
    primary = [v["vs_random"] for v in pools.values()]
    return dict(pools=pools, criterion=all(x["criterion"] for x in primary) if all(primary) else None)


def tabulate(stage, units):
    labels = tuple(units[0]["arms"]) if units else tuple(gain_values(stage))
    arms = {label: arm_summary(units, label) for label in labels}
    result = dict(closure_sha256=file_hash(HERE / stage / "closed.json"), coverage=coverage(PHASES[stage]),
                  tables=len({u["table"] for u in units}), menus=len({tuple(u["options"]) for u in units}),
                  directions=len(units), by_clause=[sum(u["clause"] == c for u in units) for c in (0, 1)],
                  signals=signal_summary(units), arms=arms)
    if stage == "screen":
        result["selection"] = fitted_sets(selection_from(units), units)
    else:
        result["archived_vs_copy"] = change(units, "copy", "layerwise_4")
        result["by_menu"] = {m: {k: subset([u for u in units if u["options"][0].split()[-1] == m], k)
                                 for k in labels if k in REFERENCE}
                             for m in sorted({u["options"][0].split()[-1] for u in units})}
        if stage == "evaluate":
            result["acquisition"] = compare_methods(units, arms)
    return result


def csv_rows(units):
    out = StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["block", "table", "clause", "from", "to", "arm", "copy_flips", "copy_tied_pairs",
                     "old_of_4", "target_of_4", "untouched_of_8", "full", "target_min_margin", "old_min_margin"])
    for u in units:
        for label, s in u["arms"].items():
            writer.writerow([u["block"], u["table"], u["clause"], u["recipient_op"], u["source_op"], label,
                             u["signal"]["flips"], u["signal"]["tied_pairs"], s["restored_old_address_hits"],
                             s["new_address_hits"], s["other_two_hits"], int(passes(u, label)),
                             min(u["margins"][label]["new_row"]), min(u["margins"][label]["old_row"])])
    return out.getvalue()


def score(stage):
    if stage == "fit":
        verified = trained_gains()
        print("Verified", len(verified), "trajectories")
        return
    units = measurements(stage)
    if stage == "screen":
        save_once(HERE / "selection.json", selection_from(units))
    result = tabulate(stage, units)
    save_once(HERE / stage / "result.json", result)
    path = HERE / stage / "directions.csv"
    data = csv_rows(units)
    if path.exists():
        require(path.read_bytes() == data.encode(), "Different direction export")
    else:
        path.write_text(data)
    print(stage, result["coverage"], result["tables"], "eligible tables", len(units), "directions")
    print({k: (v["full"], v["retained"], v["criterion"]) for k, v in result["arms"].items()})
    if stage == "evaluate":
        print("Active criterion", result["acquisition"]["criterion"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=(*PHASES, "fit"))
    score(cli.parse_args().stage)
