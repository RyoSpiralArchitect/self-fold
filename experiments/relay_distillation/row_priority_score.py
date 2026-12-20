"""Verify fixed row weights and evaluate the prospective paired protection criterion."""

import argparse
from fractions import Fraction
import math
from statistics import mean

from experiments.relay_distillation import active_edit_score as scoring
from experiments.relay_distillation import donor_selection_score as old
from experiments.relay_distillation import reciprocal_selection_score as paired
from experiments.relay_distillation import row_priority_panel as panel
from experiments.relay_distillation.active_edit_panel import (
    BUDGET, ROOT, UPDATES, file_hash, identify, model_id, read, require, save_once,
)
from experiments.relay_distillation.row_priority_panel import (
    ACQUISITION, HALVES, HERE, PHASES, POOLS, PROTOCOL, SEEDS, collect,
)

CONTROLS = ("uniform", "swap")


def bindings(stage):
    paths = [HERE / b / item for b in PHASES.get(stage, ACQUISITION)
             for item in ("qualified.json", "candidates.json", "qualification/records.jsonl.gz")]
    paths.append(panel.previous.HERE / "priority_check.py")
    if stage in ("fit", "evaluate"):
        paths.extend([HERE / "screen/closed.json", HERE / "screen/records.jsonl.gz", HERE / "selection.json"])
    if stage == "evaluate":
        paths.extend(HERE / "fit" / name for name in ("closed.json", "traces.json"))
    return {str(p.relative_to(ROOT)): file_hash(p) for p in paths}


def receipt(stage):
    return scoring.verify_receipt(stage, HERE / stage, PROTOCOL, bindings(stage))


def selection_from(units):
    # Selection never reads evaluation files. Only the canonical layout, identifiers
    # and three-row priorities are needed. The paired helper also checks the flag type.
    signals = {
        pool: [dict(id=u["id"], stratum=f"{u['clause']}/{u['recipient_op']}/{u['source_op']}",
                    stable_collapse=u["signal"]["stable_collapse"], priority=u["signal"]["priority"])
               for u in units if u["block"] in blocks] for pool, blocks in POOLS.items()
    }
    require(sum(map(len, signals.values())) == len(units), "Unexpected candidate block")
    layouts = {c["id"]: tuple(c["rows"]) for block in ACQUISITION
               for c in read(HERE / block / "candidates.json")["cases"]}
    return dict(screen_sha256=file_hash(HERE / "screen/closed.json"), signals=signals,
                **panel.plan(signals, layouts))


def checked_selection():
    stored = read(HERE / "selection.json")
    require(selection_from(measurements("screen")) == stored, "Selection differs from sealed copy logits")
    return stored


def trained_gains():
    folder = HERE / "fit"
    proof = receipt("fit")
    selection = checked_selection()
    histories = read(folder / "traces.json")
    replays = read(folder / "replay.json")
    require(file_hash(folder / "traces.json") == proof["traces_sha256"]
            and histories.keys() == replays.keys() == proof["budgets"].keys()
            == selection["weights"].keys() == selection["fits"].keys(),
            "Missing fits or altered training trajectory")
    units, _, cells = collect(ACQUISITION)
    by_id = {identify(u): u for u in units}
    total, gains, seen = 0, {}, {}
    for model, chosen in sorted(selection["fits"].items()):
        history = histories[model]
        units = scoring.inputs_for_fit(model, chosen, by_id)
        total += scoring.verify_replays(replays[model], units, cells)
        w = selection["weights"][model]
        require(len(chosen) == BUDGET and proof["budgets"][model] == dict(
            directions=BUDGET, training_choices=16*BUDGET*UPDATES, copy_parity_choices=16*BUDGET,
            updates=UPDATES, weights_sha256=scoring.digest(w))
            and [x["step"] for x in history] == list(range(1, UPDATES+1))
            and history[0]["grad_norm"] > 0, "Training budget mismatch or no initial signal")
        for step in history:
            g = step["gain"]
            require(len(g) == 42 and all(len(layer) == 2 and all(len(v) == 4 for v in layer) for layer in g)
                    and all(0 <= z <= 3 for layer in g for v in layer for z in v)
                    and all(math.isfinite(step[x]) for x in ("grad_norm", "loss_before")),
                    "Invalid layerwise gains or update")
        key = tuple((uid, tuple(w[uid])) for uid in chosen)
        require(seen.setdefault(key, history) == history, "Same weighted batch produced different traces")
        gains[model] = history[-1]["gain"]
    require(total == proof["replay_judgments"], "Training replay count differs")
    return gains


def gain_values(stage):
    require(stage in PHASES, "Unknown phase")
    return {"copy": [1.0], **(trained_gains() if stage == "evaluate" else {})}


def measurements(stage):
    return scoring.decode_measurements(HERE / stage, receipt(stage), gain_values(stage), PHASES[stage],
                                       collect, panel.copy_signal)


def protected(arm):
    return arm["restored_old_address_hits"] + arm["other_two_hits"] == 12


def decision(loss, full, table, target):
    return loss < 0 and full >= 0 and table >= 0 and target >= 0


def contrast(units, arms, pool, control):
    if not units or not arms["copy"]["retained"]:
        return None
    diffs = []
    for seed in SEEDS:
        a, b = [model_id(pool, seed, m) for m in ("own", control)]
        if a not in arms or b not in arms:
            return None
        left, right = arms[a], arms[b]
        tables = [old.fractions(units, arm) for arm in (a, b)]
        dt = mean(tables[0][t] - tables[1][t] for t in tables[0])
        dl = len(left["retention_losses"]) - len(right["retention_losses"])
        diffs.append(dict(seed=seed, losses=dl, table=str(dt), **{
            k: left[k] - right[k] for k in ("full", "target", "pair_full", "safe_repairs")}))
    av = {k: sum(Fraction(d[k]) for d in diffs)/len(diffs) for k in diffs[0] if k != "seed"}
    return dict(deltas=diffs, means={k: str(v) for k, v in av.items()},
                criterion=decision(av["losses"], av["full"], av["table"], av["target"]))


def summarize(units, labels, selection):
    result = paired.summarize(units, labels, selection)
    arms = result["arms"]
    repairable = [u for u in units if protected(u["arms"]["copy"]) and u["arms"]["copy"]["new_address_hits"] < 4]
    result["repairable"] = len(repairable)
    for label, arm in arms.items():
        arm.pop("criterion")  # older, single-arm criterion is not this experiment's decision
        arm["safe_repairs"] = sum(scoring.passes(u, label) for u in repairable)
    comparisons = {pool: {m: contrast(units, arms, pool, m) for m in CONTROLS} for pool in POOLS}
    cells = [c for group in comparisons.values() for c in group.values()]
    result["comparison"] = comparisons
    result["primary"] = None if None in cells else all(c["criterion"] for c in cells)
    return result


def tabulate(stage, units):
    labels = tuple(units[0]["arms"]) if units else tuple(gain_values(stage))
    selection = read(HERE / "selection.json")
    if stage == "screen":
        result = paired.summarize(units, labels, selection)
        result["arms"]["copy"].pop("criterion")
        result["fits"] = len(selection["fits"])
        result["support"] = {pool: [selection["draws"][f"{pool}_{s}"]["changed"] for s in SEEDS] for pool in POOLS}
    else:
        result = summarize(units, labels, selection)
        result["halves"] = {}
        for name, blocks in HALVES.items():
            sub = summarize([u for u in units if u["block"] in blocks], labels, selection)
            sub.pop("arms")
            result["halves"][name] = sub
    return dict(closure_sha256=file_hash(HERE / stage / "closed.json"),
                coverage=scoring.coverage(PHASES[stage], HERE), **result)


def score(stage):
    if stage == "fit":
        print("Verified", len(trained_gains()), "weighted trajectories")
        return
    units = measurements(stage)
    if stage == "screen":
        save_once(HERE / "selection.json", selection_from(units))
    result = tabulate(stage, units)
    save_once(HERE / stage / "result.json", result)
    path = HERE / stage / "directions.csv"
    data = scoring.csv_rows(units)
    if path.exists():
        require(path.read_bytes() == data.encode(), "Different direction export")
    else:
        path.write_text(data)
    print(stage, result["coverage"], result["tables"], "eligible tables", result["directions"], "directions")
    if stage == "screen":
        print(result["fits"], "fits", result["support"])
    else:
        print("Primary criterion", result["primary"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=(*PHASES, "fit"))
    score(cli.parse_args().stage)
