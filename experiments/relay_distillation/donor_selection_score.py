"""Verify the sealed donor-selection study and score the paired acquisition contrasts."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from statistics import mean

from experiments.relay_distillation import active_edit_panel as previous
from experiments.relay_distillation import active_edit_score as scoring
from experiments.relay_distillation.active_edit_panel import (
    BUDGET, OPS, ROOT, file_hash, model_id, read, require, save_once,
)
from experiments.relay_distillation.donor_selection_panel import (
    ACQUISITION, HALVES, HERE, METHODS, PHASES, POOLS, PROTOCOL, SEEDS, SENTINEL, TEST, collect,
    plan, signal,
)

CONTRASTS = (("collapse", "random"), ("collapse", "matched"), ("within", "random"),
             ("collapse", "flip"), ("matched", "random"))


def bindings(stage):
    blocks = TEST if stage == "evaluate" else ACQUISITION
    paths = [HERE / b / "qualified.json" for b in blocks]
    if stage in ("fit", "evaluate"):
        paths.extend([HERE / "screen/closed.json", HERE / "selection.json"])
    if stage == "evaluate":
        paths.extend(HERE / "fit" / name for name in ("closed.json", "traces.json"))
        paths.extend(previous.OLD / "fit" / name for name in ("closed.json", "traces.json"))
        paths.append(previous.HERE / "test4/qualified.json")
    return {str(p.relative_to(ROOT)): file_hash(p) for p in paths}


def receipt(stage):
    return scoring.verify_receipt(stage, HERE / stage, PROTOCOL, bindings(stage))


def selection_from(units):
    # Project onto permitted fields. The diagnostic copy scores are never passed to plan().
    signals = {
        pool: [dict(id=u["id"], stratum=f"{u['clause']}/{u['recipient_op']}/{u['source_op']}", **u["signal"])
               for u in units if u["block"] in blocks] for pool, blocks in POOLS.items()
    }
    return dict(screen_sha256=file_hash(HERE / "screen/closed.json"), signals=signals, fits=plan(signals))


def checked_selection():
    stored = read(HERE / "selection.json")
    require(selection_from(measurements("screen")) == stored, "Selection differs from sealed copy logits")
    return stored


def trained_gains():
    return scoring.verify_histories(HERE / "fit", receipt("fit"), checked_selection(), collect(ACQUISITION))


def gain_values(stage):
    values = {"copy": [1.0]}
    if stage == "evaluate":
        ref = previous.old_traces()["layerwise"][3]
        require(ref["step"] == 4, "Expected the original four-update checkpoint")
        values.update(layerwise_4=ref["gain"], **trained_gains())
    else:
        require(stage == "screen", "Only the screening and evaluation phases measure transfers")
    return values


def measurements(stage):
    return scoring.decode_measurements(HERE / stage, receipt(stage), gain_values(stage),
                                       PHASES[stage], collect, signal)


def stratum(u):
    s = u["signal"]
    if s["flips"]:
        return "flip"
    if s["tied_pairs"]:
        return "tie"
    if s["stable_collapse"]:
        return "collapse"
    if s["stable_other_split"]:
        return "split_only"
    return "consistent"


def acquisition_stats(units):
    return dict(directions=len(units), tables=len({u["table"] for u in units}),
                menus=len({tuple(u["options"]) for u in units}),
                failed=sum(not scoring.passes(u, "copy") for u in units),
                composition=dict(Counter(map(stratum, units))),
                stable_other_split=sum(u["signal"]["stable_other_split"] for u in units),
                by_target=dict(Counter(u["source_op"] for u in units)),
                by_movement=dict(Counter(f"{u['clause']}/{u['recipient_op']}/{u['source_op']}" for u in units)))


def screen_stats(units, selection):
    by_id = {u["id"]: u for u in units}
    fits = selection["fits"]
    result = {}
    for pool, blocks in POOLS.items():
        subset = [u for u in units if u["block"] in blocks]
        draws = {}
        for label, chosen in fits.items():
            if label.startswith(pool + "_"):
                selected = [by_id[uid] for uid in chosen]
                draws[label] = acquisition_stats(selected)
        result[pool] = dict(all=acquisition_stats(subset), draws=draws,
                            stable=acquisition_stats([u for u in subset if stratum(u) == "collapse"]))
    return result


def fractions(units, arm):
    """Use exact counts so that rounding cannot turn a tied table mean into a pass."""
    groups = defaultdict(list)
    for u in units:
        groups[u["table"]].append(scoring.passes(u, arm))
    return {t: Fraction(sum(hits), len(hits)) for t, hits in groups.items()}


def contrast(units, arms, selection, pool, method, control):
    if not units or len(selection["signals"][pool]) <= BUDGET:
        return None
    deltas = []
    by_table = defaultdict(list)
    menus = {u["table"]: u["options"][0].split()[-1] for u in units}
    for seed in SEEDS:
        a, b = [model_id(pool, seed, m) for m in (method, control)]
        aa, bb = arms[a], arms[b]
        left, right = fractions(units, a), fractions(units, b)
        diff = {t: left[t] - right[t] for t in left}
        for t, v in diff.items():
            by_table[t].append(v)
        cross = Counter((scoring.passes(u, a), scoring.passes(u, b)) for u in units)
        deltas.append(dict(seed=seed, gain=cross[True, False], loss=cross[False, True],
                           full=aa["full"]-bb["full"], table_mean=float(mean(diff.values())),
                           retention_losses=len(aa["retention_losses"])-len(bb["retention_losses"]),
                           overlap=len(set(selection["fits"][a]).intersection(selection["fits"][b]))))
    per_table = {t: mean(values) for t, values in by_table.items()}
    leave_out = {}
    for name in sorted(set(menus.values())):
        rest = [d for t, d in per_table.items() if menus[t] != name]
        if rest:
            leave_out[name] = float(mean(rest))
    full = mean(d["full"] for d in deltas)
    table = mean(per_table.values())
    retention = mean(d["retention_losses"] for d in deltas)
    return dict(paired=deltas, differences=dict(full=full, table_mean=float(table), retention_losses=retention),
                wins=sum(d["full"] > 0 for d in deltas), ties=sum(d["full"] == 0 for d in deltas),
                losses=sum(d["full"] < 0 for d in deltas), omit_menu_table_delta=leave_out,
                criterion=full > 0 and table > 0 and retention <= 0)


def method_stats(units, arms, selection, pool, method):
    fits = selection["fits"]
    names = [model_id(pool, seed, method) for seed in SEEDS if model_id(pool, seed, method) in fits]
    if not units or not names:
        return None
    fields = ("full", "table_mean", "correct", "old", "target", "others", "retained", "gain", "loss")
    stats = {k: mean(arms[label][k] for label in names) for k in fields}
    for field in ("complete_tables", "retention_losses", "individual_row_losses"):
        stats[field] = mean(len(arms[label][field]) for label in names)
    stats["strict_passes"] = sum(arms[label]["criterion"] for label in names)
    stats["unique_draws"] = len({tuple(fits[label]) for label in names})
    stats["by_target"] = {op: mean(arms[n]["by_target"][op]["full"] for n in names) for op in OPS}
    repair = defaultdict(list)
    for u in units:
        if not scoring.passes(u, "copy"):
            repair[stratum(u)].append(mean(scoring.passes(u, n) for n in names))
    stats["repaired"] = {k: dict(n=len(items), mean_full=sum(items)) for k, items in repair.items()}
    return stats


def comparison(units, arms, selection):
    pools = {}
    for pool in POOLS:
        panels = {f"{a}_vs_{b}": contrast(units, arms, selection, pool, a, b) for a, b in CONTRASTS}
        groups = {m: method_stats(units, arms, selection, pool, m) for m in METHODS}
        pools[pool] = dict(methods=groups, contrasts=panels)

    def passes_all(*comparisons):
        cells = [p["contrasts"][k] for p in pools.values() for k in comparisons]
        return all(c["criterion"] for c in cells) if all(cells) else None

    return dict(pools=pools, primary=passes_all("collapse_vs_random"),
                ranking=passes_all("collapse_vs_matched", "within_vs_random"))


def summarize(units, labels, selection, *, compare):
    arms = {label: scoring.arm_summary(units, label) for label in labels}
    result = dict(**acquisition_stats(units), arms=arms,
                  by_clause=[sum(u["clause"] == c for u in units) for c in (0, 1)])
    if compare:
        result["comparison"] = comparison(units, arms, selection)
    return result


def tabulate(stage, units):
    labels = tuple(units[0]["arms"]) if units else tuple(gain_values(stage))
    if stage == "screen":
        selection = selection_from(units)
        result = summarize(units, labels, selection, compare=False)
        result["selection"] = screen_stats(units, selection)
        result["coverage"] = scoring.coverage(ACQUISITION, HERE)
    else:
        selection = read(HERE / "selection.json")
        fresh = [u for u in units if u["block"] in TEST]
        boards = [u for u in units if u["block"] == SENTINEL]
        require(len(fresh) + len(boards) == len(units) and len(boards) == 6, "Wrong sentinel partition")
        result = summarize(fresh, labels, selection, compare=True)
        result["coverage"] = scoring.coverage(TEST, HERE)
        result["sentinel"] = summarize(boards, labels, selection, compare=False)
        result["halves"] = {}
        for key, blocks in HALVES.items():
            sub = summarize([u for u in fresh if u["block"] in blocks], labels, selection, compare=True)
            del sub["arms"]
            result["halves"][key] = sub
    return dict(closure_sha256=file_hash(HERE / stage / "closed.json"), **result)


def score(stage):
    if stage == "fit":
        print("Verified", len(trained_gains()), "trajectories")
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
        for key, value in result["selection"].items():
            print(key, value["all"])
    else:
        print("Primary", result["comparison"]["primary"], "within-stratum", result["comparison"]["ranking"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=(*PHASES, "fit"))
    score(cli.parse_args().stage)
