"""Score reciprocal selection on a locked panel, separately replaying previously damaged rows."""

import argparse
from collections import Counter, defaultdict
from statistics import mean

from experiments.relay_distillation import active_edit_panel as base
from experiments.relay_distillation import active_edit_score as scoring
from experiments.relay_distillation import donor_selection_panel as prior
from experiments.relay_distillation import donor_selection_score as old
from experiments.relay_distillation import reciprocal_selection_panel as panel
from experiments.relay_distillation.active_edit_panel import (
    OPS, ROOT, file_hash, model_id, read, require, save_once,
)
from experiments.relay_distillation.reciprocal_selection_panel import (
    ACQUISITION, HALVES, HERE, METHODS, PHASES, POOLS, PROTOCOL, SEEDS, SENTINEL, TEST, collect,
)

CONTRASTS = (
    ("active", "random"), ("active", "uniform"), ("active", "matched"), ("within", "random"),
    ("matched", "random"), ("active", "single"), ("random", "uniform"), ("single", "uniform"),
)


def bindings(stage):
    blocks = TEST if stage == "evaluate" else ACQUISITION
    paths = [HERE / b / "qualified.json" for b in blocks]
    if stage in ("fit", "evaluate"):
        paths.extend([HERE / "screen/closed.json", HERE / "selection.json"])
    if stage == "evaluate":
        paths.extend(HERE / "fit" / name for name in ("closed.json", "traces.json"))
        paths.extend(base.OLD / "fit" / name for name in ("closed.json", "traces.json"))
        paths.extend(prior.HERE / b / "qualified.json" for b in prior.TEST)
        paths.append(panel.PRIOR_LOSSES)
    return {str(p.relative_to(ROOT)): file_hash(p) for p in paths}


def receipt(stage):
    return scoring.verify_receipt(stage, HERE / stage, PROTOCOL, bindings(stage))


def selection_from(units):
    signals = {
        pool: [dict(id=u["id"], stratum=f"{u['clause']}/{u['recipient_op']}/{u['source_op']}", **u["signal"])
               for u in units if u["block"] in blocks] for pool, blocks in POOLS.items()
    }
    require(sum(map(len, signals.values())) == len(units), "Unexpected candidate block")
    return dict(screen_sha256=file_hash(HERE / "screen/closed.json"), signals=signals, fits=panel.plan(signals))


def checked_selection():
    stored = read(HERE / "selection.json")
    require(selection_from(measurements("screen")) == stored, "Selection differs from sealed copy logits")
    return stored


def trained_gains():
    return scoring.verify_histories(HERE / "fit", receipt("fit"), checked_selection(), collect(ACQUISITION))


def gain_values(stage):
    values = {"copy": [1.0]}
    if stage == "evaluate":
        ref = base.old_traces()["layerwise"][3]
        require(ref["step"] == 4, "Expected the original four-update checkpoint")
        values.update(layerwise_4=ref["gain"], **trained_gains())
    else:
        require(stage == "screen", "Only the screening and evaluation phases measure transfers")
    return values


def measurements(stage):
    return scoring.decode_measurements(HERE / stage, receipt(stage), gain_values(stage), PHASES[stage],
                                       collect, prior.signal)


def pair_units(units, require_both=True):
    """Opposite directions use the same donor pair, clause and menu."""
    rows = defaultdict(dict)
    for u in units:
        i, j = u["recipient_op"], u["source_op"]
        key = (u["table"], u["clause"], *sorted((i, j)))
        require(i != j and i not in rows[key], "Duplicate direction in paired data")
        rows[key][i] = u
    if require_both:
        require(all(len(group) == 2 for group in rows.values()), "Missing reverse transfer")
    return [tuple(group.values()) for group in rows.values() if len(group) == 2]


def allocation(selected):
    both = pair_units(selected, require_both=False)
    writes = Counter(u["source_op"] for u in selected)
    restores = Counter(u["recipient_op"] for u in selected)
    return dict(**old.acquisition_stats(selected), reverse_pairs=len(both),
                flagged_pairs=sum(a["signal"]["stable_collapse"] or b["signal"]["stable_collapse"] for a, b in both),
                double_flags=sum(a["signal"]["stable_collapse"] and b["signal"]["stable_collapse"] for a, b in both),
                restores=dict(restores), imbalance=sum(abs(writes[k]-restores[k]) for k in OPS)//2)


def screen_stats(units, selection):
    by_id = {u["id"]: u for u in units}
    result = {}
    for pool, blocks in POOLS.items():
        subset = [u for u in units if u["block"] in blocks]
        draws = {}
        for label, chosen in selection["fits"].items():
            if label.startswith(pool + "_"):
                selected = [by_id[uid] for uid in chosen]
                require(all(u["block"] in blocks for u in selected), "Pool overlap")
                stats = allocation(selected)
                require(len(chosen) == min(base.BUDGET, len(subset)), "Unequal budgets")
                if label.split("_")[-1] in panel.RECIPROCAL:
                    require(2*stats["reverse_pairs"] == len(chosen) and stats["imbalance"] == 0,
                            "Asymmetric training exposure")
                draws[label] = stats
        result[pool] = dict(all=allocation(subset), draws=draws)
    return result


def with_losses(arm, groups, label):
    """Count newly lost rows only among directions previously perfect off target."""
    loss_set = {tuple(key) for key in arm["retention_losses"]}
    affected = Counter(k[-1] for k in arm["individual_row_losses"] if tuple(k[:-1]) in loss_set)
    complete = sum(scoring.passes(a, label) and scoring.passes(b, label) for a, b in groups)
    return dict(**arm, pair_full=complete, row_losses={op: affected[i] for i, op in enumerate(OPS)})


def opportunities(units):
    return {op: sum(u["source_op"] != op and u["arms"]["copy"]["restored_old_address_hits"]
                    + u["arms"]["copy"]["other_two_hits"] == 12 for u in units) for op in OPS}


def compare(units, arms, selection):
    """Reuse the previous exact-fraction paired scores and the same eight seeds."""
    pools = {}
    risk = opportunities(units)
    for pool in POOLS:
        panels = {}
        for left, right in CONTRASTS:
            result = old.contrast(units, arms, selection, pool, left, right)
            if result is not None:
                for draw in result["paired"]:
                    a, b = [arms[model_id(pool, draw["seed"], m)] for m in (left, right)]
                    draw["pair_full"] = a["pair_full"] - b["pair_full"]
                    draw["on_off"] = a["row_losses"]["set2"] - b["row_losses"]["set2"]
                for key in ("pair_full", "on_off"):
                    result["differences"][key] = mean(d[key] for d in result["paired"])
            panels[f"{left}_vs_{right}"] = result
        groups = {}
        for method in METHODS:
            stats = old.method_stats(units, arms, selection, pool, method)
            if stats is not None:
                selected = [arms[model_id(pool, s, method)] for s in SEEDS]
                stats["pair_full"] = mean(a["pair_full"] for a in selected)
                stats["row_losses"] = {k: mean(a["row_losses"][k] for a in selected) for k in OPS}
            groups[method] = stats
        pools[pool] = dict(methods=groups, contrasts=panels)

    def passes_all(*comparisons):
        cells = [p["contrasts"][k] for p in pools.values() for k in comparisons]
        return all(c["criterion"] for c in cells) if all(cells) else None

    tests = [p["contrasts"]["active_vs_single"] for p in pools.values()]
    reduction = all(c["differences"]["on_off"] < 0 for c in tests) if all(tests) and risk["set2"] else None
    return dict(pools=pools, primary=passes_all("active_vs_random"),
                both_random=passes_all("active_vs_random", "active_vs_uniform"),
                ranking=passes_all("active_vs_matched", "within_vs_random"),
                reduction=reduction)


def summarize(units, labels, selection, *, compare_methods=False, exposed=False):
    groups = [] if exposed else pair_units(units)
    arms = {label: with_losses(scoring.arm_summary(units, label), groups, label) for label in labels}
    result = dict(**old.acquisition_stats(units), arms=arms, pairs=None if exposed else len(groups),
                  opportunities=opportunities(units), by_clause=[sum(u["clause"] == c for u in units) for c in (0, 1)])
    if exposed:
        for arm in arms.values():
            arm["pair_full"] = None
    if compare_methods:
        result["comparison"] = compare(units, arms, selection)
    return result


def tabulate(stage, units):
    labels = tuple(units[0]["arms"]) if units else tuple(gain_values(stage))
    if stage == "screen":
        selection = selection_from(units)
        result = summarize(units, labels, selection)
        result["selection"] = screen_stats(units, selection)
        result["coverage"] = scoring.coverage(ACQUISITION, HERE)
    else:
        selection = read(HERE / "selection.json")
        fresh = [u for u in units if u["block"] in TEST]
        exposed = [u for u in units if u["block"] == SENTINEL]
        expected = panel.recurrence_keys()
        actual = {(u["table"], u["clause"], u["recipient_op"], u["source_op"]) for u in exposed}
        require(len(fresh) + len(exposed) == len(units) and len(exposed) == len(expected) and actual == expected
                and not {u["table"] for u in fresh} & {key[0] for key in expected}, "Wrong sentinel partition")
        result = summarize(fresh, labels, selection, compare_methods=True)
        result["coverage"] = scoring.coverage(TEST, HERE)
        result["sentinel"] = summarize(exposed, labels, selection, exposed=True)
        result["halves"] = {}
        for key, blocks in HALVES.items():
            sub = summarize([u for u in fresh if u["block"] in blocks], labels, selection, compare_methods=True)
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
        print({k: v for k, v in result["comparison"].items() if k != "pools"})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=(*PHASES, "fit"))
    score(cli.parse_args().stage)
