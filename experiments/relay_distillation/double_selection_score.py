"""Assess both predeclared comparisons on the same fresh, qualified panel."""

import argparse
from collections import Counter
from statistics import mean

from experiments.relay_distillation import active_edit_score as scoring
from experiments.relay_distillation import donor_selection_panel as prior
from experiments.relay_distillation import donor_selection_score as old
from experiments.relay_distillation import double_selection_panel as panel
from experiments.relay_distillation import reciprocal_selection_score as previous
from experiments.relay_distillation.active_edit_panel import (
    ROOT, file_hash, model_id, read, require, save_once,
)
from experiments.relay_distillation.double_selection_panel import (
    ACQUISITION, HALVES, HERE, METHODS, PHASES, POOLS, PROTOCOL, SEEDS, TEST, collect,
)

CONTRASTS = (("both", "random"), ("both", "either"), ("either", "random"))


def bindings(stage):
    paths = [HERE / b / "qualified.json" for b in PHASES.get(stage, ACQUISITION)]
    paths.append(panel.previous.HERE / "double_priority.py")
    if stage in ("fit", "evaluate"):
        paths.extend([HERE / "screen/closed.json", HERE / "selection.json"])
    if stage == "evaluate":
        paths.extend(HERE / "fit" / name for name in ("closed.json", "traces.json"))
    return {str(p.relative_to(ROOT)): file_hash(p) for p in paths}


def receipt(stage):
    return scoring.verify_receipt(stage, HERE / stage, PROTOCOL, bindings(stage))


def selection_from(units):
    signals = {
        pool: [dict(id=u["id"], stratum=f"{u['clause']}/{u['recipient_op']}/{u['source_op']}", **u["signal"])
               for u in units if u["block"] in blocks] for pool, blocks in POOLS.items()
    }
    require(sum(map(len, signals.values())) == len(units), "Unexpected candidate block")
    draws = panel.plan(signals)
    return dict(screen_sha256=file_hash(HERE / "screen/closed.json"), signals=signals, draws=draws,
                fits={key: d["ids"] for key, d in draws.items()})


def checked_selection():
    stored = read(HERE / "selection.json")
    require(selection_from(measurements("screen")) == stored, "Selection differs from sealed copy logits")
    return stored


def trained_gains():
    return scoring.verify_histories(HERE / "fit", receipt("fit"), checked_selection(), collect(ACQUISITION))


def gain_values(stage):
    values = {"copy": [1.0]}
    if stage == "evaluate":
        values.update(trained_gains())
    else:
        require(stage == "screen", "Only the screening and evaluation phases measure transfers")
    return values


def measurements(stage):
    return scoring.decode_measurements(HERE / stage, receipt(stage), gain_values(stage), PHASES[stage],
                                       collect, prior.signal)


def screen_stats(selection):
    result = {}
    for pool, signals in selection["signals"].items():
        pairs = panel.previous.pairs(signals)
        flags = {s["id"] for s in signals if s["stable_collapse"]}
        draws = selection["draws"]
        totals = {m: Counter(c for s in SEEDS if model_id(pool, s, m) in draws
                             for c in draws[model_id(pool, s, m)]["counts"]) for m in METHODS}
        swapped = {}
        for a, b in CONTRASTS:
            counts = []
            for s in SEEDS if pairs else ():
                x, y = [draws[model_id(pool, s, m)]["slots"] for m in (a, b)]
                changes = sum(i != j for i, j in zip(x, y, strict=True))
                require(changes == len(set(x) - set(y)), "Replacement changed another slot")
                counts.append(changes)
            swapped[f"{a}_vs_{b}"] = counts
        result[pool] = dict(candidates=len(pairs), flags=Counter(len(flags.intersection(p["ids"]))
                            for p in pairs.values()), totals=totals, substitutions=swapped)
    return result


def compare(units, arms, selection):
    results = {}
    for pool in POOLS:
        methods = {}
        for method in METHODS:
            row = old.method_stats(units, arms, selection, pool, method)
            if row:
                fitted = [arms[model_id(pool, s, method)] for s in SEEDS]
                row["pair_full"] = mean(a["pair_full"] for a in fitted)
                row["row_losses"] = {k: mean(a["row_losses"][k] for a in fitted) for k in panel.OPS}
            methods[method] = row
        contrasts = {}
        for left, right in CONTRASTS:
            c = old.contrast(units, arms, selection, pool, left, right)
            if c is not None:
                for draw in c["paired"]:
                    x, y = [arms[model_id(pool, draw["seed"], m)] for m in (left, right)]
                    draw.update(pair_full=x["pair_full"] - y["pair_full"],
                                on_off=x["row_losses"]["set2"] - y["row_losses"]["set2"],
                                changed=panel.PAIRS - draw["overlap"]//2)
                    require(draw["overlap"] % 2 == 0, "Partial pair overlap")
                for key in ("pair_full", "on_off"):
                    c["differences"][key] = mean(d[key] for d in c["paired"])
                c["identified"] = any(d["changed"] for d in c["paired"])
                if not c["identified"]:
                    c["criterion"] = None
            contrasts[f"{left}_vs_{right}"] = c
        results[pool] = dict(methods=methods, contrasts=contrasts)

    def decision(keys):
        cells = [p["contrasts"][k] for p in results.values() for k in keys]
        if not cells or any(c is None or c["criterion"] is None for c in cells):
            return None
        return all(c["criterion"] for c in cells)

    primary = ("both_vs_random", "both_vs_either")
    return dict(pools=results, primary=decision(primary), **{k: decision((k,)) for k in primary})


def tabulate(stage, units):
    labels = tuple(units[0]["arms"]) if units else tuple(gain_values(stage))
    selection = read(HERE / "selection.json")
    result = previous.summarize(units, labels, selection)
    result["coverage"] = scoring.coverage(PHASES[stage], HERE)
    if stage == "screen":
        result["selection"] = screen_stats(selection)
    else:
        require(all(u["block"] in TEST for u in units), "Only fresh panels can be scored")
        result["comparison"] = compare(units, result["arms"], selection)
        result["halves"] = {}
        for key, blocks in HALVES.items():
            subset = [u for u in units if u["block"] in blocks]
            part = previous.summarize(subset, labels, selection)
            part["comparison"] = compare(subset, part.pop("arms"), selection)
            result["halves"][key] = part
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
        for pool, row in result["selection"].items():
            print(pool, row["candidates"], "pairs", row["substitutions"])
    else:
        print({k: v for k, v in result["comparison"].items() if k != "pools"})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=(*PHASES, "fit"))
    score(cli.parse_args().stage)
