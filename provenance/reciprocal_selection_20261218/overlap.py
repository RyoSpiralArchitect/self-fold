"""Audit stable choices and compare paired draws by the number of substituted teaching pairs."""

import argparse
from collections import Counter, defaultdict
from statistics import mean

from experiments.relay_distillation.active_edit_panel import read, require, save_once
from experiments.relay_distillation.reciprocal_selection_panel import HERE, SEEDS, SENTINEL
from provenance.active_edit_20261217.audit import actions, policy, records
from provenance.donor_selection_20261217.summaries import export


def inspect(stage):
    """Check that the only qualifying stable error actually kept the destination's original action."""
    cases = {}
    groups = defaultdict(list)
    if stage != "screen":
        for arm, chosen in read(HERE / "selection.json")["fits"].items():
            groups[tuple(chosen)].append(arm)
    repeats = [(models[0], k) for models in groups.values() for k in models[1:]]
    checked = 0
    units = defaultdict(dict)
    for record in records(HERE / stage):
        cells = record["cells"]
        for a, b in repeats:
            require(cells[a] == cells[b], f"Different outputs from identical training sets in {a} and {b}")
            checked += 1
        block = record["bank"]
        if block == SENTINEL:
            continue
        if block not in cases:
            cases[block] = {c["id"]: c for c in read(HERE / block / "candidates.json")["cases"]}
        case = cases[block][record["id"]]
        key = case["table"], case["clause"], record["recipient_op"], record["source_op"]
        units[key][case["donor"]] = (policy(case)[0], actions(case, cells["copy"]))
    flags = Counter()
    for key, pair in units.items():
        j = int(key[-1][-1])
        require(set(pair) == {0, 1} and pair[0][0] == pair[1][0], key)
        if all(x is not None and x == y for _, rows in pair.values() for x, y in rows):
            x = pair[0][1][j][0]
            if x == pair[1][1][j][0]:
                flags["original" if x == pair[0][0][j] else "opposite"] += 1
    summary = read(HERE / stage / "result.json")
    require(sum(flags.values()) == summary["composition"].get("collapse", 0), "Flag mismatch")
    save_once(HERE / stage / "overlap.json",
              dict(directions=len(units), collapse_kept=flags["original"], collapse_changed=flags["opposite"],
                   repeated_fits=len(repeats), identical_native_cells=checked))


def replacements():
    """Always include all draws in the primary estimate. This is only a breakdown."""
    pools = read(HERE / "evaluate/result.json")["comparison"]["pools"]
    for contrast in ("active_vs_random", "active_vs_matched", "within_vs_random"):
        rows = [r for p in pools.values() if p["contrasts"][contrast] is not None
                for r in p["contrasts"][contrast]["paired"]]
        for r in rows:
            require(r["overlap"] % 2 == 0 and r["seed"] in SEEDS, "Inconsistent reciprocal draw")
        for changed in range(7):
            subset = [r for r in rows if r["overlap"] == 2*(6-changed)]
            if not subset:
                continue
            fields = ("full", "table_mean", "retention_losses", "pair_full", "on_off")
            if changed == 0:
                require(all(r[k] == 0 for k in fields for r in subset), "Unequal scores at exact overlap")
            yield dict(contrast=contrast, changed=changed, draws=len(subset), wins=sum(r["full"] > 0 for r in subset),
                       ties=sum(r["full"] == 0 for r in subset), losses=sum(r["full"] < 0 for r in subset),
                       **{k: mean(r[k] for r in subset) for k in fields})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("screen", "evaluate"))
    stage = cli.parse_args().stage
    inspect(stage)
    if stage == "evaluate":
        export(HERE / "by_replacement.csv", list(replacements()))
