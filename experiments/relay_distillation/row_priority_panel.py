"""Paired, exposure-matched row weights on new frozen 9B edit donors."""

import argparse
from collections import defaultdict
from functools import lru_cache
import json

from experiments.relay_distillation import active_edit_panel as base
from experiments.relay_distillation import donor_selection_panel as prior
from experiments.relay_distillation import reciprocal_selection_panel as reciprocal
from experiments.relay_distillation import reverse_selection_panel as previous
from experiments.relay_distillation.active_edit_panel import (
    BUDGET, OPS, ROOT, menus, model_id, read, require, save_once,
)
from experiments.relay_distillation.word_transfer_panel import PRIOR_PANEL, build
from provenance.reverse_selection_20261219.priority_check import matched, rotation, spread, weights

HERE = ROOT / "provenance/row_priority_20261220"
PROTOCOL = HERE / "PROTOCOL.md"
SEEDS = previous.SEEDS
METHODS = ("uniform", "own", "swap")
NOUNS = {
    "hazel": ("helicopters harmonicas fountains cradles", "storks straps canisters iguanas",
              "bagels noodles rollers folders", "windbreakers locks turnips garages",
              "azaleas ponchos studs dalmatians"),
    "aspen": ("motorcycles gongs waterfalls trellises", "pelicans tentacles teapots caterpillars",
              "crackers patties slides wrappers", "parkas clamps onions hangars",
              "peonies waistcoats thimbles retrievers"),
    "beech": ("excavators violins temples cupboards", "magpies antennas pails newts",
              "biscuits boughs tricycles serviettes", "swimsuits gears beets warehouses",
              "petunias turtlenecks statuettes bulldogs"),
    "glen": ("barges chimes mills counters", "herons whiskers kettles geckos",
             "pretzels twigs skateboards postcards", "overcoats knobs chillies workshops",
             "carnations turbans jewels panthers", "hamsters aisles seaplanes tweezers"),
    "delta": ("airships horns churches barrels", "gulls snouts funnels salamanders",
              "waffles stalks wheelbarrows tablecloths", "jumpers nuts lentils studios",
              "primroses undershirts nuggets leopards", "hedgehogs streets catamarans spools"),
}
BLOCKS = {f"{bank}{k}": tuple(f"{adj} {noun}" for adj, noun in
                               zip(prior.MODIFIERS[k-1], words.split(), strict=True))
          for bank, columns in NOUNS.items() for k, words in enumerate(columns, 1)}
POOLS = {p: tuple(f"{p}{i}" for i in range(1, 6)) for p in ("hazel", "aspen", "beech")}
HALVES = {p: tuple(f"{p}{i}" for i in range(1, 7)) for p in ("glen", "delta")}
ACQUISITION = sum(POOLS.values(), ())
TEST = sum(HALVES.values(), ())
PHASES = {"screen": ACQUISITION, "evaluate": TEST}


@lru_cache(maxsize=1)
def candidates():
    seen = {a for pair in base.MENUS for a in pair}
    for path in (base.DEV / "candidates.json", base.OLD / "candidates.json", PRIOR_PANEL):
        seen.update(a for c in read(path)["cases"] for a in c["options"])
    for study in (base, prior, reciprocal, previous.archived, previous):
        seen.update(a for bank in study.candidates().values() for group in bank["menus"] for a in group)
    nouns = {a.split()[-1] for a in seen}
    require(tuple(BLOCKS) == ACQUISITION + TEST, "Unexpected partition")
    panels = {}
    for block, triples in BLOCKS.items():
        labels = menus(triples)
        names = {a for pair in labels for a in pair}
        new = {a.split()[-1] for a in names}
        require(len(new) == 4 and len(names) == 8 and not (seen & names or nouns & new),
                f"Action pair or noun reused in {block}: {nouns & new}")
        seen.update(names)
        nouns.update(new)
        panels[block] = json.loads(json.dumps(build(labels, OPS)))
    return panels


def load_block(block, locked=True):
    require(block in BLOCKS, f"Unknown block {block}")
    path = HERE / block
    bank = read(path / "candidates.json")
    require(bank == candidates()[block], f"Unregistered panel {block}")
    ledger = base.qualify(ROOT, path / "qualification", OPS, path, protocol=PROTOCOL)
    if locked:
        require(ledger == read(path / "qualified.json"), f"Eligibility differs for {block}")
    cases = base.indexed(bank["cases"])
    records = base.indexed(base.rows(path / "qualification/records.jsonl.gz"))
    cells = {(k, op): c for k, row in records.items() for op, c in row["cells"].items()}
    return ledger, cases, cells


def collect(blocks):
    units, cases, cells = [], {}, {}
    for block in blocks:
        ledger, new_cases, new_cells = load_block(block)
        require(not (cases.keys() & new_cases.keys()), "Overlapping blocks")
        cases.update(new_cases)
        cells.update(new_cells)
        units.extend(ledger["units"])
    return units, cases, cells


def copy_signal(donors, j):
    """Align A/B signs to physical action 0. Only protected rows enter the priority."""
    signal = prior.signal(donors, j)
    gaps = defaultdict(list)
    for donor in donors:
        for q in donor:
            if q["row"] != j:
                gaps[q["row"]].append((q["a"]-q["b"]) * (1-2*q["order"]))
    ranges = [None if r == j else spread(gaps[r]) for r in range(4)]
    return dict(**signal, ranges=ranges, priority=list(weights(gaps, j)))


def assign(slots, groups, priorities):
    """The adjacent slots have identical addresses in both directions."""
    require(len(slots) == len(set(slots)) == BUDGET//2, "Need three disjoint matched pairs")
    swapped = {}
    for a, b in zip(slots[::2], slots[1::2], strict=True):
        require(groups[a]["stratum"] == groups[b]["stratum"], "Incompatible row or clause order")
        block = groups[a]["ids"] + groups[b]["ids"]
        flipped = rotation(block, priorities)
        require(any(priorities[k] != flipped[k] for k in block), "No priority contrast")
        swapped.update(flipped)
    ids = sorted(swapped)
    require(len(ids) == BUDGET, "Wrong number of training directions")
    return {"uniform": {k: [1.0]*4 for k in ids}, "own": {k: priorities[k] for k in ids},
            "swap": {k: swapped[k] for k in ids}}


def plan(pool_signals, layouts):
    draws, fits, plans = {}, {}, {}
    for pool, signals in pool_signals.items():
        priorities = {s["id"]: s["priority"] for s in signals}
        groups = reciprocal.pairs(signals)
        for draw in matched(pool, signals, priorities, layouts):
            seed = draw["seed"]
            slots = draw["slots"].split("|") if draw["slots"] else []
            draws[f"{pool}_{seed}"] = {**draw, "slots": slots}
            if not slots:
                continue
            methods = assign(slots, groups, priorities)
            require(sum(methods["own"][k] != methods["swap"][k] for k in methods["own"]) == draw["changed"],
                    "Changed exposure count")
            for method in METHODS:
                label = model_id(pool, seed, method)
                fits[label] = sorted(methods[method])
                plans[label] = methods[method]
    return dict(draws=draws, fits=fits, weights=plans)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", *PHASES))
    mode = parser.parse_args().mode
    if mode == "prepare":
        for block, bank in candidates().items():
            save_once(HERE / block / "candidates.json", bank)
        print(len(BLOCKS), "blocks", sum(len(b["cases"]) for b in candidates().values()), "reports")
    else:
        for block in PHASES[mode]:
            ledger, _, _ = load_block(block, locked=False)
            save_once(HERE / block / "qualified.json", ledger)
            print(block, ledger["coverage"]["overall"])


if __name__ == "__main__":
    main()
