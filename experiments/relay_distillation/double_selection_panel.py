"""Matched reciprocal draws for the three-way test of double donor collapse."""

import argparse
from functools import lru_cache
import json

from experiments.relay_distillation import active_edit_panel as base
from experiments.relay_distillation import donor_selection_panel as prior
from experiments.relay_distillation import reciprocal_selection_panel as previous
from experiments.relay_distillation.active_edit_panel import (
    BUDGET, OPS, ROOT, menus, model_id, read, require, save_once,
)
from experiments.relay_distillation.word_transfer_panel import PRIOR_PANEL, build
from provenance.reciprocal_selection_20261218.double_priority import propose

HERE = ROOT / "provenance/double_selection_20261218"
PROTOCOL = HERE / "PROTOCOL.md"
SEEDS = previous.SEEDS
PAIRS = BUDGET // 2
METHODS = ("random", "either", "both")
NOUNS = {
    "cedar": ("taxis goblets towers bridges", "ponies whistles pitchers starfish",
              "stamps pages skates lanterns", "blazers hinges radishes cabins",
              "daisies quilts ornaments huskies"),
    "maple": ("wagons flutes stadiums railings", "penguins skis beakers parakeets",
              "platters stems strollers wallets", "raincoats brackets strawberries farms",
              "poppies cardigans anchors lambs"),
    "birch": ("windmills amulets cottages stairs", "pandas leashes vials canaries",
              "wells threads kayaks booklets", "aprons valves currants caves",
              "lilies jerseys plaques squirrels"),
    "north": ("bicycles pendulums gardens sheds", "pigeons wands jugs snakes",
              "coasters brushes prams liners", "hoods plugs figs shops",
              "butterflies leggings needles kittens", "donkeys hallways canoes zippers"),
    "south": ("pianos harps pools arches", "pups oars tumblers beetles",
              "wafers branches guitars streamers", "overalls coils vegetables fish",
              "pansies beanies chandeliers bats", "bunnies tunnels gliders tongs"),
}
BLOCKS = {f"{bank}{k}": tuple(f"{adj} {noun}" for adj, noun in
                               zip(prior.MODIFIERS[k-1], words.split(), strict=True))
          for bank, columns in NOUNS.items() for k, words in enumerate(columns, 1)}
POOLS = {p: tuple(f"{p}{i}" for i in range(1, 6)) for p in ("cedar", "maple", "birch")}
HALVES = {p: tuple(f"{p}{i}" for i in range(1, 7)) for p in ("north", "south")}
ACQUISITION = sum(POOLS.values(), ())
TEST = sum(HALVES.values(), ())
PHASES = {"screen": ACQUISITION, "evaluate": TEST}


@lru_cache(maxsize=1)
def candidates():
    seen = {a for pair in base.MENUS for a in pair}
    for path in (base.DEV / "candidates.json", base.OLD / "candidates.json", PRIOR_PANEL):
        seen.update(a for c in read(path)["cases"] for a in c["options"])
    for study in (base, prior, previous):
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


def select(signals, seed):
    """Use exactly the proposal on the old branch, retaining slot order and sorted fit inputs."""
    data = previous.pairs(signals)
    random, either, both, counts = propose(signals, seed)
    draws = {}
    for method, keys in zip(METHODS, (random, either, both), strict=True):
        ids = sorted(uid for key in keys for uid in data[key]["ids"])
        require(len(ids) == len(set(ids)) == min(BUDGET, len(signals)), "Unexpected sample size")
        draws[method] = dict(slots=keys, counts=[counts[key] for key in keys], ids=ids)
    for d, e, b in zip(random, either, both, strict=True):
        require(d == e or counts[d] == 0 < counts[e], "Illegal either-direction substitution")
        require(e == b or (counts[e], counts[b]) == (1, 2), "Illegal double substitution")
    return draws


def plan(pool_signals):
    return {model_id(pool, seed, method): draw
            for pool, signals in pool_signals.items() if signals
            for seed in SEEDS for method, draw in select(signals, seed).items()}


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
