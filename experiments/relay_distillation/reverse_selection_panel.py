"""Match the failed direction and its initial layout while prioritizing a stable reverse."""

import argparse
from functools import lru_cache
import json

from experiments.relay_distillation import active_edit_panel as base
from experiments.relay_distillation import donor_selection_panel as prior
from experiments.relay_distillation import double_selection_panel as archived
from experiments.relay_distillation import reciprocal_selection_panel as previous
from experiments.relay_distillation.active_edit_panel import (
    BUDGET, OPS, ROOT, menus, model_id, read, require, save_once,
)
from experiments.relay_distillation.word_transfer_panel import PRIOR_PANEL, build
from provenance.double_selection_20261218.reverse_check import diagnose
from provenance.reciprocal_selection_20261218.double_priority import propose

HERE = ROOT / "provenance/reverse_selection_20261219"
PROTOCOL = HERE / "PROTOCOL.md"
SEEDS = previous.SEEDS
PAIRS = BUDGET // 2
METHODS = ("random", "either", "reverse")
NOUNS = {
    "alder": ("airplanes compasses hotels piers", "badgers flippers decanters lorries",
              "trivets planks earmuffs tags", "sweatshirts rivets sauces huts",
              "hyacinths vests anklets terriers"),
    "spruce": ("ferries trumpets museums decks", "moths reins carafes budgies",
               "doilies tendrils pinwheels wraps", "blouses gaskets raspberries barns",
               "crocuses neckties cufflinks collies"),
    "willow": ("sleds saxophones factories pergolas", "crows hoses cylinders finches",
               "pancakes filaments highchairs pennants", "anoraks washers papayas kiosks",
               "dahlias bonnets tiaras spaniels"),
    "coast": ("bulldozers cymbals theaters walkways", "ravens paddles saucers grasshoppers",
              "tarts slats hairpins knapsacks", "sweatbands bushings smoothies bungalows",
              "zinnias pullovers baubles poodles", "moose corridors submarines clasps"),
    "ridge": ("sailboats medallions mansions verandas", "falcons fins aquariums crickets",
              "parcels strands mitts garlands", "sweatpants pulleys maracas rooms",
              "marigolds headbands trinkets pigs", "otters alleys biplanes fasteners"),
}
BLOCKS = {f"{bank}{k}": tuple(f"{adj} {noun}" for adj, noun in
                               zip(prior.MODIFIERS[k-1], words.split(), strict=True))
          for bank, columns in NOUNS.items() for k, words in enumerate(columns, 1)}
POOLS = {p: tuple(f"{p}{i}" for i in range(1, 6)) for p in ("alder", "spruce", "willow")}
HALVES = {p: tuple(f"{p}{i}" for i in range(1, 7)) for p in ("coast", "ridge")}
ACQUISITION = sum(POOLS.values(), ())
TEST = sum(HALVES.values(), ())
KNOWN = {
    "fish": ("south4", "word-transfer-fish-06", 1, "set0", "set3"),
    "brushes": ("north3", "word-transfer-brushes-03", 1, "set1", "set3"),
}
PHASES = {"screen": ACQUISITION, "evaluate": (*TEST, *KNOWN)}


@lru_cache(maxsize=1)
def candidates():
    seen = {a for pair in base.MENUS for a in pair}
    for path in (base.DEV / "candidates.json", base.OLD / "candidates.json", PRIOR_PANEL):
        seen.update(a for c in read(path)["cases"] for a in c["options"])
    for study in (base, prior, previous, archived):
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
    if block in KNOWN:
        previous_block, t, c, i, j = KNOWN[block]
        ledger, cases, cells = archived.load_block(previous_block)
        picked = [u for u in ledger["units"] if (u["table"], u["clause"], u["recipient_op"], u["source_op"])
                  == (t, c, i, j)]
        require(len(picked) == 1, "Missing known failure")
        return {"units": picked}, cases, cells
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


def layouts(blocks=ACQUISITION):
    return {c["id"]: tuple(c["rows"]) for block in blocks
            for c in read(HERE / block / "candidates.json")["cases"]}


def select(signals, seed, assignments):
    """Reuse the two archived rules. Only one-flag slots are eligible for the last change."""
    data = previous.pairs(signals)
    if not data:
        return {}
    random, either, _, counts = propose(signals, seed)
    audit = diagnose(signals, assignments, either, seed)
    reverse = audit["after"].split("|")
    require(audit["stable_after"]-audit["stable_before"] == audit["changed"], "Invalid reverse count")
    draws = {}
    for method, keys in zip(METHODS, (random, either, reverse), strict=True):
        ids = sorted(uid for key in keys for uid in data[key]["ids"])
        require(len(ids) == len(set(ids)) == min(BUDGET, len(signals)), "Unexpected sample size")
        draws[method] = dict(slots=keys, counts=[counts[key] for key in keys], ids=ids)
    for r, e, v in zip(random, either, reverse, strict=True):
        require(r == e or counts[r] == 0 < counts[e], "Illegal either-direction substitution")
        require(e == v or counts[e] == counts[v] == 1, "Changed a fixed slot")
    return draws


def plan(pool_signals, assignments):
    return {model_id(pool, seed, method): draw
            for pool, signals in pool_signals.items() if signals
            for seed in SEEDS for method, draw in select(signals, seed, assignments).items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", *PHASES))
    mode = parser.parse_args().mode
    if mode == "prepare":
        for block, bank in candidates().items():
            save_once(HERE / block / "candidates.json", bank)
        print(len(BLOCKS), "blocks", sum(len(b["cases"]) for b in candidates().values()), "reports")
    else:
        for block in (ACQUISITION if mode == 'screen' else TEST):
            ledger, _, _ = load_block(block, locked=False)
            save_once(HERE / block / "qualified.json", ledger)
            print(block, ledger["coverage"]["overall"])


if __name__ == "__main__":
    main()
