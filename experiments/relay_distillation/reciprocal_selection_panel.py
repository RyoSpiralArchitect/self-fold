"""Balance write and restore exposure by sampling unordered row pairs from one table."""

import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import json

from experiments.relay_distillation import active_edit_panel as base
from experiments.relay_distillation import donor_selection_panel as prior
from experiments.relay_distillation.active_edit_panel import (
    BUDGET, OPS, ROOT, file_hash, menus, model_id, ranking, read, require, save_once,
)
from experiments.relay_distillation.word_transfer_panel import build

HERE = ROOT / "provenance/reciprocal_selection_20261218"
PROTOCOL = HERE / "PROTOCOL.md"
SEEDS = prior.SEEDS
PAIRS = BUDGET // 2
RECIPROCAL = ("active", "random", "matched", "within")
METHODS = (*RECIPROCAL, "single", "uniform")
# Preserve modifier blocks and vary the shared head nouns across all banks.
NOUNS = {
    "fir": ("tractors brooches dolls racks", "ducks tails bins melons",
            "mugs logs bookmarks bandages", "tunics pans chilies lions",
            "parrots sacks badges mittens"),
    "yew": ("trams bangles puppets bearings", "hens shorts crates pumpkins",
            "muffins rulers tickets pads", "cloaks spikes cucumbers foxes",
            "orchids pouches awards veils"),
    "bay": ("vans pendants ships beams", "geese trousers tubs squashes",
            "pebbles discs flyers packets", "sandals bolts peas zebras",
            "irises robes statues stockings"),
    "lake": ("scooters lockets spheres poles", "seals beaks basins lizards",
             "tokens blades stickers covers", "costumes rails cabbages frogs",
             "violets pajamas crosses blinds", "vessels lanes yachts shutters"),
    "hill": ("coaches buckles cubes steps", "doves feathers flasks mangoes",
             "donuts notebooks posters rolls", "uniforms magnets berries monkeys",
             "roses gowns charms shawls", "shells rivers signals fences"),
}
BLOCKS = {f"{bank}{k}": tuple(f"{adj} {noun}" for adj, noun in
                               zip(prior.MODIFIERS[k-1], words.split(), strict=True))
          for bank, columns in NOUNS.items() for k, words in enumerate(columns, 1)}
POOLS = {p: tuple(f"{p}{i}" for i in range(1, 6)) for p in ("fir", "yew", "bay")}
HALVES = {p: tuple(f"{p}{i}" for i in range(1, 7)) for p in ("lake", "hill")}
ACQUISITION = sum(POOLS.values(), ())
TEST = sum(HALVES.values(), ())
SENTINEL = "recurrence"
PRIOR_LOSSES = prior.HERE / "row_losses.csv"
LOSSES_SHA = "b82bb156ee81bf18769e3c15c51e032e031be52ca8f5b27e3d5f5757e88ba378"
PHASES = {"screen": ACQUISITION, "evaluate": (*TEST, SENTINEL)}


@lru_cache(maxsize=1)
def candidates():
    seen = {a for pair in base.MENUS for a in pair}
    for path in (base.DEV, base.OLD):
        seen.update(a for c in read(path / "candidates.json")["cases"] for a in c["options"])
    for bank in (*base.candidates().values(), *prior.candidates().values()):
        seen.update(a for group in bank["menus"] for a in group)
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


def recurrence_keys():
    """Only directions with a newly damaged non-target row under the prior collapse rule."""
    require(file_hash(PRIOR_LOSSES) == LOSSES_SHA, "Earlier study changed")
    with PRIOR_LOSSES.open(newline="") as stream:
        keys = {(r["table"], int(r["clause"]), r["source"], r["destination"])
                for r in csv.DictReader(stream) if r["method"] == "collapse" and r["new_three_row_loss"] == "True"}
    require(len(keys) == 10 and len({k[0] for k in keys}) == 9, "Unexpected sentinel")
    return keys


def load_block(block, locked=True):
    if block == SENTINEL:
        expected = recurrence_keys()
        units, cases, cells = prior.collect(prior.TEST)
        found = [u for u in units if (u["table"], u["clause"], u["recipient_op"], u["source_op"]) in expected]
        require(len(found) == len(expected), "Missing exposed transfer")
        return {"units": found}, cases, cells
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


def pairs(signals):
    """Match directions by the full donor report ID and menu, keeping the clause in the stratum."""
    rows = defaultdict(dict)
    for s in signals:
        rid, menu, i, j = s["id"].split(":")
        clause, old, destination = s["stratum"].split("/")
        require(clause in ("0", "1") and rid.endswith(f"-c{clause}-d0") and menu == "0"
                and i in OPS and j in OPS and i != j and (i, j) == (old, destination)
                and isinstance(s["stable_collapse"], bool), "Invalid direction or signal")
        lo, hi = sorted((i, j))
        key = f"{rid}:{menu}:{lo}:{hi}"
        require(i not in rows[key], "Duplicate direction")
        rows[key][i] = s
    found = {}
    for key, row in rows.items():
        require(len(row) == 2, f"Missing reverse direction for {key}")
        a, b = [row[k] for k in sorted(row)]
        found[key] = dict(ids=[a["id"], b["id"]], stratum=a["stratum"],
                          flagged=a["stable_collapse"] or b["stable_collapse"])
    return found


def select(signals, seed):
    data = pairs(signals)
    order = sorted(data, key=lambda uid: ranking(seed, "pair/"+uid))
    priority = sorted(order, key=lambda uid: not data[uid]["flagged"])
    k = min(PAIRS, len(order))

    def matched(template, queue):
        quotas = Counter(data[key]["stratum"] for key in template[:k])
        chosen = []
        for key in queue:
            group = data[key]["stratum"]
            if quotas[group]:
                chosen.extend(data[key]["ids"])
                quotas[group] -= 1
        require(len(chosen) == len(set(chosen)) == 2*k, "Unfilled or duplicated pair quota")
        return sorted(chosen)

    directed = prior.select(signals, seed)
    return dict(active=matched(priority, priority), random=matched(order, order),
                matched=matched(priority, order), within=matched(order, priority),
                single=directed["collapse"], uniform=directed["random"])


def plan(pool_signals):
    return {model_id(pool, seed, method): selected
            for pool, signals in pool_signals.items() for seed in SEEDS
            for method, selected in select(signals, seed).items() if selected}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", *PHASES))
    mode = parser.parse_args().mode
    if mode == "prepare":
        base.old_traces()
        recurrence_keys()
        for block, bank in candidates().items():
            save_once(HERE / block / "candidates.json", bank)
        print(len(BLOCKS), "blocks", sum(len(b["cases"]) for b in candidates().values()), "reports")
    else:
        for block in PHASES[mode]:
            if block == SENTINEL:
                continue
            ledger, _, _ = load_block(block, locked=False)
            save_once(HERE / block / "qualified.json", ledger)
            print(block, ledger["coverage"]["overall"])


if __name__ == "__main__":
    main()
