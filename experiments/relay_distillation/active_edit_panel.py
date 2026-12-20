"""Prospective menu blocks, endpoint locks and acquisition rules for four-update transfers."""

import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json

from experiments.relay_distillation.cross_donor_score import indexed
from experiments.relay_distillation.cut_timing_score import rows
from experiments.relay_distillation.edit_learning_panel import (
    DEV, HERE as OLD, OPS, ROOT, file_hash, read, require, unit_key,
)
from experiments.relay_distillation.pilot_panel import MENUS
from experiments.relay_distillation.word_transfer_panel import build
from experiments.relay_distillation.word_transfer_score import qualify

HERE = ROOT / "provenance/active_edit_20261217"
PROTOCOL = HERE / "PROTOCOL.md"
OLD_FIT_SHA = "6f9390853788d3e177f00389871a69cf271e6c5b8afd4b1d69c02c319e440409"
OLD_TRACES_SHA = "39ad66c556ead158bd9b9102fe015c667a3866f423aa2c90fd0e8b48b550292f"
# Each triplet gives modifier 0, modifier 1 and a shared noun.
BLOCKS = {
    "rep1": ("gold silver rings", "large small bags", "round square tables", "blue red hats"),
    "rep2": ("wood metal chairs", "green yellow socks", "white black stones", "long short sticks"),
    "rep3": ("paper plastic cards", "dark light coats", "orange purple balls", "iron copper pots"),
    "rep4": ("silk wool scarves", "flat deep bowls", "pink brown shoes", "steel glass pipes"),
    "pool1": ("red green apples", "thin thick books", "clay stone bricks", "gold silver stars"),
    "pool2": ("cotton wool gloves", "large small tents", "black white dice", "wood metal spoons"),
    "pool3": ("blue orange boats", "round square mirrors", "silk linen shirts", "glass plastic bottles"),
    "pool4": ("white brown eggs", "silver gold bars", "yellow purple flowers", "paper cloth napkins"),
    "pool5": ("light dark blankets", "steel brass rods", "green red lights", "large small wheels"),
    "pool6": ("glass wood frames", "blue pink towels", "short long ropes", "black white candles"),
    "test1": ("red blue cars", "silver gold medals", "small large drums", "metal wood doors"),
    "test2": ("green yellow leaves", "short long nails", "paper plastic envelopes", "round square mats"),
    "test3": ("orange purple blocks", "wool cotton sweaters", "white black boots", "steel copper wires"),
    "test4": ("gold silver chains", "small large lamps", "pink blue pillows", "thin thick boards"),
    "test5": ("dark light curtains", "wood stone benches", "red green grapes", "glass metal shelves"),
    "test6": ("round square clocks", "black brown belts", "yellow blue banners", "clay plastic vases"),
}
REPLICATION = tuple(b for b in BLOCKS if b.startswith("rep"))
POOLS = {"north": ("pool1", "pool2", "pool3"), "south": ("pool4", "pool5", "pool6")}
ACQUISITION = tuple(b for pool in POOLS.values() for b in pool)
TEST = tuple(b for b in BLOCKS if b.startswith("test"))
PHASES = {"replicate": REPLICATION, "screen": ACQUISITION, "evaluate": TEST}
BUDGET = 12
UPDATES = 4
SEEDS = tuple(range(121701, 121707))
METHODS = ("active", "random", "matched")
REFERENCE = ("copy", "layerwise_4", "shared_4", "layerwise_16")


def old_traces():
    folder = OLD / "fit"
    require(file_hash(folder / "closed.json") == OLD_FIT_SHA
            and file_hash(folder / "traces.json") == OLD_TRACES_SHA, "Original fit changed")
    return read(folder / "traces.json")


def menus(triples):
    return tuple((f"{a} {noun}", f"{b} {noun}") for a, b, noun in (s.split() for s in triples))


@lru_cache(maxsize=1)
def candidates():
    seen = {a for pair in MENUS for a in pair}
    for base in (DEV, OLD):
        seen.update(a for case in read(base / "candidates.json")["cases"] for a in case["options"])
    nouns = {a.split()[-1] for a in seen}
    panels = {}
    for block, triples in BLOCKS.items():
        labels = menus(triples)
        names = {a for pair in labels for a in pair}
        new = {a.split()[-1] for a in names}
        require(len(new) == 4 and len(names) == 8 and not (seen & names or nouns & new),
                f"Action pair or noun reused in {block}")
        seen.update(names)
        nouns.update(new)
        panels[block] = json.loads(json.dumps(build(labels, OPS)))
    require(tuple(BLOCKS) == (*REPLICATION, *ACQUISITION, *TEST), "Unexpected partition")
    return panels


def load_block(block, locked=True):
    path = HERE / block
    bank = read(path / "candidates.json")
    require(bank == candidates()[block], f"Unregistered panel {block}")
    ledger = qualify(ROOT, path / "qualification", OPS, path, protocol=PROTOCOL)
    if locked:
        require(ledger == read(path / "qualified.json"), f"Eligibility differs for {block}")
    cases = indexed(bank["cases"])
    records = indexed(rows(path / "qualification/records.jsonl.gz"))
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


def identify(unit):
    ids, order, i, j = unit_key(unit)
    return f"{ids[0]}:{order}:{i}:{j}"


def order_signal(paired_judgments):
    """Count actual action reversals. Gold labels and teacher answers are not inputs."""
    require(len(paired_judgments) == 2, "Both donors required")
    flips = ties = 0
    for donor in paired_judgments:
        answers = {}
        for q in donor:
            key = q["row"], q["order"]
            require(key not in answers, "Duplicate query")
            delta = q["a"] - q["b"]
            answers[key] = None if delta == 0 else q["order"] ^ int(delta < 0)
        require(set(answers) == {(r, o) for r in range(4) for o in range(2)}, "Incomplete orders")
        for r in range(4):
            a, b = answers[r, 0], answers[r, 1]
            if a is None or b is None:
                ties += 1
            else:
                flips += a != b
    return dict(flips=flips, tied_pairs=ties)


def ranking(seed, uid):
    return sha256(f"{seed}/{uid}".encode()).hexdigest()


def select(signals, seed):
    """Same unique budget for disagreement, uniform random and direction-matched random."""
    by_id = {s["id"]: s for s in signals}
    require(len(signals) == len(by_id), "Duplicate acquisition candidate")
    shuffled = sorted(by_id, key=lambda uid: ranking(seed, uid))
    k = min(BUDGET, len(shuffled))
    active = sorted(shuffled, key=lambda uid: -by_id[uid]["flips"])[:k]
    quotas = Counter(by_id[uid]["stratum"] for uid in active)
    matched = []
    for uid in shuffled:
        group = by_id[uid]["stratum"]
        if quotas[group]:
            matched.append(uid)
            quotas[group] -= 1
    require(len(matched) == k, "Unfilled matched draw")
    return {"active": sorted(active), "random": sorted(shuffled[:k]), "matched": sorted(matched)}


def model_id(pool, seed, method):
    return f"{pool}_{seed}_{method}"


def plan(pool_signals):
    return {model_id(pool, seed, method): selected
            for pool, signals in pool_signals.items() for seed in SEEDS
            for method, selected in select(signals, seed).items() if selected}


def save_once(path, obj):
    data = json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if path.exists():
        require(path.read_text() == data, f"Refusing to overwrite {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", *PHASES))
    mode = parser.parse_args().mode
    if mode == "prepare":
        old_traces()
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
