"""Paired selection by stable loss of the distinction between opposed defaults."""

import argparse
from collections import Counter
from functools import lru_cache
import json
import math

from experiments.relay_distillation import active_edit_panel as previous
from experiments.relay_distillation.active_edit_panel import (
    BUDGET, OPS, ROOT, menus, model_id, order_signal, ranking, read, require, save_once,
)
from experiments.relay_distillation.word_transfer_panel import build

HERE = ROOT / "provenance/donor_selection_20261217"
PROTOCOL = HERE / "PROTOCOL.md"
# Four action pairs per column. Match modifiers across acquisition pools and test halves.
# Every entry in NOUNS is a distinct, previously unused shared head.
MODIFIERS = (
    ("red blue", "silver gold", "large small", "wood metal"),
    ("white black", "short long", "plastic glass", "yellow green"),
    ("round square", "thin thick", "blue pink", "paper cloth"),
    ("dark light", "steel copper", "green red", "small large"),
    ("purple orange", "cotton wool", "gold silver", "black white"),
    ("brown gray", "wide narrow", "blue yellow", "metal plastic"),
)
NOUNS = {
    "ash": ("kites forks baskets gates", "swans pencils tubes beans",
            "windows sheets balloons fans", "suits screws peppers birds",
            "sails jackets pins horses"),
    "elm": ("trucks watches suitcases handles", "cats skirts lids pears",
            "cushions slices bikes labels", "jeans hooks tomatoes cakes",
            "umbrellas caps crowns goats"),
    "oak": ("rockets earrings houses ladders", "dogs sleeves marbles limes",
            "carpets panels planes masks", "shades springs plums trees",
            "tulips dresses trophies cows"),
    "east": ("buses bracelets pizzas desks", "rabbits strings lenses lemons",
             "signs slabs sneakers tapes", "fabrics fittings cherries sandwiches",
             "sunglasses slippers helmets bears", "wolves paths rugs clips"),
    "west": ("trains necklaces castles stools", "sheep trails containers bananas",
             "cookies straws buckets strips", "walls cables olives elephants",
             "parachutes hoodies shields rats", "mice roads rafts combs"),
}
BLOCKS = {f"{bank}{k}": tuple(f"{adj} {noun}" for adj, noun in
                               zip(MODIFIERS[k-1], words.split(), strict=True))
          for bank, columns in NOUNS.items() for k, words in enumerate(columns, 1)}
POOLS = {p: tuple(f"{p}{i}" for i in range(1, 6)) for p in ("ash", "elm", "oak")}
HALVES = {p: tuple(f"{p}{i}" for i in range(1, 7)) for p in ("east", "west")}
ACQUISITION = sum(POOLS.values(), ())
TEST = sum(HALVES.values(), ())
SENTINEL = "boards"
SENTINEL_TABLE = "word-transfer-boards-10"
PHASES = {"screen": ACQUISITION, "evaluate": (*TEST, SENTINEL)}
SEEDS = tuple(range(121711, 121719))
METHODS = ("collapse", "random", "matched", "within", "flip")


@lru_cache(maxsize=1)
def candidates():
    seen = {a for pair in previous.MENUS for a in pair}
    for path in (previous.DEV, previous.OLD):
        seen.update(a for c in read(path / "candidates.json")["cases"] for a in c["options"])
    for bank in previous.candidates().values():
        seen.update(a for group in bank["menus"] for a in group)
    nouns = {a.split()[-1] for a in seen}
    require(tuple(BLOCKS) == ACQUISITION + TEST, "Unexpected partition")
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
    return panels


def load_block(block, locked=True):
    if block == SENTINEL:
        ledger, cases, cells = previous.load_block("test4")
        units = [u for u in ledger["units"] if u["table"] == SENTINEL_TABLE]
        require(len(units) == 6, "Unexpected boards panel")
        return {**ledger, "units": units}, cases, cells
    path = HERE / block
    bank = read(path / "candidates.json")
    require(bank == candidates()[block], f"Unregistered panel {block}")
    ledger = previous.qualify(ROOT, path / "qualification", OPS, path, protocol=PROTOCOL)
    if locked:
        require(ledger == read(path / "qualified.json"), f"Eligibility differs for {block}")
    cases = previous.indexed(bank["cases"])
    records = previous.indexed(previous.rows(path / "qualification/records.jsonl.gz"))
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


def signal(pair, j):
    """Only copy A/B logits, action order, row and intended destination enter scoring."""
    require(j in range(4), "Unknown destination")
    base = order_signal(pair)
    require(all(math.isfinite(q[k]) for donor in pair for q in donor for k in ("a", "b")),
            "Nonfinite choice")
    stable = base["flips"] == base["tied_pairs"] == 0
    collapse = split = False
    if stable:
        # order_signal verified both orders, so order zero suffices on stable rows.
        actions = [{q["row"]: q["a"] > q["b"] for q in donor if q["order"] == 0}
                   for donor in pair]
        collapse = actions[0][j] == actions[1][j]
        split = any(actions[0][r] != actions[1][r] for r in range(4) if r != j)
    return dict(**base, stable_collapse=collapse, stable_other_split=split)


def select(signals, seed):
    """Cross the source of the direction quotas with the ranking inside each stratum."""
    rows = {s["id"]: s for s in signals}
    require(len(rows) == len(signals), "Duplicate acquisition candidate")
    shuffled = sorted(rows, key=lambda uid: ranking(seed, uid))
    by_collapse = sorted(shuffled, key=lambda uid: -int(rows[uid]["stable_collapse"]))
    k = min(BUDGET, len(shuffled))

    def matched(template, order):
        quota = Counter(rows[uid]["stratum"] for uid in template[:k])
        chosen = []
        for uid in order:
            key = rows[uid]["stratum"]
            if quota[key]:
                chosen.append(uid)
                quota[key] -= 1
        require(len(chosen) == k, "Unfilled quota")
        return sorted(chosen)

    return dict(collapse=sorted(by_collapse[:k]), random=sorted(shuffled[:k]),
                matched=matched(by_collapse, shuffled), within=matched(shuffled, by_collapse),
                flip=sorted(sorted(shuffled, key=lambda uid: -rows[uid]["flips"])[:k]))


def plan(pool_signals):
    return {model_id(pool, seed, method): selected
            for pool, signals in pool_signals.items() for seed in SEEDS
            for method, selected in select(signals, seed).items() if selected}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", *PHASES))
    mode = parser.parse_args().mode
    if mode == "prepare":
        previous.old_traces()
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
