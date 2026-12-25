"""Matched training draws from the sealed acquisition bank and two new 9B panels."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
import json

from experiments.relay_distillation import timing_panel as prior
from experiments.relay_distillation import timing_evidence as source
from experiments.relay_distillation.active_edit_panel import (
    BUDGET, OPS, ROOT, file_hash, menus, model_id, read, require, save_once,
)
from experiments.relay_distillation.word_transfer_panel import PRIOR_PANEL, build

HERE = ROOT / "provenance/within_pool_20261224"
PROTOCOL = HERE / "PROTOCOL.md"
ACQUISITION = prior.ACQUISITION
SEEDS = tuple(range(122401, 122413))
SIDES = ("left", "right")
# A and B have the same endpoints but complementary row assignments.
TYPES = {"A": (3, "1/set1/set3"), "B": (12, "1/set1/set3"), "C": (12, "1/set2/set3")}
TEMPLATES = {
    "cedar": ("AAB", "ABB", "AAC", "ABC", "BBC", "ABC"),
    "birch": ("AAB", "ABB", "BBB", "AAB", "ABB", "BBB"),
}
PLAN = dict(zip(SEEDS, ((p, t) for p, ts in TEMPLATES.items() for t in ts), strict=True))
NOUNS = {
    "glen": (
        "gondolas lyres annexes sideboards",
        "jackdaws whips dishes leeks",
        "tortillas manuals kneepads placards",
        "pinafores grids jams terminals",
        "lupins stoles coronets buffaloes",
        "chinchillas canyons skiffs scalpels",
        "pickups batons estates wardrobes",
        "sparrows drawstrings ashtrays chilis",
        "pies textbooks trainers sachets",
        "waistbands latches dips lodges",
        "foxgloves neckerchiefs candlesticks piglets",
        "walruses railways cruisers scoops",
    ),
    "vale": (
        "trawlers lutes abbeys cabinets",
        "wrens fringes glasses shoots",
        "loaves hardbacks bathers totes",
        "singlets prongs soups arcades",
        "bouquets garters teaspoons foals",
        "boars streams campers graters",
        "sleighs fiddles villas podiums",
        "pheasants plumes ampules pawpaws",
        "potholders workbooks outfits brochures",
        "bodices couplers oranges taverns",
        "delphiniums capris doubloons sheepdogs",
        "deer inlets mopeds whisks",
    ),
}
BLOCKS = {f"{bank}{k}": tuple(f"{adj} {noun}" for adj, noun in
                               zip(prior.last.prior.MODIFIERS[(k-1) % 6], words.split(), strict=True))
          for bank, columns in NOUNS.items() for k, words in enumerate(columns, 1)}
INSPECTION = tuple(f"glen{i}" for i in range(1, 13))
TEST = tuple(f"vale{i}" for i in range(1, 13))
PANELS = {"inspect": INSPECTION, "test": TEST}
MEASURE = {"look1": INSPECTION, "look2": INSPECTION, "evaluate": TEST}
TRAIN = ("first", "second", "spend", "finish")
STAGES = ("first", "inspect", "look1", "second", "look2", "spend", "finish", "test", "evaluate")


def fit_id(side, seed):
    return model_id(side, seed, "uniform")


@lru_cache(maxsize=1)
def candidates():
    base = prior.last.base
    nouns = {a.split()[-1] for pair in base.MENUS for a in pair}
    for path in (base.DEV / "candidates.json", base.OLD / "candidates.json", PRIOR_PANEL):
        nouns.update(a.split()[-1] for c in read(path)["cases"] for a in c["options"])
    last, prev = prior.last, prior.prev
    for study in (base, last.prior, last.reciprocal, last.previous.archived, last.previous, last,
                  prev.prev.prev, prev.prev, prev, prior):
        nouns.update(a.split()[-1] for bank in study.candidates().values() for group in bank["menus"] for a in group)
    require(tuple(BLOCKS) == INSPECTION + TEST and len(BLOCKS) == 24, "Unexpected partition")
    panels = {}
    for block, triples in BLOCKS.items():
        labels = menus(triples)
        new = {a.split()[-1] for pair in labels for a in pair}
        require(len(new) == 4 and not nouns & new, f"Noun reused in {block}: {nouns & new}")
        nouns.update(new)
        panels[block] = json.loads(json.dumps(build(labels, OPS)))
    return panels


def load_block(block, locked=True):
    require(block in BLOCKS, "Unknown block")
    path = HERE / block
    bank = read(path / "candidates.json")
    require(bank == candidates()[block], f"Unregistered panel {block}")
    ledger = prior.last.base.qualify(ROOT, path / "qualification", OPS, path, protocol=PROTOCOL)
    if locked:
        require(ledger == read(path / "qualified.json"), f"Eligibility differs for {block}")
    cases = prior.last.base.indexed(bank["cases"])
    records = prior.last.base.indexed(prior.last.base.rows(path / "qualification/records.jsonl.gz"))
    cells = {(k, op): c for k, row in records.items() for op, c in row["cells"].items()}
    return ledger, cases, cells


def collect(blocks):
    if blocks == ACQUISITION:
        return prior.collect(blocks)
    units, cases, cells = [], {}, {}
    for block in blocks:
        ledger, extra, answers = load_block(block)
        require(not (cases.keys() & extra.keys()), "Overlapping blocks")
        cases.update(extra)
        cells.update(answers)
        units.extend(ledger["units"])
    return units, cases, cells



def rank(seed, name):
    return sha256(f"matched-v1/{seed}/{name}".encode("ascii")).digest()


def options_for(signals, cases):
    """Match two reciprocal edits with different protected-row priorities."""
    groups = prior.last.reciprocal.pairs(signals)
    flags = {s["id"]: s["priority"] for s in signals}
    matches = defaultdict(list)
    for a, b in combinations(sorted(groups), 2):
        ca, cb = (cases[k.split(":")[0]] for k in (a, b))
        if (ca["menu"] == cb["menu"] or ca["mask"] != cb["mask"] or
                groups[a]["stratum"] != groups[b]["stratum"]):
            continue
        if any(flags[x] != flags[y] for x, y in zip(groups[a]["ids"], groups[b]["ids"], strict=True)):
            matches[ca["mask"], groups[a]["stratum"]].append((a, b))
    return groups, matches


def pack(seed, template, matches, menus):
    """First complete pair of batches in seeded order. Each column uses four distinct heads."""
    schedule = [TYPES[t] for t in template for _ in SIDES]
    orders = [sorted(matches[st], key=lambda ab: rank(seed, f"slot/{k}/{ab[0]}/{ab[1]}"))
              for k, st in enumerate(schedule)]
    names = {ab: frozenset((menus[ab[0]], menus[ab[1]])) for seq in orders for ab in seq}

    @lru_cache(maxsize=None)
    def visit(k, used):
        if k == len(schedule):
            return ()
        for ab in orders[k]:
            if len(names[ab]) != 2 or not used.isdisjoint(names[ab]):
                continue
            more = visit(k+1, used | names[ab])
            if more is not None:
                return (ab, *more)
        return None

    blocks = visit(0, frozenset())
    require(blocks is not None, f"No disjoint packing for {seed}")
    flip = rank(seed, "side")[0] & 1
    return {side: [key for ab in blocks[(i ^ flip)::2] for key in ab] for i, side in enumerate(SIDES)}


def verify_draw(template, slots, groups, cases):
    require(set(slots) == set(SIDES), "Two sides required")
    expected = Counter(TYPES[t] for t in template for _ in range(2))
    names = set()
    for keys in slots.values():
        observed = Counter()
        for k in keys:
            case = cases[k.split(":")[0]]
            require(case["menu"] not in names, "Reused noun within draw")
            names.add(case["menu"])
            observed[case["mask"], groups[k]["stratum"]] += 1
        require(observed == expected, "Joint layout and ordered exposure mismatch")
    require(len(names) == 12, "Expected twelve different noun heads")


@lru_cache(maxsize=1)
def build_selection():
    # Re-derive priority signals and check all parent receipts, never open fitted answers.
    previous = source.selection()
    bank = read(prior.HERE / "selection.json")
    draws, fits = {}, {}
    for pool, blocks in prior.POOLS.items():
        cases = {c["id"]: c for block in blocks for c in read(prior.HERE / block / "candidates.json")["cases"]}
        groups, matches = options_for(bank["signals"][pool], cases)
        menus_by_pair = {k: cases[k.split(":")[0]]["menu"] for k in groups}
        for seed, (owner, template) in PLAN.items():
            if owner != pool:
                continue
            slots = pack(seed, template, matches, menus_by_pair)
            verify_draw(template, slots, groups, cases)
            draws[str(seed)] = dict(pool=pool, template=template, slots=slots)
            for side, keys in slots.items():
                ids = sorted(uid for item in keys for uid in groups[item]["ids"])
                require(len(ids) == len(set(ids)) == BUDGET, "Wrong batch size")
                fits[fit_id(side, seed)] = ids
    require(set(fits) == {fit_id(p, s) for p in SIDES for s in SEEDS}, "Incomplete panel")
    unique = {tuple(v) for v in fits.values()}
    require(len(unique) == len(fits) and unique.isdisjoint(map(tuple, previous.values())), "Duplicate batch")
    return dict(parent_sha256=file_hash(prior.HERE / "selection.json"),
                screen_sha256=file_hash(prior.HERE / "screen/closed.json"), draws=draws, fits=fits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", *PANELS))
    stage = parser.parse_args().stage
    if stage == "prepare":
        save_once(HERE / "selection.json", build_selection())
        for block, bank in candidates().items():
            save_once(HERE / block / "candidates.json", bank)
        print(len(BLOCKS), "blocks", sum(len(b["cases"]) for b in candidates().values()), "reports")
    else:
        for block in PANELS[stage]:
            ledger, _, _ = load_block(block, locked=False)
            save_once(HERE / block / "qualified.json", ledger)
            print(block, ledger["coverage"]["overall"])


if __name__ == "__main__":
    main()
