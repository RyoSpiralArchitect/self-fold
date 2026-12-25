"""New nouns and three-way matched draws for the eight-update comparison."""

import argparse
from functools import lru_cache
import json

from experiments.relay_distillation import six_panel as prev
from experiments.relay_distillation import row_priority_panel as last
from experiments.relay_distillation.active_edit_panel import (
    OPS, ROOT, menus, model_id, read, require, save_once,
)
from experiments.relay_distillation.word_transfer_panel import PRIOR_PANEL, build

HERE = ROOT / "provenance/eight_updates_20261222"
PROTOCOL = HERE / "PROTOCOL.md"
SEEDS = last.SEEDS
NOUNS = {
    "cedar": (
        "motorboats cornets auditoriums bedposts",
        "swifts tusks saltcellars grapefruits",
        "hamburgers louvers duffels pennons",
        "windcheaters flywheels tomatillos storehouses",
        "fuchsias nightcaps nosepins pugs",
    ),
    "birch": (
        "monorails bugles amphitheaters turntables",
        "kestrels dreadlocks saltshakers plantains",
        "brownies chopsticks rollerblades backdrops",
        "jumpsuits couplings persimmons cafeterias",
        "lotuses bathmats signets schnauzers",
    ),
    "pine": (
        "limousines flugelhorns conservatories chests",
        "macaws fronds dispensers avocados",
        "buns headboards lunchboxes pinatas",
        "dungarees sprockets jalapenos lockers",
        "petals wristbands circlets greyhounds",
    ),
    "brook": (
        "sailboards mandolins playhouses barricades",
        "gannets plaits hourglasses citrons",
        "ravioli bristles briefs windsocks",
        "sundresses flanges radicchios libraries",
        "anemones sashes hairbands rams",
        "chipmunks sidewalks hydrofoils carabiners",
    ),
    "field": (
        "forklifts xylophones gyms bookcases",
        "hawks lanyards droppers zucchinis",
        "scones crayons toolboxes pompons",
        "nightshirts armatures capsicums laundromats",
        "snapdragons headscarves wristwatches bulls",
        "raccoons footpaths paddleboats screwdrivers",
    ),
}
BLOCKS = {f"{bank}{k}": tuple(f"{adj} {noun}" for adj, noun in
                               zip(last.prior.MODIFIERS[k-1], words.split(), strict=True))
          for bank, columns in NOUNS.items() for k, words in enumerate(columns, 1)}
POOLS = {p: tuple(f"{p}{i}" for i in range(1, 6)) for p in ("cedar", "birch", "pine")}
ACQUISITION = sum(POOLS.values(), ())
INSPECTION = tuple(f"brook{i}" for i in range(1, 7))
TEST = tuple(f"field{i}" for i in range(1, 7))
PANELS = {"intake": ACQUISITION, "inspect": INSPECTION, "test": TEST}
MEASURE = {"screen": ACQUISITION, "look1": INSPECTION, "evaluate": TEST}
TRAIN = ("first", "spend", "finish")
STAGES = ("intake", "screen", "first", "inspect", "look1", "spend", "finish", "test", "evaluate")


def fit_id(pool, seed):
    return model_id(pool, seed, "uniform")


@lru_cache(maxsize=1)
def candidates():
    base = last.base
    nouns = {a.split()[-1] for pair in base.MENUS for a in pair}
    for path in (base.DEV / "candidates.json", base.OLD / "candidates.json", PRIOR_PANEL):
        nouns.update(a.split()[-1] for c in read(path)["cases"] for a in c["options"])
    for study in (base, last.prior, last.reciprocal, last.previous.archived, last.previous, last, prev.prev, prev):
        nouns.update(a.split()[-1] for bank in study.candidates().values() for group in bank["menus"] for a in group)
    require(tuple(BLOCKS) == ACQUISITION + INSPECTION + TEST and len(BLOCKS) == 27, "Unexpected partition")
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
    ledger = last.base.qualify(ROOT, path / "qualification", OPS, path, protocol=PROTOCOL)
    if locked:
        require(ledger == read(path / "qualified.json"), f"Eligibility differs for {block}")
    cases = last.base.indexed(bank["cases"])
    records = last.base.indexed(last.base.rows(path / "qualification/records.jsonl.gz"))
    cells = {(k, op): c for k, row in records.items() for op, c in row["cells"].items()}
    return ledger, cases, cells


def collect(blocks):
    units, cases, cells = [], {}, {}
    for block in blocks:
        ledger, extra, answers = load_block(block)
        require(not (cases.keys() & extra.keys()), "Overlapping blocks")
        cases.update(extra)
        cells.update(answers)
        units.extend(ledger["units"])
    return units, cases, cells


def draw(signals, layouts):
    require(POOLS == prev.POOLS and SEEDS == prev.SEEDS, "Candidate coordinates changed")
    return prev.draw(signals, layouts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", *PANELS))
    stage = parser.parse_args().stage
    if stage == "prepare":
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
