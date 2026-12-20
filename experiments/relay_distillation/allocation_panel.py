"""New nouns and three-way matched draws for the early-allocation comparison."""

import argparse
from functools import lru_cache
import json

from experiments.relay_distillation import row_priority_panel as last
from experiments.relay_distillation.active_edit_panel import (
    BUDGET, OPS, ROOT, menus, model_id, read, require, save_once,
)
from experiments.relay_distillation.word_transfer_panel import PRIOR_PANEL, build

HERE = ROOT / "provenance/early_allocation_20261221"
PROTOCOL = HERE / "PROTOCOL.md"
SEEDS = last.SEEDS
NOUNS = {
    "cedar": ("unicycles trombones gazebos catapults", "owls ponytails flacons mangroves",
              "pastries shoelaces toothbrushes pamphlets", "rainboots pistons nectarines depots",
              "lilacs kimonos sculptures beagles"),
    "birch": ("hovercraft clarinets greenhouses easels", "cranes braids vats spruces",
              "doorknobs bulbs snowshoes maps", "loafers ratchets peaches banks",
              "dandelions nightgowns figurines dachshunds"),
    "pine": ("snowmobiles banjos lighthouses seesaws", "egrets mustaches urns willows",
             "puddings wicks handbags menus", "clothes turbines apricots offices",
             "bluebells caftans neckbands chihuahuas"),
    "brook": ("locomotives tambourines observatories turnstiles", "flamingos beards tanks oaks",
              "placemats levers headphones calendars", "cleats axles blueberries hospitals",
              "sunflowers smocks candelabras cheetahs", "marmots avenues speedboats trowels"),
    "field": ("carriages accordions cathedrals scarecrows", "woodpeckers eyelashes cisterns cedars",
              "wreaths spindles briefcases handouts", "clogs switches pineapples stations",
              "daffodils kilts diamonds tigers", "ferrets canals dinghies scissors"),
}
BLOCKS = {f"{bank}{k}": tuple(f"{adj} {noun}" for adj, noun in
                               zip(last.prior.MODIFIERS[k-1], words.split(), strict=True))
          for bank, columns in NOUNS.items() for k, words in enumerate(columns, 1)}
POOLS = {p: tuple(f"{p}{i}" for i in range(1, 6)) for p in ("cedar", "birch", "pine")}
ACQUISITION = sum(POOLS.values(), ())
INSPECTION = tuple(f"brook{i}" for i in range(1, 7))
TEST = tuple(f"field{i}" for i in range(1, 7))
PANELS = {"intake": ACQUISITION, "inspect": INSPECTION, "test": TEST}
MEASURE = {"screen": ACQUISITION, "look1": INSPECTION, "look4": INSPECTION, "evaluate": TEST}
TRAIN = ("first", "spend", "finish")
STAGES = ("intake", "screen", "first", "inspect", "look1", "spend", "finish", "look4", "test", "evaluate")


def fit_id(pool, seed):
    return model_id(pool, seed, "uniform")


@lru_cache(maxsize=1)
def candidates():
    base = last.base
    nouns = {a.split()[-1] for pair in base.MENUS for a in pair}
    for path in (base.DEV / "candidates.json", base.OLD / "candidates.json", PRIOR_PANEL):
        nouns.update(a.split()[-1] for c in read(path)["cases"] for a in c["options"])
    for study in (base, last.prior, last.reciprocal, last.previous.archived, last.previous, last):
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
    """Reuse the previous priority-matched sampling exactly. Keep only the uniform dose."""
    all_arms = last.plan(signals, layouts)
    fits = {k: v for k, v in all_arms["fits"].items() if k.endswith("_uniform")}
    require(all(len(set(v)) == BUDGET for v in fits.values()), "Incomplete batch")
    return dict(draws=all_arms["draws"], fits=fits,
                eligible=set(fits) == {fit_id(p, s) for p in POOLS for s in SEEDS})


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
