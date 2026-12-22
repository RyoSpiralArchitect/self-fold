"""New nouns and paired draws to isolate the timing of a single inspection."""

import argparse
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
import json

from experiments.relay_distillation import eight_panel as prev
from experiments.relay_distillation import row_priority_panel as last
from experiments.relay_distillation.active_edit_panel import (
    BUDGET, OPS, ROOT, menus, model_id, read, require, save_once,
)
from experiments.relay_distillation.word_transfer_panel import PRIOR_PANEL, build

from provenance.reciprocal_selection_20261218.double_priority import identity

HERE = ROOT / "provenance/inspection_timing_20261222"
PROTOCOL = HERE / "PROTOCOL.md"
SEEDS = tuple(range(121711, 121723))
NOUNS = {
    "cedar": (
        "sailplanes saxhorns arenas bedsteads",
        "puffins tethers carboys courgettes",
        "flatbreads binders washcloths drapes",
        "polos winches peapods restaurants",
        "chrysanthemums comforters links mules",
        "bison driveways surfboards tripods",
    ),
    "birch": (
        "trolleybuses clarions colleges dressers",
        "vultures tassels growlers kiwis",
        "dumplings baguettes purses handkerchiefs",
        "tracksuits housings artichokes apartments",
        "hollyhocks slacks bezels puppies",
        "beavers highways jetboats crutches",
    ),
    "brook": (
        "shuttles mouthpieces forts bookshelves",
        "condors stirrups cruets gourds",
        "ottomans mattresses parasols wipes",
        "jerkins shims pomegranates cinemas",
        "freesias pants heirlooms tapirs",
        "sloths passageways snowboards staplers",
        "trailers kazoos townhouses bedframes",
        "cockatoos bridles demijohns eggplants",
        "pavers yarns bibs filters",
        "camisoles shafts curries airports",
        "gladioli mufflers ingots calves",
        "koalas valleys paddleboards corkscrews",
    ),
    "field": (
        "motorbikes metronomes palaces cubbies",
        "rooks laces shakers parsnips",
        "doormats markers goggles runners",
        "frocks nozzles salads galleries",
        "hibiscuses petticoats crucifixes yaks",
        "camels roadways jets ladles",
        "taxicabs tuners courthouses handrails",
        "terns haircuts coolers sprouts",
        "chocolates ledgers trunks patches",
        "bowties castings scallions boutiques",
        "blossoms pyjamas talismans minks",
        "kangaroos channels windsurfers strainers",
    ),
}
BLOCKS = {f"{bank}{k}": tuple(f"{adj} {noun}" for adj, noun in
                               zip(last.prior.MODIFIERS[(k-1) % 6], words.split(), strict=True))
          for bank, columns in NOUNS.items() for k, words in enumerate(columns, 1)}
POOLS = {p: tuple(f"{p}{i}" for i in range(1, 7)) for p in ("cedar", "birch")}
ACQUISITION = sum(POOLS.values(), ())
INSPECTION = tuple(f"brook{i}" for i in range(1, 13))
TEST = tuple(f"field{i}" for i in range(1, 13))
PANELS = {"intake": ACQUISITION, "inspect": INSPECTION, "test": TEST}
MEASURE = {"screen": ACQUISITION, "look1": INSPECTION, "look2": INSPECTION, "evaluate": TEST}
TRAIN = ("first", "second", "spend", "finish")
STAGES = ("intake", "screen", "first", "inspect", "look1", "second", "look2", "spend", "finish", "test", "evaluate")


def fit_id(pool, seed):
    return model_id(pool, seed, "uniform")


@lru_cache(maxsize=1)
def candidates():
    base = last.base
    nouns = {a.split()[-1] for pair in base.MENUS for a in pair}
    for path in (base.DEV / "candidates.json", base.OLD / "candidates.json", PRIOR_PANEL):
        nouns.update(a.split()[-1] for c in read(path)["cases"] for a in c["options"])
    for study in (base, last.prior, last.reciprocal, last.previous.archived, last.previous, last,
                  prev.prev.prev, prev.prev, prev):
        nouns.update(a.split()[-1] for bank in study.candidates().values() for group in bank["menus"] for a in group)
    require(tuple(BLOCKS) == ACQUISITION + INSPECTION + TEST and len(BLOCKS) == 36, "Unexpected partition")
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
    """Same priority-matched sampling as the earlier trial, now with twelve hash orders."""
    require(set(signals) == set(POOLS), "Incomplete acquisition pools")
    draws, fits = {}, {}
    for pool, data in signals.items():
        priorities = {r["id"]: r["priority"] for r in data}
        groups = last.reciprocal.pairs(data)
        options = [(a, b) for a, b in combinations(sorted(groups), 2)
                   if groups[a]["stratum"] == groups[b]["stratum"]
                   and layouts[a.split(":")[0]] == layouts[b.split(":")[0]]
                   and identity(a)[0] != identity(b)[0]
                   and any(priorities[x] != priorities[y] for x, y in
                           zip(groups[a]["ids"], groups[b]["ids"], strict=True))]
        for seed in SEEDS:
            order = sorted(options, key=lambda x: sha256(f"{seed}/risk/{x[0]}/{x[1]}".encode()).digest())
            chosen = next((sample for sample in combinations(order, 3)
                           if len({identity(k)[0] for pair in sample for k in pair}) == 6), ())
            slots = [k for pair in chosen for k in pair]
            draws[f"{pool}_{seed}"] = dict(pool=pool, seed=seed, options=len(options), slots=slots)
            if slots:
                ids = sorted(uid for item in slots for uid in groups[item]["ids"])
                require(len(ids) == len(set(ids)) == BUDGET, "Wrong batch size")
                fits[fit_id(pool, seed)] = ids
    return dict(draws=draws, fits=fits,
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
