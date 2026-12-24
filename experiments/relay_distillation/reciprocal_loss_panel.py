"""Fixed, disjoint transfer panels and the separate, previously observed return cases."""

import argparse
from csv import DictReader
from functools import lru_cache
import json

from experiments.relay_distillation import within_evidence, within_panel as matched
from experiments.relay_distillation.active_edit_panel import (
    OPS, ROOT, file_hash, identify, menus, read, require, save_once,
)
from experiments.relay_distillation.word_transfer_panel import PRIOR_PANEL, build

BASE = "db25a90bf0bad6852a8802b2b4a9ff35e603febd"
HERE = ROOT / "provenance/reciprocal_loss_20261224"
PROTOCOL = HERE / "PROTOCOL.md"
ACQUISITION, prior = matched.ACQUISITION, matched.prior
NOUNS = {
    "cove": (
        "schooners cellos shrines banisters",
        "stoats sprigs washbasins pomelos",
        "doughnuts albums visors linings",
        "breeches catches squash bazaars",
        "wildflowers gaiters daggers chicks",
        "armadillos stairwells diggers dustpans",
        "tugboats keyboards inns workbenches",
        "albatrosses ties paperweights mangos",
        "macaroons handbooks bows screens",
        "culottes faucets roots villages",
        "blooms collars diadems cattle",
        "wombats entrances wheelchairs sieves",
    ),
    "reef": (
        "freighters ukuleles theatres partitions",
        "cubs brushstrokes caddies jackfruits",
        "cupcakes dictionaries bandannas souvenirs",
        "tops tines herbs bakeries",
        "lupines watchcaps swords ducklings",
        "meerkats pathways buggies colanders",
        "sidecars zithers monasteries columns",
        "quails tresses magnifiers durians",
        "tortes anthologies sunhats tarps",
        "nightdresses spouts marrows eateries",
        "gladiolas headwraps sceptres goslings",
        "ocelots alleyways convertibles sifters",
    ),
}
BLOCKS = {f"{bank}{k}": tuple(f"{adj} {noun}" for adj, noun in
                               zip(prior.last.prior.MODIFIERS[(k-1) % 6], words.split(), strict=True))
          for bank, columns in NOUNS.items() for k, words in enumerate(columns, 1)}
NEW = tuple(f"{p}{k}" for p in ("cove", "reef") for k in range(1, 13))
TRAIN = ("uniform", "paired")
MEASURE = {"cove": NEW[:12], "reef": NEW[12:], "legacy": matched.TEST}
STAGES = (*TRAIN, "qualify", *MEASURE)
METADATA = matched.HERE / "roundtrip_pairs.csv"


@lru_cache(maxsize=1)
def candidates():
    base = prior.last.base
    nouns = {a.split()[-1] for pair in base.MENUS for a in pair}
    for path in (base.DEV / "candidates.json", base.OLD / "candidates.json", PRIOR_PANEL):
        nouns.update(a.split()[-1] for c in read(path)["cases"] for a in c["options"])
    last, prev = prior.last, prior.prev
    for study in (base, last.prior, last.reciprocal, last.previous.archived, last.previous, last,
                  prev.prev.prev, prev.prev, prev, prior, matched):
        nouns.update(a.split()[-1] for bank in study.candidates().values() for group in bank["menus"] for a in group)
    require(tuple(BLOCKS) == NEW and len(BLOCKS) == 24, "Unexpected partition")
    panels = {}
    for block, triples in BLOCKS.items():
        labels = menus(triples)
        new = {a.split()[-1] for pair in labels for a in pair}
        require(len(new) == 4 and not nouns & new, f"Noun reused in {block}: {nouns & new}")
        nouns.update(new)
        panels[block] = json.loads(json.dumps(build(labels, OPS)))
    return panels


def specifications():
    batches = within_evidence.selection()
    require(len(batches) == 24 and len(set(map(tuple, batches.values()))) == 24, "Candidate count")
    for group in batches.values():
        require(group == sorted(set(group)) and len(group) == 12, "Unique ordered IDs")
        for uid in group:
            key, a, b = uid.rsplit(":", 2)
            require(a != b and f"{key}:{b}:{a}" in group, "No reciprocal partner")
    return dict(base=BASE, source_sha256=file_hash(matched.HERE / "selection.json"), fits=batches)


def legacy_cases():
    """This known subset never supplies training inputs or a decision rule."""
    with METADATA.open(newline="") as f:
        rows = [row for row in DictReader(f) if row["late6"] == "1" and row["pair"] == "1-3"
                and row["outcome"] == "reverse_only"]
    links = [dict(model=f"{r['side']}_{r['seed']}_uniform", before=r["passed_at_two"],
                  reverse=r["missed_at_two"]) for r in rows]
    require(len(links) == len({(x["model"], x["before"]) for x in links}) == 107 and
            len({x["before"] for x in links}) == 16 and
            all(x["before"].endswith(":set3:set1") and
                x["reverse"] == x["before"][:-9]+"set1:set3" for x in links), "Changed legacy cohort")
    return dict(source_sha256=file_hash(METADATA), pairs=links)


@lru_cache(maxsize=1)
def legacy_ids():
    cohort = legacy_cases()
    require(cohort == read(HERE / "legacy_cases.json"), "Changed retrospective lock")
    return {x[k] for x in cohort["pairs"] for k in ("before", "reverse")}


def load_block(block, locked=True):
    require(block in BLOCKS, "Unknown block")
    root = HERE / block
    bank = read(root / "candidates.json")
    require(bank == candidates()[block], block)
    base = prior.last.base
    ledger = base.qualify(ROOT, root / "qualification", OPS, root, protocol=PROTOCOL)
    if locked:
        require(ledger == read(root / "qualified.json"), f"Eligibility differs for {block}")
    cases = base.indexed(bank["cases"])
    records = base.indexed(base.rows(root / "qualification/records.jsonl.gz"))
    cells = {(k, op): c for k, row in records.items() for op, c in row["cells"].items()}
    return ledger, cases, cells


def collect(blocks):
    if blocks == ACQUISITION:
        return matched.collect(blocks)
    units, cases, cells = [], {}, {}
    for block in blocks:
        if block in matched.TEST:
            ledger, extra, answers = matched.load_block(block)
            part = [u for u in ledger["units"] if identify(u) in legacy_ids()]
        else:
            ledger, extra, answers = load_block(block)
            part = ledger["units"]
        require(not (cases.keys() & extra.keys()), "Overlapping blocks")
        cases.update(extra)
        cells.update(answers)
        units.extend(part)
    if tuple(blocks) == matched.TEST:
        require({identify(u) for u in units} == legacy_ids() and len(units) == 32, "Legacy coverage")
    return units, cases, cells


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("prepare", "qualify"))
    if cli.parse_args().action == "prepare":
        save_once(HERE / "selection.json", specifications())
        save_once(HERE / "legacy_cases.json", legacy_cases())
        for block, bank in candidates().items():
            save_once(HERE / block / "candidates.json", bank)
        print("new blocks", len(candidates()), "legacy directions", len(collect(matched.TEST)[0]))
    else:
        for block in NEW:
            ledger, _, _ = load_block(block, locked=False)
            save_once(HERE / block / "qualified.json", ledger)
            print(block, ledger["coverage"]["overall"])
