"""Frozen inputs for the three source interventions and the complementary report test."""

import argparse
from itertools import product, permutations
import json

from experiments.relay_distillation.active_edit_panel import (
    OPS, ROOT, menus, old_traces, read, require, save_once,
)
from experiments.relay_distillation.edit_learning_panel import DEV, HERE as FIT
from experiments.relay_distillation.pilot_panel import MENUS, WORLDS
from experiments.relay_distillation.word_transfer_panel import PRIOR_PANEL, build, DISPLAY
from experiments.relay_distillation.word_transfer_score import qualify

BASE = "91a51feb3647cdd0163ceaf11daf0a3844c6257c"
HERE = ROOT / "provenance/role_sources_20261226"
PROTOCOL = HERE / "PROTOCOL.md"
MODIFIERS = ("red blue", "black white", "large small", "green yellow")
NOUNS = {
    "reed": "hammers flashlights satellites thermometers",
    "fern": "typewriters stopwatches radios projectors",
    "moss": "clipboards microscopes toasters doorbells",
    "pine": "keychains blenders tablets binoculars",
}
BLOCKS = tuple(NOUNS)
GAINS = ("copy", "four")
ORDERS = (0, 1)
MOVES = tuple(permutations(range(4), 2))
PAIRINGS = tuple(product(ORDERS, repeat=4))  # supply donor flip, order, visible donor flip, order
PROBES = ("rows", "opposite_rows", "bare")
CAP = 128


def previous_nouns():
    """Only the locked word-transfer family. No held-out blind challenge is read."""
    from experiments.relay_distillation import reciprocal_loss_panel as last
    matched, prior = last.matched, last.prior
    base, first, prev = prior.last.base, prior.last, prior.prev
    nouns = {a.split()[-1] for pair in MENUS for a in pair}
    for path in (DEV / "candidates.json", FIT / "candidates.json", PRIOR_PANEL):
        nouns.update(a.split()[-1] for case in read(path)["cases"] for a in case["options"])
    for study in (base, first.prior, first.reciprocal, first.previous.archived, first.previous,
                  first, prev.prev.prev, prev.prev, prev, prior, matched, last):
        for key in study.BLOCKS:
            panel = read(study.HERE / key / "candidates.json")
            nouns.update(a.split()[-1] for pair in panel["menus"] for a in pair)
    return nouns


def candidates():
    seen = previous_nouns()
    banks = {}
    for bank, words in NOUNS.items():
        new = words.split()
        require(len(set(new)) == 4 and not seen.intersection(new), f"Overlap in {bank}")
        seen.update(new)
        options = menus([f"{adj} {word}" for adj, word in zip(MODIFIERS, new, strict=True)])
        banks[bank] = json.loads(json.dumps(build(options, OPS)))
    return banks


def tables(bank):
    """Key a complete four-way crossing by absolute clause order and donor."""
    grouped = {}
    for case in bank["cases"]:
        key = case["clause"], case["donor"]
        table = grouped.setdefault(case["table"], {})
        require(key not in table, case["id"])
        table[key] = case
    require(len(grouped) == 24 and all(set(t) == set(product(ORDERS, repeat=2))
                                      for t in grouped.values()), "Unbalanced crossing")
    return grouped


def rows_only(case, opposite=False):
    return "\n".join(f"{case['options'][case['rows'][k] ^ int(opposite)]} applies at {WORLDS[k]}."
                     for k in DISPLAY)


def request(options, roles=False):
    """No row assignment, role, edit or question in the writing request."""
    lines = [f"[NAME] applies at {WORLDS[k]}." for k in DISPLAY]
    if roles:
        lines.extend(("[NAME] is the default.", "[NAME] is the alternative."))
    count = "six" if roles else "four"
    return (f"Use the stored policy to fill this report. The two action names are {options[0]} "
            f"and {options[1]}. Replace each [NAME] with one exact action name. "
            f"Output only the {count} completed lines.\n" + "\n".join(lines))


def locked_ledger(bank, *, write=False):
    path = HERE / bank
    ledger = qualify(ROOT, path / "qualification", OPS, path, protocol=PROTOCOL)
    target = path / "qualified.json"
    if write:
        save_once(target, ledger)
    require(read(target) == ledger, f"Changed support at {bank}")
    return ledger


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "qualify"))
    stage = parser.parse_args().stage
    require(old_traces()["layerwise"][3]["step"] == 4, "Wrong gains")
    for block, panel in candidates().items():
        destination = HERE / block / "candidates.json"
        if stage == "prepare":
            save_once(destination, panel)
        require(panel == read(destination), "Bad panel")
        print(block, len(tables(panel)), "tables", len(panel["cases"]), "sources")
        if stage == "qualify":
            print(locked_ledger(block, write=True)["coverage"]["overall"])


if __name__ == "__main__":
    main()
