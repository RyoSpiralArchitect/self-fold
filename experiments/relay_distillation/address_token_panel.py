"""Select the two-ended successful edit comparisons before changing address-token caches."""

import argparse
from collections import Counter
import json
from pathlib import Path

from experiments.relay_distillation.cross_donor_score import require
from experiments.relay_distillation.cut_timing_score import file_hash, read
from experiments.relay_distillation.edit_tail_score import PREVIOUS, STUDY, score_files
from experiments.relay_distillation.pilot_panel import OPERATIONS, WORLDS

ROOT = Path(__file__).resolve().parents[2]
INPUTS = {
    "panel.json": "2d395423baed5392575279a4ae17f4aeb0702b884543ea6a4d33cefadc3b4f07",
    "result.json": "9a6aed5bb21e3dbeaa6a69fa3dad4430902cf925851db89965c0723f88cd358d",
    "native/records.jsonl.gz": "5b113cdbef927a3472be75ffcdcb48cd97dd06257c81dd4a4655a3874f614b3c",
    "native/runtime.json": "8388eab582fbbc6953deee5638d97fbec5ca318d048a30bc1eb676c3b546c9d3",
}
POSITIONS = (4, 6)
ARMS = ("sham", "tail8", "address2", "address2_tail8")


def build(root):
    prior = root / STUDY
    require(all(file_hash(prior / name) == h for name, h in INPUTS.items()), "Previous study changed")
    scored = read(prior / "result.json")
    require(score_files(root) == scored, "Historical tail-exchange scores did not replay")
    panel = read(prior / "panel.json")
    token_ids = read(prior / "native/runtime.json")["edit_token_ids"]
    labels = [f"set{i}" for i in range(len(WORLDS))]
    require(all(WORLDS[i] in OPERATIONS[op] for i, op in enumerate(labels)), "Unexpected edit commands")
    require(all(len(token_ids[op]) == 22 for op in labels), "Unexpected edit token count")
    variable_positions = [i for i, column in enumerate(zip(*(token_ids[op] for op in labels), strict=True))
                          if len(set(column)) > 1]
    require(variable_positions == list(POSITIONS), "Unexpected locations differ between instructions")
    ids_by_word = []
    for axis, position in enumerate(POSITIONS):
        words = {}
        for op, world in zip(labels, WORLDS, strict=True):
            word = world.split("/")[axis]
            observed = token_ids[op][position]
            require(words.setdefault(word, observed) == observed, "Address token is context dependent")
        require(set(words) == {"ON", "OFF"} and len(set(words.values())) == 2, "Missing polarity contrast")
        ids_by_word.append(words)

    anchors = read(root / PREVIOUS / "result.json")["units"]
    good = {(tuple(u["donor_ids"]), u["menu_order"], u["op"]) for u in anchors
            if u["category"] == "edit_default" and u["retained"]}
    units = []
    for u in panel["units"]:
        pair = tuple(u["donor_ids"]), u["menu_order"]
        eligible = all((*pair, u[op]) in good for op in ("recipient_op", "source_op"))
        require(eligible == (u["recipient_qualified"] and u["source_qualified"]), "Qualification drift")
        if eligible:
            i, j = labels.index(u["recipient_op"]), labels.index(u["source_op"])
            changes = [a != b for a, b in zip(WORLDS[i].split("/"), WORLDS[j].split("/"), strict=True)]
            changed = {(True, False): "first", (False, True): "second", (True, True): "both"}[tuple(changes)]
            units.append(dict(**u, switch_change=changed))
    require(Counter(u["switch_change"] for u in units) == {"first": 8, "second": 6, "both": 2},
            "Wrong doubly-qualified directed comparisons")
    case_keys = {(rid, u["menu_order"]) for u in units for rid in u["donor_ids"]}
    cases = [c for c in panel["cases"] if (c["id"], c["menu_order"]) in case_keys]
    lookup = {(c["id"], c["menu_order"]): c for c in cases}
    geometry = []
    for g in panel["geometry"]:
        key = g["id"], g["menu_order"]
        if key in lookup:
            c = lookup[key]
            indices = [c["initial_physical"] + k for k in POSITIONS]
            require(c["initial_next_position"] == 392 and g["next_position"] == 414
                    and g["rotary_tail_start"] == 406 and g["physical_width"] == c["initial_physical"] + 22
                    and g["physical_tail_start"] == c["initial_physical"] + 14, "Mismatched archived geometry")
            geometry.append(dict(**g, physical_address_positions=indices))
    unique = {(u["table"], tuple(lookup[rid, u["menu_order"]]["text"] for rid in u["donor_ids"]),
               u["recipient_op"], u["source_op"]) for u in units}
    require(len(cases) == len(case_keys) == len(geometry) == len(unique) == 12, "Wrong 16-exchange panel")
    return dict(inputs_sha256={str(STUDY / n): h for n, h in INPUTS.items()}, arms=ARMS,
                address_relative_positions=POSITIONS, absolute_address_positions=[396, 398],
                address_token_ids_by_axis=ids_by_word, cases=cases, geometry=geometry, units=units)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    print(json.dumps(build(cli.parse_args().root), indent=2, sort_keys=True, allow_nan=False))
