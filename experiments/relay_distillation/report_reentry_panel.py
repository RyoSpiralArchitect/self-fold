"""Seal the development fork identities for a generated vs supplied report comparison."""

import argparse
import gzip
from hashlib import sha256
from itertools import permutations, product
import json
import math
import re
from pathlib import Path

from experiments.relay_distillation.pilot_panel import OPERATIONS, WORLDS, gold, render, tables

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "provenance/row_order_20261204/predictions.jsonl.gz"
FITTED = ROOT / "provenance/front_pair_20261204/predictions.jsonl.gz"
BASE_SHA = "cd6c2e7298ba8e55aecb680c4ce8bd9323ca2a9da249f42a5e0b4442589632da"
FITTED_SHA = "9214e9b27dd20d7a4ab504344c5f19f8d74a76e8965b388849ba244b1f8bcb1d"


def paired_orders(rows):
    first = next(perm for perm in permutations(range(4)) if [rows[i] for i in perm[:2]] == [0, 1])
    a, b, c, d = first
    return first, (b, a, c, d)


def report_requests(faithful, options):
    substitution = re.compile("|".join(map(re.escape, options)))
    skeleton, substitutions = substitution.subn("[NAME]", faithful)
    if substitutions != 6 or skeleton.count("[NAME]") != 6 or len(skeleton.splitlines()) != 7:
        raise ValueError("Expected a seven-line report with six missing names")
    requests = [
        f"Use the stored policy to fill this report. The two action names are {a} and {b}. "
        "Replace each [NAME] with one exact action name. Output only the seven completed lines.\n"
        + skeleton
        for a, b in (options, options[::-1])
    ]
    return skeleton, requests


def conditions():
    """Select all coordinates from table contents before opening score archives."""
    for table in tables("train"):
        menu = table["menu"]
        ops = tuple(f"set{i}" for i in range(4))
        for display, order in enumerate(paired_orders(table["rows"])):
            for clause, donor in product(range(2), repeat=2):
                source_form = f"source_train{1+menu%2}"
                faithful_form = f"faithful_train{1+menu%2}"
                faithful = render(table, faithful_form, donor, clause, order)
                skeleton, requests = report_requests(faithful, table["options"])
                expected = {op: [gold(table, donor, op, q, o) for q, o in product(range(4), range(2))]
                            for op in ops}
                after = {op: [donor if q == i else val for q, val in enumerate(table["rows"])]
                         for i, op in enumerate(ops)}
                yield dict(id=f"{table['id']}-p{display}-c{clause}-d{donor}", table=table["id"], menu=menu,
                           options=table["options"], rows=table["rows"], donor=donor, clause=clause,
                           display=display, permutation=list(order), edits={op: OPERATIONS[op] for op in ops},
                           worlds=list(WORLDS), edited_rows=after, expected_ab=expected, skeleton=skeleton,
                           requests=requests, request_sha256=[sha256(p.encode()).hexdigest() for p in requests],
                           source_form=source_form, faithful_form=faithful_form,
                           source_text=render(table, source_form, donor, clause, order), faithful_text=faithful)


def sign(score):
    if not math.isfinite(score):
        raise ValueError("Nonfinite archived readout margin")
    return (score > 0) - (score < 0)


def collect_anchors(cases):
    keys = {}
    for case in cases:
        for kind, stage in product(("source", "faithful"), ("pre", *case["edits"])):
            key = (case["table"], case[kind+"_form"], case["donor"], case["clause"],
                   tuple(case["permutation"]), stage)
            if key in keys:
                raise ValueError("Panel reused a state")
            keys[key] = (case, kind, stage)
    if sha256(BASE.read_bytes()).hexdigest() != BASE_SHA or sha256(FITTED.read_bytes()).hexdigest() != FITTED_SHA:
        raise ValueError("Archived readout predictions changed")
    with gzip.open(BASE, "rt") as baseline, gzip.open(FITTED, "rt") as fitted:
        for line, newer in zip(baseline, fitted, strict=True):
            old = json.loads(line)
            key = (old["table"], old["form"], old["donor"], old["clause"], tuple(old["permutation"]), old["op"])
            if key not in keys:
                continue
            case, kind, stage = keys.pop(key)
            r = json.loads(newer)
            if any(r[k] != old[k] for k in ("state_sha256", "menu", "index")):
                raise ValueError("Model state identity differs across archived readouts")
            if (old["physical"] != 8 or sha256(case[kind+"_text"].encode()).hexdigest() != old["text_sha256"]):
                raise ValueError("Text or relay width differs from archived state")
            case[kind+"_sha256"] = old["text_sha256"]
            if stage == "pre":
                case[kind+"_state_sha256"] = old["state_sha256"]
            else:
                case.setdefault(kind+"_post_sha256", {})[stage] = old["state_sha256"]
            case[kind+"_"+stage+"_next_position"] = old["next_position"]
            target = 2 * case["donor"] - 1
            role = sign(old["last_default"])
            factor = {name: sign(r[name][0]) * role == target for name in ("front", "random")}
            case.setdefault("archived_readout", {})[kind+"_"+stage] = dict(
                native_state_index=old["index"], role_correct=role == 2*case["clause"]-1,
                direct_correct=sign(old["direct"]) == target,
                old_composed_correct=sign(old["last_name"]) * role == target,
                front_draw0_composed_correct=factor["front"], random_draw0_composed_correct=factor["random"])
    if keys:
        raise ValueError("Selected states missing from the closed archives")


def panel():
    cases = list(conditions())
    if len({c["id"] for c in cases}) != 128 or len({c["table"] for c in cases}) != 16:
        raise ValueError("Unbalanced panel")
    for a, b in zip(cases[::2], cases[1::2], strict=True):
        if a["requests"] != b["requests"] or a["donor"] == b["donor"] or a["rows"] != b["rows"]:
            raise ValueError("Writer request changed with hidden donor role")
    collect_anchors(cases)
    return dict(cases=cases, panel="full 16 earlier fitting tables with complementary-table external readouts",
                original_prediction_sha256=BASE_SHA, four_display_prediction_sha256=FITTED_SHA,
                archived_readout_draw=0, independent_final_opened=False,
                expected_ab_order="canonical row 0..3, then answer order 0,1 inside row")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = (json.dumps(panel(), ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()
    if args.output.exists() and args.output.read_bytes() != data:
        raise ValueError("Existing manifest differs")
    if not args.output.exists():
        args.output.write_bytes(data)
    print(sha256(data).hexdigest())


if __name__ == "__main__":
    main()
