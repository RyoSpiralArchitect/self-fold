"""Swap a same-donor edit's last eight KV positions at a fixed opposed-report query."""

import argparse
import gzip
import json
from pathlib import Path
import subprocess

import torch

from experiments.kv_midpoint_20261202.kv_host import FullSnapshot
from experiments.relay_distillation.cross_donor_native import capture, reports_and_pairs
from experiments.relay_distillation.expanded_analysis import digest, read, require
from experiments.relay_distillation.fit_evaluate import check_manifest, encoded, locked, write_atomic
from experiments.relay_distillation.pilot_panel import OPERATIONS, questions
from experiments.relay_distillation.report_cut_timing import append, measure, physical, restore_prefix, suffix
from experiments.relay_distillation.report_reentry_native import EDITS, open_endpoint
from experiments.relay_distillation.train import ROOT

CROSS = ROOT / "provenance/cross_donor_20261208"
CROSS_SHA = "f1d7c8b584b0212a75f9c18d071e5cca67260b1cddf9361dda7c6f48d8fe3075"
CROSS_RUNTIME_SHA = "ce5b2a430df60bd3dfb0c7c5364fd0363420e209c5df870b9a977b372e68d446"
CROSS_PANEL_SHA = "01f63fb8ddbfad6673e0eeb00ef8e9b5a70a3259b1cb5c0ff8ef29289a48bfa0"


def before_last_eight(state):
    layers = tuple(tuple(t[..., :-8, :] for t in layer) for layer in state.layers)
    return FullSnapshot(layers, state.next_pos - 8)


def edit_states(host, own, opposite, ids, old_zero, old_cross):
    """Compute four edits independently and reconstruct the four archived opposed-report boundaries."""
    require(physical(own) == physical(opposite) and own.next_pos == opposite.next_pos,
            "Opposed prefix must have identical physical and rotary dimensions")
    states, tails = {}, {}
    for op in EDITS:
        full = append(host, own, ids[op], own.next_pos, False)
        require(full.sha256() == old_zero["full"]["updated_sha256"][op], "Full edit cache differs")
        # Replace the report only. Its old last eight positions precede the instruction in full.
        edited_suffix = suffix(full, 8 + len(ids[op]))
        require(edited_suffix.sha256() == old_cross["suffix_sha256"][op], "Original edit suffix differs")
        state = restore_prefix(opposite, edited_suffix)
        require(state.sha256() == old_cross["routes"]["crossed"]["updated_sha256"][op],
                "Opposed-report native state differs")
        # The new tail must come from the matching edit of the *same* donor.
        tail = suffix(full, 8)
        require(tail.sha256() == old_zero["late8"]["updated_sha256"][op], "Final eight positions differ")
        states[op], tails[op] = state, tail
    require(len({(physical(s), s.next_pos) for s in states.values()}) == 1,
            "Native edit instructions give incompatible tail positions")
    return states, tails


def examine(host, case, own, opposite, ids, old_zero, old_cross):
    states, tails = edit_states(host, own, opposite, ids, old_zero, old_cross)
    head_sha = {op: before_last_eight(state).sha256() for op, state in states.items()}
    tail_sha = {op: tail.sha256() for op, tail in tails.items()}
    cells = {}
    qs = questions(case)
    for recipient, state in states.items():
        cells[recipient] = {}
        for source, tail in tails.items():
            require(physical(tail) == 8 and state.next_pos == tail.next_pos, "Unaligned edit tail")
            # restore_prefix checks exact K and V on both sides of the join in every layer.
            joined = restore_prefix(state, tail)
            require(physical(joined) == physical(state), "Tail exchange changed physical query width")
            checksum = joined.sha256()
            if recipient == source:
                require(checksum == old_cross["routes"]["crossed"]["updated_sha256"][recipient],
                        "Same-edit tail rejoin changed native state")
            cells[recipient][source] = dict(state_sha256=checksum, physical=physical(joined),
                                            next_position=joined.next_pos,
                                            judgments=measure(host, joined, case, recipient, qs))
    return dict(head_sha256=head_sha, tail_sha256=tail_sha, cells=cells)


def verify_record(row, rec, old_zero, old_cross, runtime_sha):
    require(all(row[k] == rec[k] for k in ("id", "partner_id", "menu_order", "text_sha256"))
            and row["runtime_sha256"] == runtime_sha, "Wrong report or native runtime")
    old = old_cross["routes"]["crossed"]
    require(set(row["head_sha256"]) == set(row["cells"]) == set(EDITS)
            and row["tail_sha256"] == old_zero["late8"]["updated_sha256"], "Incomplete edit hashes")
    for recipient, branches in row["cells"].items():
        require(set(branches) == set(EDITS), "Incomplete tail grid")
        sham = branches[recipient]
        historical = [q for q in old["judgments"] if q["op"] == recipient]
        require(len(historical) == 8 and sham["judgments"] == historical
                and sham["state_sha256"] == old["updated_sha256"][recipient],
                "Diagonal failed historical logit, greedy or post-state parity")
        for cell in branches.values():
            require(cell["physical"] == old["physical"][recipient]
                    and cell["next_position"] == old["next_position"][recipient], "Invalid physical or rotary end")
            for observed, expected in zip(cell["judgments"], historical, strict=True):
                require(all(observed[k] == expected[k] for k in ("op", "row", "order", "prompt_sha256", "gold"))
                        and observed["margin"] == observed["a"] - observed["b"], "Invalid native judgment")


def run(args):
    seal = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    require(seal == args.seal and not subprocess.check_output(["git", "status", "--porcelain", "-uno"], cwd=ROOT),
            "Expected a sealed clean checkout")
    require(not args.out.resolve().is_relative_to(ROOT), "Use a separate output directory")
    panel = read(args.panel)
    prior_path = CROSS / "native/records.jsonl.gz"
    require(digest(prior_path) == CROSS_SHA and digest(CROSS / "native/runtime.json") == CROSS_RUNTIME_SHA
            and digest(CROSS / "panel.json") == CROSS_PANEL_SHA, "Wrong archived report exchange")
    require(panel["cases"] == read(CROSS / "panel.json")["cases"], "Report panel differs")
    pairs, originals, archive = reports_and_pairs(panel)
    with gzip.open(prior_path, "rt") as stream:
        crossed = {(r["id"], r["menu_order"]): r for r in map(json.loads, stream)}
    require(len(crossed) == 54, "Wrong crossed report archive")
    case_dir = args.out / "cases"
    case_dir.mkdir(parents=True, exist_ok=True)
    with locked(args.out, "run"), torch.inference_mode():
        host, native = open_endpoint(args)
        require(native == read(CROSS / "native/runtime.json")["native"], "Native host differs from historical")
        torch.set_num_threads(2)
        host.offsets.zero_()
        relay = host.reference.relay
        ids = {op: host.reference._ids("\n" + OPERATIONS[op]) + relay for op in EDITS}
        require(len(relay) == 8 and all(sequence[-8:] == relay for sequence in ids.values())
                and len({len(sequence) for sequence in ids.values()}) == 1,
                "Edit tails do not share the same token sequence and absolute positions")
        manifest = dict(seal=seal, native=native, panel_sha256=digest(args.panel), protocol_sha256=digest(args.protocol),
                        archive_sha256=CROSS_SHA, edit_token_ids=ids, relay_offsets="zero", tail_positions=8,
                        model_updates=0, new_generations=0)
        check_manifest(args.out / "runtime.json", manifest)
        runtime_sha = digest(args.out / "runtime.json")
        raw = []
        for index, pair in enumerate(pairs):
            paths = [case_dir / f"{index:03}-d{d}.json" for d in range(2)]
            keys = [(r["id"], r["menu_order"]) for r in pair]
            histories = [archive[k]["settings"]["zero"] for k in keys]
            states = None
            if not all(p.exists() for p in paths):
                states = [capture(host, r, h["full"]) for r, h in zip(pair, histories, strict=True)]
            for d, (rec, path, key, old) in enumerate(zip(pair, paths, keys, histories, strict=True)):
                if path.exists():
                    row = read(path)
                else:
                    outcomes = examine(host, originals[rec["id"]], states[d], states[1-d], ids, old, crossed[key])
                    row = {k: rec[k] for k in ("id", "partner_id", "menu_order", "text_sha256")}
                    row.update(runtime_sha256=runtime_sha, **outcomes)
                    verify_record(row, rec, old, crossed[key], runtime_sha)
                    check_manifest(path, row)
                verify_record(row, rec, old, crossed[key], runtime_sha)
                raw.append(encoded(row))
            print(f"Completed {index+1}/{len(pairs)} report pairs", flush=True)
        require(len(raw) == 54 and not torch.count_nonzero(host.offsets).item(), "Report or offset drift")
        path = args.out / "records.jsonl.gz"
        output = gzip.compress(b"".join(raw), mtime=0)
        if path.exists():
            require(output == path.read_bytes(), "Conflicting closed records")
        else:
            write_atomic(path, output)
        check_manifest(args.out / "closed.json", dict(records_sha256=digest(path), runtime_sha256=runtime_sha,
                       reports=54, diagonal_units=108, off_diagonal_units=324, native_judgments=6912,
                       exact_historical_queries=1728, exact_historical_post_states=216, exact_historical_tails=216,
                       model_updates=0, new_generations=0, final_opened=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "training", "evaluation", "panel", "protocol", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--seal", required=True)
    torch.set_num_interop_threads(1)
    run(cli.parse_args())
