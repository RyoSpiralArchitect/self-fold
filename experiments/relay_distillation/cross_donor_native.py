"""Swap just the report prefix before a native read of a frozen Gemma edit."""

import argparse
import gzip
import json
import subprocess
from pathlib import Path

import torch

from experiments.relay_distillation.expanded_analysis import digest, read, require
from experiments.relay_distillation.fit_evaluate import check_manifest, encoded, locked, sha, write_atomic
from experiments.relay_distillation.pilot_panel import OPERATIONS, questions
from experiments.relay_distillation.report_cut_timing import append, measure, physical, restore_prefix, suffix
from experiments.relay_distillation.report_prefix_writer import PANEL_HASH, STUDY
from experiments.relay_distillation.report_reentry_native import EDITS, open_endpoint
from experiments.relay_distillation.train import ROOT

PRIOR = ROOT / "provenance/cut_timing_20261205/native/records.jsonl.gz"
PRIOR_SHA = "3b758280710255e8989bffe1b142a587921f06aa798dddefa8c35cc4a4c91f33"
ROUTES = ("sham", "crossed")


def reports_and_pairs(panel):
    require(digest(PRIOR) == PRIOR_SHA and digest(STUDY / "panel.json") == PANEL_HASH,
            "Historical inputs differ")
    originals = {c["id"]: c for c in read(STUDY / "panel.json")["cases"]}
    with gzip.open(PRIOR, "rt") as source:
        archived = {(r["id"], r["menu_order"]): r for r in map(json.loads, source)}
    records = {(r["id"], r["menu_order"]): r for r in panel["cases"]}
    require(len(records) == len(panel["cases"]) == 54, "Expected 54 distinct donor presentations")
    pairs = []
    for (case_id, cue), presentation in records.items():
        orig = originals[case_id]
        partner = records[presentation["partner_id"], cue]
        other = originals[partner["id"]]
        require(orig["donor"] in (0, 1) and orig["donor"] == 1 - other["donor"]
                and partner["partner_id"] == case_id and questions(orig) == questions(other)
                and all(orig[k] == other[k] for k in ("table", "clause", "rows", "options", "permutation")),
                "Invalid opposed donor pair")
        old = archived[case_id, cue]
        require(presentation["text"] == old["text"] and presentation["text_sha256"] == old["text_sha256"]
                == sha(presentation["text"].encode()), "Archived report differs")
        if orig["donor"] == 0:
            pairs.append((presentation, partner))
    require(len(pairs) == 27, "Expected 27 pairs of reports")
    return pairs, originals, archived


def capture(host, presentation, historical):
    ref = host.reference
    ids = [ref.tokenizer.bos_token_id] + ref._ids("<start_of_turn>user\n" + presentation["text"])
    require(len(ref.relay) == 8 and len(ids) <= ref.width, "Unexpected relay or report width")
    state = append(host, None, ids + ref.relay, ref.width - len(ids), False)
    require(state.sha256() == historical["initial_sha256"] and state.next_pos == historical["initial_next_position"]
            and physical(state) == historical["initial_physical"], "Full-intake cache differs from the archive")
    return state


def examine(host, case, own, partner, historical):
    require(physical(own) == physical(partner) and own.next_pos == partner.next_pos,
            "Crossed report must occupy the same physical and absolute positions")
    routes = {arm: dict(updated_sha256={}, physical={}, next_position={}, judgments=[]) for arm in ROUTES}
    suffix_hashes = {}
    qs = questions(case)
    for op in EDITS:
        ids = host.reference._ids("\n" + OPERATIONS[op]) + host.reference.relay
        updated = append(host, own, ids, own.next_pos, False)
        updated_sha = updated.sha256()
        require(updated_sha == historical["updated_sha256"][op], "Original full edit differs from the archive")
        tail = suffix(updated, 8 + len(ids))
        suffix_hashes[op] = tail.sha256()
        for arm, prefix in zip(ROUTES, (own, partner), strict=True):
            # restore_prefix checks every layer of the joined cache against both source tensors.
            joined = restore_prefix(prefix, tail)
            state_sha = joined.sha256()
            require(physical(joined) == physical(updated) and joined.next_pos == updated.next_pos,
                    "Query positions changed during the swap")
            if arm == "sham":
                require(state_sha == updated_sha, "Same-donor rejoin changed the full edit")
            rec = routes[arm]
            rec["updated_sha256"][op] = state_sha
            rec["physical"][op] = physical(joined)
            rec["next_position"][op] = joined.next_pos
            rec["judgments"].extend(measure(host, joined, case, op, qs))
    require(routes["sham"]["judgments"] == historical["judgments"], "Same-donor predictions changed")
    return routes, suffix_hashes


def verify_record(row, rec, historical, runtime_sha):
    require(all(row[k] == rec[k] for k in ("id", "partner_id", "menu_order", "text_sha256"))
            and row["runtime_sha256"] == runtime_sha and set(row["routes"]) == set(ROUTES)
            and set(row["suffix_sha256"]) == set(EDITS), "Wrong resumable record")
    sham, crossed = (row["routes"][arm] for arm in ROUTES)
    require(all(sham[k] == historical[k] for k in ("judgments", "updated_sha256", "physical", "next_position")),
            "Historical sham mismatch")
    require(crossed["physical"] == sham["physical"] and crossed["next_position"] == sham["next_position"]
            and set(crossed["updated_sha256"]) == set(EDITS)
            and all(crossed["updated_sha256"][op] != sham["updated_sha256"][op] for op in EDITS),
            "Crossed cache identity or position mismatch")
    for a, b in zip(sham["judgments"], crossed["judgments"], strict=True):
        require(all(a[k] == b[k] for k in ("op", "row", "order", "gold", "prompt_sha256"))
                and b["margin"] == b["a"] - b["b"], "Mismatched crossed question")


def run(args):
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    require(commit == args.seal and not subprocess.check_output(["git", "status", "--porcelain", "-uno"], cwd=ROOT),
            "Run from the sealed clean checkout")
    require(not args.out.resolve().is_relative_to(ROOT), "Place receipts outside the sealed checkout")
    panel = read(args.panel)
    pairs, originals, archived = reports_and_pairs(panel)
    cases_out = args.out / "cases"
    cases_out.mkdir(parents=True, exist_ok=True)
    with locked(args.out, "run"), torch.inference_mode():
        host, native = open_endpoint(args)
        require(native == read(STUDY / "reuse/runtime.json")["runtime"], "Host differs from historical reader")
        torch.set_num_threads(2)
        host.offsets.zero_()
        require(not torch.count_nonzero(host.offsets).item(), "Zero-offset endpoint changed")
        manifest = dict(seal=commit, native=native, panel_sha256=digest(args.panel), protocol_sha256=digest(args.protocol),
                        archive_sha256=PRIOR_SHA, routes=ROUTES, relay_offsets="zero", model_updates=0,
                        new_generations=0, retained_suffix="intake relay, edit instruction, edited relay")
        check_manifest(args.out / "runtime.json", manifest)
        runtime_sha = digest(args.out / "runtime.json")
        raw = []
        for index, pair in enumerate(pairs):
            paths = [cases_out / f"{index:03}-d{d}.json" for d in range(2)]
            histories = [archived[r["id"], r["menu_order"]]["settings"]["zero"]["full"] for r in pair]
            states = None
            if not all(path.exists() for path in paths):
                states = [capture(host, r, h) for r, h in zip(pair, histories, strict=True)]
            for d, (rec, path, hist) in enumerate(zip(pair, paths, histories, strict=True)):
                if path.exists():
                    row = read(path)
                else:
                    routes, hashes = examine(host, originals[rec["id"]], states[d], states[1-d], hist)
                    row = {k: rec[k] for k in ("id", "partner_id", "menu_order", "text_sha256")}
                    row.update(runtime_sha256=runtime_sha, suffix_sha256=hashes, routes=routes)
                    verify_record(row, rec, hist, runtime_sha)
                    check_manifest(path, row)
                verify_record(row, rec, hist, runtime_sha)
                raw.append(encoded(row))
            print(f"Completed {index + 1}/{len(pairs)} opposed reports", flush=True)
        require(len(raw) == 54 and not torch.count_nonzero(host.offsets).item(), "Incomplete run")
        output = args.out / "records.jsonl.gz"
        data = gzip.compress(b"".join(raw), mtime=0)
        if output.exists():
            require(output.read_bytes() == data, "Conflicting closed experiment")
        else:
            write_atomic(output, data)
        check_manifest(args.out / "closed.json", dict(records_sha256=digest(output), runtime_sha256=runtime_sha,
                       reports=54, paired_edit_units=108, native_judgments=3456, exact_historical_queries=1728,
                       exact_historical_post_states=216, model_updates=0, new_generations=0, final_opened=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "training", "evaluation", "panel", "protocol", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--seal", required=True)
    torch.set_num_interop_threads(1)
    run(cli.parse_args())
