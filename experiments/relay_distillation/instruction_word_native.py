"""Add one unchanged instruction word's contextual K/V to a two-token row-address exchange."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import subprocess

import torch

from experiments.relay_distillation.address_token_native import ADDRESS, exchange, load_raw, token_positions
from experiments.relay_distillation.cross_donor_native import capture, reports_and_pairs
from experiments.relay_distillation.edit_tail_native import CROSS, CROSS_SHA, edit_states
from experiments.relay_distillation.expanded_analysis import digest, read, require
from experiments.relay_distillation.fit_evaluate import check_manifest, encoded, locked, write_atomic
from experiments.relay_distillation.pilot_panel import questions
from experiments.relay_distillation.report_cut_timing import measure, physical
from experiments.relay_distillation.report_reentry_native import open_endpoint
from experiments.relay_distillation.train import ROOT


PREVIOUS = ROOT / "provenance/address_token_20261208"
REFERENCE_SHA = "7233971d257e318e6679bdf9a0d13a519636709cc2500a842558e0060d562f68"
RUNTIME_SHA = "8874542fadf34bc62e1faa2c862a7a0b0fd2ce7c47b2f933b7d98606a932c907"
WORD_POSITIONS = {"row": 399, "default": 403}
WORD_IDS = {"row": 2172, "default": 3097}
ARMS = {"address2": ADDRESS, **{f"address_{word}": (*ADDRESS, pos) for word, pos in WORD_POSITIONS.items()}}


def measure_words(host, task, states, recipient_op, source_op):
    cells, positions = {}, {}
    prompts = questions(task)
    for arm, absolute in ARMS.items():
        # exchange verifies both the moved tensors and their complement, including the recipient tail.
        joined, positions[arm] = exchange(states[recipient_op], states[source_op], absolute)
        cells[arm] = dict(state_sha256=joined.sha256(), physical=physical(joined), next_position=joined.next_pos,
                          judgments=measure(host, joined, task, recipient_op, prompts))
    return dict(cells=cells, positions=positions)


def verify(row, previous, runtime_sha):
    fields = ("id", "menu_order", "partner_id", "text_sha256", "recipient_op", "source_op")
    require(all(row[k] == previous[k] for k in fields) and row["runtime_sha256"] == runtime_sha,
            "Wrong report, direction or runtime")
    cells = row["cells"]
    control = previous["cells"]["address2"]
    require(set(cells) == set(row["positions"]) == set(ARMS) and cells["address2"] == control,
            "Address-only control differs from its archived state or native outputs")
    for arm, cell in cells.items():
        require(row["positions"][arm] == [control["physical"] - 414 + p for p in ARMS[arm]]
                and cell["physical"] == control["physical"] and cell["next_position"] == control["next_position"] == 414,
                "Wrong cache geometry or intervention positions")
        for observed, ref in zip(cell["judgments"], control["judgments"], strict=True):
            require(all(observed[k] == ref[k] for k in ("op", "row", "order", "prompt_sha256", "gold"))
                    and observed["a"] - observed["b"] == observed["margin"], "Mismatched query or native margin")


def run(args):
    seal = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    require(seal == args.seal and not subprocess.check_output(["git", "status", "--porcelain", "-uno"], cwd=ROOT),
            "Expected a sealed clean checkout")
    out = args.out
    require(not out.resolve().is_relative_to(ROOT), "Use a separate output directory")
    require(digest(PREVIOUS / "native/runtime.json") == RUNTIME_SHA, "Historical runtime changed")
    historical_runtime = read(PREVIOUS / "native/runtime.json")
    require(digest(args.panel) == historical_runtime["panel_sha256"], "Use the original sixteen directed comparisons")
    panel = read(args.panel)
    archive = PREVIOUS / "native/records.jsonl.gz"
    require(digest(archive) == REFERENCE_SHA, "Historical native judgments changed")
    with gzip.open(archive, "rt") as raw:
        reference = {(r["id"], r["menu_order"], r["recipient_op"], r["source_op"]): r for r in map(json.loads, raw)}
    operations = defaultdict(list)
    coordinates = set()
    for unit in panel["units"]:
        pair, cue = tuple(unit["donor_ids"]), unit["menu_order"]
        i, j = unit["recipient_op"], unit["source_op"]
        operations[pair, cue].append((i, j))
        coordinates.update((rid, cue, i, j) for rid in pair)
    require(len(panel["units"]) == 16 and len(coordinates) == 32 and coordinates == set(reference),
            "Incomplete qualified panel or calibration archive")
    pairs, originals, zero_archive = reports_and_pairs(read(CROSS / "panel.json"))
    crossed = load_raw(CROSS / "native/records.jsonl.gz", CROSS_SHA)
    (out / "cases").mkdir(parents=True, exist_ok=True)
    with locked(out, "run"), torch.inference_mode():
        host, native = open_endpoint(args)
        require(native == historical_runtime["native"], "Changed frozen native receiver")
        torch.set_num_threads(2)
        host.offsets.zero_()
        ids, address_words = token_positions(host.reference, historical_runtime)
        for word, absolute in WORD_POSITIONS.items():
            for seq in ids.values():
                tok = seq[absolute - 392]
                require(tok == WORD_IDS[word] and host.reference.tokenizer.decode(
                    [tok], clean_up_tokenization_spaces=False).strip() == word, "Unexpected instruction-word token")
        manifest = dict(seal=seal, native=native, panel_sha256=digest(args.panel), protocol_sha256=digest(args.protocol),
                        archive_sha256=REFERENCE_SHA, edit_token_ids=ids, address_tokens=address_words, arms=list(ARMS),
                        absolute_address_positions=list(ADDRESS), absolute_word_positions=WORD_POSITIONS,
                        word_token_ids=WORD_IDS, relay_offsets="zero", model_updates=0, new_generations=0)
        check_manifest(out / "runtime.json", manifest)
        runtime_sha = digest(out / "runtime.json")
        records = []
        for pair in pairs:
            group = tuple(r["id"] for r in pair), pair[0]["menu_order"]
            if group not in operations:
                continue
            keys = [(r["id"], r["menu_order"]) for r in pair]
            history = [zero_archive[key]["settings"]["zero"] for key in keys]
            reports = [capture(host, r, h["full"]) for r, h in zip(pair, history, strict=True)]
            for d, (rec, key) in enumerate(zip(pair, keys, strict=True)):
                require(reports[d].next_pos == 392, "Wrong native start for the edit instruction")
                states, _ = edit_states(host, reports[d], reports[1-d], ids, history[d], crossed[key])
                for i, j in operations[group]:
                    old = reference[key + (i, j)]
                    path = out / "cases" / f"{rec['id']}-m{rec['menu_order']}-{i}-{j}.json"
                    if path.exists():
                        row = read(path)
                    else:
                        row = {name: rec[name] for name in ("id", "menu_order", "partner_id", "text_sha256")}
                        row.update(recipient_op=i, source_op=j, runtime_sha256=runtime_sha,
                                   **measure_words(host, originals[key[0]], states, i, j))
                        verify(row, old, runtime_sha)
                        check_manifest(path, row)
                    verify(row, old, runtime_sha)
                    records.append(encoded(row))
            print(f"Completed {len(records)}/32 directed donor records", flush=True)
        require(len(records) == 32 and not torch.count_nonzero(host.offsets).item(), "Incomplete run")
        path = out / "records.jsonl.gz"
        data = gzip.compress(b"".join(records), mtime=0)
        if path.exists():
            require(path.read_bytes() == data, "Conflicting closed records")
        else:
            write_atomic(path, data)
        check_manifest(out / "closed.json", dict(records_sha256=digest(path), runtime_sha256=runtime_sha,
                       directed_units=16, donor_records=32, native_judgments=768, exact_reference_judgments=256,
                       exact_reference_cells=32, model_updates=0, new_generations=0, final_opened=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "training", "evaluation", "panel", "protocol", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--seal", required=True)
    torch.set_num_interop_threads(1)
    run(cli.parse_args())
