"""Cross edit-address and post-edit KV positions on the sixteen qualified directed swaps."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import subprocess

import torch

from experiments.kv_midpoint_20261202.kv_host import FullSnapshot
from experiments.relay_distillation.cross_donor_native import capture, reports_and_pairs
from experiments.relay_distillation.edit_tail_native import CROSS, CROSS_SHA, edit_states
from experiments.relay_distillation.expanded_analysis import digest, read, require
from experiments.relay_distillation.fit_evaluate import check_manifest, encoded, locked, write_atomic
from experiments.relay_distillation.pilot_panel import OPERATIONS, WORLDS, questions
from experiments.relay_distillation.report_cut_timing import measure, physical
from experiments.relay_distillation.report_reentry_native import EDITS, open_endpoint
from experiments.relay_distillation.train import ROOT


TAIL = ROOT / "provenance/edit_tail_20261208"
TAIL_SHA = "5b113cdbef927a3472be75ffcdcb48cd97dd06257c81dd4a4655a3874f614b3c"
TAIL_RUNTIME = "8388eab582fbbc6953deee5638d97fbec5ca318d048a30bc1eb676c3b546c9d3"
ADDRESS = (396, 398)
LAST = tuple(range(406, 414))
ARMS = dict(sham=(), tail8=LAST, address2=ADDRESS, address2_tail8=ADDRESS + LAST)


def load_raw(path, sha):
    require(digest(path) == sha, f"Changed historical file {path.name}")
    with gzip.open(path, "rt") as stream:
        return {(r["id"], r["menu_order"]): r for r in map(json.loads, stream)}


def token_positions(ref, archive):
    ids = {op: ref._ids("\n" + OPERATIONS[op]) + ref.relay for op in EDITS}
    require(ids == archive["edit_token_ids"] and len(ref.relay) == 8, "Wrong tokenizer or edit")
    words = {}
    for op, world in zip(EDITS, WORLDS, strict=True):
        tokens = ids[op]
        fields = [ref.tokenizer.decode([tokens[k]], clean_up_tokenization_spaces=False).strip()
                  for k in (4, 5, 6)]
        require(fields == [world.split("/")[0], "/", world.split("/")[1]]
                and len(tokens) == 22 and tokens[-8:] == ref.relay, "Unexpected address tokenization")
        words[op] = fields
    return ids, words


def exchange(recipient, source, absolute_positions):
    """Copy selected CPU KV positions and verify both parts of the result byte for byte."""
    width = physical(recipient)
    require(width == physical(source) and recipient.next_pos == source.next_pos == 414,
            "Mismatched physical or rotary geometry")
    selected = [width - (recipient.next_pos - p) for p in absolute_positions]
    require(all(0 <= p < width for p in selected) and len(set(selected)) == len(selected),
            "Invalid source positions")
    moved = torch.tensor(selected, dtype=torch.long)
    retained = torch.tensor([p for p in range(width) if p not in selected], dtype=torch.long)
    layers = []
    for own_layer, other_layer in zip(recipient.layers, source.layers, strict=True):
        out = []
        for own, other in zip(own_layer, other_layer, strict=True):
            require(own.shape == other.shape and own.dtype == other.dtype, "Incompatible layer tensors")
            value = own.clone()
            incoming = other.index_select(-2, moved)
            value.index_copy_(-2, moved, incoming)
            require(torch.equal(value.index_select(-2, moved).view(torch.uint8), incoming.view(torch.uint8))
                    and torch.equal(value.index_select(-2, retained).view(torch.uint8),
                                    own.index_select(-2, retained).view(torch.uint8)),
                    "Exchanged KV positions differ from designated source")
            out.append(value)
        layers.append(tuple(out))
    return FullSnapshot(tuple(layers), recipient.next_pos), selected


def examine(host, task, states, i, j):
    cells, positions = {}, {}
    for arm, absolute in ARMS.items():
        joined, positions[arm] = exchange(states[i], states[j], absolute)
        cells[arm] = dict(state_sha256=joined.sha256(), physical=physical(joined), next_position=joined.next_pos,
                          judgments=measure(host, joined, task, i, questions(task)))
    return dict(cells=cells, positions=positions)


def verify(row, rec, i, j, previous, runtime_sha):
    require(all(row[k] == rec[k] for k in ("id", "menu_order", "partner_id", "text_sha256"))
            and (row["recipient_op"], row["source_op"], row["runtime_sha256"]) == (i, j, runtime_sha),
            "Record identity differs")
    cells = row["cells"]
    require(set(cells) == set(row["positions"]) == set(ARMS), "Missing intervention")
    # The original scorer stored exactly these per-cell state and native judgment fields.
    require(cells["sham"] == previous["cells"][i][i] and cells["tail8"] == previous["cells"][i][j],
            "Sham or tail-only cell differs from the archived cache, both logits, or greedy token")
    sham = cells["sham"]
    for arm, cell in cells.items():
        require(row["positions"][arm] == [sham["physical"] - 414 + p for p in ARMS[arm]]
                and cell["physical"] == sham["physical"] and cell["next_position"] == sham["next_position"] == 414,
                "Invalid recorded coordinates")
        for a, b in zip(cell["judgments"], sham["judgments"], strict=True):
            require(all(a[k] == b[k] for k in ("op", "row", "order", "prompt_sha256", "gold"))
                    and a["a"] - a["b"] == a["margin"], "Invalid native judgment")


def run(args):
    seal = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    require(seal == args.seal and not subprocess.check_output(["git", "status", "--porcelain", "-uno"], cwd=ROOT),
            "Expected a sealed clean checkout")
    require(not args.out.resolve().is_relative_to(ROOT), "Use a separate output directory")
    panel = read(args.panel)
    pairs, originals, zero_archive = reports_and_pairs(read(CROSS / "panel.json"))
    crossed = load_raw(CROSS / "native/records.jsonl.gz", CROSS_SHA)
    previous = load_raw(TAIL / "native/records.jsonl.gz", TAIL_SHA)
    require(digest(TAIL / "native/runtime.json") == TAIL_RUNTIME, "Archived runtime differs")
    old_runtime = read(TAIL / "native/runtime.json")
    def coordinates(unit):
        return tuple(unit["donor_ids"]), unit["menu_order"], unit["recipient_op"], unit["source_op"]
    units = [coordinates(u) for u in panel["units"]]
    eligible = {coordinates(u) for u in read(TAIL / "result.json")["units"]
                if u["recipient_qualified"] and u["source_qualified"]}
    require(len(units) == len(eligible) == 16 and set(units) == eligible, "Changed 16-swap panel")
    operations = defaultdict(list)
    for donor_ids, cue, i, j in units:
        operations[donor_ids, cue].append((i, j))
    out = args.out
    (out / "cases").mkdir(parents=True, exist_ok=True)
    with locked(out, "run"), torch.inference_mode():
        host, native = open_endpoint(args)
        require(native == old_runtime["native"], "Host differs from archived reader")
        torch.set_num_threads(2)
        host.offsets.zero_()
        ids, words = token_positions(host.reference, old_runtime)
        manifest = dict(seal=seal, native=native, panel_sha256=digest(args.panel), protocol_sha256=digest(args.protocol),
                        archive_sha256=TAIL_SHA, edit_token_ids=ids, address_tokens=words, arms=list(ARMS),
                        absolute_address_positions=list(ADDRESS), absolute_tail_positions=list(LAST),
                        relay_offsets="zero", model_updates=0, new_generations=0)
        check_manifest(out / "runtime.json", manifest)
        runtime_sha = digest(out / "runtime.json")
        records = []
        for pair in pairs:
            key = tuple(r["id"] for r in pair), pair[0]["menu_order"]
            if key not in operations:
                continue
            keys = [(r["id"], r["menu_order"]) for r in pair]
            history = [zero_archive[k]["settings"]["zero"] for k in keys]
            reports = [capture(host, r, h["full"]) for r, h in zip(pair, history, strict=True)]
            for d, (rec, k) in enumerate(zip(pair, keys, strict=True)):
                require(reports[d].next_pos + 4 == ADDRESS[0] and reports[d].next_pos + 6 == ADDRESS[1],
                        "Address positions differ from live edit boundary")
                states, _ = edit_states(host, reports[d], reports[1-d], ids, history[d], crossed[k])
                for i, j in operations[key]:
                    path = out / "cases" / f"{rec['id']}-m{rec['menu_order']}-{i}-{j}.json"
                    if path.exists():
                        row = read(path)
                    else:
                        row = {name: rec[name] for name in ("id", "menu_order", "partner_id", "text_sha256")}
                        row.update(recipient_op=i, source_op=j, runtime_sha256=runtime_sha,
                                   **examine(host, originals[k[0]], states, i, j))
                        verify(row, rec, i, j, previous[k], runtime_sha)
                        check_manifest(path, row)
                    verify(row, rec, i, j, previous[k], runtime_sha)
                    records.append(encoded(row))
            print(f"Completed {len(records)}/32 directed donor records", flush=True)
        require(len(records) == 32 and not torch.count_nonzero(host.offsets).item(), "Incomplete run")
        raw = out / "records.jsonl.gz"
        contents = gzip.compress(b"".join(records), mtime=0)
        if raw.exists():
            require(raw.read_bytes() == contents, "Conflicting closed records")
        else:
            write_atomic(raw, contents)
        check_manifest(out / "closed.json", dict(records_sha256=digest(raw), runtime_sha256=runtime_sha,
                       directed_units=16, donor_records=32, native_judgments=1024, exact_reference_judgments=512,
                       exact_reference_cells=64, model_updates=0, new_generations=0, final_opened=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "training", "evaluation", "panel", "protocol", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--seal", required=True)
    torch.set_num_interop_threads(1)
    run(cli.parse_args())
