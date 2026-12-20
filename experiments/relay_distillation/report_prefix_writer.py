"""Test the native writing cue retaining the source and the original eight trained tail slots."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

import torch

from experiments.relay_distillation.expanded_analysis import digest, read, require
from experiments.relay_distillation.fit_evaluate import check_manifest, cut_length, encoded
from experiments.relay_distillation.report_reentry_native import open_endpoint
from experiments.relay_distillation.train import ROOT

STUDY = ROOT / "provenance/report_boundary_20261205"
PANEL_HASH = "ff4c8662e36d9446080257f6c6cd0c7bc945557df047355b617bfc8cb48eafee"


def selected(cases):
    first = {m: min(c["table"] for c in cases if c["menu"] == m) for m in range(8)}
    pick = [c for c in cases if c["table"] == first[c["menu"]] and c["display"] == 0]
    require(len(pick) == 32 and len({(c["menu"], c["donor"], c["clause"]) for c in pick}) == 32, "Wrong control panel")
    return pick


def full_source(host, case):
    ref = host.reference
    ids = [ref.tokenizer.bos_token_id] + ref._ids("<start_of_turn>user\n" + case["source_text"])
    require(len(ids) <= ref.width, "Source too long")
    _, kv = host._forward(None, [ids + ref.relay], ref.width - len(ids), True)
    end = ref.width + len(ref.relay)
    compact = ref._save(kv, end, full=False)
    require(compact.sha256() == case["source_state_sha256"], "Compact tail differs from primary source")
    full = ref._save(kv, end, full=True)
    require(cut_length(full, "teacher") == len(ids) + 8, "Missing source prefix")
    return full


def main(args):
    require(subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip() == args.seal, "Wrong revision")
    require(not subprocess.check_output(["git","status","--porcelain","-uno"],cwd=ROOT), "Modified native code")
    require(digest(STUDY / "panel.json") == PANEL_HASH, "Source panel changed")
    cases = selected(read(STUDY / "panel.json")["cases"])
    args.out.mkdir(parents=True, exist_ok=True)
    records_folder = args.out / "cases"
    records_folder.mkdir(exist_ok=True)
    with torch.inference_mode():
        host, runtime = open_endpoint(args)
        manifest = dict(runtime=runtime, seal=args.seal, protocol_sha256=digest(STUDY / "FULL_WRITER.md"),
                        panel_sha256=PANEL_HASH, generation_budget=128, compact_tail_verified=True)
        check_manifest(args.out / "runtime.json", manifest)
        manifest_sha = digest(args.out / "runtime.json")
        rows = []
        for case in cases:
            path = records_folder / (case["id"] + ".json")
            if not path.exists():
                full = full_source(host, case)
                snapshot = full.sha256()
                generations = []
                for request in case["requests"]:
                    emission = host.reference.report(full, request, max_new_tokens=128)
                    require(host.reference.tokenizer.decode(emission["token_ids"],skip_special_tokens=True,
                            clean_up_tokenization_spaces=False) == emission["text"], "Non-verbatim generation")
                    generations.append(emission)
                require(full.sha256() == snapshot, "Writing mutated source")
                check_manifest(path, dict(id=case["id"], runtime_sha256=manifest_sha, source_sha256=case["source_sha256"],
                              compact_state_sha256=case["source_state_sha256"], full_state_sha256=snapshot,
                              full_physical=cut_length(full, "teacher"), rotary_next=full.next_pos,
                              request_sha256=case["request_sha256"], generations=generations))
            row = read(path)
            require(row["id"] == case["id"] and row["runtime_sha256"] == manifest_sha
                    and row["compact_state_sha256"] == case["source_state_sha256"]
                    and row["request_sha256"] == case["request_sha256"] and len(row["generations"]) == 2,
                    "Control receipt mismatch")
            rows.append(encoded(row))
            if len(rows) % 4 == 0:
                print(f"Verified {len(rows)}/{len(cases)} source cases", flush=True)
        data = gzip.compress(b"".join(rows), mtime=0)
        p = args.out / "prefix-reports.jsonl.gz"
        if p.exists():
            require(p.read_bytes() == data, "Previous results differ")
        else:
            p.write_bytes(data)
        check_manifest(args.out / "closed.json", dict(sources=len(rows), reports=2*len(rows), model_updates=0,
                       reports_sha256=hashlib.sha256(data).hexdigest(), runtime_sha256=manifest_sha))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("checkpoint", "training", "evaluation", "out"):
        cli.add_argument("--"+field, required=True, type=Path)
    cli.add_argument("--seal", required=True)
    torch.set_num_interop_threads(1)
    main(cli.parse_args())
