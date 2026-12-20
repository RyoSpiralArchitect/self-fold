"""Read every intact-source writer report after the same four receiver edits."""
import argparse
import gzip
import json
from pathlib import Path
import subprocess

import torch

from experiments.relay_distillation.expanded_analysis import digest, read, require
from experiments.relay_distillation.expanded_inference import tensor_sha
from experiments.relay_distillation.fit_evaluate import check_manifest, encoded, locked, sha, write_atomic
from experiments.relay_distillation.report_reentry_native import native_read, open_endpoint
from experiments.relay_distillation.report_prefix_writer import PANEL_HASH, STUDY, selected
from experiments.relay_distillation.train import ROOT


def main(args):
    require(subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip() == args.seal
            and not subprocess.check_output(["git", "status", "--porcelain", "-uno"], cwd=ROOT), "Unsealed run")
    require(args.protocol.is_file() and not args.out.resolve().is_relative_to(ROOT), "Invalid protocol/output")
    parent = read(args.writer / "closed.json")
    writer_identity = read(args.writer / "runtime.json")
    written = args.writer / "prefix-reports.jsonl.gz"
    require(parent["reports_sha256"] == digest(written) == "8aff2a5a2dd05c95b0a439689de7eea41c1c07f465fc2c6ca15917231d61281d"
            and parent["runtime_sha256"] == digest(args.writer / "runtime.json")
            and parent["sources"] == 32 and parent["reports"] == 64
            and digest(STUDY / "panel.json") == writer_identity["panel_sha256"] == PANEL_HASH, "Unknown reports")
    cases = selected(read(STUDY / "panel.json")["cases"])
    args.out.mkdir(parents=True, exist_ok=True)
    with locked(args.out, "run"), torch.inference_mode(), gzip.open(written, "rt") as stream:
        host, runtime = open_endpoint(args)
        require(encoded(runtime) == encoded(writer_identity["runtime"]), "Native endpoint changed")
        manifest = dict(runtime=runtime, seal=args.seal, protocol_sha256=digest(args.protocol),
                        writer_closure_sha256=digest(args.writer / "closed.json"), writer_sha256=parent["reports_sha256"],
                        writer_runtime_sha256=parent["runtime_sha256"], panel_sha256=PANEL_HASH)
        check_manifest(args.out / "runtime.json", manifest)
        records = []
        for case, raw in zip(cases, stream, strict=True):
            previous = json.loads(raw)
            require(previous["id"] == case["id"] and previous["runtime_sha256"] == parent["runtime_sha256"]
                    and previous["request_sha256"] == case["request_sha256"]
                    and len(previous["generations"]) == 2, "Bad source or request association")
            for menu_order, generation in enumerate(previous["generations"]):
                text = generation["text"]
                require(host.reference.tokenizer.decode(generation["token_ids"], skip_special_tokens=True,
                        clean_up_tokenization_spaces=False) == text, "Writer token sequence changed")
                # Only the report text crosses the boundary. Each edit starts from a fresh view
                # of this same receiver state. No original source or writer prompt is appended.
                compact = native_read(host, host.capture(text), text, case, "compact")
                full = native_read(host, host.full(text), text, case, "full_faithful")
                records.append(encoded(dict(id=case["id"], menu_order=menu_order, text=text, text_sha256=sha(text.encode()),
                    source_runtime_sha256=parent["runtime_sha256"], routes=dict(compact=compact, full=full))))
            if len(records) % 8 == 0:
                print(f"Read {len(records)}/64 reports", flush=True)
        require(len(records) == 64 and tensor_sha(host.offsets) == runtime["offset_tensor_sha256"], "Unclosed run")
        data = gzip.compress(b"".join(records), mtime=0)
        target = args.out / "records.jsonl.gz"
        if target.exists():
            require(target.read_bytes() == data, "Completed judgments changed")
        else:
            write_atomic(target, data)
        check_manifest(args.out / "closed.json", dict(records_sha256=digest(target), runtime_sha256=digest(args.out / "runtime.json"),
                       records=len(records), native_judgments=4096, new_generations=0, model_updates=0, final_opened=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "training", "evaluation", "writer", "protocol", "out"):
        cli.add_argument("--"+key, type=Path, required=True)
    cli.add_argument("--seal", required=True)
    torch.set_num_interop_threads(1)
    main(cli.parse_args())
