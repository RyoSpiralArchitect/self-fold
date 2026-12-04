"""Measure the frozen relay on every fitting assignment in two row displays."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import subprocess

import torch
import transformers

from experiments.relay_distillation.fit_evaluate import (
    ROUTES, TYPES, check_manifest, encoded, evaluate_fork, load_offsets, locked,
    name_of, sha, verified_rows, write_atomic,
)
from experiments.relay_distillation.pilot_panel import OPERATIONS, questions, render, tables
from experiments.relay_distillation.train import ROOT, old, open_relay
from selffold.records import file_sha

OFFSET_SHA = "6c4711bfe5e30dab3f5248ac624b6463f7761eb443b4aef5ff539723a57f586f"
DISPLAYS = ("fitted", "reversed")
THREADS = 6


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def tensor_sha(tensor):
    return sha(tensor.detach().cpu().contiguous().numpy().tobytes())


def table_in_display(table, display):
    if display not in DISPLAYS:
        raise ValueError(f"Unknown display: {display}")
    order = table["display"]
    return dict(table, display=list(order if display == "fitted" else reversed(order)))


def forks():
    for table in tables("train"):
        for display in DISPLAYS:
            presented = table_in_display(table, display)
            for kind in TYPES:
                form = f"{kind}_train{1 + table['menu'] % 2}"
                for donor in (0, 1):
                    for clause in (0, 1):
                        yield presented, display, form, donor, clause


def open_cuda_host(checkpoint):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 unavailable")
    free, total = torch.cuda.mem_get_info()
    if free < 24*(1<<30):
        raise RuntimeError(f"Insufficient unused GPU memory: {free} of {total} bytes")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    host, identity = open_relay(checkpoint, THREADS)
    ref = host.reference
    device = torch.device("cuda", torch.cuda.current_device())
    # Move the complete registered model, including the paired FP32 writer modules.
    # Moving by device alone preserves every existing parameter dtype.
    ref.model.to(device=device)
    ref.device = device
    host.offsets = torch.nn.Parameter(host.offsets.detach().to(device), requires_grad=False)
    if (ref.model.training or ref.model.get_input_embeddings().weight.dtype != torch.bfloat16
            or any(p.requires_grad or p.device != device for p in ref.model.parameters())):
        raise ValueError("The CUDA model must be frozen and preserve the BF16 backbone")
    return host, identity


def evaluate_route(host, route, out, inputs, offset, protocol_sha):
    directory = out/route
    directory.mkdir(exist_ok=True)
    count = 0
    files = {}
    host.offsets.copy_(offset)
    for table, display, form, donor, clause in inputs:
        relative = f"{display}/{name_of(table, form, donor, clause)}"
        path = directory/relative
        if not path.exists():
            path.parent.mkdir(exist_ok=True)
            rows = evaluate_fork(host, route, table, form, donor, clause)
            for row in rows:
                row["display"] = display
            write_atomic(path, b"".join(encoded(row) for row in rows))
        rows = verified_rows(path, route, table, form, donor, clause)
        if len(rows) != 48 or any(row["display"] != display for row in rows):
            raise ValueError(f"Incomplete or mixed display in {path}")
        files[relative] = file_sha(path)
        count += len(rows)
        if len(files) % 16 == 0:
            print(utc_now(), route, len(files), count, flush=True)
    expected_tensor = tensor_sha(offset)
    if count != 12288 or len(files) != 256 or tensor_sha(host.offsets) != expected_tensor:
        raise ValueError("Incomplete route grid or changed offsets")
    check_manifest(directory/"closed.json", dict(files=files, count=count, forks=len(files),
        route=route, protocol_sha256=protocol_sha, offset_tensor_sha256=expected_tensor,
        final_opened=False))
    return file_sha(directory/"closed.json")


def run(args):
    seal = subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT, text=True).strip()
    if seal != args.seal or subprocess.check_output(["git","status","--porcelain","-uno"], cwd=ROOT):
        raise ValueError("Expected a clean, pinned checkout")
    if args.out.resolve().is_relative_to(ROOT) or file_sha(args.offsets) != OFFSET_SHA:
        raise ValueError("Expected the archived step-64 tensor and an external output directory")
    torch.set_num_interop_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    with locked(args.out, "expansion"):
        if not (args.out/"start.json").exists():
            check_manifest(args.out/"start.json", dict(utc=utc_now(), seal=seal))
        host, identity = open_cuda_host(args.checkpoint)
        ref = host.reference
        trained = load_offsets(args.offsets)
        if tuple(trained.shape) != (8,3584) or trained.shape != host.offsets.shape:
            raise ValueError("Unexpected relay offset shape")
        inputs = list(forks())
        if len(inputs) != 256:
            raise ValueError("Expected 256 distinct renderings per route")
        check_manifest(args.out/"protocol.json", dict(seal=seal,
            protocol_commit="d06378dd389653c6ddda2cddce174ed6a68b16fb",
            protocol_text_sha256=file_sha(ROOT/"provenance/relay_expansion_20261204/PROTOCOL.md"),
            tables=tables("train"),
            displays=list(DISPLAYS), rendered_displays={t["id"]:{d:table_in_display(t,d)["display"]
                for d in DISPLAYS} for t in tables("train")}, routes=ROUTES, offset_sha256=OFFSET_SHA,
            offset_tensor_sha256=tensor_sha(trained), archived_base=identity,
            paired_writer_sha256=old.ENDPOINT_SHA, label_ids=ref.label_ids,
            threads=THREADS, width=ref.width, depth=ref.depth,
            backend=dict(device=str(ref.device), gpu=torch.cuda.get_device_name(),
                         capability=torch.cuda.get_device_capability(), torch=torch.__version__,
                         transformers=transformers.__version__, cuda=torch.version.cuda,
                         tf32=False, backbone_dtype=str(ref.model.get_input_embeddings().weight.dtype)),
            decisions_per_route=12288, final_opened=False))
        table, _, form, donor, clause = inputs[0]
        parity = host.parity(render(table,form,donor,clause), OPERATIONS["set0"],
                             [q["text"] for q in questions(table)])
        check_manifest(args.out/"parity.json", dict(table=table["id"], form=form, donor=donor,
                         clause=clause, operation="set0", questions=8, **parity))
        if not parity["exact"]:
            raise ValueError(f"CUDA relay differs from zero-offset native replay: {parity}")
        print(utc_now(), "Qualified frozen CUDA host", flush=True)
        protocol_sha = file_sha(args.out/"protocol.json")
        route_hashes = {}
        with torch.inference_mode():
            zero = torch.zeros_like(trained)
            for route in ROUTES:
                route_hashes[route] = evaluate_route(host, route, args.out, inputs,
                    trained if route == "trained" else zero, protocol_sha)
        if not (args.out/"end.json").exists():
            check_manifest(args.out/"end.json", dict(utc=utc_now(), seal=seal,
                final_offset_tensor_sha256=tensor_sha(host.offsets),
                model_parameters_trainable=sum(p.requires_grad for p in ref.model.parameters()),
                peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(ref.device)))
        check_manifest(args.out/"closed.json", dict(protocol_sha256=protocol_sha,
            parity_sha256=file_sha(args.out/"parity.json"), start_sha256=file_sha(args.out/"start.json"),
            end_sha256=file_sha(args.out/"end.json"), routes=route_hashes, count=36864, final_opened=False))
        print(utc_now(), "Closed expanded inference", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "offsets", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--seal", required=True)
    run(parser.parse_args())
