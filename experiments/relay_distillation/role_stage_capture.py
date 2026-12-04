"""Extract fixed linear summaries of the hash-verified paired 9B relay states."""

import argparse
import os
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

import numpy as np
import torch
import transformers

from experiments.relay_distillation import expanded_inference as expansion
from experiments.relay_distillation.expanded_analysis import (
    digest, read, require, verify_fork,
)
from experiments.relay_distillation.fit_evaluate import (
    OPS, check_manifest, cut_length, encoded, load_offsets, locked, name_of,
    verified_rows,
)
from experiments.relay_distillation.pilot_panel import OPERATIONS, render
from experiments.relay_distillation.train import ROOT

REFERENCE_CLOSURE = "54f5c8071e6db822d9434c285b3a3b7bfa05824d50935f92b11f9b53a5661b85"
TRAINING_CLOSURE = "26d72cbccac6c7bc96eeee1ca42d46ad640a568c8c2244f32b97c208e791976f"
LAYERS = (10, 20, 31, 41)
STATE_COUNT = 1536


def pooled_features(layer):
    """Convert the two consecutive bins on each cache channel to FP32 means."""
    parts = []
    for tensor in layer:
        if tensor.shape != (1, 8, 8, 256) or tensor.dtype != torch.bfloat16:
            raise ValueError("Expected the eight native BF16 positions and KV heads")
        bins = tensor[0].float().reshape(8, 2, 4, 256).mean(dim=2)
        parts.append(bins.permute(1, 0, 2))
    return torch.stack(parts).contiguous().cpu().numpy()


def write_layer(path, matrix):
    require(np.isfinite(matrix).all(), "Nonfinite pooled feature")
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        try:
            np.savez_compressed(stream, features=matrix)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            Path(stream.name).unlink(missing_ok=True)
            raise
    os.replace(stream.name, path)
    with np.load(path, allow_pickle=False) as saved:
        require(saved.files == ["features"] and np.array_equal(saved["features"], matrix),
                "Saved feature matrix changed")
    return dict(bytes=path.stat().st_size, sha256=digest(path))


def extract(args):
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    require(revision == args.seal and not subprocess.check_output(
        ["git", "status", "--porcelain", "-uno"], cwd=ROOT), "Unsealed extraction checkout")
    require(not args.out.resolve().is_relative_to(ROOT), "Store large features outside the checkout")
    require(digest(args.evaluation / "closed.json") == REFERENCE_CLOSURE
            and digest(args.training / "closed.json") == TRAINING_CLOSURE,
            "Expected the registered 64-update paired run")
    reference = read(args.evaluation / "closed.json")
    reference_arm = args.evaluation / "paired"
    require(digest(reference_arm / "closed.json") == reference["routes"]["paired"]
            and digest(args.evaluation / "protocol.json") == reference["protocol_sha256"],
            "Evaluation parent hash mismatch")
    archived = read(reference_arm / "closed.json")
    protocol = read(args.evaluation / "protocol.json")
    trained = args.training / "paired"
    info = protocol["training"]["paired"]
    require(digest(trained / "closed.json") == read(args.training / "closed.json")["arms"]["paired"]
            and info == read(trained / "closed.json") and info["updates"] == 64
            and digest(trained / "offsets.pt") == info["offsets_sha256"],
            "Training endpoint changed")
    weights = load_offsets(trained / "offsets.pt")
    require(expansion.tensor_sha(weights) == info["offset_tensor_sha256"]
            == archived["offset_tensor_sha256"], "Offset tensor mismatch")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_interop_threads(1)
    with locked(args.out, "capture"), torch.inference_mode():
        require(not (args.out / "closed.json").exists(), "Extraction already closed")
        host, identity = expansion.open_cuda_host(args.checkpoint)
        require(encoded(identity) == encoded(protocol["host"])
                and torch.__version__ == protocol["backend"]
                and torch.cuda.get_device_name() == protocol["gpu"]
                and host.reference.depth == 42, "Model, writer, backend or depth changed")
        host.offsets.copy_(weights)
        check_manifest(args.out / "protocol.json", dict(
            revision=revision, source_evaluation=REFERENCE_CLOSURE, source_training=TRAINING_CLOSURE,
            offset_tensor_sha256=info["offset_tensor_sha256"], layers=LAYERS, operations=OPS,
            axes=["state", "KV", "slot_bin", "KV_head", "coordinate"],
            bins=[[0, 1, 2, 3], [4, 5, 6, 7]], feature_shape=[STATE_COUNT, 2, 2, 8, 256],
            dtype="float32", cuda=torch.version.cuda, torch=torch.__version__,
            transformers=transformers.__version__, gpu=protocol["gpu"], final_opened=False,
        ))
        states = []
        features = {li: np.empty((STATE_COUNT, 2, 2, 8, 256), dtype=np.float32) for li in LAYERS}
        files = set()
        for table, display, form, donor, clause in expansion.forks():
            relative = f"{display}/{name_of(table, form, donor, clause)}"
            file = reference_arm / relative
            require(digest(file) == archived["files"][relative], "Reference fork changed")
            rows = verified_rows(file, "paired", table, form, donor, clause)
            verify_fork(rows, "paired", display)
            by_operation = {r["op"]: r for r in rows}
            initial = host.capture(render(table, form, donor, clause))
            for op in OPS:
                state = initial if op == "pre" else host.update(initial, OPERATIONS[op])
                record = by_operation[op]
                state_hash = state.sha256()
                require((state_hash, cut_length(state, "paired"), state.next_pos)
                        == (record["state_sha256"], record["physical"], record["next_position"]),
                        f"Native state replay mismatch: {relative}/{op}")
                index = len(states)
                for li in LAYERS:
                    features[li][index] = pooled_features(state.layers[li])
                states.append(dict(index=index, table=table["id"], menu=table["menu"], display=display,
                                   form=form, donor=donor, clause=clause, op=op, state_sha256=state_hash,
                                   text_sha256=record["text_sha256"], initial_sha256=record["initial_sha256"],
                                   physical=record["physical"], next_position=state.next_pos))
            files.add(relative)
            if len(files) % 32 == 0:
                print(expansion.utc_now(), "matched forks", len(files), "states", len(states), flush=True)
        require(files == set(archived["files"]) and len(states) == STATE_COUNT
                and expansion.tensor_sha(host.offsets) == info["offset_tensor_sha256"],
                "Incomplete grid or changed endpoints")
        check_manifest(args.out / "states.json", states)
        hashes = {}
        for li, matrix in features.items():
            name = f"layer-{li}.npz"
            hashes[name] = write_layer(args.out / name, matrix)
        check_manifest(args.out / "closed.json", dict(
            protocol_sha256=digest(args.out / "protocol.json"), states_sha256=digest(args.out / "states.json"),
            files=hashes, forks=len(files), states=len(states), final_opened=False,
        ))
        print(expansion.utc_now(), "closed features", len(states), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "training", "evaluation", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--seal", required=True)
    extract(p.parse_args())
