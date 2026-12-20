"""Evaluate two frozen step-64 objectives against the earlier CUDA cache readout."""

import argparse
from pathlib import Path
import subprocess

import torch

from experiments.relay_distillation import expanded_inference as expansion
from experiments.relay_distillation.expanded_analysis import digest, read, require
from experiments.relay_distillation.fit_evaluate import (
    check_manifest,
    encoded,
    evaluate_fork,
    load_offsets,
    locked,
    name_of,
)
from experiments.relay_distillation.train import ROOT

ARMS = ("independent", "paired")
REFERENCE = "bcb9f8b03c4ab287206799bec613debeee25554f29f3e829053feff24611a1c5"
REFERENCE_ARCHIVE = "c8165b1f77fecc3748a97383f68d9a071fd30cf93a2c2202e0aeae84379765b5"


def reference_identity(directory):
    closure = read(directory / "closed.json")
    require(
        digest(directory / "closed.json") == REFERENCE and closure["count"] == 36864,
        "Expected the sealed earlier CUDA comparison",
    )
    require(
        digest(directory / "protocol.json") == closure["protocol_sha256"],
        "Reference protocol changed",
    )
    for route in ("teacher", "zero", "trained"):
        require(
            digest(directory / route / "closed.json") == closure["routes"][route],
            f"Reference route changed: {route}",
        )
    return read(directory / "protocol.json")


def anchor_replay(host, directory, inputs):
    """Replay the two opposed donors of the first fitted description, blind to model output."""
    import json

    matches = {}
    for route in ("teacher", "zero"):
        route_dir = directory / route
        archive = read(route_dir / "closed.json")["files"]
        counts = {"decisions": 0, "forks": 0}
        for table, display, form, donor, clause in (inputs[0], inputs[2]):
            require(
                display == "fitted" and clause == 0 and form == "source_train1",
                "Incorrect preselected calibration fork",
            )
            relative = f"{display}/{name_of(table, form, donor, clause)}"
            file = route_dir / relative
            require(
                digest(file) == archive[relative],
                "Reference calibration samples changed",
            )
            expected = [json.loads(line) for line in file.read_bytes().splitlines()]
            current = evaluate_fork(host, route, table, form, donor, clause)
            for old, new in zip(expected, current, strict=True):
                require(
                    old == dict(new, display=display),
                    f"Anchor replay differs: {route}/{relative}",
                )
            counts["decisions"] += len(current)
            counts["forks"] += 1
        require(counts == {"decisions": 96, "forks": 2}, "Missing calibration samples")
        matches[route] = counts
    return matches


def evaluate(args):
    seal = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    require(
        args.seal == seal
        and not subprocess.check_output(
            ["git", "status", "--porcelain", "-uno"], cwd=ROOT
        ),
        "Expected a clean sealed evaluation checkout",
    )
    require(
        not args.out.resolve().is_relative_to(ROOT),
        "Place receipts outside the sealed checkout",
    )
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_interop_threads(1)
    prior = reference_identity(args.reference)
    require((args.training / "closed.json").is_file(), "Both arms must have closed")
    training = {}
    offsets = {}
    for arm in ARMS:
        folder = args.training / arm
        root_closure = read(args.training / "closed.json")
        require(
            root_closure["final_opened"] is False
            and root_closure["updates_per_arm"] == 64
            and root_closure["arms"][arm] == digest(folder / "closed.json")
            and root_closure["lock_sha256"] == digest(args.training / "lock.json"),
            "Inconsistent training closure",
        )
        info = read(folder / "closed.json")
        require(
            info["arm"] == arm
            and info["updates"] == 64
            and info["final_opened"] is False,
            "Incorrect training arm or checkpoint",
        )
        require(
            digest(folder / "offsets.pt") == info["offsets_sha256"]
            and digest(folder / "steps.json") == info["history_sha256"],
            "Training files changed",
        )
        tensor = load_offsets(folder / "offsets.pt")
        require(
            tuple(tensor.shape) == (8, 3584)
            and expansion.tensor_sha(tensor) == info["offset_tensor_sha256"],
            "Training offset tensor differs",
        )
        training[arm] = info
        offsets[arm] = tensor
    with locked(args.out, "evaluation"):
        host, identity = expansion.open_cuda_host(args.checkpoint)
        require(
            encoded(identity) == encoded(prior["archived_base"])
            and host.reference.label_ids == prior["label_ids"],
            "Evaluation checkpoint or tokenizer differs",
        )
        check_manifest(
            args.out / "protocol.json",
            dict(
                seal=seal,
                training=training,
                training_closed_sha256=digest(args.training / "closed.json"),
                reference_closed_sha256=REFERENCE,
                host=identity,
                labels=host.reference.label_ids,
                gpu=torch.cuda.get_device_name(),
                backend=torch.__version__,
                final_opened=False,
            ),
        )
        protocol_sha = digest(args.out / "protocol.json")
        inputs = list(expansion.forks())
        with torch.inference_mode():
            host.offsets.zero_()
            check_manifest(
                args.out / "anchors.json", anchor_replay(host, args.reference, inputs)
            )
            print(
                expansion.utc_now(),
                "192 CUDA reference judgments exactly replayed",
                flush=True,
            )
            routes = {
                arm: expansion.evaluate_route(
                    host, arm, args.out, inputs, offsets[arm], protocol_sha
                )
                for arm in ARMS
            }
        check_manifest(
            args.out / "closed.json",
            dict(
                protocol_sha256=protocol_sha,
                anchors_sha256=digest(args.out / "anchors.json"),
                routes=routes,
                count=24576,
                final_opened=False,
            ),
        )
        print(expansion.utc_now(), "Closed paired endpoints", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "training", "reference", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--seal", required=True)
    evaluate(parser.parse_args())
