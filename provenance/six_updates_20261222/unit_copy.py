"""Study-local native entry point after a signed-zero mismatch at gain one.

All original experiment modules remain unchanged. Bind the correction in
the two consumers for this process only. The original exact splice hash,
gradient, optimizer, native logit and receipt checks remain in force.
"""

import argparse
from pathlib import Path
import subprocess

import torch

from experiments.relay_distillation import allocation_native as optimizer
from experiments.relay_distillation import edit_learning_native as base
from experiments.relay_distillation import six_native as runner, six_panel as panel

ORIGINAL = base.patch


def restore_zero(moved, source, scale):
    """For an exact unit splice, retain the sign of a negative source zero.

    -(+0 - x) is -0 when x is either signed zero, with derivative +1.
    Leave every nonzero value untouched for the byte comparison.
    """
    mask = (scale == 1) & (source == 0) & torch.signbit(source) & (moved == 0)
    return torch.where(mask, -(torch.zeros_like(moved) - moved), moved)


def exact_patch(recipient, selected, gain, indices):
    original = ORIGINAL(recipient, selected, gain, indices)
    scales = gain.expand(len(original.layers), 2, len(base.POSITIONS))
    result = []
    for layer, (outputs, inputs) in enumerate(zip(original.layers, selected, strict=True)):
        pair = []
        for kind, (out, src) in enumerate(zip(outputs, inputs, strict=True)):
            x = out.index_select(-2, indices)
            z = restore_zero(x, src, scales[layer, kind].view(1, 1, -1, 1))
            pair.append(out.index_copy(-2, indices, z))
        result.append(tuple(pair))
    return base.FullSnapshot(tuple(result), original.next_pos)


def run(args):
    panel.require(base.patch is optimizer.patch is ORIGINAL, "Different gain implementation")
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=panel.ROOT, text=True).strip()

    sources = {}
    for file in (Path(__file__), panel.HERE / "COPY.md", Path(base.__file__), Path(optimizer.__file__),
                 Path(runner.__file__)):
        path = file.resolve().relative_to(panel.ROOT)
        panel.require(git("rev-parse", f"{args.seal}:{path}") == git("hash-object", str(path)),
                      "Copy correction not in seal")
        sources[str(path)] = runner.file_hash(file)
    runner.check_manifest(args.out / "unit_copy.json",
                          dict(stage=args.stage, seal=args.seal, sources=sources,
                               change="preserve negative source zero at exact gain one"))
    # measurement and training_examples resolve base.patch. The training loop
    # resolves optimizer.patch, which was imported by name at module load time.
    base.patch = optimizer.patch = exact_patch
    try:
        runner.run(args)
    finally:
        base.patch = optimizer.patch = ORIGINAL


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=(*panel.MEASURE, *panel.TRAIN))
    for name in ("checkpoint", "training", "evaluation", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--seal", required=True)
    run(cli.parse_args())
