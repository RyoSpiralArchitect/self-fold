"""Audit only the table at which the first copy screen failed, without scoring any transfers."""

import argparse
from pathlib import Path

import torch

from experiments.relay_distillation import edit_learning_native as base, six_panel as panel
from experiments.relay_distillation import six_evidence as scoring, six_native as runner


def compare(gain_state, reference):
    diffs = []
    for layer, (left, right) in enumerate(zip(gain_state.layers, reference.layers, strict=True)):
        for kind, a, b in zip(("key", "value"), left, right, strict=True):
            panel.require(a.dtype == b.dtype == torch.bfloat16 and a.shape == b.shape, "Geometry")
            for point in (a.view(torch.int16) != b.view(torch.int16)).nonzero():
                idx = tuple(point.tolist())
                diffs.append(dict(layer=layer, kind=kind, index=list(idx),
                                  computed=float(a[idx]), direct=float(b[idx]),
                                  computed_bits=int(a.view(torch.int16)[idx]) & 65535,
                                  direct_bits=int(b.view(torch.int16)[idx]) & 65535))
    return diffs


@torch.no_grad()
def run(args):
    runner.verify_checkout(args, scoring.bindings("screen"))
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    args.out.mkdir(parents=True, exist_ok=False)
    host, native = runner.open_endpoint(args)
    host.offsets.zero_()
    prior = panel.read(runner.PRIOR_RUNTIME)
    panel.require(native == prior["native"], "Unexpected reader")
    ids, _ = runner.token_positions(host.reference, prior)
    control = runner.archive_control(host, ids)
    units, cases, ref = panel.collect(("pine2",))
    grouped = base.grouped([u for u in units if u["table"] == "word-transfer-eyedroppers-09"])
    panel.require(len(grouped) == 1, "Failed table")
    (group, directions), = grouped.items()
    replay, summary = [], []
    pair, states = base.replay_pair(host, ids, cases, ref, group, directions, replay)
    device = host.reference.device
    for i, j in directions:
        for donor, case in enumerate(pair):
            src, dst = states[donor, i], states[donor, j]
            initial, selected, idx = base.inputs(src, dst, device)
            direct, positions = base.exchange(src, dst, base.POSITIONS)
            computed = base.as_cpu(base.patch(initial, selected, torch.ones(1, device=device), idx))
            a, b = computed.sha256(), direct.sha256()
            diffs = compare(computed, direct)
            panel.require(bool(diffs) == (a != b), "Hash mismatch not explained by BF16 differences")
            summary.append(dict(id=case["id"], origin=i, destination=j, positions=positions,
                                computed=a, direct=b, differences=diffs))
            print(case["id"], i, j, len(diffs), diffs[:2], flush=True)
    runner.check_manifest(args.out / "audit.json", dict(
        seal=args.seal, protocol_sha256=runner.file_hash(panel.PROTOCOL),
        archive_control_sha256=runner.sha(runner.encoded(control)), calibration_judgments=8,
        replay_judgments=8*len(replay), replay=replay, transfer_judgments=0,
        updates=0, results=summary))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "training", "evaluation", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--seal", required=True)
    run(cli.parse_args())
