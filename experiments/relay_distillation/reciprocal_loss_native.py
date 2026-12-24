"""Run the next sealed stage of the reciprocal loss comparison on the archived 9B host."""

import argparse
from base64 import b64encode
import gzip
import struct
from pathlib import Path
import subprocess

import torch
from torch.nn import functional as F

from provenance.six_updates_20261222 import unit_copy
from experiments.relay_distillation import allocation_native, edit_learning_native

from experiments.relay_distillation import reciprocal_loss_panel as panel
from experiments.relay_distillation import reciprocal_loss_evidence as scoring
from experiments.relay_distillation.edit_learning_panel import grouped
from experiments.relay_distillation.active_edit_score import inputs_for_fit
from experiments.relay_distillation.active_edit_panel import ROOT, file_hash, identify, read, require, rows
from experiments.relay_distillation.address_token_native import token_positions
from experiments.relay_distillation.edit_learning_native import (
    measure_banks, training_examples,
)
from experiments.relay_distillation.edit_learning_panel import POSITIONS
from experiments.relay_distillation.row_priority_native import attach_weights
from experiments.relay_distillation.fit_evaluate import check_manifest, encoded, locked, sha, write_atomic
from experiments.relay_distillation.report_reentry_native import open_endpoint
from experiments.relay_distillation.word_transfer_native import PRIOR_RUNTIME, PRIOR_RUNTIME_SHA, archive_control


def train(host, examples, start, stop, arm, selected):
    order = [(donors, cue, i, j) for (donors, cue), moves in grouped(selected).items() for i, j in moves]
    ids = [f"{donors[0]}:{cue}:{i}:{j}" for donors, cue, i, j in order]
    scoring.check_order(ids)
    require(ids == [identify(x) for x in selected] and len(examples) == 24, "Gradient layout")
    gain, optimizer = allocation_native.resume(host.reference.device, start)
    history, components = [], []
    for step in range(1 if start is None else start["step"]+1, stop+1):
        optimizer.zero_grad(set_to_none=True)
        pieces, means, donors = [], [], []
        for z, (initial, chosen, idx, prompts, target, mask, expected) in enumerate(examples):
            state = edit_learning_native.patch(initial, chosen, gain, idx)
            logits = edit_learning_native.answer_logits(host, state, prompts)
            if step == 1:
                with torch.no_grad():
                    ref, _ = host.read(edit_learning_native.as_cpu(state), [q["text"] for q in prompts])
                require(torch.equal(logits.detach(), ref) and torch.equal(logits.detach(), expected),
                        "Native, differentiable and screened copy differ")
            signed = target * (logits[:, 0] - logits[:, 1])
            avg = (F.softplus(1-signed)*mask).mean()
            # Release this donor's computation graph before loading the next donor.
            derivative, = torch.autograd.grad(avg/len(examples), gain)
            pieces.append(derivative.detach().clone())
            means.append(avg.detach())
            donors.append(dict(direction=ids[z//2], donor=order[z//2][0][z%2],
                               signs=target.int().tolist(), logits=logits.detach().tolist(), mean=avg.item(),
                               grad=b64encode(struct.pack("<336f", *derivative.flatten().tolist())).decode("ascii")))
        directional = [((a+b)/2).item() for a, b in zip(means[::2], means[1::2], strict=True)]
        weights = scoring.multipliers(arm, directional)
        losses = []
        for z, (part, avg) in enumerate(zip(pieces, means, strict=True)):
            weight = weights[z//2]
            contribution = part*weight
            if z == 0:
                gain.grad = contribution
            else:
                gain.grad.add_(contribution)
            losses.append((avg/len(examples))*weight)
        require(gain.grad is not None and torch.isfinite(gain.grad).all().item(), "Invalid gradient")
        norm = gain.grad.norm().item()
        require(step != 1 or norm > 0, "Zero initial gradient")
        optimizer.step()
        with torch.no_grad():
            gain.clamp_(0, 3)
        record = allocation_native.step_record(gain, optimizer, torch.stack(losses).sum().item(), norm)
        require(record["step"] == step, "Adam step mismatch")
        history.append(record)
        components.append(dict(step=step, donors=donors, direction_loss=directional, weights=weights))
        print("update", step, "loss before", record["loss_before"], flush=True)
    return history, components


def fit(host, ids, out, plan, arm):
    units, cases, cells = panel.collect(panel.ACQUISITION)
    by_id = {identify(u): u for u in units}
    screen = {(r["id"], r["recipient_op"], r["source_op"]): r["cells"]["copy"]["judgments"]
              for r in rows(panel.prior.HERE / "screen/records.jsonl.gz")}
    traces, replays, budgets, parts = {}, {}, {}, []
    for model, (start, stop) in plan.items():
        chosen = scoring.selection()[model]
        print(model, len(chosen), "directions", flush=True)
        selected = inputs_for_fit(model, chosen, by_id)
        replay = []
        plain = training_examples(host, ids, replay, (selected, cases, cells))
        examples = attach_weights(plain, selected, {uid: [1.0]*4 for uid in chosen}, screen)
        replays[model] = replay
        traces[model], terms = train(host, examples, start, stop, arm, selected)
        parts.extend(dict(fit=model, **item) for item in terms)
        budgets[model] = scoring.budget(start, stop)
        check_manifest(out / f"{model}.json", dict(replay=replay, history=traces[model], terms=terms, budget=budgets[model]))
        del examples, plain
    check_manifest(out / "replay.json", replays)
    check_manifest(out / "traces.json", traces)
    path = out / "parts.jsonl.gz"
    raw = gzip.compress(b"".join(encoded(item) for item in parts), mtime=0)
    if path.exists():
        require(path.read_bytes() == raw, "Refusing to replace training evidence")
    else:
        write_atomic(path, raw)
    return dict(traces_sha256=file_hash(out / "traces.json"), budgets=budgets, parts_sha256=file_hash(path),
                replay_judgments=sum(map(len, replays.values())) * 8)


def verify_checkout(args, inputs):
    def git(*cmd):
        return subprocess.check_output(["git", *cmd], cwd=ROOT, text=True).strip()

    require(git("rev-parse", "HEAD") == args.seal and not git("status", "--porcelain"),
            "The run requires a clean sealed checkout")
    require(not args.out.resolve().is_relative_to(ROOT) and file_hash(PRIOR_RUNTIME) == PRIOR_RUNTIME_SHA,
            "External output and archived native host required")
    for path in (panel.PROTOCOL, Path(__file__), Path(panel.__file__), Path(scoring.__file__),
                 Path(__file__).with_name("reciprocal_loss_score.py"),
                 Path(__file__).with_name("allocation_native.py"),
                 *(ROOT / relative for relative in inputs)):
        relative = path.resolve().relative_to(ROOT.resolve())
        require(git("rev-parse", f"HEAD:{relative}") == git("hash-object", str(path)),
                f"Input missing from seal: {relative}")


def run_checked(args):
    stage, out = args.stage, args.out
    inputs = scoring.bindings(stage)
    verify_checkout(args, inputs)
    if stage in panel.TRAIN:
        plan = scoring.jobs(stage)
    else:
        values = scoring.gains()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    out.mkdir(parents=True, exist_ok=True)
    with locked(out, "run"):
        require(not (out / "closed.json").exists(), "Already closed")
        check_manifest(out / "unit_copy.json", dict(
            stage=stage, seal=args.seal, sources={k: inputs[k] for k in scoring.SOURCES}))
        with torch.no_grad():
            host, native = open_endpoint(args)
            host.offsets.zero_()
            prior = read(PRIOR_RUNTIME)
            require(native == prior["native"], "Unexpected frozen reader")
            ids, _ = token_positions(host.reference, prior)
            control = archive_control(host, ids)
        check_manifest(out / "runtime.json", dict(
            model=native, stage=stage, seal=args.seal, positions=POSITIONS, relay_offsets="zero",
            protocol_sha256=file_hash(panel.PROTOCOL), archive_control_sha256=sha(encoded(control)),
            input_sha256=inputs,
        ))
        if stage in panel.TRAIN:
            result = fit(host, ids, out, plan, stage)
        else:
            gains = {key: torch.tensor(value, device=host.reference.device, dtype=torch.float32)
                     for key, value in values.items()}
            banks = ((block, panel.collect((block,))) for block in panel.MEASURE[stage])
            result = measure_banks(host, ids, out, gains, banks, journal=True)
            result["gains_sha256"] = sha(encoded(values))
        require(not torch.count_nonzero(host.offsets) and all(
            not p.requires_grad and p.grad is None for p in host.reference.model.parameters()),
            "Backbone or offset changed")
        check_manifest(out / "closed.json", dict(
            stage=stage, runtime_sha256=file_hash(out / "runtime.json"), model_updates=0,
            generations=0, calibration_judgments=8, final_opened=False,
            replay_sha256=file_hash(out / "replay.json"), **result))


def run(args):
    """Use the verified splice for screening, differentiable training and scoring."""
    original = unit_copy.ORIGINAL
    require(allocation_native.patch is edit_learning_native.patch is original, "Unexpected splice")
    allocation_native.patch = edit_learning_native.patch = unit_copy.exact_patch
    try:
        run_checked(args)
    finally:
        allocation_native.patch = edit_learning_native.patch = original


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=(*panel.MEASURE, *panel.TRAIN))
    for name in ("checkpoint", "training", "evaluation", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--seal", required=True)
    run(cli.parse_args())
