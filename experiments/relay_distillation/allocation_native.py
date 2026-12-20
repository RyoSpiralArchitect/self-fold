"""Run the next sealed stage of the early allocation trial on the archived 9B host."""

import argparse
from pathlib import Path
import subprocess

import torch
from torch.nn import functional as F

from experiments.relay_distillation import allocation_panel as panel
from experiments.relay_distillation import allocation_evidence as scoring
from experiments.relay_distillation.active_edit_score import inputs_for_fit
from experiments.relay_distillation.active_edit_panel import ROOT, file_hash, identify, read, require, rows
from experiments.relay_distillation.address_token_native import token_positions
from experiments.relay_distillation.edit_learning_native import (
    answer_logits, as_cpu, measure_banks, patch, training_examples,
)
from experiments.relay_distillation.edit_learning_panel import POSITIONS
from experiments.relay_distillation.row_priority_native import attach_weights
from experiments.relay_distillation.fit_evaluate import check_manifest, encoded, locked, sha
from experiments.relay_distillation.report_reentry_native import open_endpoint
from experiments.relay_distillation.word_transfer_native import PRIOR_RUNTIME, PRIOR_RUNTIME_SHA, archive_control


def resume(device, start):
    size = (42, 2, len(POSITIONS))
    initial = torch.ones(size, dtype=torch.float32, device=device) if start is None else torch.tensor(
        start["gain"], device=device, dtype=torch.float32)
    require(initial.shape == size, "Invalid gain dimensions")
    gain = torch.nn.Parameter(initial)
    optimizer = torch.optim.Adam([gain], lr=0.1, betas=(0.9, 0.999), eps=1e-8, weight_decay=0, foreach=False)
    if start is not None:
        scoring.verify_step(start, start["step"])
        optimizer.state[gain] = dict(
            step=torch.tensor(float(start["step"]), dtype=torch.float32, device="cpu"),
            exp_avg=gain.new_tensor(start["m"]), exp_avg_sq=gain.new_tensor(start["v"]))
    return gain, optimizer


def step_record(gain, optimizer, loss_before, norm):
    state = optimizer.state[gain]
    n = int(state["step"].item())
    result = dict(step=n, adam_step=n, loss_before=loss_before, grad_norm=norm,
                  gain=gain.detach().cpu().tolist(), grad=gain.grad.detach().cpu().tolist(),
                  m=state["exp_avg"].cpu().tolist(), v=state["exp_avg_sq"].cpu().tolist())
    scoring.verify_step(result, n)
    return result


def train(host, examples, start, stop):
    gain, optimizer = resume(host.reference.device, start)
    history = []
    for step in range(1 if start is None else start["step"]+1, stop+1):
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for initial, selected, idx, prompts, target, weights, expected in examples:
            state = patch(initial, selected, gain, idx)
            logits = answer_logits(host, state, prompts)
            if step == 1:
                with torch.no_grad():
                    ref, _ = host.read(as_cpu(state), [q["text"] for q in prompts])
                require(torch.equal(logits.detach(), ref) and torch.equal(logits.detach(), expected),
                        "Differentiable, native and screened copy logits must match")
            signed = target * (logits[:, 0] - logits[:, 1])
            loss = (F.softplus(1 - signed) * weights).mean() / len(examples)
            loss.backward()
            losses.append(loss.detach())
        require(gain.grad is not None and torch.isfinite(gain.grad).all().item(), "Invalid gain gradient")
        norm = gain.grad.norm().item()
        require(step != 1 or norm > 0, "Zero initial gradient")
        optimizer.step()
        with torch.no_grad():
            gain.clamp_(0, 3)
        record = step_record(gain, optimizer, torch.stack(losses).sum().item(), norm)
        require(record["step"] == step, "Adam step changed")
        history.append(record)
        print("update", step, "loss before", record["loss_before"], flush=True)
    return history


def fit(host, ids, out, plan):
    units, cases, cells = panel.collect(panel.ACQUISITION)
    by_id = {identify(u): u for u in units}
    screen = {(r["id"], r["recipient_op"], r["source_op"]): r["cells"]["copy"]["judgments"]
              for r in rows(panel.HERE / "screen/records.jsonl.gz")}
    traces, replays, budgets = {}, {}, {}
    for model, (start, stop) in plan.items():
        chosen = scoring.selection()[model]
        print(model, len(chosen), "directions", flush=True)
        selected = inputs_for_fit(model, chosen, by_id)
        replay = []
        plain = training_examples(host, ids, replay, (selected, cases, cells))
        examples = attach_weights(plain, selected, {uid: [1.0]*4 for uid in chosen}, screen)
        replays[model] = replay
        traces[model] = train(host, examples, start, stop)
        budgets[model] = scoring.budget(start, stop)
        check_manifest(out / f"{model}.json", dict(replay=replay, history=traces[model], budget=budgets[model]))
        del examples, plain
    check_manifest(out / "replay.json", replays)
    check_manifest(out / "traces.json", traces)
    return dict(traces_sha256=file_hash(out / "traces.json"), budgets=budgets,
                replay_judgments=sum(map(len, replays.values())) * 8)


def verify_checkout(args, inputs):
    def git(*cmd):
        return subprocess.check_output(["git", *cmd], cwd=ROOT, text=True).strip()

    require(git("rev-parse", "HEAD") == args.seal and not git("status", "--porcelain"),
            "The run requires a clean sealed checkout")
    require(not args.out.resolve().is_relative_to(ROOT) and file_hash(PRIOR_RUNTIME) == PRIOR_RUNTIME_SHA,
            "External output and archived native host required")
    for path in (panel.PROTOCOL, Path(__file__), Path(panel.__file__), Path(scoring.__file__),
                 Path(__file__).with_name("allocation_choice.py"),
                 *(ROOT / relative for relative in inputs)):
        relative = path.resolve().relative_to(ROOT.resolve())
        require(git("rev-parse", f"HEAD:{relative}") == git("hash-object", str(path)),
                f"Input missing from seal: {relative}")


def run(args):
    stage, out = args.stage, args.out
    inputs = scoring.bindings(stage)
    verify_checkout(args, inputs)
    if stage in panel.TRAIN:
        plan = scoring.jobs(stage)
    else:
        values = scoring.gains(stage)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    out.mkdir(parents=True, exist_ok=True)
    with locked(out, "run"):
        require(not (out / "closed.json").exists(), "Already closed")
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
            result = fit(host, ids, out, plan)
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


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=(*panel.MEASURE, *panel.TRAIN))
    for name in ("checkpoint", "training", "evaluation", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--seal", required=True)
    run(cli.parse_args())
