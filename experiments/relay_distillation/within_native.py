"""Run the next sealed stage of the matched within-pool trial on the archived 9B host."""

import argparse
from pathlib import Path
import subprocess

import torch

from provenance.six_updates_20261222 import unit_copy
from experiments.relay_distillation import allocation_native, edit_learning_native

from experiments.relay_distillation import within_panel as panel
from experiments.relay_distillation import within_evidence as scoring
from experiments.relay_distillation.allocation_native import train
from experiments.relay_distillation.active_edit_score import inputs_for_fit
from experiments.relay_distillation.active_edit_panel import ROOT, file_hash, identify, read, require, rows
from experiments.relay_distillation.address_token_native import token_positions
from experiments.relay_distillation.edit_learning_native import (
    measure_banks, training_examples,
)
from experiments.relay_distillation.edit_learning_panel import POSITIONS
from experiments.relay_distillation.row_priority_native import attach_weights
from experiments.relay_distillation.fit_evaluate import check_manifest, encoded, locked, sha
from experiments.relay_distillation.report_reentry_native import open_endpoint
from experiments.relay_distillation.word_transfer_native import PRIOR_RUNTIME, PRIOR_RUNTIME_SHA, archive_control


def fit(host, ids, out, plan):
    units, cases, cells = panel.collect(panel.ACQUISITION)
    by_id = {identify(u): u for u in units}
    screen = {(r["id"], r["recipient_op"], r["source_op"]): r["cells"]["copy"]["judgments"]
              for r in rows(panel.prior.HERE / "screen/records.jsonl.gz")}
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
                 Path(__file__).with_name("within_choice.py"),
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
        values = scoring.gains(stage)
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
