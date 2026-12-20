"""Run one stage of the reciprocal comparison with the unchanged four-update native learner."""

import argparse
from pathlib import Path
import subprocess

import torch

from experiments.relay_distillation import reciprocal_selection_panel as panel
from experiments.relay_distillation import reciprocal_selection_score as scoring
from experiments.relay_distillation.active_edit_native import fit
from experiments.relay_distillation.active_edit_panel import ROOT, file_hash, read, require
from experiments.relay_distillation.address_token_native import token_positions
from experiments.relay_distillation.edit_learning_native import measure_banks
from experiments.relay_distillation.edit_learning_panel import POSITIONS
from experiments.relay_distillation.fit_evaluate import check_manifest, encoded, locked, sha
from experiments.relay_distillation.report_reentry_native import open_endpoint
from experiments.relay_distillation.word_transfer_native import PRIOR_RUNTIME, PRIOR_RUNTIME_SHA, archive_control


def verify_checkout(args, inputs):
    def git(*cmd):
        return subprocess.check_output(["git", *cmd], cwd=ROOT, text=True).strip()

    require(git("rev-parse", "HEAD") == args.seal and not git("status", "--porcelain"),
            "The run requires a clean sealed checkout")
    require(not args.out.resolve().is_relative_to(ROOT) and file_hash(PRIOR_RUNTIME) == PRIOR_RUNTIME_SHA,
            "External output and archived native host required")
    for path in (panel.PROTOCOL, Path(__file__), Path(panel.__file__), Path(scoring.__file__),
                 *(ROOT / relative for relative in inputs)):
        relative = path.resolve().relative_to(ROOT.resolve())
        require(git("rev-parse", f"HEAD:{relative}") == git("hash-object", str(path)),
                f"Input missing from seal: {relative}")


def run(args):
    stage, out = args.stage, args.out
    inputs = scoring.bindings(stage)
    verify_checkout(args, inputs)
    if stage == "fit":
        selection = scoring.checked_selection()
    else:
        values = scoring.gain_values(stage)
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
        if stage == "fit":
            result = fit(host, ids, out, selection, panel.collect(panel.ACQUISITION))
        else:
            gains = {key: torch.tensor(value, device=host.reference.device, dtype=torch.float32)
                     for key, value in values.items()}
            banks = ((block, panel.collect((block,))) for block in panel.PHASES[stage])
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
    cli.add_argument("stage", choices=(*panel.PHASES, "fit"))
    for name in ("checkpoint", "training", "evaluation", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--seal", required=True)
    run(cli.parse_args())
