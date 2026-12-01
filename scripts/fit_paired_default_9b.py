"""Fit the paired four-row objective on the matched 9B input-order curriculum."""

import argparse
from collections import Counter
import json
from shutil import copyfile
from pathlib import Path
import subprocess
import tarfile
from tempfile import TemporaryDirectory

import fit_input_order_only as old
import fit_paired_role_writer as prior
from fit_paired_row_objectives import ARCHIVE, fit_arm
import fit_writer_order_tags as order
from run_gemma_scale import host_for
from selffold.records import RunStore, digest, file_sha
from selffold.structured_report_writer import attach_writer, detach_writer

STUDY = prior.ROOT / "provenance/paired_default_9b_20261202"
CONTROL = old.CANDIDATE
CANDIDATE = "paired_rows"
OBJECTIVE = "combined"
ARMS = {CONTROL: old.ARMS[CONTROL], CANDIDATE: old.ARMS[CONTROL]}
BASELINE_ARCHIVE = old.STUDY / "run.tgz"
BASELINE_SHA = "5964859bc79ca530ee7c884639fbfa5b473dfcdcccaf9cc417a3a9553ee3189d"
RAW_FILES = (
    "binding.json",
    "host.json",
    "sample_sha.json",
    "compute.json",
    "fit_closed.json",
    f"{CANDIDATE}/{OBJECTIVE}.npz",
    f"{CANDIDATE}/{OBJECTIVE}_training.jsonl",
    "reports.jsonl",
)
# The archived fit reached evaluate() after its backbone check, before receipts were emitted.
HISTORICAL_RAW_SHA = "96db7f7c3dcfbaf8db4dd449f90701f7c17539776addfb3992ea79be0099b6a5"
GENERATION_RECEIPT = "generation_verified.json"


def checked_data(baseline):
    old.replay(baseline)
    prepared = old.inputs()
    _, _, _, variants, batches, _ = prepared
    queries = variants[CONTROL]
    paired_fields = ("menu", "pattern", "rotation", "display", "output", "rows")
    for batch in batches:
        for i, j in zip(batch[::2], batch[1::2], strict=True):
            a, b = queries[i], queries[j]
            if (
                any(a[key] != b[key] for key in paired_fields)
                or (a["default"], b["default"]) != (0, 1)
                or a["bit"] == b["bit"]
                or a["values"][:4] != b["values"][:4]
                or a["values"][4] == b["values"][4]
                or i // 512 != j // 512
            ):
                raise ValueError("Mismatched donor pair in the frozen curriculum")
    return prepared


def binding(prepared, baseline, seal):
    return dict(
        study=old.binding(prepared, seal),
        plan=file_sha(STUDY / "PLAN.md"),
        baseline=BASELINE_SHA,
        baseline_source=prior.read(baseline / "binding.json")["source"],
        initial=file_sha(baseline / "initial.npz"),
        objective=OBJECTIVE,
    )


def evaluate(prepared, baseline, candidate_reports):
    cfg, actor, names, _, _, panels = prepared
    baseline_reports = [
        r for r in prior.read_lines(baseline / "reports.jsonl") if r["arm"] == CONTROL
    ]
    if len(candidate_reports) != len(baseline_reports) or any(
        r["arm"] != CANDIDATE for r in candidate_reports
    ):
        raise ValueError("Unexpected candidate report coverage or arm")
    reports = {
        (r["arm"], r["panel"], r["id"]): r for r in baseline_reports + candidate_reports
    }
    if len(reports) != len(baseline_reports) + len(candidate_reports):
        raise ValueError("Duplicate report")
    outcomes = order.score(
        cfg, actor, names, panels, reports, prior.banks_from(ARCHIVE, cfg), arms=ARMS
    )
    entries = order.summarize_routes(
        outcomes, old.PANELS, (*ARMS, "L", "oracle"), ((CONTROL, CANDIDATE),)
    )
    historical = prior.read(baseline / "summary.json")["panels"]
    for panel in old.PANELS:
        for arm in (CONTROL, "L", "oracle"):
            if (
                old.json_data(entries[panel]["arms"][arm])
                != historical[panel]["arms"][arm]
            ):
                raise ValueError(f"Frozen comparison changed: {panel}/{arm}")
    return outcomes, dict(
        panels=entries,
        primary=order.primary_gate(entries, CANDIDATE, control_arm=CONTROL),
        stops={
            arm: dict(Counter(r["stop"] for k, r in reports.items() if k[0] == arm))
            for arm in ARMS
        },
    )


def run(prepared, baseline, folder, checkpoint, seal):
    if folder.resolve().is_relative_to(prior.ROOT):
        raise ValueError("Use an output directory outside the source checkout")
    git = ["git", "-C", str(prior.ROOT)]
    if subprocess.check_output(
        [*git, "rev-parse", "HEAD"], text=True
    ).strip() != seal or (subprocess.check_output([*git, "status", "--porcelain"])):
        raise ValueError("Need exact clean source")
    cfg, _, names, variants, batches, panels = prepared
    store = RunStore(folder)
    store.write("binding.json", binding(prepared, baseline, seal))
    host, identity = host_for("9b", checkpoint)
    backbone = prior.parameter_sha(host.model)
    turn = host.tokenizer.convert_tokens_to_ids("<end_of_turn>")
    if turn not in host.tokenizer.all_special_ids:
        raise ValueError("Expected the native special turn terminator")
    host.eos_ids.add(turn)
    receipt = dict(identity=identity, base=backbone, stop_ids=sorted(host.eos_ids))
    if old.json_data(receipt) != prior.read(baseline / "host.json"):
        raise ValueError("Backbone, checkpoint files or stops differ from the control")
    store.write("host.json", receipt)
    samples = [order.encode(host, q, names) for q in variants[CONTROL]]
    lengths = [len(s[0]) for s in samples]
    exposures = old.exposure_manifest({CONTROL: variants[CONTROL]}, {CONTROL: lengths})
    if (
        old.json_data(exposures[CONTROL])
        != prior.read(baseline / "exposures.json")[CONTROL]
    ):
        raise ValueError("Candidate exposures differ from the control")
    for batch in batches:
        for i, j in zip(batch[::2], batch[1::2], strict=True):
            left, right = samples[i][2], samples[j][2]
            if any(a[1] != b[1] for a, b in zip(left, right, strict=True)):
                raise ValueError("Paired action branches are misaligned")
    store.write("sample_sha.json", digest(samples))
    compute = dict(
        steps=len(batches),
        exposures=len(samples),
        total_tokens=sum(lengths),
        supervised_tokens=sum(len(s[0]) - s[1] for s in samples),
        padded_tokens=sum(len(b) * max(lengths[i] for i in b) for b in batches),
    )
    if compute != prior.read(baseline / "compute.json"):
        raise ValueError("Compute differs from the frozen control")
    store.write("compute.json", compute)
    adapters = attach_writer(host, cfg)
    try:
        print(CANDIDATE, "fit", len(batches), flush=True)
        fitted = fit_arm(
            host,
            adapters,
            samples,
            batches,
            cfg,
            OBJECTIVE,
            RunStore(folder / CANDIDATE),
            initial=baseline / "initial.npz",
            expected_parameters=old.PARAMETERS,
        )
        endpoint = folder / CANDIDATE / f"{OBJECTIVE}.npz"
        store.write("fit_closed.json", {"endpoint": fitted})
        if file_sha(endpoint) != fitted:
            raise ValueError("Candidate endpoint changed")
        prior.restore(adapters, endpoint)
        old.generate(host, panels, store, CANDIDATE)
    finally:
        detach_writer(host, adapters)
    after = prior.parameter_sha(host.model)
    if after != backbone:
        raise ValueError("Frozen backbone changed")
    store.write(
        GENERATION_RECEIPT, dict(before=backbone, after=after, files=raw_hashes(folder))
    )
    close_run(prepared, baseline, store)


def close_run(prepared, baseline, store):
    folder = store.path
    verify_fit(prepared, baseline, folder)
    outcomes, summary = evaluate(
        prepared, baseline, prior.read_lines(folder / "reports.jsonl")
    )
    for name, value in (("outcomes.json", outcomes), ("summary.json", summary)):
        if (folder / name).exists():
            if digest(prior.read(folder / name)) != digest(old.json_data(value)):
                raise ValueError(f"Existing reduction disagrees: {name}")
        else:
            store.write(name, value)
    store.write("closed.json", hashes(folder))


def raw_hashes(folder):
    return {name: file_sha(folder / name) for name in RAW_FILES}


def verify_generation(folder):
    files = raw_hashes(folder)
    receipt = folder / GENERATION_RECEIPT
    if receipt.is_file():
        backbone = prior.read(folder / "host.json")["base"]
        if prior.read(receipt) != dict(before=backbone, after=backbone, files=files):
            raise ValueError(
                "Generation receipt differs from the saved backbone or raw files"
            )
    elif digest(files) != HISTORICAL_RAW_SHA:
        raise ValueError("Missing post-generation verification for this run")


def finish_saved(prepared, baseline, original, output):
    original, output = original.resolve(), output.resolve()
    if output.is_relative_to(original) or output.is_relative_to(prior.ROOT):
        raise ValueError(
            "Choose a new output outside the original run and the checkout"
        )
    if (original / "closed.json").exists():
        raise ValueError("Use --reduce to replay a closed run")
    verify_generation(original)
    dest = RunStore(output)
    for name in (*RAW_FILES, GENERATION_RECEIPT, "outcomes.json", "summary.json"):
        if (original / name).is_file():
            target = output / name
            target.parent.mkdir(exist_ok=True, parents=True)
            copyfile(original / name, target)
    close_run(prepared, baseline, dest)


def hashes(folder):
    return {
        str(p.relative_to(folder)): file_sha(p)
        for p in sorted(folder.rglob("*"))
        if p.is_file() and p != folder / "closed.json"
    }


def verify_fit(prepared, baseline, folder):
    verify_generation(folder)
    declared = prior.read(folder / "binding.json")
    if binding(prepared, baseline, declared["study"]["source"]) != declared:
        raise ValueError("Bound study inputs changed")
    for filename in ("host.json", "compute.json"):
        if file_sha(folder / filename) != file_sha(baseline / filename):
            raise ValueError(f"Archived fit differs in {filename}")
    trace = prior.read_lines(folder / CANDIDATE / f"{OBJECTIVE}_training.jsonl")
    if [r["indices"] for r in trace] != prepared[4] or file_sha(
        folder / CANDIDATE / f"{OBJECTIVE}.npz"
    ) != prior.read(folder / "fit_closed.json")["endpoint"]:
        raise ValueError("Exposure schedule or endpoint differs")


def replay(prepared, baseline, folder):
    if hashes(folder) != prior.read(folder / "closed.json"):
        raise ValueError("Run archive changed")
    verify_fit(prepared, baseline, folder)
    reports = prior.read_lines(folder / "reports.jsonl")
    outcomes, summary = evaluate(prepared, baseline, reports)
    for name, value in (("outcomes.json", outcomes), ("summary.json", summary)):
        if digest(prior.read(folder / name)) != digest(old.json_data(value)):
            raise ValueError(f"Outcome replay differs: {name}")
    return dict(
        replay_exact=True, new_reports=len(reports), route_presentations=len(outcomes)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--run", type=Path)
    mode.add_argument("--reduce", type=Path)
    mode.add_argument("--finish", type=Path, metavar="ORIGINAL_RUN")
    parser.add_argument("--finished-output", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--seal")
    args = parser.parse_args()
    if file_sha(BASELINE_ARCHIVE) != BASELINE_SHA:
        raise ValueError("Wrong baseline archive")
    with TemporaryDirectory(prefix="paired-default-baseline-") as tmp:
        with tarfile.open(BASELINE_ARCHIVE) as archive:
            archive.extractall(tmp, filter="data")
        baseline = Path(tmp) / "run"
        prepared = checked_data(baseline)
        if args.check:
            print(
                json.dumps(
                    dict(pairs=1024, updates=len(prepared[4]), objective=OBJECTIVE)
                )
            )
        elif args.reduce:
            print(json.dumps(replay(prepared, baseline, args.reduce)))
        elif args.finish:
            if not args.finished_output:
                parser.error("--finish requires a new --finished-output")
            finish_saved(prepared, baseline, args.finish, args.finished_output)
        else:
            if not args.checkpoint or not args.seal:
                parser.error("--run requires --checkpoint and --seal")
            run(prepared, baseline, args.run, args.checkpoint, args.seal)
