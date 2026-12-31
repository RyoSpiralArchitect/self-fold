"""Run one sealed, frozen stage of the three source and report interventions."""

import argparse
from datetime import datetime, timezone
import gzip
from pathlib import Path
import subprocess
from types import SimpleNamespace

import torch

from experiments.relay_distillation import role_sources_panel as p, role_sources_receipts as r
from experiments.relay_distillation.address_token_native import token_positions
from experiments.relay_distillation.fit_evaluate import check_manifest, locked, write_atomic
from experiments.relay_distillation.report_cut_timing import append, physical, suffix
from experiments.relay_distillation.report_reentry_native import open_endpoint
from experiments.relay_distillation.word_transfer_native import archive_control
from experiments.relay_distillation.active_edit_panel import file_hash, read, require


def capture(host, text):
    ref = host.reference
    tokens = [ref.tokenizer.bos_token_id] + ref._ids("<start_of_turn>user\n" + text)
    require(len(tokens) <= ref.width == 384 and len(ref.relay) == 8, "Unexpected capture geometry")
    return append(host, None, tokens + ref.relay, ref.width - len(tokens), False)


def identity(state):
    return dict(next_position=state.next_pos, physical=physical(state), sha256=state.sha256())


def generate(env, case):
    full = capture(env.host, case["text"])
    states = {"P": full, "Z": suffix(full, 8)}
    source = {mode: identity(state) for mode, state in states.items()}
    prompts = r.requests(case)
    outputs = {}
    for mode in r.FORMATS:
        key = mode[0]
        report = env.host.reference.report(states[key], prompts[mode], p.CAP)
        outputs[mode] = dict(**report, text_sha256=r.sha(report["text"].encode()),
                             start_sha256=source[key]["sha256"])
    require({k: identity(s) for k, s in states.items()} == source, "Writing changed a shared capture")
    return dict(id=case["id"], source_text_sha256=case["text_sha256"], runtime_sha256=env.signature,
                states=source, requests=prompts, reports=outputs)


def trace(*fields):
    print(datetime.now(timezone.utc).isoformat(timespec="seconds"), *fields, flush=True)


def unit(env, bank, key, produce, verify):
    """Only complete, verified units can be reused after interruption."""
    folder = env.out / "journal" / bank
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (key + ".json")
    if path.exists():
        saved = read(path)
        row = saved["record"]
        require(saved["sha256"] == r.sha(r.canonical(row)), "Journal hash mismatch")
        trace(bank, key, "verified resume")
    else:
        row = produce()
    require(row["runtime_sha256"] == env.signature, "Wrong run")
    verify(row)
    data = r.canonical(row)
    check_manifest(path, dict(sha256=r.sha(data), record=row))
    trace(bank, key, "complete")
    return data


def write_bank(env, bank, panel):
    ref = env.host.reference
    for case in panel["cases"]:
        yield unit(env, bank, case["id"], lambda: generate(env, case),
                   lambda row: r.verify_written(row, case, env.signature, ref.eos, ref.tokenizer))


def check_checkout(args):
    def git(*command):
        return subprocess.check_output(["git", *command], cwd=p.ROOT, text=True).strip()

    require(not args.out.resolve().is_relative_to(p.ROOT) and git("rev-parse", "HEAD") == args.seal
            and not git("status", "--porcelain"), "Use a clean checkout and external outputs")
    require(not (args.out / "closed.json").exists(), "Stage already closed")


def stage_spec(stage, panels):
    if stage == "write":
        return r.writer_settings(), r.WRITE_COUNTS, write_bank, None
    if stage == "move":
        from experiments.relay_distillation.role_sources_move import prepare
    else:
        from experiments.relay_distillation.role_sources_read import prepare
    return prepare(panels)


def run(args):
    check_checkout(args)
    panels = r.banks()
    settings, counts, collect, prepare = stage_spec(args.stage, panels)
    manifest = r.bindings(args.stage, args.seal, settings)
    args.out.mkdir(exist_ok=True, parents=True)
    with locked(args.out, "run"), torch.inference_mode():
        check_checkout(args)
        torch.set_num_threads(2)
        host, native = open_endpoint(args)
        require(native == manifest["model"], "Frozen endpoint changed")
        host.offsets.zero_()
        ids, _ = token_positions(host.reference, read(r.PIN))
        check_manifest(args.out / "runtime.json", manifest)
        check_manifest(args.out / "archive_control.json", archive_control(host, ids))
        require(file_hash(args.out / "archive_control.json")
                == file_hash(p.HERE / p.BLOCKS[0] / "qualification/archive_control.json"),
                "Intact control changed")
        env = SimpleNamespace(host=host, ids=ids, out=args.out,
                              signature=file_hash(args.out / "runtime.json"))
        if prepare:
            prepare(env)
        trace(args.stage, args.seal, "calibrated")
        checksums = {}
        n = 0
        for bank, panel in panels.items():
            raw = b"".join(collect(env, bank, panel))
            n += raw.count(b"\n")
            path = args.out / (bank + ".jsonl.gz")
            if path.exists():
                require(gzip.decompress(path.read_bytes()) == raw, "Sealed block changed")
            else:
                write_atomic(path, gzip.compress(raw, compresslevel=6, mtime=0))
            checksums[bank] = file_hash(path)
        require(n == counts["records"] and not host.offsets.count_nonzero().item(), "Count or offset changed")
        check_checkout(args)
        closure = dict(stage=args.stage, model_updates=0, final_opened=False, calibration_judgments=8,
                       records_sha256=checksums, runtime_sha256=env.signature,
                       archive_control_sha256=file_hash(args.out / "archive_control.json"), **counts)
        check_manifest(args.out / "closed.json", closure)
        trace(args.stage, "closed", n)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("write", "move", "read"))
    for item in ("checkpoint", "training", "evaluation", "out"):
        cli.add_argument("--" + item, type=Path, required=True)
    cli.add_argument("--seal", required=True)
    torch.set_num_interop_threads(1)
    run(cli.parse_args())
