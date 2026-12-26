"""Run one frozen intervention in an isolated checkout."""
import argparse
import gzip
from pathlib import Path
from types import SimpleNamespace

import torch

from experiments.relay_distillation import role_sources_native as base, row_order_panel as plan
from experiments.relay_distillation import role_sources_panel as p, role_sources_receipts as r
from experiments.relay_distillation.active_edit_panel import file_hash, read, require
from experiments.relay_distillation.fit_evaluate import check_manifest, locked, write_atomic


def generate(env, state, prompt):
    out = env.host.reference.report(state, prompt, p.CAP)
    return dict(**out, request=prompt, text_sha256=r.sha(out["text"].encode()), start_sha256=state.sha256())


def writer(env, case, replay):
    states = {str(k): base.capture(env.host, plan.source(case, k)) for k in plan.SHIFTS}
    captures = {key: base.identity(s) for key, s in states.items()}
    require(captures["0"] == env.old[case["id"]]["states"]["P"], "Wrong source")
    reports = {}
    for arm in plan.ARMS if replay else plan.NEW:
        i, o, menu = plan.ARMS[arm]
        reports[arm] = generate(env, states[str(i)], plan.request(case, o, menu))
        if arm == "original":
            old = env.old[case["id"]]
            require(reports[arm] == dict(old["reports"]["P4"], request=old["requests"]["P4"]),
                    "Cannot replay the original report")
    require(captures == {key: base.identity(s) for key, s in states.items()}, "Writer changed a capture")
    return dict(id=case["id"], runtime_sha256=env.signature, captures=captures, reports=reports,
                source_sha256=[r.sha(plan.source(case, k).encode()) for k in plan.SHIFTS])


def write_bank(env, bank, panel):
    for n, case in enumerate(panel["cases"]):
        yield base.unit(env, bank, case["id"], lambda: writer(env, case, n == 0),
                        lambda row: plan.verify_writer(row, case, env.old, env.signature, n == 0,
                                                       env.host.reference.tokenizer))


def run(args, panels, settings, counts, collect, **extra):
    base.check_checkout(args)
    manifest = plan.manifest(args.stage, args.seal, settings, panels)
    args.out.mkdir(exist_ok=True, parents=True)
    with locked(args.out, "run"), torch.inference_mode():
        base.check_checkout(args)
        torch.set_num_threads(2)
        host, model = base.open_endpoint(args)
        require(manifest["model"] == model, "Original 9B unavailable")
        host.offsets.zero_()
        ids, _ = base.token_positions(host.reference, read(r.PIN))
        check_manifest(args.out / "runtime.json", manifest)
        check_manifest(args.out / "archive_control.json", base.archive_control(host, ids))
        require(file_hash(args.out/"archive_control.json") ==
                file_hash(p.HERE / p.BLOCKS[0] / "qualification/archive_control.json"), "Calibration changed")
        env = SimpleNamespace(host=host, ids=ids, out=args.out,
                              signature=file_hash(args.out/"runtime.json"), **extra)
        base.trace(args.stage, args.seal, "calibrated")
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
        base.check_checkout(args)
        check_manifest(args.out / "closed.json", plan.closure(args.stage, env.signature, checksums, counts))
        base.trace(args.stage, "closed", n)


def cli(stage):
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ("checkpoint", "training", "evaluation", "out"):
        parser.add_argument("--" + item, type=Path, required=True)
    parser.add_argument("--seal", required=True)
    torch.set_num_interop_threads(1)
    args = parser.parse_args()
    args.stage = stage
    return args


if __name__ == "__main__":
    args = cli("write")
    panels = r.banks()
    run(args, panels, plan.write_settings(), plan.COUNTS, write_bank, old=r.written(panels))
