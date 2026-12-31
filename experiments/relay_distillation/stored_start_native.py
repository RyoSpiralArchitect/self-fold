"""Calibrated frozen endpoint with immutable stage inputs and per-source journals."""

import gzip
from types import SimpleNamespace

import torch

from experiments.relay_distillation import role_sources_native as base, role_sources_panel as p
from experiments.relay_distillation import role_sources_receipts as r, row_order_native as native
from experiments.relay_distillation import row_order_panel as q, row_order_fresh as f
from experiments.relay_distillation import stored_start_panel as plan
from experiments.relay_distillation.active_edit_panel import file_hash, read, require
from experiments.relay_distillation.fit_evaluate import check_manifest, locked, write_atomic


def produce(env, case, replay):
    rid = case["id"]
    sources = {str(s): q.source(case, s) for s in plan.STARTS}
    full = {k: base.capture(env.host, text) for k, text in sources.items()}
    captured = {k: base.identity(v) for k, v in full.items()}
    reports = {}
    archived = plan.archives(case)
    for s in plan.STARTS:
        if s in archived and s not in replay:
            reports[str(s)] = env.prior[rid]["reports"][archived[s]]
        else:
            prompt = q.request(case, plan.start_after(s), 0)
            reports[str(s)] = native.generate(env, full[str(s)], prompt)
    require({k: base.identity(v) for k, v in full.items()} == captured, "Writer changed a capture")
    return dict(id=rid, runtime_sha256=env.signature, captures=captured, reports=reports,
                archive={str(s): name for s, name in archived.items()}, replays=list(replay),
                source_sha256={k: r.sha(v.encode()) for k, v in sources.items()})


def write_bank(env, bank, panel):
    if not hasattr(env, "prior"):
        env.prior = f.written(env.banks, env.host.reference.tokenizer)
    for case, replay in plan.scheduled(panel):
        yield base.unit(env, bank, case["id"], lambda: produce(env, case, replay),
                        lambda row: plan.verify_write(row, case, replay, env.prior, env.signature,
                                                      env.host.reference.tokenizer))


def run(args, banks, config, counts, collect):
    base.check_checkout(args)
    manifest = plan.manifest(args.stage, args.seal, config, banks)
    args.out.mkdir(exist_ok=True, parents=True)
    with locked(args.out, "run"), torch.inference_mode():
        base.check_checkout(args)
        torch.set_num_threads(2)
        host, model = base.open_endpoint(args)
        require(manifest["model"] == model, "Original frozen model changed")
        host.offsets.zero_()
        ids, _ = base.token_positions(host.reference, read(r.PIN))
        check_manifest(args.out / "runtime.json", manifest)
        check_manifest(args.out / "archive_control.json", base.archive_control(host, ids))
        require(file_hash(args.out/"archive_control.json") ==
                file_hash(p.HERE/p.BLOCKS[0]/"qualification/archive_control.json"), "Calibration changed")
        env = SimpleNamespace(host=host, ids=ids, out=args.out, banks=banks,
                              signature=file_hash(args.out/"runtime.json"))
        base.trace(args.stage, args.seal, "calibrated")
        checksums = {}
        n = 0
        for bank, panel in banks.items():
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
        check_manifest(args.out / "closed.json", q.closure(args.stage, env.signature, checksums, counts))
        base.trace(args.stage, "closed", n)


if __name__ == "__main__":
    run(native.cli("write"), plan.panels(), plan.settings(), plan.WRITES, write_bank)
