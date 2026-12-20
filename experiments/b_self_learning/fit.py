"""Fit the visible-table 9B report writer on its own paired reports."""

import argparse
import json
import subprocess
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch

import active9_tables
import fit_active9 as old
from run_gemma_scale import REVISIONS, STUDY
from selffold.cli import make_host
from selffold.records import RunStore, digest, file_sha
from selffold.paired_row_objectives import batch_objective
from selffold.structured_report_writer import (
    attach_writer, detach_writer, free_reports, pad_batch, training_record,
)

EVIDENCE = old.prior.ROOT / "provenance/active9_20261202/active9-evidence.tgz"


def from_archive(path, member):
    with tarfile.open(path) as archive:
        entry = archive.getmember(member)
        if not entry.isfile():
            raise ValueError(f"Expected file: {member}")
        return archive.extractfile(entry).read()


def open_host(checkpoint, device, threads):
    if checkpoint.name != REVISIONS["9b"]:
        raise ValueError("Wrong 9B revision")
    host, ident = make_host(SimpleNamespace(
        backend="hf", profile=STUDY / "gemma9b.yaml", checkpoint=checkpoint,
        device=device, dtype="bfloat16", cpu_threads=threads, reviewed_local_code=None,
        transport=None, slots=8, cut=None, writer=None, max_context=1024,
        max_new_tokens=None, wall_seconds=2700,
    ))
    parity = host.native_parity()
    if not parity["exact"]:
        raise ValueError(f"Native hook parity failed: {parity}")
    turn = host.tokenizer.convert_tokens_to_ids("<end_of_turn>")
    if turn not in host.tokenizer.all_special_ids:
        raise ValueError("Missing native end of turn")
    host.eos_ids.add(turn)
    receipt = dict(identity=dict(id=host.identity, parity=parity, files=ident["files"]),
                   base=old.prior.parameter_sha(host.model), stop_ids=sorted(host.eos_ids))
    if digest(receipt) != digest(json.loads(from_archive(old.PARENT, "run/host.json"))):
        raise ValueError("Host checkpoint, backbone, native parity, or software identity changed")
    return host, receipt


def probe(host, store, started):
    # Reconstruct the original first generation batch, including its left padding.
    ordered = sorted(active9_tables.dataset()["pool"],
                     key=lambda q: digest([old.SEED, "generate", q["id"]]))[:8]
    oldrows = {r["id"]: r for r in map(json.loads, from_archive(
        EVIDENCE, "development/pool.jsonl").splitlines())}
    begin = monotonic()
    actual = free_reports(host, [q["prompt"] for q in ordered], 160)
    exact = []
    for q, got in zip(ordered, actual, strict=True):
        expected = oldrows[q["id"]]
        if digest(q["prompt"]) != expected["prompt_sha256"]:
            raise ValueError("Archived prompt changed")
        equal = all(got[k] == expected[k] for k in ("text", "token_ids", "stop"))
        exact.append(equal)
        store.append("preflight.jsonl", dict(id=q["id"], equal=equal,
                     expected={k: expected[k] for k in ("stop","text","token_ids")}, actual=got))
    result = dict(exact=sum(exact), total=len(exact), batch_seconds=monotonic()-begin,
                  total_seconds=monotonic()-started)
    store.write("parity.json", result)
    print(json.dumps(result), flush=True)
    if not all(exact):
        raise ValueError("Historical free-generation parity failed")
    return result


def training_batches(host, samples):
    batches = []
    for wave in (1, 2):
        records = samples[wave]
        if len(records) != 16 or len({r["id"] for r in records}) != 16:
            raise ValueError("Unexpected wave schedule")
        for start in (0, 8):
            group = records[start:start + 8]
            for left, right in zip(group[::2], group[1::2], strict=True):
                if (left["table_id"] != right["table_id"] or left["rotation"] != right["rotation"]
                        or (left["donor_id"], right["donor_id"]) != (0, 1)):
                    raise ValueError("Donor pair lost alignment")
            cases = [training_record(host, q["prompt"], q["values"], q["options"]) for q in group]
            lengths = [len(seq) for seq, _, _ in cases]
            budget = dict(examples=len(cases), nonpad=sum(lengths),
                          supervised=sum(len(seq) - n for seq, n, _ in cases),
                          padded=len(cases) * max(lengths))
            batches.append((wave, [q["id"] for q in group], cases, budget))
    return batches


def save_endpoint(adapters, path):
    np.savez_compressed(path, **{k: v.detach().cpu().numpy()
                                 for k, v in old.prior.weights(adapters).items()})
    return file_sha(path)


def fit(host, adapters, parent, store):
    from data import build_acquisition, read_pool

    panels = active9_tables.dataset()
    reports = read_pool(EVIDENCE, panels["pool"])
    selected, audit = build_acquisition(panels["pool"], reports)
    store.write("acquisition.json", audit)
    store.write("training_targets.json", selected)
    schedules = {arm: training_batches(host, selected[arm]) for arm in old.ARMS}
    budgets = {arm: [r[-1] for r in schedule] for arm, schedule in schedules.items()}
    store.write("budget.json", budgets)
    if budgets["active"] != budgets["random"]:
        raise ValueError("Per-update example or token exposure differs")
    params = list(old.prior.weights(adapters).values())
    if sum(p.numel() for p in params) != old.PARAMETERS or {id(p) for p in params} != {
            id(p) for p in host.model.parameters() if p.requires_grad}:
        raise ValueError("Unexpected trainable parameters")
    store.write("evaluation_panel.json", dict(
        split="final", input_hashes={q["id"]: digest(q["prompt"]) for q in panels["final"]},
        parent=old.ENDPOINT_SHA, parameters=old.PARAMETERS,
    ))
    cfg = old.prior.read(old.prior.CFG)
    for arm in old.ARMS:
        old.prior.restore(adapters, parent)
        # One optimizer per arm, including its moment history across waves.
        opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0)
        previous = old.ENDPOINT_SHA
        for step, (wave, ids, batch, budget) in enumerate(schedules[arm], start=1):
            tokens, mask = pad_batch([r[0] for r in batch], host.tokenizer.pad_token_id,
                                     host.device, left=False)
            logits = host.model(input_ids=tokens, attention_mask=mask, use_cache=False).logits
            loss, parts = batch_objective(logits, tokens, batch, "combined", cfg["margin"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            filename = f"{arm}_{step}.npz"
            current = save_endpoint(adapters, store.path / filename)
            store.append("training.jsonl", dict(
                step=step, wave=wave, arm=arm, ids=ids, budget=budget, loss=loss.item(),
                grad_norm=grad.item(), previous=previous, endpoint=current, file=filename,
                **{key: value.item() for key, value in parts.items()},
            ))
            previous = current
            print("trained", arm, step, current[:12], flush=True)
            del logits, loss, parts
        del opt

    # All fits and schedules have closed before any evaluation outcome is read.
    for arm, step in (("baseline", 0), ("active", 2), ("random", 2),
                      ("active", 4), ("random", 4)):
        path = store.path / f"{arm}_{step}.npz" if step else parent
        old.prior.restore(adapters, path)
        old.eval_endpoint(host, panels["final"], arm, step, "final", store)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), required=True)
    parser.add_argument("--threads", type=int, default=8, choices=range(1, 9))
    parser.add_argument("--phase", choices=("preflight", "fit"), required=True)
    parser.add_argument("--seal", help="Clean checkout commit for fitting")
    args = parser.parse_args()
    start = monotonic()
    store = RunStore(args.out)
    torch.set_num_interop_threads(1)
    try:
        if args.phase == "fit":
            git = ["git", "-C", str(old.prior.ROOT)]
            head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
            if head != args.seal or subprocess.check_output([*git, "status", "--porcelain"]):
                raise ValueError("Fit requires the sealed clean checkout")
            if not Path(__file__).resolve().is_relative_to(old.prior.ROOT.resolve()):
                raise ValueError("Run the fit from the sealed tree")
            if args.out.resolve().is_relative_to(old.prior.ROOT.resolve()):
                raise ValueError("Use an external evidence directory")
        if file_sha(old.PARENT) != old.PARENT_SHA:
            raise ValueError("Incorrect parent archive")
        store.write("binding.json", dict(seal=args.seal, script=file_sha(Path(__file__)), phase=args.phase,
                    evidence=file_sha(EVIDENCE), parent=old.PARENT_SHA, device=args.device,
                    threads=args.threads, checkpoint=args.checkpoint.name))
        print("loading", args.device, flush=True)
        host, receipt = open_host(args.checkpoint, args.device, args.threads)
        store.write("host.json", receipt)
        print("host verified", monotonic()-start, flush=True)
        adapters = attach_writer(host, old.prior.read(old.prior.CFG))
        with TemporaryDirectory() as folder:
            parent = Path(folder) / "parent.npz"
            parent.write_bytes(from_archive(old.PARENT, "run/paired_rows/combined.npz"))
            if file_sha(parent) != old.ENDPOINT_SHA:
                raise ValueError("Historical writer mismatch")
            try:
                old.prior.restore(adapters, parent)
                probe(host, store, start)
                if args.phase == "fit":
                    fit(host, adapters, parent, store)
            finally:
                detach_writer(host, adapters)
        after = old.prior.parameter_sha(host.model)
        if after != receipt["base"]:
            raise ValueError("Frozen parameters changed")
        store.write("backbone.json", dict(before=receipt["base"], after=after))
        store.write("closed.json", old.manifest(store.path))
    except Exception as err:
        store.write("failure.json", {"error": str(err), "seconds": monotonic()-start})
        raise


if __name__ == "__main__":
    main()
