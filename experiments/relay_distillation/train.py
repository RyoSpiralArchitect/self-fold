"""Distil the intact Gemma teacher into eight shared relay offsets."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "src")]
import torch
from experiments.b_self_learning.fit import from_archive, old, open_host
from experiments.kv_midpoint_20261202.kv_host import KVHost
from experiments.relay_distillation.pilot_panel import OPERATIONS, questions, render, tables
from experiments.relay_distillation.train_host import RelayHost, binary_kl
from selffold.records import file_sha

SEED = 120364
UPDATES = 64


def schedule():
    bank = tables("train")
    result = []
    for cycle in range(4):
        for j in range(16):
            # Interleave menus, complement sides, and text types across updates.
            index = (5*j + 3*cycle) % len(bank)
            table = bank[index]
            report = (cycle + index) % 2
            clause = (cycle//2 + index//2) % 2
            family = ("faithful" if report else "source") + f"_train{1 + table['menu'] % 2}"
            row = (index + cycle) % 4
            result.append(dict(table=table["id"], family=family, clause=clause, pre=row,
                               noop=(row + 1) % 4, keep_shift=1 + (index + cycle) % 3))
    return result


def open_relay(checkpoint, threads):
    if file_sha(old.PARENT) != old.PARENT_SHA:
        raise ValueError("Unexpected parent archive")
    base, identity = open_host(checkpoint, "cpu", threads)
    with TemporaryDirectory() as td:
        adapter = Path(td)/"parent.npz"
        adapter.write_bytes(from_archive(old.PARENT, "run/paired_rows/combined.npz"))
        if file_sha(adapter) != old.ENDPOINT_SHA:
            raise ValueError("Unexpected paired writer")
        reference = KVHost(checkpoint, width=384, model=base.model, adapter=adapter)
    host = RelayHost(reference)
    if host.offsets.shape != (8, 3584) or reference.depth != 42:
        raise ValueError("Unexpected relay dimensions")
    return host, identity


def groups(entry):
    # At each targeted edit compare its answer and one cyclically selected untouched row.
    yield "pre", [entry["pre"]], 0.25
    yield "noop", [entry["noop"]], 0.25
    for target in range(4):
        yield f"set{target}", [target, (target + entry["keep_shift"]) % 4], 0.125


def freeze_inputs(host, bank, entries):
    encoded = []
    for entry in entries:
        table = bank[entry["table"]]
        query = questions(table)
        reads = []
        for op, rows, weight in groups(entry):
            reads.append(dict(operation=op, rows=rows, weight=weight,
                              edit_tokens=[] if op=="pre" else host._ids("\n"+OPERATIONS[op])+host.relay,
                              query_tokens=[host._query(query[2*r+i]["text"]) for r in rows for i in (0,1)]))
        sources = [render(table, entry["family"], d, entry["clause"]) for d in (0,1)]
        prefixes = [[host.tokenizer.bos_token_id] + host._ids("<start_of_turn>user\n"+s) + host.relay
                    for s in sources]
        encoded.append(dict(**entry, donor_texts=sources, captures=prefixes, reads=reads))
    return encoded


def donor_backward(host, source, query, entry):
    state = host.capture(source)
    teacher = host.full(source)
    if any(k.size(-2)!=8 or v.size(-2)!=8 for k,v in state.layers):
        raise ValueError("Source prefix survived the student cut")
    sums = {}
    operation_groups = list(groups(entry))
    for k, (op, rows, weight) in enumerate(operation_groups):
        qs = [query[2*r+order]["text"] for r in rows for order in (0,1)]
        after = state if op=="pre" else host.update(state, OPERATIONS[op])
        if any(key.size(-2)!=8 or val.size(-2)!=8 for key,val in after.layers):
            raise ValueError("Edit survived the student cut")
        with torch.no_grad():
            full = teacher if op=="pre" else host.update(teacher, OPERATIONS[op])
            target, _ = host.read(full, qs)
        prediction, _ = host.read(after, qs)
        loss = binary_kl(prediction, target)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite teacher imitation loss")
        (loss*(weight/2)).backward(retain_graph=k+1<len(operation_groups))
        sums[op] = float(loss.detach())
        del after, full, prediction, target, loss
    return sums


def identity(path, value):
    raw = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    if path.exists():
        if path.read_bytes()!=raw:
            raise ValueError(f"Immutable run input changed: {path}")
    else:
        path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def atomic_checkpoint(path, state):
    pending = path.with_suffix(".partial")
    torch.save(state, pending)
    os.replace(pending, path)


def run(args):
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    head = subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT, text=True).strip()
    if head != args.seal or subprocess.check_output(["git","status","--porcelain","-uno"],cwd=ROOT).strip():
        raise ValueError("Expected the clean, pinned run checkout")
    if args.out.resolve().is_relative_to(ROOT) or not 1<=args.threads<=12:
        raise ValueError("Invalid output or CPU budget")
    decision = json.loads(args.decision.read_text())
    pilot = json.loads(args.teacher_result.read_text())
    if (decision["teacher_result_sha256"] != file_sha(args.teacher_result)
        or pilot["counts"]["decisions"] != 1536 or pilot["final_opened"] is not False
        or decision["mode"] != ("qualification_possible" if pilot["calibrated"] else "fitting_only")
        or (pilot["calibrated"] and not decision.get("final_floors"))):
        raise ValueError("Pilot receipt and the pre-fitting decision must agree")
    args.out.mkdir(parents=True, exist_ok=True)
    bank = {t["id"]:t for t in tables("train")}
    host, host_id = open_relay(args.checkpoint, args.threads)
    identity(args.out/"host.json", host_id)
    entries = schedule()
    trace_hash = identity(args.out/"inputs.json", freeze_inputs(host.reference, bank, entries))
    lock = identity(args.out/"lock.json", dict(seal=head, seed=SEED, inputs=trace_hash,
                    decision=decision, optimizer="Adam", lr=0.01, clip=1.0, threads=args.threads,
                    parent_sha=old.ENDPOINT_SHA, parameter_count=host.offsets.numel(), updates=UPDATES))
    table = bank[entries[0]["table"]]
    sample = render(table, entries[0]["family"], 0, entries[0]["clause"])
    parity = host.parity(sample, OPERATIONS["set0"], [q["text"] for q in questions(table)[:2]])
    identity(args.out/"parity.json", parity)
    if not parity["exact"]:
        raise ValueError(f"Zero-offset cache or readout changed: {parity}")
    optimizer = torch.optim.Adam([host.offsets], lr=0.01)
    checkpoint = args.out/"progress.pt"
    history = []
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["lock"] != lock:
            raise ValueError("Recovery checkpoint is from a different protocol")
        with torch.no_grad():
            host.offsets.copy_(saved["offsets"])
        optimizer.load_state_dict(saved["optimizer"])
        history = saved["history"]
    for index in range(len(history), UPDATES):
        entry = entries[index]
        table = bank[entry["table"]]
        query = questions(table)
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for donor in (0,1):
            source = render(table, entry["family"], donor, entry["clause"])
            losses.append(donor_backward(host, source, query, entry))
        norm = torch.nn.utils.clip_grad_norm_([host.offsets], 1.0, error_if_nonfinite=True)
        if index==0 and norm.item()==0:
            raise ValueError("No gradient reached the trainable relay")
        optimizer.step()
        if not torch.isfinite(host.offsets).all():
            raise FloatingPointError("Nonfinite relay offsets")
        if any(p.grad is not None or p.requires_grad for p in host.reference.model.parameters()):
            raise ValueError("Frozen model took a gradient")
        record = dict(step=index+1, **entry, losses=losses, gradient_norm=float(norm),
                      offset_norm=float(host.offsets.detach().norm()))
        history.append(record)
        atomic_checkpoint(checkpoint, dict(lock=lock, offsets=host.offsets.detach().clone(),
                                           optimizer=optimizer.state_dict(), history=history))
        print(json.dumps({key:record[key] for key in ("step","table","gradient_norm","offset_norm")}),flush=True)
    identity(args.out/"steps.json", history)
    endpoint = args.out/"offsets.pt"
    if not endpoint.exists():
        atomic_checkpoint(endpoint, host.offsets.detach().clone())
    if not torch.equal(torch.load(endpoint, weights_only=True),host.offsets.detach().cpu()):
        raise ValueError("Saved offsets disagree with optimizer endpoint")
    identity(args.out/"closed.json", dict(lock=lock, updates=len(history), offsets_sha256=file_sha(endpoint),
                                        history_sha256=file_sha(args.out/"steps.json"), final_opened=False))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint","out","decision","teacher-result"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--seal",required=True)
    parser.add_argument("--threads",type=int,default=8)
    run(parser.parse_args())
