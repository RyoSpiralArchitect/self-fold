"""Test a fixed relay checkpoint on four prespecified fitting tables."""

import argparse
from collections import defaultdict
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from experiments.relay_distillation.pilot_panel import OPERATIONS, gold, questions, render, tables

ROUTES = ("teacher", "zero", "trained")
OPS = ("pre", *OPERATIONS)
TYPES = ("source", "faithful")
HERE = Path(__file__).resolve().parent


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encoded(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode() + b"\n"


def write_atomic(path, data):
    """Publish a complete fork or manifest. An interrupted write can be retried."""
    with NamedTemporaryFile(dir=path.parent, prefix=".pending-", delete=False) as stream:
        pending = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            pending.unlink(missing_ok=True)
            raise
    try:
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def check_manifest(path, value):
    data = encoded(value)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Evaluation identity changed at {path}")
    else:
        write_atomic(path, data)


@contextmanager
def locked(out, name):
    with (out / (name + ".lock")).open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def forks():
    for table in tables("train")[:4]:
        for kind in TYPES:
            form = f"{kind}_train{1 + table['menu'] % 2}"
            for donor in (0, 1):
                for clause in (0, 1):
                    yield table, form, donor, clause


def name_of(table, form, donor, clause):
    return f"{table['id']}-{form}-d{donor}-c{clause}.jsonl"


def load_offsets(offsets):
    if isinstance(offsets, (str, Path)):
        path = Path(offsets)
        if path.suffix == ".pt":
            offsets = torch.load(path, map_location="cpu", weights_only=True)
        else:
            import numpy as np
            arr = np.load(path, allow_pickle=False)
            if isinstance(arr, np.lib.npyio.NpzFile):
                with arr:
                    offsets = torch.from_numpy(arr["offsets"])
            else:
                offsets = torch.from_numpy(arr)
    if not isinstance(offsets, torch.Tensor) or offsets.dtype != torch.float32:
        raise ValueError("Expected a float32 offset tensor")
    offsets = offsets.detach().to("cpu", copy=True).contiguous()
    if not torch.isfinite(offsets).all():
        raise ValueError("Nonfinite trained offsets")
    return offsets


def cut_length(state, route):
    lengths = {t.shape[-2] for layer in state.layers for t in layer}
    if len(lengths) != 1:
        raise ValueError("Inconsistent physical lengths across KV tensors")
    size = lengths.pop()
    if (route == "teacher" and size <= 8) or (route != "teacher" and size != 8):
        raise ValueError(f"Invalid {route} physical cache length {size}")
    return size


def evaluate_fork(host, route, table, form, donor, clause):
    text = render(table, form, donor, clause)
    initial = host.full(text) if route == "teacher" else host.capture(text)
    # Construct all five independent updates before exposing any question or A/B order.
    states = {"pre": initial}
    initial_hash = initial.sha256()
    for op, instruction in OPERATIONS.items():
        states[op] = host.update(initial, instruction)
    query = questions(table)
    prompts = [q["text"] for q in query]
    rows = []
    meta = dict(route=route, table=table["id"], form=form, donor=donor, clause=clause,
                text_sha256=sha(text.encode()), initial_sha256=initial_hash)
    for op, state in states.items():
        physical = cut_length(state, route)
        state_hash = initial_hash if op == "pre" else state.sha256()
        ab, greedy = host.read(state, prompts)
        for q, (a, b), token in zip(query, ab.tolist(), greedy.tolist(), strict=True):
            rows.append(dict(**meta, op=op, row=q["row"], order=q["order"],
                             prompt_sha256=sha(q["text"].encode()), state_sha256=state_hash,
                             physical=physical, next_position=state.next_pos,
                             gold=gold(table, donor, op, q["row"], q["order"]),
                             a=a, b=b, margin=a-b, greedy=token))
    if initial.sha256() != initial_hash:
        raise ValueError("Read or update mutated the captured fork")
    return rows


def verified_rows(path, route, table, form, donor, clause):
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    expected = {(op, r, j) for op in OPS for r in range(4) for j in (0, 1)}
    seen = set()
    query_hash = {(q["row"], q["order"]): sha(q["text"].encode()) for q in questions(table)}
    text_hash = sha(render(table, form, donor, clause).encode())
    for r in rows:
        op, row, order = r["op"], r["row"], r["order"]
        key = (op, row, order)
        if (key not in expected or key in seen or
            (r["route"], r["table"], r["form"], r["donor"], r["clause"])
                != (route, table["id"], form, donor, clause) or
            r["text_sha256"] != text_hash or r["prompt_sha256"] != query_hash[row, order] or
            r["gold"] != gold(table, donor, op, row, order) or
            not all(math.isfinite(r[x]) for x in ("a", "b", "margin")) or r["a"]-r["b"] != r["margin"]):
            raise ValueError(f"Invalid or duplicate judgment in {path}")
        seen.add(key)
    if seen != expected:
        raise ValueError(f"Incomplete judgment grid in {path}")
    return rows


def stage(r):
    if r["op"] in ("pre", "noop"):
        return r["op"]
    return "target" if r["op"] == f"set{r['row']}" else "preserved"


def correct(r):
    return r["margin"] * (1 if r["gold"] == "A" else -1) > 0


def reduction(rows_by_route, label_ids):
    """Reduce fully validated, equally ordered route panels. Ties never count as correct."""
    report = {}
    teacher = rows_by_route["teacher"]
    key_fields = ("table", "form", "donor", "clause", "op", "row", "order")
    def key(r):
        return tuple(r[k] for k in key_fields)
    expected = {(t["id"], form, donor, clause, op, row, order)
                for t, form, donor, clause in forks()
                for op in OPS for row in range(4) for order in (0, 1)}
    ground = {key(r): r for r in teacher}
    if len(expected) != 1536 or set(ground) != expected or len(teacher) != len(expected):
        raise ValueError("Unexpected number of teacher decisions")
    table_ids = sorted(t["id"] for t in tables("train")[:4])
    for route in ROUTES:
        rows = rows_by_route[route]
        if len(rows) != len(expected) or {key(r) for r in rows} != expected:
            raise ValueError(f"Incomplete {route} decisions")
        by_type = {}
        for kind in TYPES:
            subset = [r for r in rows if r["form"].split("_")[0] == kind]
            strict = {}
            targets = defaultdict(list)
            for tbl in table_ids:
                group = [r for r in subset if r["table"] == tbl]
                if len(group) != 192:
                    raise ValueError(f"Expected 192 decisions per form for {tbl}")
                strict[tbl] = all(map(correct, group))
                for target in range(4):
                    selected = [r for r in group if r["op"] == f"set{target}" and r["row"] == target]
                    if len(selected) != 8:
                        raise ValueError("Expected both donors, clause orders and answer orders")
                    if all(map(correct, selected)):
                        targets[f"set{target}"].append(tbl)
            agree = eligible = ties = 0
            errors = []
            for r in subset:
                tm = ground[key(r)]["margin"]
                errors.append(abs(r["margin"] - tm))
                eligible += tm != 0
                agree += tm * r["margin"] > 0
                ties += r["margin"] == 0
            def counts(block):
                return dict(count=len(block), correct=sum(map(correct, block)),
                            greedy_correct=sum(r["greedy"] == label_ids[0 if r["gold"]=="A" else 1]
                                               for r in block), ties=sum(r["margin"] == 0 for r in block))
            by_type[kind] = dict(**counts(subset), strict=[k for k, v in strict.items() if v],
                stages={s:counts([r for r in subset if stage(r)==s]) for s in ("pre","noop","target","preserved")},
                opposed_reversal_tables={f"set{i}":targets[f"set{i}"] for i in range(4)},
                teacher_sign=dict(agreements=agree, eligible=eligible, teacher_ties=len(subset)-eligible,
                                  route_ties=ties, meets_95pct=eligible>0 and 100*agree>=95*eligible),
                mean_absolute_margin_difference=sum(errors)/len(errors))
        joint = sorted(set(by_type["source"]["strict"]) & set(by_type["faithful"]["strict"]))
        report[route] = dict(count=len(rows), types=by_type, jointly_strict=joint,
                             fit_screen=len(joint)>=3 and all(x["teacher_sign"]["meets_95pct"] for x in by_type.values()))
    return dict(count_per_route=1536, tables=table_ids, routes=report,
                trained_fitting_pass=report["trained"]["fit_screen"], final_opened=False)


@torch.no_grad()
def evaluate(host, trained_offsets, out, *, host_identity, routes=ROUTES):
    """Evaluate selected routes; resume completed forks and reduce once all three routes exist."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if not routes or len(set(routes)) != len(routes) or set(routes) - set(ROUTES):
        raise ValueError("Expected unique evaluation routes")
    trained = load_offsets(trained_offsets) if "trained" in routes else None
    if trained is not None and trained.shape != host.offsets.shape:
        raise ValueError("Trained offset dimensions differ from the host")
    grid = list(forks())
    check = dict(host=host_identity, width=host.reference.width, labels=list(host.reference.label_ids),
                 physical_tables=tables("train")[:4], operations=OPERATIONS, decisions_per_route=1536,
                 code={str(p.name):sha(p.read_bytes()) for p in
                       (Path(__file__), HERE/"pilot_panel.py", HERE/"train_host.py", HERE.parent/"kv_midpoint_20261202"/"kv_host.py")})
    with locked(out, "protocol"):
        check_manifest(out/"protocol.json", check)
    original = host.offsets.detach().clone()
    try:
        for route in routes:
            directory = out/route
            directory.mkdir(exist_ok=True)
            with locked(out, route):
                offset_sha = None
                if route != "teacher":
                    if route == "trained":
                        host.offsets.copy_(trained)
                    else:
                        host.offsets.zero_()
                    offset_sha = sha(host.offsets.detach().cpu().contiguous().numpy().tobytes())
                check_manifest(directory/"identity.json", dict(route=route, float32_offsets_sha256=offset_sha))
                if route == "trained" and isinstance(trained_offsets, (str, Path)):
                    check_manifest(directory/"checkpoint.json", {
                        "checkpoint_file_sha256":sha(Path(trained_offsets).read_bytes()),
                        "float32_offsets_sha256":offset_sha,
                    })
                hashes = {}
                for table, form, donor, clause in grid:
                    path = directory/name_of(table, form, donor, clause)
                    if not path.exists():
                        rows = evaluate_fork(host, route, table, form, donor, clause)
                        write_atomic(path, b"".join(map(encoded, rows)))
                    verified_rows(path, route, table, form, donor, clause)
                    hashes[path.name] = sha(path.read_bytes())
                    if donor == 1 and clause == 1:
                        print(route, table["id"], form, "complete", flush=True)
                check_manifest(directory/"closed.json", hashes)
    finally:
        host.offsets.copy_(original)
    with locked(out, "reduction"):
        if not all((out/r/"closed.json").exists() for r in ROUTES):
            return None
        all_rows = {}
        for route in ROUTES:
            directory = out/route
            sealed = json.loads((directory/"closed.json").read_text())
            rows = []
            for table, form, donor, clause in grid:
                path = directory/name_of(table, form, donor, clause)
                if sha(path.read_bytes()) != sealed[path.name]:
                    raise ValueError(f"Changed completed receipt {path}")
                rows.extend(verified_rows(path, route, table, form, donor, clause))
            all_rows[route] = rows
        result = reduction(all_rows, host.reference.label_ids)
        result["receipts_sha256"] = {r:sha((out/r/"closed.json").read_bytes()) for r in ROUTES}
        result["offset_sha256"] = {r:json.loads((out/r/"identity.json").read_bytes())["float32_offsets_sha256"] for r in ROUTES}
        # A live tensor and its byte-identical serialized endpoint give the same
        # numerical result. The serialized container checksum has its own receipt.
        check_manifest(out/"result.json", result)
        return result


def main():
    from experiments.relay_distillation.train import open_relay
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--offsets", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threads", type=int, default=6, choices=range(1,13))
    p.add_argument("--routes", nargs="+", choices=ROUTES, default=ROUTES)
    args = p.parse_args()
    if "trained" in args.routes and args.offsets is None:
        p.error("--offsets is required for the trained route")
    torch.set_num_interop_threads(1)
    host, identity = open_relay(args.checkpoint, args.threads)
    from experiments.b_self_learning.fit import old
    result = evaluate(host, args.offsets, args.out, host_identity=dict(
        backbone=identity, paired_writer=old.ENDPOINT_SHA, threads=args.threads), routes=args.routes)
    print("fit screen:", result["trained_fitting_pass"] if result else "awaiting more routes", flush=True)


if __name__ == "__main__":
    main()
