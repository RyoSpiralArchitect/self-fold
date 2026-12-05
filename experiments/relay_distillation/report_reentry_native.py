"""Generate reports from the cut 9B relay and run the same four edits on every route."""
import argparse
import gzip
import json
from pathlib import Path
import subprocess

import torch
import transformers

from experiments.relay_distillation import expanded_inference as expansion
from experiments.relay_distillation.expanded_analysis import digest, read, require
from experiments.relay_distillation.fit_evaluate import check_manifest, cut_length, encoded, load_offsets, locked, sha, write_atomic
from experiments.relay_distillation.pilot_panel import OPERATIONS, gold, questions
from experiments.relay_distillation.role_stage_capture import REFERENCE_CLOSURE, TRAINING_CLOSURE
from experiments.relay_distillation.train import ROOT

EDITS = tuple(f"set{i}" for i in range(4))
GENERATED = ("generated_01", "generated_10")
ROUTES = ("direct", "faithful", "full_faithful", *GENERATED)
GEN_LIMIT = 128


def open_endpoint(args):
    require(digest(args.evaluation / "closed.json") == REFERENCE_CLOSURE and
            digest(args.training / "closed.json") == TRAINING_CLOSURE, "Unknown paired endpoint")
    reference = read(args.evaluation / "closed.json")
    require(digest(args.evaluation / "protocol.json") == reference["protocol_sha256"], "Evaluation protocol changed")
    protocol = read(args.evaluation / "protocol.json")
    trained = args.training / "paired"
    info = protocol["training"]["paired"]
    require(digest(trained / "closed.json") == read(args.training / "closed.json")["arms"]["paired"]
            and read(trained / "closed.json") == info and info["updates"] == 64
            and digest(trained / "offsets.pt") == info["offsets_sha256"], "Offset checkpoint changed")
    offsets = load_offsets(trained / "offsets.pt")
    require(expansion.tensor_sha(offsets) == info["offset_tensor_sha256"], "Wrong offset tensor")
    host, identity = expansion.open_cuda_host(args.checkpoint)
    require(encoded(identity) == encoded(protocol["host"]) and torch.__version__ == protocol["backend"]
            and torch.cuda.get_device_name() == protocol["gpu"] and host.reference.depth == 42,
            "Expected the original paired Gemma host")
    host.offsets.copy_(offsets)
    runtime = dict(host=identity, offset_tensor_sha256=info["offset_tensor_sha256"],
                   pytorch=torch.__version__, cuda=torch.version.cuda, transformers=transformers.__version__,
                   device=protocol["gpu"], label_ids=host.reference.label_ids, stop_ids=sorted(host.reference.eos))
    return host, runtime


def native_read(host, initial, text, case, route, expected=None):
    """Fork all four edits separately. No answers, candidate order or source enter the update."""
    initial_sha = initial.sha256()
    updated_hashes, judgments = {}, []
    queries = questions(case)
    prompts = [q["text"] for q in queries]
    mode = "teacher" if route == "full_faithful" else "paired"
    physical = cut_length(initial, mode)
    for op in EDITS:
        updated = host.update(initial, OPERATIONS[op])
        state_sha = updated.sha256()
        if expected is not None:
            require(state_sha == expected[op], f"Edited archive mismatch {case['id']} {route} {op}")
        updated_hashes[op] = state_sha
        cut_length(updated, mode)
        ab, greedy = host.read(updated, prompts)
        for q, (a, b), token in zip(queries, ab.tolist(), greedy.tolist(), strict=True):
            judgments.append(dict(op=op, row=q["row"], order=q["order"], gold=gold(case, case["donor"], op, q["row"], q["order"]),
                                  a=a, b=b, margin=a-b, greedy=token, prompt_sha256=sha(q["text"].encode())))
    require(initial.sha256() == initial_sha, "Editing mutated a shared source cache")
    return dict(text=text, text_sha256=sha(text.encode()), initial_sha256=initial_sha, updated_sha256=updated_hashes,
                physical=physical, next_position=initial.next_pos, judgments=judgments)


def run_case(host, case):
    source = case["source_text"]
    faithful = case["faithful_text"]
    initial = host.capture(source)
    source_sha = initial.sha256()
    require(source_sha == case["source_state_sha256"], f"Source cache mismatch {case['id']}")
    reports = []
    for order, request in enumerate(case["requests"]):
        r = host.generate(initial, request, GEN_LIMIT)
        require(r["stop"] in ("eos", "length") and len(r["token_ids"]) + (r["stop"] == "eos") <= GEN_LIMIT
                and ((r["stop"] == "length" and len(r["token_ids"]) == GEN_LIMIT and r["stop_token_id"] is None)
                     or (r["stop"] == "eos" and r["stop_token_id"] in host.reference.eos)), "Invalid termination")
        require(host.reference.tokenizer.decode(r["token_ids"], skip_special_tokens=True,
                clean_up_tokenization_spaces=False) == r["text"], "Generated text differs from token receipt")
        reports.append(dict(**r, menu_order=order, request=request, source_state_sha256=source_sha))
    require(initial.sha256() == source_sha, "Writing mutated the common source state")
    controls = {"direct": native_read(host, initial, source, case, "direct", case["source_post_sha256"])}
    z_gold = host.capture(faithful)
    require(z_gold.sha256() == case["faithful_state_sha256"], f"Faithful cache mismatch {case['id']}")
    controls["faithful"] = native_read(host, z_gold, faithful, case, "faithful", case["faithful_post_sha256"])
    controls["full_faithful"] = native_read(host, host.full(faithful), faithful, case, "full_faithful")
    for arm, r in zip(GENERATED, reports, strict=True):
        controls[arm] = dict(native_read(host, host.capture(r["text"]), r["text"], case, arm), **r)
    return dict(**{k: case[k] for k in ("id", "table", "menu", "donor", "clause", "permutation", "options", "rows")},
                source_state_sha256=source_sha, routes=controls)


def run(args):
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    require(commit == args.seal and not subprocess.check_output(["git", "status", "--porcelain", "-uno"], cwd=ROOT),
            "Run from the sealed clean checkout")
    require(not args.out.resolve().is_relative_to(ROOT), "Keep live outputs outside the source checkout")
    panel_path = ROOT / "provenance/report_boundary_20261205/panel.json"
    study = panel_path.with_name("PROTOCOL.md")
    require(digest(panel_path) == "ff4c8662e36d9446080257f6c6cd0c7bc945557df047355b617bfc8cb48eafee", "Panel differs from the sealed inputs")
    cases = read(panel_path)["cases"]
    require(len(cases) == len({c["id"] for c in cases}) == 128, "Expected all predeclared sources")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "cases").mkdir(exist_ok=True)
    with locked(args.out, "run"), torch.inference_mode():
        host, runtime = open_endpoint(args)
        manifest = dict(**runtime, seal=commit, panel_sha256=digest(panel_path), protocol_sha256=digest(study),
                        training_sha256=TRAINING_CLOSURE, evaluation_sha256=REFERENCE_CLOSURE, gen_limit=GEN_LIMIT,
                        route_names=ROUTES, updates=0, final_opened=False)
        check_manifest(args.out / "runtime.json", manifest)
        manifest_sha = digest(args.out / "runtime.json")
        records, receipts = [], {}
        for index, case in enumerate(cases):
            path = args.out / "cases" / f"{index:03}.json"
            if path.exists():
                row = read(path)
                require(row["runtime_sha256"] == manifest_sha and row["id"] == case["id"]
                        and row["source_state_sha256"] == case["source_state_sha256"], "Resume identity mismatch")
            else:
                row = dict(run_case(host, case), runtime_sha256=manifest_sha)
                check_manifest(path, row)
            require(set(row["routes"]) == set(ROUTES) and all(len(r["judgments"]) == 32 for r in row["routes"].values()),
                    "Incomplete fork")
            records.append(encoded(row))
            receipts[str(index)] = digest(path)
            if (index+1) % 8 == 0:
                print(expansion.utc_now(), "completed", index+1, "of", len(cases), flush=True)
        require(expansion.tensor_sha(host.offsets) == manifest["offset_tensor_sha256"], "Offsets changed")
        raw = gzip.compress(b"".join(records), compresslevel=9, mtime=0)
        target = args.out / "records.jsonl.gz"
        if target.exists():
            require(target.read_bytes() == raw, "Completed raw records changed")
        else:
            write_atomic(target, raw)
        check_manifest(args.out / "closed.json", dict(runtime_sha256=manifest_sha, records_sha256=digest(target),
                       files=receipts, sources=len(cases), generated_reports=len(cases)*2, routes=ROUTES,
                       native_judgments=len(cases)*len(ROUTES)*32, exact_source_pre=len(cases),
                       exact_faithful_pre=len(cases), exact_source_post=len(cases)*4, exact_faithful_post=len(cases)*4,
                       model_updates=0, final_opened=False))
        print(expansion.utc_now(), "closed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "training", "evaluation", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--seal", required=True)
    torch.set_num_interop_threads(1)
    run(parser.parse_args())
