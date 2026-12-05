"""Measure the two missing full-context combinations of capture and edit relay offsets."""
import argparse
import gzip
import json
from pathlib import Path
import subprocess

import torch

from experiments.relay_distillation.expanded_analysis import digest, read, require
from experiments.relay_distillation.expanded_inference import tensor_sha
from experiments.relay_distillation.fit_evaluate import check_manifest, encoded, locked, write_atomic
from experiments.relay_distillation.pilot_panel import OPERATIONS, questions
from experiments.relay_distillation.report_cut_timing import EDITS, ROOT, append, inputs, measure, open_endpoint, physical


STUDY = ROOT / "provenance/cut_timing_20261205"
MAIN_SHA = "3b758280710255e8989bffe1b142a587921f06aa798dddefa8c35cc4a4c91f33"


def mixed(host, text, case, capture_offset, primary):
    ref = host.reference
    prefix = [ref.tokenizer.bos_token_id] + ref._ids("<start_of_turn>user\n" + text)
    initial = append(host, None, prefix + ref.relay, ref.width-len(prefix), capture_offset)
    initial_digest = initial.sha256()
    require(initial_digest == primary["initial_sha256"] and physical(initial) == primary["initial_physical"]
            and initial.next_pos == primary["initial_next_position"], "Primary report capture did not replay")
    result = dict(initial_sha256=initial_digest, initial_physical=physical(initial),
                  initial_next_position=initial.next_pos, updated_sha256={}, physical={}, next_position={}, judgments=[])
    qs = questions(case)
    for op in EDITS:
        edit = ref._ids("\n"+OPERATIONS[op]) + ref.relay
        updated = append(host, initial, edit, initial.next_pos, not capture_offset)
        require(physical(updated) == primary["physical"][op] and updated.next_pos == primary["next_position"][op],
                "Position differs from primary edit")
        result["updated_sha256"][op] = updated.sha256()
        result["physical"][op] = physical(updated)
        result["next_position"][op] = updated.next_pos
        result["judgments"].extend(measure(host, updated, case, op, qs))
    require(initial.sha256() == initial_digest, "Shared report cache changed")
    return result


def run(args):
    require(subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT, text=True).strip() == args.seal
            and not subprocess.check_output(["git","status","--porcelain","-uno"], cwd=ROOT), "Unexpected checkout")
    primary = STUDY / "native/records.jsonl.gz"
    prior = read(STUDY / "native/closed.json")
    require(digest(primary) == prior["records_sha256"] == MAIN_SHA and
            digest(STUDY/"native/runtime.json") == prior["runtime_sha256"], "Unexpected preceding decisions")
    args.out.mkdir(parents=True, exist_ok=True)
    require(not args.out.resolve().is_relative_to(ROOT), "Use separate output directory")
    with locked(args.out, "compare"), torch.inference_mode(), gzip.open(primary, "rt") as stream:
        host, runtime = open_endpoint(args)
        require(runtime == read(STUDY/"native/runtime.json")["native"], "Native endpoint differs")
        torch.set_num_threads(2)
        check_manifest(args.out/"runtime.json",dict(native=runtime, label_ids=host.reference.label_ids, seal=args.seal,
                       primary_sha256=MAIN_SHA, protocol_sha256=digest(STUDY/"offset_sites/PROTOCOL.md"),
                       capture_only=dict(capture=True,edit=False), edit_only=dict(capture=False,edit=True)))
        runtime_sha = digest(args.out/"runtime.json")
        raw = []
        for (case, cue, generation, _), line in zip(inputs(), stream, strict=True):
            control = json.loads(line)
            text = generation["text"]
            require((case["id"],cue,text) == (control["id"],control["menu_order"],control["text"]), "Wrong report")
            outputs = {key:mixed(host, text, case, cap, control["settings"][parent]["full"])
                       for key,cap,parent in (("capture_only",True,"learned"),("edit_only",False,"zero"))}
            raw.append(encoded(dict(id=case["id"],menu_order=cue,text=text,text_sha256=control["text_sha256"],
                                    runtime_sha256=runtime_sha,settings=outputs)))
            if len(raw)%8 == 0:
                print(f"Completed {len(raw)}/64 reports", flush=True)
        require(len(raw) == 64 and tensor_sha(host.offsets) == runtime["offset_tensor_sha256"], "Unclosed run")
        target = args.out/"records.jsonl.gz"
        data = gzip.compress(b"".join(raw),mtime=0)
        if target.exists():
            require(target.read_bytes() == data, "Conflicting raw records")
        else:
            write_atomic(target,data)
        check_manifest(args.out/"closed.json",dict(records_sha256=digest(target),runtime_sha256=runtime_sha,
                       reports=64,native_judgments=4096,exact_initial_hashes=128,model_updates=0,new_generations=0))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint","training","evaluation","out"):
        cli.add_argument("--"+key,type=Path,required=True)
    cli.add_argument("--seal",required=True)
    torch.set_num_interop_threads(1)
    run(cli.parse_args())
