"""Keep different contiguous portions of one native policy update for the same questions."""

import argparse
import gzip
import json
from pathlib import Path
import subprocess

import torch

from experiments.kv_midpoint_20261202.kv_host import FullSnapshot
from experiments.relay_distillation.expanded_analysis import digest, read, require
from experiments.relay_distillation.expanded_inference import tensor_sha
from experiments.relay_distillation.fit_evaluate import check_manifest, encoded, locked, sha, write_atomic
from experiments.relay_distillation.pilot_panel import OPERATIONS, gold, questions
from experiments.relay_distillation.report_prefix_writer import PANEL_HASH, STUDY, selected
from experiments.relay_distillation.report_reentry_native import EDITS, open_endpoint
from experiments.relay_distillation.train import ROOT

METHODS = ("early8", "late8", "early_suffix", "late_suffix", "full", "restored")
WRITER_SHA = "8aff2a5a2dd05c95b0a439689de7eea41c1c07f465fc2c6ca15917231d61281d"
OLD_REUSE_SHA = "dfd5036fca8be86fe7a164a0f3b912b8d43cf1861f0069007219bc84c0e8e757"


def physical(state):
    lengths = {t.shape[-2] for layer in state.layers for t in layer}
    require(len(lengths) == 1, "Mismatched cache layers")
    return lengths.pop()


def suffix(full, length):
    require(8 <= length <= physical(full), "Invalid retained length")
    layers = tuple(tuple(t[..., -length:, :].clone(memory_format=torch.contiguous_format)
                         for t in layer) for layer in full.layers)
    return FullSnapshot(layers, full.next_pos)


def restore_prefix(report, early_suffix):
    """Only add originally stored report positions. Keep the early update bytes and rotary start."""
    layers = []
    for original, updated in zip(report.layers, early_suffix.layers, strict=True):
        layer = []
        for captured, edited in zip(original, updated, strict=True):
            prefix = captured[..., :-8, :]
            restored = torch.cat((prefix, edited), dim=-2)
            require(torch.equal(restored[..., :prefix.shape[-2], :], prefix)
                    and torch.equal(restored[..., prefix.shape[-2]:, :], edited), "Prefix restoration changed data")
            layer.append(restored)
        layers.append(tuple(layer))
    return FullSnapshot(tuple(layers), early_suffix.next_pos)


def append(host, initial, ids, start, learned):
    # The entire cache is saved once. Suffix interventions below perform no additional update.
    _, kv = host._forward(initial, [ids], start, relay_tail=learned)
    end = start + len(ids)
    state = host.reference._save(kv, end, full=True)
    require(physical(state) == (physical(initial) if initial else 0) + len(ids), "Physical cache size differs")
    return state


def measure(host, state, case, op, qs):
    logits, greedy = host.read(state, [q["text"] for q in qs])
    rows = []
    for q, (a, b), token in zip(qs, logits.tolist(), greedy.tolist(), strict=True):
        label = gold(case, case["donor"], op, q["row"], q["order"])
        rows.append(dict(op=op, row=q["row"], order=q["order"], a=a, b=b, margin=a-b,
                         greedy=token, gold=label, prompt_sha256=sha(q["text"].encode())))
    return rows


def examine(host, text, case, learned):
    ref = host.reference
    ids = [ref.tokenizer.bos_token_id] + ref._ids("<start_of_turn>user\n" + text)
    require(len(ids) <= ref.width and len(ref.relay) == 8, "Unexpected report or relay length")
    report = append(host, None, ids + ref.relay, ref.width-len(ids), learned)
    first8 = suffix(report, 8)
    states = {"early": first8, "late": report}
    started = {key: obj.sha256() for key, obj in states.items()}
    out = {}
    for method in METHODS:
        key = "early" if method.startswith("early") or method == "restored" else "late"
        initial = states[key]
        out[method] = dict(initial_sha256=started[key], initial_physical=physical(initial),
                           initial_next_position=initial.next_pos, updated_sha256={}, physical={},
                           next_position={}, judgments=[])
    qs = questions(case)
    for op in EDITS:
        input_ids = ref._ids("\n"+OPERATIONS[op]) + ref.relay
        early = append(host, first8, input_ids, first8.next_pos, learned)
        full = append(host, report, input_ids, report.next_pos, learned)
        keep = 8 + len(input_ids)
        require(physical(early) == keep and physical(full) - keep == len(ids), "Wrong edit boundary")
        retained = dict(early8=suffix(early, 8), late8=suffix(full, 8), early_suffix=early,
                        late_suffix=suffix(full, keep), full=full, restored=restore_prefix(report, early))
        require(physical(retained["restored"]) == physical(full), "Restoration gave different position count")
        for method, state in retained.items():
            features = out[method]
            features["updated_sha256"][op] = state.sha256()
            features["physical"][op] = physical(state)
            features["next_position"][op] = state.next_pos
            features["judgments"].extend(measure(host,state,case,op,qs))
        require(retained["early8"].sha256() == suffix(retained["early_suffix"],8).sha256()
                and retained["late8"].sha256() == suffix(retained["late_suffix"],8).sha256()
                and retained["late8"].sha256() == suffix(full,8).sha256(), "Post-edit relay slice changed")
    require(all(v.sha256() == started[k] for k,v in states.items()), "An edit mutated its starting state")
    return out


def inputs():
    writer = STUDY / "prefix/prefix-reports.jsonl.gz"
    prior = STUDY / "reuse/records.jsonl.gz"
    require(digest(writer) == WRITER_SHA and digest(prior) == OLD_REUSE_SHA
            and digest(STUDY / "panel.json") == PANEL_HASH, "Prior artifacts changed")
    cases = selected(read(STUDY / "panel.json")["cases"])
    with gzip.open(writer,"rt") as source, gzip.open(prior,"rt") as old:
        rows = [json.loads(line) for line in old]
        require(len(rows) == 64, "Wrong archived receiver panel")
        idx = 0
        for case, line in zip(cases, source, strict=True):
            written = json.loads(line)
            require(case["id"] == written["id"] and len(written["generations"]) == 2, "Wrong source")
            for cue, generation in enumerate(written["generations"]):
                archived = rows[idx]
                idx += 1
                require(archived["id"] == case["id"] and archived["menu_order"] == cue
                        and archived["text"] == generation["text"]
                        and archived["text_sha256"] == sha(generation["text"].encode()), "Changed report")
                yield case, cue, generation, archived


def check_parity(result, historical):
    require(result["initial_sha256"] == historical["initial_sha256"]
            and result["updated_sha256"] == historical["updated_sha256"]
            and result["judgments"] == historical["judgments"], "Historical native output mismatch")


def run(args):
    seal = subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT, text=True).strip()
    require(seal == args.seal and not subprocess.check_output(
        ["git","status","--porcelain","-uno"], cwd=ROOT), "Expected a sealed checkout")
    protocol = ROOT / "provenance/cut_timing_20261205/PROTOCOL.md"
    args.out.mkdir(parents=True, exist_ok=True)
    require(not args.out.resolve().is_relative_to(ROOT), "Place receipts outside the sealed checkout")
    (args.out/"cases").mkdir(exist_ok=True)
    with locked(args.out, "cut"), torch.inference_mode():
        host, runtime = open_endpoint(args)
        require(runtime == read(STUDY/"reuse/runtime.json")["runtime"], "Host differs from archived native read")
        coefficients = host.offsets.detach().clone()
        torch.set_num_threads(2)
        manifest = dict(seal=seal, protocol_sha256=digest(protocol), native=runtime, label_ids=host.reference.label_ids,
                        routes=METHODS, settings=["learned","zero"], writer_sha256=WRITER_SHA,
                        reference_sha256=OLD_REUSE_SHA, panel_sha256=PANEL_HASH, new_generations=0, model_updates=0)
        check_manifest(args.out/"runtime.json", manifest)
        msha = digest(args.out/"runtime.json")
        raw, anchors = [], 0
        for i, (case,cue,g,archived) in enumerate(inputs()):
            file = args.out / "cases" / f"{i:03}.json"
            if file.exists():
                row = read(file)
            else:
                text = g["text"]
                require(host.reference.tokenizer.decode(g["token_ids"], skip_special_tokens=True,
                        clean_up_tokenization_spaces=False) == text, "Writer token mismatch")
                host.offsets.copy_(coefficients)
                trained = examine(host,text,case,True)
                host.offsets.zero_()
                zero = examine(host,text,case,False)
                row = dict(id=case["id"], menu_order=cue, text=text, text_sha256=sha(text.encode()),
                           runtime_sha256=msha, settings=dict(learned=trained, zero=zero))
                check_parity(trained["early8"], archived["routes"]["compact"])
                check_parity(zero["full"], archived["routes"]["full"])
                check_manifest(file,row)
            require(row["id"] == case["id"] and row["menu_order"] == cue and row["runtime_sha256"] == msha
                    and row["text_sha256"] == archived["text_sha256"] and row["text"] == archived["text"],
                    "Changed resumed record")
            check_parity(row["settings"]["learned"]["early8"],archived["routes"]["compact"])
            check_parity(row["settings"]["zero"]["full"],archived["routes"]["full"])
            anchors += 64
            raw.append(encoded(row))
            if len(raw)%8 == 0:
                print(f"Completed {len(raw)}/64 reports", flush=True)
        host.offsets.copy_(coefficients)
        require(tensor_sha(host.offsets)==runtime["offset_tensor_sha256"] and len(raw)==64 and anchors==4096,
                "Unexpected endpoint or missing records")
        output = args.out/"records.jsonl.gz"
        data = gzip.compress(b"".join(raw), mtime=0)
        if output.exists():
            require(output.read_bytes() == data, "Conflicting closed experiment")
        else:
            write_atomic(output,data)
        check_manifest(args.out/"closed.json",dict(records_sha256=digest(output),runtime_sha256=msha,
                       reports=64,native_judgments=24576,exact_historical_queries=anchors,
                       exact_historical_initial_states=128,exact_historical_post_states=512,
                       model_updates=0,new_generations=0,final_opened=False))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint","training","evaluation","out"):
        cli.add_argument("--"+key,type=Path,required=True)
    cli.add_argument("--seal",required=True)
    torch.set_num_interop_threads(1)
    run(cli.parse_args())
