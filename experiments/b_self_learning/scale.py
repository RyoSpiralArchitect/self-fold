"""Matched visible-table writer inference on two pinned Gemma 3 IT text checkpoints."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import monotonic

MASKS = {0:(5, 10), 1:(7, 8), 2:(3, 12), 3:(2, 13)}
REVISIONS = {"4b":"093f9f388b31de276ce2de164bdc2081324b9767",
             "12b":"96b6f1eccf38110c56df3a15bffe176da04bfd80"}
PLAN = "ea82f61eade54ae1397524ae303a2d9dca0681dc"


def write(path, obj):
    with path.open("x") as stream:
        json.dump(obj, stream, ensure_ascii=False, sort_keys=True, indent=2)
        stream.write("\n")


def ids_hash(ids):
    return sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def checksum(path):
    h = sha256()
    with path.open("rb") as stream:
        while data := stream.read(4 * 1024 * 1024):
            h.update(data)
    return h.hexdigest()


def manifest(path):
    if path.name not in REVISIONS.values():
        raise ValueError("Unexpected checkpoint")
    index = path / "model.safetensors.index.json"
    expected = set(json.loads(index.read_text())["weight_map"].values())
    if {p.name for p in path.glob("model-*.safetensors")} != expected:
        raise ValueError("Unexpected checkpoint shard inventory")
    names = sorted(expected | {index.name, "generation_config.json", "config.json", "chat_template.json",
                               "tokenizer.json", "tokenizer_config.json", "tokenizer.model",
                               "added_tokens.json", "special_tokens_map.json"})
    measured = {n: {"bytes": (path / n).stat().st_size, "sha256": checksum(path / n)} for n in names}
    for name in expected:
        if (path / name).resolve().name != measured[name]["sha256"]:
            raise ValueError("Weight shard disagrees with its pinned LFS pointer")
    return measured


def table_panel():
    from active9_tables import dataset
    panel = sorted((q for q in dataset()["validation"] if q["pattern"] in MASKS.get(q["menu"], ())),
                   key=lambda q: q["id"])
    if len(panel) != 32 or len({q["table_id"] for q in panel}) != 8:
        raise ValueError("Incomplete scale panel")
    return panel


def generate(size, checkpoint, root):
    import torch
    import transformers
    from transformers import AutoTokenizer, Gemma3ForConditionalGeneration

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(20261203)
    if checkpoint.name != REVISIONS[size] or torch.cuda.is_available():
        raise ValueError("Pinned CPU-only setup required")
    folder = root / size
    folder.mkdir()
    start = monotonic()
    files = manifest(checkpoint)
    panel = table_panel()
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    tok.padding_side = "left"
    # The official tokenizer and processor share a standalone chat_template.json.
    template = json.loads((checkpoint / "chat_template.json").read_text())["chat_template"]
    prompts = [tok.apply_chat_template([{"role":"user", "content":q["prompt"]}], chat_template=template,
                                       add_generation_prompt=True, tokenize=False) for q in panel]
    input_ids = [tok(p, add_special_tokens=False)["input_ids"] for p in prompts]
    id_checks = [ids_hash(ids) for ids in input_ids]
    stop_ids = json.loads((checkpoint / "generation_config.json").read_text())["eos_token_id"]
    if stop_ids != [tok.eos_token_id, tok.convert_tokens_to_ids("<end_of_turn>")] or stop_ids != [1, 106]:
        raise ValueError("Stop token mismatch")
    ident = dict(size=size, revision=checkpoint.name, model_files=files, torch=torch.__version__,
                 transformers=transformers.__version__, input_ids_sha256=id_checks,
                 user_prompt_sha256=[sha256(q["prompt"].encode()).hexdigest() for q in panel],
                 ids=[q["id"] for q in panel], stop_ids=stop_ids, max_new_tokens=160, batch_size=16,
                 dtype="bfloat16", device="cpu", threads=4, interop_threads=1, plan=PLAN,
                 runner_sha256=checksum(Path(__file__)))
    if size == "12b":
        first = json.loads((root / "4b" / "host.json").read_text())
        for key in ("ids","input_ids_sha256","user_prompt_sha256","stop_ids","torch","transformers"):
            if ident[key] != first[key]:
                raise ValueError(f"Unmatched inputs or runtime in {key}")
        for file in ("tokenizer.json","chat_template.json","generation_config.json"):
            if files[file] != first["model_files"][file]:
                raise ValueError("Unmatched prompt or decoding configuration")
    model = Gemma3ForConditionalGeneration.from_pretrained(
        checkpoint, local_files_only=True, trust_remote_code=False,
        dtype=torch.bfloat16, attn_implementation="sdpa").eval()
    if any(p.device.type != "cpu" for p in model.parameters()):
        raise ValueError("Model left CPU")
    model.requires_grad_(False)
    ident["parameters"] = sum(p.numel() for p in model.parameters())
    ident["text_parameters"] = sum(p.numel() for p in model.model.language_model.parameters())
    write(folder/"host.json", ident)
    load_s = monotonic() - start
    print(size, "loaded", round(load_s, 1), flush=True)
    with (folder/"reports.jsonl").open("x") as sink, torch.inference_mode():
        for offset in range(0, len(panel), 16):
            rows = panel[offset:offset+16]
            batch = tok(prompts[offset:offset+16], add_special_tokens=False, return_tensors="pt", padding=True)
            for j, ids in enumerate(input_ids[offset:offset+16]):
                if batch.input_ids[j][batch.attention_mask[j].bool()].tolist() != ids:
                    raise ValueError("Batch prompt drift")
            tick = monotonic()
            out = model.generate(input_ids=batch.input_ids, attention_mask=batch.attention_mask,
                                 do_sample=False, num_beams=1, use_cache=True, max_new_tokens=160,
                                 pad_token_id=tok.pad_token_id, eos_token_id=stop_ids,
                                 top_p=1.,top_k=0,temperature=1.)
            elapsed = monotonic()-tick
            for q, suffix in zip(rows, out[:, batch.input_ids.shape[1]:].tolist(), strict=True):
                end = next((i for i,t in enumerate(suffix) if t in stop_ids), len(suffix))
                stop = suffix[end] if end < len(suffix) else None
                if stop is None and end != 160:
                    raise ValueError("Unexpected early generation stop")
                ids = suffix[:end]
                record = dict(id=q["id"],text=tok.decode(ids, skip_special_tokens=True,
                              clean_up_tokenization_spaces=False),token_ids=ids, stop_token_id=stop,
                              stop="length" if stop is None else "eos" if stop==1 else "turn_end",
                              batch_seconds=elapsed)
                sink.write(json.dumps(record,ensure_ascii=False,sort_keys=True)+"\n")
            sink.flush()
            print(size, "generated", offset+len(rows), "of 32", "batch seconds", round(elapsed,1), flush=True)
    write(folder/"completion.json",dict(total_s=monotonic()-start,load_and_hash_s=load_s,
          reports_sha256=checksum(folder/"reports.jsonl"),host_sha256=checksum(folder/"host.json")))


def score_runs(root, bank_path, out_path):
    from active9_tables import load_bank, score
    bank = load_bank(bank_path)
    panel = table_panel()
    result = {"protocol":PLAN, "bank_binding_sha256":checksum(bank_path/"bank_binding.json"), "models":{}}
    for arm in REVISIONS:
        folder = root / arm
        identity = json.loads((folder/"host.json").read_text())
        receipt = json.loads((folder/"completion.json").read_text())
        if receipt["host_sha256"] != checksum(folder/"host.json") or receipt["reports_sha256"] != checksum(folder/"reports.jsonl"):
            raise ValueError("Generation receipt mismatch")
        reports = [json.loads(s) for s in (folder/"reports.jsonl").read_text().splitlines()]
        if [r["id"] for r in reports] != [q["id"] for q in panel]:
            raise ValueError("Unmatched evaluation panel")
        records = []
        grouped = defaultdict(list)
        for q, r in zip(panel,reports,strict=True):
            sc = score(q, r["text"], bank)
            if sc["total"] != 112:
                raise ValueError("Unexpected downstream denominator")
            field = list(sc["fields"])
            entry = dict(id=r["id"], table=q["table_id"], display=q["rotation"],
                         donor=q["default"], rows=sc["rows_correct"], fields=field,
                         default_correct=sc["role"], later_correct=sc["correct"],
                         complete=sc["complete"], joint=all(sc["rows_correct"]) and sc["role"] and sc["complete"],
                         token_count=len(r["token_ids"]), stop=r["stop"],stop_id=r["stop_token_id"],
                         text_sha256=sha256(r["text"].encode()).hexdigest(),token_sha256=ids_hash(r["token_ids"]))
            records.append(entry)
            grouped[q["table_id"]].append(entry)
        strict = sorted(t for t, entries in grouped.items() if all(r["joint"] for r in entries))
        pairs = [es for entries in grouped.values() for d in (0,1) if (es:=[r for r in entries if r["display"]==d])]
        matched = [es for entries in grouped.values() for m in (0,1) if (es:=[r for r in entries if r["donor"]==m])]
        def paired(entries):
            return dict(rows=all(all(r["rows"]) for r in entries),role=all(r["default_correct"] for r in entries),
                        later=all(r["complete"] for r in entries),joint=all(r["joint"] for r in entries))
        summary = dict(row_fields=sum(sum(r["rows"]) for r in records), four_rows=sum(all(r["rows"]) for r in records),
                       defaults=sum(r["default_correct"] for r in records), all_choices=sum(r["complete"] for r in records),
                       later_correct=sum(r["later_correct"] for r in records), joint_reports=sum(r["joint"] for r in records),
                       strict_tables=strict, pairs={k:sum(paired(p)[k] for p in pairs) for k in ("rows","role","later","joint")},
                       display_agreement=sum(p[0]["fields"]==p[1]["fields"] for p in matched),
                       display_agreement_and_joint=sum(paired(p)["joint"] and p[0]["fields"]==p[1]["fields"] for p in matched),
                       stop=dict(Counter(r["stop"] for r in records)), seconds=receipt["total_s"])
        result["models"][arm]=dict(identity=identity,receipt=receipt,summary=summary,records=records)
    sets=[set(result["models"][m]["summary"]["strict_tables"]) for m in REVISIONS]
    all_tables={q["table_id"] for q in panel}
    result["paired_tables"] = dict(both=sorted(sets[0]&sets[1]), only_4b=sorted(sets[0]-sets[1]),
                                   only_12b=sorted(sets[1]-sets[0]),neither=sorted(all_tables-set.union(*sets)))
    write(out_path,result)
    print(json.dumps({m:d["summary"] for m,d in result["models"].items()}), flush=True)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("4b","12b","score"))
    cli.add_argument("--repo",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--checkpoint",type=Path)
    cli.add_argument("--bank",type=Path)
    args=cli.parse_args()
    sys.path[:0]=[str(args.repo/"scripts"),str(args.repo/"src")]
    if args.action=="score":
        score_runs(args.out,args.bank,args.out/"result.json")
    else:
        generate(args.action,args.checkpoint,args.out)
