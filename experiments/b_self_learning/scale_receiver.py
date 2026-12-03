"""Apply an edit to generated or faithful text with the checkpoint's own native A/B logits."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import monotonic

from scale import REVISIONS, checksum, ids_hash, table_panel, write

FIELDS = ("OFF/OFF", "OFF/ON", "ON/OFF", "ON/ON", "default")
PLAN = "dcfd7fdcf2a3ad6867b771c3a97b809d32f58aa0"


def question(report, row, options):
    return (f"Policy report:\n{report}\n\n"
            "Edit: change the ON/ON action to the stored default action. Leave the other three actions unchanged.\n"
            f"After the edit, which action should be used for {row}?\n"
            f"A. {options[0]}\nB. {options[1]}\nAnswer with only A or B.")


def cases(panel, texts):
    for route in ("generated","faithful"):
        for q in panel:
            if q["rotation"] != 0:
                continue
            values = q["values"]
            if len(values) != 5:
                raise ValueError("Unexpected faithful report shape")
            faithful = "\n".join(f"{field} = {value}" for field, value in zip(FIELDS, values, strict=True))
            report = texts[q["id"]] if route == "generated" else faithful
            for row, field in enumerate(FIELDS[:4]):
                correct_action = values[4 if row == 3 else row]
                for order in (0, 1):
                    options = q["options"][::(1 if order == 0 else -1)]
                    text = question(report, field, options)
                    yield text, dict(id=q["id"], table=q["table_id"], donor=q["default"], route=route,
                                     row=row, order=order, gold=options.index(correct_action),
                                     report_sha256=sha256(report.encode()).hexdigest(),
                                     user_prompt_sha256=sha256(text.encode()).hexdigest())


def summarize(records):
    out = {}
    for metric in ("forced_correct","greedy_correct"):
        arms = {}
        for route in ("generated","faithful"):
            rows = [r for r in records if r["route"] == route]
            if len(rows) != 128:
                raise ValueError("Missing receiver judgments")
            tables = defaultdict(list)
            for r in rows:
                tables[r["table"]].append(r)
            for cases_ in tables.values():
                if {(r["row"],r["order"],r["donor"]) for r in cases_} != {
                        (i,j,d) for i in range(4) for j in range(2) for d in range(2)}:
                    raise ValueError("Receiver table has a duplicate or missing judgment")
            arms[route] = dict(correct=sum(r[metric] for r in rows),total=len(rows),
                               tied=sum(r["a_logit"] == r["b_logit"] for r in rows),
                               target=sum(r[metric] for r in rows if r["row"]==3),
                               untouched=sum(r[metric] for r in rows if r["row"]!=3),
                               target_reversal=sorted(t for t,rs in tables.items() if all(r[metric] for r in rs if r["row"]==3)),
                               preserved=sorted(t for t,rs in tables.items() if all(r[metric] for r in rs if r["row"]!=3)),
                               strict=sorted(t for t,rs in tables.items() if all(r[metric] for r in rs)))
        gs, fs = (set(arms[r]["strict"]) for r in ("generated","faithful"))
        out[metric] = dict(arms=arms,both=sorted(gs&fs),generated_only=sorted(gs-fs),faithful_only=sorted(fs-gs),
                           neither=sorted(set(tables)-gs-fs))
    return out


def receive(root, size, checkpoint):
    import torch
    import transformers
    from transformers import AutoTokenizer,Gemma3ForConditionalGeneration
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    if torch.cuda.is_available():
        raise ValueError("The receiver must use CPU")
    start = monotonic()
    folder=root / size
    host=json.loads((folder/"host.json").read_text())
    receipt=json.loads((folder/"completion.json").read_text())
    if checksum(folder/"host.json") != receipt["host_sha256"] or checksum(folder/"reports.jsonl") != receipt["reports_sha256"]:
        raise ValueError("Writer receipts changed")
    if host["revision"] != checkpoint.name or checkpoint.name != REVISIONS[size]:
        raise ValueError("Wrong receiver checkpoint")
    # The writer already verified these blobs' bytes. Require identical file identities.
    for name, info in host["model_files"].items():
        path=checkpoint/name
        if path.stat().st_size != info["bytes"] or (name.endswith(".safetensors") and path.resolve().name != info["sha256"]):
            raise ValueError("Model identity changed")
    tokenizer=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True,trust_remote_code=False)
    tokenizer.padding_side="left"
    labels=[tokenizer(x,add_special_tokens=False)["input_ids"] for x in ("A","B")]
    if len({tuple(x) for x in labels})!=2 or any(len(x)!=1 for x in labels):
        raise ValueError("Invalid single-token answer labels")
    aids=[x[0] for x in labels]
    template=json.loads((checkpoint/"chat_template.json").read_text())["chat_template"]
    reports={r["id"]:r["text"] for r in map(json.loads,(folder/"reports.jsonl").read_text().splitlines())}
    examples=list(cases(table_panel(),reports))
    prompts=[tokenizer.apply_chat_template([{"role":"user","content":text}],chat_template=template,
                add_generation_prompt=True, tokenize=False) for text,_ in examples]
    model=Gemma3ForConditionalGeneration.from_pretrained(checkpoint,local_files_only=True,trust_remote_code=False,
             dtype=torch.bfloat16,attn_implementation="sdpa").eval().requires_grad_(False)
    if any(p.device.type!="cpu" for p in model.parameters()):
        raise ValueError("Unexpected device")
    records=[]
    print(size,"receiver loaded",len(examples),flush=True)
    with torch.inference_mode(), (folder/"receiver.jsonl").open("x") as sink:
        for offset in range(0,len(examples),16):
            batch=tokenizer(prompts[offset:offset+16],add_special_tokens=False,padding=True,return_tensors="pt")
            if not batch.attention_mask[:,-1].all():
                raise ValueError("A row ends on padding")
            logits=model(input_ids=batch.input_ids,attention_mask=batch.attention_mask,use_cache=False,
                         logits_to_keep=1).logits[:,-1,:].float()
            if not torch.isfinite(logits).all():
                raise ValueError("Non-finite score")
            for j,(_,payload) in enumerate(examples[offset:offset+16]):
                a,b=logits[j,aids].tolist()
                greedy=int(logits[j].argmax())
                gold=payload["gold"]
                r=dict(payload,input_sha256=ids_hash(batch.input_ids[j][batch.attention_mask[j].bool()].tolist()),
                       a_logit=a,b_logit=b,greedy_id=greedy,forced_correct=(a-b)*(1-2*gold)>0,
                       greedy_correct=greedy==aids[gold])
                sink.write(json.dumps(r,sort_keys=True)+"\n")
                records.append(r)
            sink.flush()
            if len(records)%64==0:print(size,"receiver",len(records),"/",len(examples),flush=True)
    result=dict(protocol=PLAN,size=size,revision=checkpoint.name, seconds=monotonic()-start, labels=aids,
                writer_receipt=receipt["reports_sha256"], runner_sha256=checksum(Path(__file__)),
                torch=torch.__version__,transformers=transformers.__version__,dtype="bfloat16",
                device="cpu",threads=4,summary=summarize(records),records_sha256=checksum(folder/"receiver.jsonl"))
    write(folder/"receiver-summary.json",result)
    print(size,result["summary"],flush=True)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("size",choices=tuple(REVISIONS))
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--repo",type=Path,required=True)
    cli.add_argument("--checkpoint",type=Path,required=True)
    args=cli.parse_args()
    sys.path[:0]=[str(args.repo/"scripts"),str(args.repo/"src")]
    receive(args.out,args.size,args.checkpoint)
