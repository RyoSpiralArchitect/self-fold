"""Replay control gold, ideal language, prompt conditioning and scores from JSON."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

ARMS=("baseline","default_name","role_fields","table_fields","menu_01","menu_10")
IDEAL=("one_name","role_fields","table_fields")
RULES=("OFF/OFF","OFF/ON","ON/OFF","ON/ON")


def read(path):
    return json.loads(path.read_text())


def require(test, description):
    if not test:
        raise ValueError(description)


def rendered(kind, r):
    options=r["options"]
    default=options[r["donor"]]
    if kind=="one_name":
        return default
    if kind=="role_fields":
        return f"Alternative: {options[1-r['donor']]}\nDefault: {default}"
    rows=[f"{world}: {options[action]}" for world,action in zip(RULES,r["rows"],strict=True)]
    return "\n".join([*rows, f"Default: {default}"])


def verify(controls_path, bank, run):
    bank_index=bank/"index.json"
    info=read(run/"lineage.json")
    digest=hashlib.sha256(bank_index.read_bytes()).hexdigest()
    require(digest==info["bank_index_sha256"],"Bank differs from sweep lineage")
    src={r["id"]:r for r in read(bank_index)}
    require(len(src)==384 and len({r["table_id"] for r in src.values()})==24 and
            len({r["group_id"] for r in src.values()})==96, "Unexpected bank design")
    controls=read(controls_path)
    expected_keys={"zero_"+arm for arm in ARMS}|{"ideal_"+kind for kind in IDEAL}
    require(set(controls["cells"])==set(controls["metrics"])==expected_keys,"Control treatments missing or duplicated")
    prompts={tuple(v["options"]):v["arms"] for v in info["prompts"]}
    require(len(prompts)==4 and all(set(v)==set(ARMS) for v in prompts.values()), "Invalid prompt bank")
    reports=controls["zero_reports"]
    require(set(reports)=={p for v in prompts.values() for p in v.values()} and len(reports)==12,
            "Zero report generation must have one entry per distinct instruction")
    for report in reports.values():
        ids=report["token_ids"]
        require(isinstance(ids,list) and all(type(t) is int and t>=0 and t not in (1,107) for t in ids) and
                ((report["stop"]=="eos" and len(ids)<128 and report["stop_token_id"] in (1,107)) or
                 (report["stop"]=="length" and len(ids)==128 and report["stop_token_id"] is None)),
                "Unexpected stop for a zero input")
    h=hashlib.sha256(b"392")
    for _ in range(42*2):
        h.update(b"(torch.bfloat16, (1, 8, 8, 256))")
        h.update(bytes(8*8*256*2))
    require(h.hexdigest()==controls["zero_hash"],"Control midpoint is not the BF16 all-zero state")
    state_ids={}
    for c in read(run/"index.json"):
        text=c["report"]["text"]
        pair=c["encoded_report_sha"],c["zb2_sha"]
        require(state_ids.setdefault(text,pair)==pair,"Experimental bridge state depends on an extra input")
    reader={}
    counts={}
    for kind,arr in controls["cells"].items():
        require(len(arr)==len(src) and {c["id"] for c in arr}==set(src),"Incomplete control panel")
        success=set()
        for c in arr:
            r=src[c["id"]]
            require((c["gold"],c["table"],c["group"])==(r["donor"],r["table_id"],r["group_id"]),
                    "Mismatch between control and source")
            if kind.startswith("zero_"):
                prompt=prompts[tuple(r["options"])][kind[5:]]
                text=reports[prompt]["text"]
            else:
                text=rendered(kind[6:],r)
            require(c["text"]==text,"Control report contains unexpected input")
            pair=c["encoded_sha"],c["zb2_sha"]
            require(all(len(s)==64 and all(x in "0123456789abcdef" for x in s) for s in pair),"Invalid state ID")
            require(state_ids.setdefault(text,pair)==pair,"Identical control text produced different states")
            margin=c["margin"]
            pred=None if margin==0 else int(margin>0)
            require(math.isfinite(margin) and c["prediction"]==pred,"Margin disagrees with label")
            require(reader.setdefault((r["menu"],text),(pred,margin))==(pred,margin),
                    "Known-menu frozen reader does not depend solely on re-encoded text")
            if pred==r["donor"]:
                success.add(c["id"])
        values={"correct":len(success)}
        for key,column,denom in (("group_strict","group_id",4),("table_strict","table_id",16)):
            groups=defaultdict(set)
            for k,r in src.items():
                groups[r[column]].add(k)
            require(all(len(v)==denom for v in groups.values()),"Missing condition")
            values[key]=sum(v<=success for v in groups.values())
        require(controls["metrics"][kind]==values,"Incorrect control aggregate")
        counts[kind]=values
    return dict(status="verified", scope="Recorded control language, state identity, margins and score aggregation",
                bank_sha256=digest, zero_input_sha256=h.hexdigest(), distinct_zero_prompts=len(reports),
                cells=len(src)*len(expected_keys), metrics=counts,
                control_sha256=hashlib.sha256(controls_path.read_bytes()).hexdigest())


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for k in ("controls","bank","run"):
        parser.add_argument("--"+k,type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(verify(args.controls,args.bank,args.run),indent=2,sort_keys=True))
