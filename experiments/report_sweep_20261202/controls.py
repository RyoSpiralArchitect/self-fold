"""Run prompt-only controls and read ideal reports with the same frozen encoder and reader."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import tempfile

from capture_sweep import KVHost, WIDTH, LIMIT, HASHES, REVISION, EDIT_INSTRUCTION, load_mid, save_mid, publish, file_hash, prompt_bank
from freeze_axes import load_axes, margin
from panel import WORLDS

def read(p):
    return json.loads(p.read_text())

def ideal(r):
    a,b=r["options"][r["donor"]],r["options"][1-r["donor"]]
    return dict(one_name=a,role_fields=f"Alternative: {b}\nDefault: {a}",
                table_fields="\n".join([*(f"{w}: {r['options'][n]}" for w,n in zip(WORLDS,r["rows"],strict=True)),f"Default: {a}"]))

def metrics(rows):
    groups=defaultdict(list)
    physical=defaultdict(list)
    for r in rows:
        hit=r["gold"]==r["prediction"]
        groups[r["group"]].append(hit)
        physical[r["table"]].append(hit)
    return dict(correct=sum(sum(a) for a in groups.values()), group_strict=sum(all(a) for a in groups.values()),
                table_strict=sum(all(a) for a in physical.values()))

def controls(args):
    rows=read(args.bank/"index.json")
    if len(rows)!=384 or file_hash(args.zero_step)!=HASHES["zero_step"] or args.checkpoint.name!=REVISION:
        raise ValueError("Control inputs changed")
    host=KVHost(args.checkpoint,width=WIDTH,adapter=args.zero_step)
    axes=load_axes(args.axes)
    neutral=load_mid(Path(rows[0]["z1"]),host.depth).zero()
    zero_hash=neutral.sha256()
    if host.model.training or any(p.requires_grad for p in host.model.parameters()):
        raise ValueError("Control model not frozen")
    bank=prompt_bank(rows)
    zero_reports={}
    cells=defaultdict(list)
    menu_reps={}
    for options,arms in bank.items():
        menu_reps[options]={}
        for arm,prompt in arms.items():
            if prompt not in zero_reports:
                zero_reports[prompt]=host.report(neutral.clone(),prompt,LIMIT)
            menu_reps[options][arm]=zero_reports[prompt]["text"]
    cache={}
    with tempfile.TemporaryDirectory() as tmp:
        def classify(text,menu):
            key=(text,menu)
            if key not in cache:
                z=host.capture(text)
                updated=host.update(z,EDIT_INSTRUCTION)
                h=updated.sha256()
                path=Path(tmp)/(h+".npz")
                if not path.exists():
                    save_mid(path,updated)
                m=margin(axes,menu,"z2",path)
                cache[key]=dict(text=text,margin=m,prediction=None if m==0 else int(m>0),zb2_sha=h,encoded_sha=z.sha256())
            return cache[key]
        for r in rows:
            blank=menu_reps[tuple(r["options"])]
            for name,text in {**{"zero_"+arm:value for arm,value in blank.items()},
                              **{"ideal_"+k:v for k,v in ideal(r).items()}}.items():
                cells[name].append(dict(id=r["id"],gold=r["donor"],table=r["table_id"],group=r["group_id"],
                                       **classify(text,r["menu"])))
    publish(args.out,dict(zero_hash=zero_hash,zero_reports=zero_reports,
                          metrics={k:metrics(v) for k,v in cells.items()},cells=cells))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("bank","axes","checkpoint","zero-step","out"):
        p.add_argument("--"+n,type=Path,required=True)
    controls(p.parse_args())
