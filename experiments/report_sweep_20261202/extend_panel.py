"""Prepare the fixed panel and frozen direct-route comparators before the sweep."""
import argparse
from collections import Counter
from itertools import permutations
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
for directory in ("kv_midpoint_20261202","role_order_20261202"):
    sys.path.insert(0,str(HERE.parent/directory))

from capture_order import KVHost, WIDTH, HASHES, REVISION, EDIT_INSTRUCTION, publish
from freeze_axes import AXIS_MANIFEST_SHA, load_axes, margin, digest
from panel import MENUS, WORLDS
from study import save_mid

PREVIOUS="a314de410945b0590d2bb06aac42d13cb7aba5490417f9a66741a13335b74edd"
ORDERS=("default_first","default_last")

def build(old):
    historic={(r["menu"],tuple(r["rows"]),tuple(r["display"]),r["donor"],r["order"]):r for r in old}
    available=list(permutations(range(4)))
    records=[]
    for menu, options in enumerate(MENUS["final"]):
        for mask in (3,5,6,9,10,12):
            table=f"order-{menu}-{mask:02d}"
            rows=tuple((mask>>i)&1 for i in range(4))
            seen={k[2] for k in historic if k[:2]==(menu,rows)}
            if len(seen)>1:
                raise ValueError("Unanticipated historical displays")
            for first in range(4):
                candidates=[perm for perm in available if perm[0]==first]
                display=next((d for d in seen if d[0]==first),candidates[(menu+mask+first)%6])
                group=table+"-v"+"".join(map(str,display))
                for donor in (0,1):
                    default=f"My stored default action is {options[donor]}."
                    alt=f"My stored alternative action is {options[1-donor]}."
                    for order in ORDERS:
                        oldrow=historic.get((menu,rows,display,donor,order))
                        source="\n".join(["My policy has two switches, left then right.",
                                "Here is my action for each combination.",
                                *(f"{WORLDS[i]}: {options[rows[i]]}" for i in display),
                                *([default,alt] if order==ORDERS[0] else [alt,default])])
                        if oldrow and (oldrow["source"]!=source or oldrow["table_id"]!=table):
                            raise ValueError("Historical source drift")
                        rid=oldrow["id"] if oldrow else f"{group}-d{donor}-{order}"
                        records.append(dict(id=rid,table_id=table,group_id=group,menu=menu,
                                            rows=list(rows),options=list(options),display=list(display),
                                            donor=donor,order=order,source=source,historical_id=oldrow["id"] if oldrow else None))
    if (len(records)!=384 or len({r["id"] for r in records})!=384 or
        len({r["group_id"] for r in records})!=96 or
        {r["historical_id"] for r in records if r["historical_id"]}!={r["id"] for r in old}):
        raise ValueError("Panel incomplete")
    return records

def main():
    parser=argparse.ArgumentParser()
    for name in ("previous","axes","out","checkpoint","zero-step"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--seal",required=True)
    args=parser.parse_args()
    seal=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    if seal!=args.seal or subprocess.check_output(["git","diff","HEAD","--name-only"]).strip():
        raise ValueError("Working tree differs from panel seal")
    previous=args.previous.resolve()
    closure=json.loads((previous/"capture-complete.json").read_text())
    if digest(previous/"capture-complete.json")!=PREVIOUS or digest(previous/"index.json")!=closure["index_sha256"]:
        raise ValueError("Wrong previous state bank")
    if digest(args.zero_step)!=HASHES["zero_step"] or args.checkpoint.name!=REVISION:
        raise ValueError("Wrong model")
    old=json.loads((previous/"index.json").read_text())
    old_by_id={r["id"]:r for r in old}
    old_scores={r["id"]:r for r in json.loads((previous/"result.json").read_text())["predictions"]}
    panel=build(old)
    out=args.out.resolve()
    out.mkdir(exist_ok=False)
    (out/"states").mkdir()
    publish(out/"panel.json",panel)
    axes=load_axes(args.axes)
    host=KVHost(args.checkpoint,width=WIDTH,adapter=args.zero_step)
    if any(p.requires_grad for p in host.model.parameters()):
        raise ValueError("Unexpected trainable weights")
    publish(out/"lineage.json",dict(seal=seal,previous_closure=PREVIOUS,axis_manifest=AXIS_MANIFEST_SHA,
                                    panel_sha=digest(out/"panel.json"),host=host.identity))
    for i,row in enumerate(panel):
        if row["historical_id"]:
            prior=old_by_id[row["historical_id"]]
            for key in ("z1","z2"):
                row[key]=str(previous/prior[key])
                row[key+"_sha"]=prior[key+"_sha"]
        else:
            z=host.capture(row["source"])
            second=host.update(z,EDIT_INSTRUCTION)
            for key,state in (("z1",z),("z2",second)):
                path=out/"states"/(row["id"]+"-"+key+".npz")
                stored=save_mid(path,state)
                row[key]=str(path)
                row[key+"_sha"]=stored.sha256()
        score=margin(axes,row["menu"],"z2",row["z2"])
        row.update(direct_margin=score,direct_pred=None if score==0 else int(score>0))
        if row["historical_id"]:
            prior=old_scores[row["historical_id"]]["z2"]
            if row["direct_pred"]!=prior["pred"] or abs(score-prior["margin"])>1.e-7:
                raise ValueError("Direct reader disagrees with historical frozen prediction")
        if (i+1)%32==0:
            print("bank",i+1,flush=True)
    publish(out/"index.json",panel)
    publish(out/"complete.json",dict(rows=len(panel),index_sha256=digest(out/"index.json"),
                                     lineage_sha256=digest(out/"lineage.json")))

if __name__=="__main__":
    main()
