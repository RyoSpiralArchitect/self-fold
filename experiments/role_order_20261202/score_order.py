"""Score the donor-by-clause-order intervention with the exact archived reader."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
from statistics import median
from freeze_axes import AXIS_MANIFEST_SHA, digest, load_axes, margin
from order_panel import ORDERS, panel

STAGES = ("z1","z2","zb2")

def sign(value):
    return None if value == 0 else int(value > 0)

def direction(values):
    return dict(positive=sum(v>0 for v in values), tie=values.count(0),
                negative=sum(v<0 for v in values), median=median(values))

def summarize(rows,stage):
    groups=defaultdict(dict)
    orders={name:dict(correct=0,paired=0) for name in ORDERS}
    for row in rows:
        groups[row["table_id"]][row["donor"],row["order"]]=row
        orders[row["order"]]["correct"]+=int(row[stage]["pred"]==row["donor"])
    behaviors=Counter({k:0 for k in ("role","last","first","opposite","tie")})
    strict_tables=set()
    per_menu=Counter()
    role_differences=[]
    last_differences=[]
    for table_id, cells in groups.items():
        good={order:all(cells[d,order][stage]["pred"]==d for d in (0,1)) for order in ORDERS}
        menu=cells[0,ORDERS[0]]["menu"]
        for order in ORDERS:
            orders[order]["paired"]+=int(good[order])
        per_menu[menu]+=int(all(good.values()))
        if all(good.values()):
            strict_tables.add(table_id)
        for d in (0,1):
            first,last=(cells[d,order][stage]["pred"] for order in ORDERS)
            if first is None or last is None:
                behavior="tie"
            elif first==last:
                behavior="role" if first==d else "opposite"
            else:
                behavior="last" if last==d else "first"
            behaviors[behavior]+=1
            fixed_donor={cells[d,o]["last"]:cells[d,o][stage]["margin"] for o in ORDERS}
            last_differences.append(fixed_donor[1]-fixed_donor[0])
        for name in (0,1):
            fixed_name={d:cells[d,o][stage]["margin"] for d in (0,1) for o in ORDERS
                        if cells[d,o]["last"]==name}
            role_differences.append(fixed_name[1]-fixed_name[0])
    return dict(singles_correct=sum(v["correct"] for v in orders.values()),by_order=orders,
                strict=len(strict_tables),per_menu=dict(per_menu),donor_behavior=dict(behaviors),
                last_name_hits=sum(r[stage]["pred"]==r["last"] for r in rows),
                fixed_name_role_contrast=direction(role_differences),
                fixed_donor_last_contrast=direction(last_differences),
                passes=len(strict_tables)>=13 and all(per_menu[m]>=math.ceil(0.75*n)
                                                      for m,n in enumerate((4,2,4,4)))), strict_tables

def run(folder, axes_path):
    closed=json.loads((folder/"capture-complete.json").read_text())
    if closed["index_sha256"]!=digest(folder/"index.json") or closed["records"]!=56 or closed["states"]!=168:
        raise ValueError("Incomplete capture")
    bank=json.loads((folder/"index.json").read_text())
    planned=panel()
    axes=load_axes(axes_path)
    outputs=[]
    report_stats=Counter()
    for r,p in zip(bank,planned,strict=True):
        if any(r[k]!=v for k,v in p.items()) or not r["z1_sha"]==r["decoder_input_sha"]==r["direct_input_sha"]:
            raise ValueError("Unexpected source or fork")
        row={k:r[k] for k in ("id","table_id","menu","order","donor")}
        row["last"]=r["donor"] if r["order"]=="default_last" else 1-r["donor"]
        for stage in STAGES:
            score=margin(axes,r["menu"],stage,folder/r[stage])
            row[stage]=dict(pred=sign(score),margin=score)
        outputs.append(row)
        report=r["report"]
        report_stats[report["stop"]]+=1
        report_stats["any_menu_name"]+=int(any(re.search(r"\b"+re.escape(n)+r"\b",report["text"],re.I)
                                                 for n in r["options"]))
    results={}
    successes={}
    for stage in STAGES:
        results[stage],successes[stage]=summarize(outputs,stage)
    direct,report=successes["z2"],successes["zb2"]
    discord=dict(both=len(direct & report),L_only=len(direct-report),B_only=len(report-direct),
                 neither=14-len(direct|report))
    with (folder/"result.json").open("x") as out:
        json.dump(dict(predictions=outputs,routes=results,discord=discord,reports=dict(report_stats),
                       axes_sha256=AXIS_MANIFEST_SHA,index_sha256=closed["index_sha256"]),
                  out,indent=2,sort_keys=True,allow_nan=False)
        out.write("\n")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--run",required=True,type=Path)
    parser.add_argument("--axes",required=True,type=Path)
    args=parser.parse_args()
    run(args.run,args.axes)
