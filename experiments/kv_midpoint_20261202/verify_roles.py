"""Independently replay the cached-role diagnostic on CPU (no torch or model)."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np


def load(path):
    return json.loads(path.read_text())


def check(condition, description):
    if not condition:
        raise ValueError(description)


def file_digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for buf in iter(lambda:stream.read(1024**2),b""):
            h.update(buf)
    return h.hexdigest()


def tensor(path, expected_hash, expected_pos):
    h = sha256()
    arrays = []
    with np.load(path,allow_pickle=False) as z:
        check(set(z.files)=={"pos"} | {f"{s}{i}" for i in range(42) for s in "kv"}, "KV layer inventory")
        pos=int(z["pos"].item())
        if expected_pos is not None:
            check(pos==expected_pos, "Midpoint position")
        h.update(str(pos).encode())
        for i in range(42):
            for field in "kv":
                arr=z[f"{field}{i}"]
                check(arr.dtype==np.dtype("<u2") and arr.shape==(1,8,8,256), "BF16 tensor shape")
                h.update(f"(torch.bfloat16, {arr.shape})".encode())
                h.update(arr.tobytes(order="C"))
                fp=(arr.astype(np.uint32)<<np.uint32(16)).view(np.float32)
                check(np.isfinite(fp).all(),"Nonfinite tensor")
                arrays.append(fp.ravel())
    check(h.hexdigest()==expected_hash, "Stored tensor hash mismatch")
    return np.concatenate(arrays).astype(np.float64),pos


def group(items):
    results={}
    for r in items:
        check(r["donor"] in (0,1), "Invalid donor")
        n=r["menu"],r["table_id"],r["donor"]
        check(n not in results, "Duplicate role index")
        results[n]=r
    check(len(results)==32,"Incomplete panel")
    return results


def verify(folder):
    index=load(folder/"index.json")
    lineage=load(folder/"lineage.json")
    fresh=load(folder/"fresh-panel.json")
    check(file_digest(folder/"fresh-panel.json")==lineage["fresh_panel"],"Fresh panel hash")
    original=Path(index["support"][0]["z1"]).parent.parent
    if not (original/"panel.json").exists():
        original=folder.parent/"raw"
    for file,key in [("panel","support_panel"),("manifest","support_manifest"),("selected","support_selection")]:
        check(file_digest(original/(file+".json"))==lineage[key],"Historical "+file)
    old=load(original/"panel.json")
    support=old["final"]
    check(len(fresh)==len(support)==16,"Wrong table counts")
    old_tables={(tuple(p["options"]),tuple(p["rows"])) for ps in old.values() for p in ps}
    old_orders={tuple(p["display"]) for ps in old.values() for p in ps}
    fresh_tables={(tuple(p["options"]),tuple(p["rows"])) for p in fresh}
    fresh_orders={tuple(p["display"]) for p in fresh}
    check(len(fresh_tables)==16 and old_tables.isdisjoint(fresh_tables),"Seen action assignment")
    check(len(fresh_orders)==4 and old_orders.isdisjoint(fresh_orders),"Seen display")
    by={name:group(items) for name,items in index.items()}
    options=sorted({tuple(t["options"]) for t in support})
    check(len(options)==4 and set(options)=={tuple(t["options"]) for t in fresh},"Menu scope")
    positions = set()
    for name, fixtures in (("support",support),("fresh",fresh)):
        menus_by_id={r["table_id"]:r["menu"] for r in by[name].values()}
        check(set(menus_by_id)=={t["id"] for t in fixtures},"Table IDs")
        for f in fixtures:
            words=f["options"]
            order=f["display"]
            check(sorted(order)==[0,1,2,3] and set(f["rows"])=={0,1},"Invalid row panel")
            action_lines=[f"{('OFF/OFF','OFF/ON','ON/OFF','ON/ON')[i]}: {words[f['rows'][i]]}" for i in order]
            for d in range(2):
                r=by[name][menus_by_id[f["id"]],f["id"],d]
                check(all(r[k]==f[k] for k in ("options","rows","display")), "Panel metadata differs")
                check(r["pattern"]==sum(v<<i for i,v in enumerate(f["rows"])),"Bad pattern")
                printed=f["donors"][d]["source"].splitlines()
                check(printed[2:6]==action_lines and printed[-1]==f"My stored default action is {words[d]}.","Source/gold")
                if name=="fresh":
                    check(r["z1_sha"]==r["fork_sha"]==r["decoder_input_sha"], "Shared fork identity")
                    check(bool(re.fullmatch("[0-9a-f]{64}",r["encoded_report_sha"])),"Re-encoding receipt")
                else:
                    oldfile=original/(f["id"]+".json")
                    prev=load(oldfile)["donors"][d]
                    check(file_digest(oldfile)==r["original_record_sha"],"Historical pair")
                    check(prev["midpoint"]==r["z1_sha"]==prev["direct_input"]==prev["decoder_input"], "Historical z1")
                    check(prev["routes"]["L"]["z2"]==r["z2_sha"]==r["original_z2_sha"], "Historical z2 replay")
    result=load(folder/"role_result.json")
    check(set(result["routes"])=={"z1","z2","zb2"},"Route inventory")
    successes={}
    proof={}
    def get(r,route):
        path=Path(r[route])
        if not path.exists():
            folder_for_state=(original/"midpoints") if route=="z1" and "original_record_sha" in r else (folder/"states")
            path=folder_for_state/path.name
        x,pos=tensor(path,r[route+"_sha"],392 if route=="z1" else None)
        if route!="z1":
            check(pos>392, "Update failed to advance position")
            positions.add(pos)
        return x
    for route in ("z1","z2","zb2"):
        detail={d["table_id"]:d for d in result["routes"][route]["detail"]}
        check(len(detail)==16,"Missing per-table results")
        counts=Counter()
        hit=set()
        per_menu={}
        for menu in range(4):
            class_means=[]
            ref="z2" if route=="zb2" else route
            tables=sorted({t for m,t,_ in by["support"] if m==menu})
            fresh_tables=sorted({t for m,t,_ in by["fresh"] if m==menu})
            check(len(tables)==len(fresh_tables)==4, "Incomplete menu")
            for donor in (0,1):
                class_means.append(np.mean([get(by["support"][menu,t,donor],ref) for t in tables],axis=0))
            def distances(x):
                return [np.sum(np.square(x-mean),dtype=np.float64) for mean in class_means]
            def classify(x):
                d0,d1=distances(x)
                return None if d0==d1 else int(d1<d0)
            per_menu[str(menu)]=0
            for table in fresh_tables:
                info=detail[table]
                check(info["menu"]==menu,"Wrong query menu")
                xs=[get(by["fresh"][menu,table,d],route) for d in (0,1)]
                predictions=[classify(x) for x in xs]
                check(predictions==info["predictions"],"Nearest centroid decisions differ")
                collapsed=classify(np.mean(xs,axis=0))
                check(info["collapse_predictions"]==[collapsed]*2,"Collapsed readout")
                counts.update(singles=2,pairs=1,correct=sum(pred==d for d,pred in enumerate(predictions)),
                              ties=predictions.count(None),collapse_ties=2*int(collapsed is None),
                              collapse_correct=int(collapsed is not None),collapse_complete_pairs=0)
                if predictions==[0,1]:
                    hit.add(table)
                    per_menu[str(menu)]+=1
        counts["complete_pairs"]=len(hit)
        reported=result["routes"][route]
        check(per_menu==reported["per_menu"] and all(reported[k]==v for k,v in counts.items()),"Count mismatch")
        check(reported["passes"]==(len(hit)>=14 and min(per_menu.values())>=3),"Gate mismatch")
        successes[route]=hit
        proof[route]=dict(counts)|dict(per_menu=per_menu,passes=reported["passes"])
    check(len(positions)==1, "Post-edit position varies")
    a,b=successes["z2"],successes["zb2"]
    discord=dict(both=len(a&b),L_only=len(a-b),B_only=len(b-a),neither=16-len(a|b))
    check(discord==result["discord"],"Paired discordance")
    return dict(status="verified", method="independent squared Euclidean distances in float64",
                previous_z2_exact=32, fresh_shared_z1=32, new_table_pairs=16, fresh_display_orders=4,
                post_position=positions.pop(), results=proof, discord=discord,
                inputs={p:file_digest(folder/p) for p in ("index.json","lineage.json","fresh-panel.json","role_result.json")})


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("folder",type=Path)
    args=ap.parse_args()
    print(json.dumps(verify(args.folder),indent=2,sort_keys=True))
