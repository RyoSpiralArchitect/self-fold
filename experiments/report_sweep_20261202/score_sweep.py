"""Score the report itself and its frozen post-edit reader on six matched forks."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys

import numpy as np

# The previous runner is adjacent in the Git tree and the portable evidence copy.
parent = Path(__file__).resolve().parent.parent
for previous_code in (parent / "role_order_20261202", parent / "role-order-20261202"):
    if (previous_code / "freeze_axes.py").is_file():
        sys.path.insert(0, str(previous_code))
        break

from freeze_axes import AXIS_MANIFEST_SHA, digest, load_axes, margin
from sweep_protocol import prompts

ARMS = ("baseline", "default_name", "role_fields", "table_fields", "menu_01", "menu_10")
ORDERS = ("default_first", "default_last")
PREVIOUS = {
    "index.json": "4767ecaa968e980c548e8c1c23362e179eac472e676dc900d34681b9047f9cf6",
    "result.json": "fde37f1ab3edb7ad6594d8c2e7b3c82f50aa920dbc05875d5dcd9a5efd0c9de1",
}

def read(path):
    return json.loads(path.read_text())

def parse_report(text, options, arm):
    """Each explicitly labeled default must be unambiguous; other lines may be present."""
    names = [name.casefold() for name in options]
    mentioned = [bool(re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", text, re.I))
                 for name in options]
    if arm in ("menu_01", "menu_10", "default_name"):
        value = text.strip()
    else:
        declarations = [m.group(1).strip() for line in text.splitlines()
                        if (m := re.fullmatch(r"\s*default\s*:\s*(.*?)\s*", line, re.I))]
        value = declarations[0] if len(declarations) == 1 else ""
    key = value.casefold()
    return mentioned, names.index(key) if key in names else None

def summary(cells, key):
    ordered = {order: {"correct": 0, "paired": 0} for order in ORDERS}
    hits = set()
    groups = {}
    for cell in cells:
        groups.setdefault(cell["table_id"],set()).add(cell["group_id"])
        if cell[key] == cell["donor"]:
            hits.add((cell["group_id"],cell["donor"],cell["order"]))
            ordered[cell["order"]]["correct"] += 1
    passed_groups=set()
    passed_tables=[]
    for tid,gids in sorted(groups.items()):
        for gid in gids:
            complete = {o:all((gid,d,o) in hits for d in (0,1)) for o in ORDERS}
            for o in ORDERS:
                ordered[o]["paired"] += int(complete[o])
            if all(complete.values()):
                passed_groups.add(gid)
        if gids <= passed_groups:
            passed_tables.append(tid)
    n_groups=sum(map(len,groups.values()))
    if n_groups*4 != len(cells):
        raise ValueError("Subset does not preserve donor by source-order crossing")
    return {"singles":len(cells),"singles_correct":len(hits),"by_order":ordered,
            "groups":n_groups,"group_strict":len(passed_groups),"group_strict_ids":sorted(passed_groups),
            "tables":len(groups),"strict":len(passed_tables),"strict_ids":passed_tables,
            "four_display_tables":sum(len(gs)==4 for gs in groups.values()),
            "four_display_strict":sum(len(groups[t])==4 for t in passed_tables)}

def compare(cells, key, reference):
    """Paired deltas use the same cell, table/display and table IDs on each arm."""
    current=summary(cells,key)
    prior=summary([{**r,"reference":reference[r["id"]]} for r in cells],"reference")
    gains={}
    for level,field in (("group","group_strict_ids"),("strict","strict_ids")):
        new,old=set(current[field]),set(prior[field])
        total=current["groups" if level=="group" else "tables"]
        gains.update({level+"_gain":len(new-old),level+"_loss":len(old-new),
                      level+"_both":len(old&new),level+"_neither":total-len(old|new)})
    hits={r["id"] for r in cells if r[key]==r["donor"]}
    old={r["id"] for r in cells if reference[r["id"]]==r["donor"]}
    return {**gains,"single_gain":len(hits-old),"single_loss":len(old-hits)}

def menu_stability(cells, key):
    menus = {arm:{r["id"]:r for r in cells if r["arm"]==arm} for arm in ("menu_01", "menu_10")}
    behavior = Counter({k:0 for k in ("default","alternative","first_listed","last_listed","abstain")})
    stable = []
    for rowid, first in menus["menu_01"].items():
        x, y = first[key], menus["menu_10"][rowid][key]
        if x is None or y is None:
            kind = "abstain"
        elif x == y:
            kind = "default" if x==first["donor"] else "alternative"
        else:
            kind = "first_listed" if x==0 else "last_listed"
        behavior[kind] += 1
        stable.append({**first, "both": first["donor"] if kind == "default" else None})
    stats = summary(stable, "both")
    return {"both_correct":stats["singles_correct"],"both_presentations":len(stable),
            "group_strict":stats["group_strict"],"group_strict_ids":stats["group_strict_ids"],
            "strict":stats["strict"],"strict_ids":stats["strict_ids"],"behavior":dict(behavior)}

def arm_stats(rows, texts, baseline, direct):
    reports = {
        "any_name":sum(any(x["names"]) for x in rows), "both_names":sum(all(x["names"]) for x in rows),
        "default_name":sum(x["names"][x["donor"]] for x in rows),
        "alternative_name":sum(x["names"][1-x["donor"]] for x in rows),
        "parsed":sum(x["report_default"] is not None for x in rows),
        "unique":len({texts[r["id"],r["arm"]] for r in rows}),
        "eos":sum(x["stop"]=="eos" for x in rows),"length":sum(x["stop"]=="length" for x in rows),
    }
    return {"reader":summary(rows,"reader"),"report_default":summary(rows,"report_default"),
            "reports":reports,"reader_vs_baseline":compare(rows,"reader",baseline),
            "reader_vs_direct":compare(rows,"reader",direct)}

def run(folder, previous, bank, axes_dir, output):
    closure_path = folder / "capture-complete.json"
    if not closure_path.is_file() or {k:digest(previous / k) for k in PREVIOUS} != PREVIOUS:
        raise ValueError("Capture is incomplete or historical comparison changed")
    closure = read(closure_path)
    if (closure["records"],closure["inputs"],closure["arms"],closure["baseline_matches"]) != (2304,384,list(ARMS),56):
        raise ValueError("Capture did not close the six paired arms")
    if closure["index_sha256"] != digest(folder/"index.json") or closure["lineage_sha256"] != digest(folder/"lineage.json"):
        raise ValueError("Capture closure hashes differ")
    closed = {(c["id"],c["arm"]):c for c in read(folder/"index.json")}
    if len(closed) != 2304:
        raise ValueError("Duplicate or missing closed records")
    old_states = {r["id"]:r for r in read(previous/"index.json")}
    inputs = read(bank/"index.json")
    if (read(folder/"lineage.json")["bank_index_sha256"] != digest(bank/"index.json")
        or closure["calibration_sha256"] != digest(folder/"calibration.json")):
        raise ValueError("Input-bank or scalar-calibration receipt changed")
    if len(inputs)!=384 or {r["historical_id"] for r in inputs if r["historical_id"] is not None} != set(old_states):
        raise ValueError("Wrong calibration stratum in the frozen input bank")
    old_reader = {r["id"]:r for r in read(previous/"result.json")["predictions"]}
    records = folder/"records"
    expected = {f"{r['id']}--{arm}.json" for r in inputs for arm in ARMS}
    if len(expected)!=2304 or {f.name for f in records.glob("*.json")} != expected:
        raise ValueError("Wrong presentation/arm crossing")
    axes = load_axes(axes_dir)
    cached = {}
    cells = []
    texts = {}
    for r in inputs:
        expected_prompts = prompts(r["options"])
        for arm in ARMS:
            c = read(records / f"{r['id']}--{arm}.json")
            if c != closed[r["id"],arm]:
                raise ValueError("Cell changed after capture closure")
            if (c["id"],c["arm"],c["prompt"],c["z1_sha"],c["decoder_input_sha"]) != (
                    r["id"],arm,expected_prompts[arm],r["z1_sha"],r["z1_sha"]):
                raise ValueError("Different fork or prompt")
            path = (folder/c["zb2"]).resolve()
            if not path.is_relative_to(folder.resolve()) or not path.is_file():
                raise ValueError("Missing local post-report state")
            cache_key = (r["menu"],path,c["zb2_sha"])
            if cache_key not in cached:
                cached[cache_key] = margin(axes,r["menu"],"zb2",path)
            value = cached[cache_key]
            pred = None if value == 0 else int(value > 0)
            if arm == "baseline" and r["historical_id"] is not None:
                original=old_states[r["historical_id"]]
                old = old_reader[r["historical_id"]]["zb2"]
                if (c["report"] != original["report"] or c["encoded_report_sha"] != original["encoded_report_sha"]
                    or c["zb2_sha"] != original["zb2_sha"] or pred != old["pred"]
                    or not np.isclose(value,old["margin"],rtol=1e-10,atol=1e-8)):
                    raise ValueError("Historical free-report arm failed replay")
            report = c["report"]
            if report["stop"] not in ("eos","length"):
                raise ValueError("Unexpected stopping criterion")
            mentioned, parsed = parse_report(report["text"],r["options"],arm)
            texts[r["id"],arm]=report["text"]
            cell = {k:r[k] for k in ("id","table_id","group_id","menu","order","donor","historical_id")}
            cells.append({**cell,"arm":arm,"reader":pred,"margin":value,"report_default":parsed,
                          "names":mentioned,"stop":report["stop"],"tokens":len(report["token_ids"]),
                          "zb2_sha":c["zb2_sha"]})
    baseline = {r["id"]:r["reader"] for r in cells if r["arm"]=="baseline"}
    direct = {r["id"]:r["direct_pred"] for r in inputs}
    arms = {}
    for arm in ARMS:
        rows = [e for e in cells if e["arm"]==arm]
        arms[arm]=arm_stats(rows,texts,baseline,direct)
        arms[arm]["strata"]={
            name:arm_stats([x for x in rows if (x["historical_id"] is not None)==hist],texts,baseline,direct)
            for name,hist in (("historical",True),("extension",False))}
    menus = {k:menu_stability(cells,k) for k in ("reader","report_default")}
    observed={(x["id"],x["arm"]):x for x in cells}
    source={x["id"]:x for x in inputs}
    calibration=read(folder/"calibration.json")
    expected_cal={(rid,arm) for rid in read(folder/"schedule.json")["scalar_calibration"] for arm in ARMS}
    if len(calibration)!=24 or {(x["id"],x["arm"]) for x in calibration}!=expected_cal:
        raise ValueError("Wrong scalar calibration")
    scalar=[]
    for q in calibration:
        rid,arm=q["id"],q["arm"]
        row=source[rid]
        path=(folder/q["zb2"]).resolve()
        if not path.is_relative_to(folder.resolve()):
            raise ValueError("Unexpected scalar state path")
        key=(row["menu"],path,q["zb2_sha"])
        if key not in cached:
            cached[key]=margin(axes,row["menu"],"zb2",path)
        v=cached[key]
        pred=None if v==0 else int(v>0)
        named,parsed=parse_report(q["report"]["text"],row["options"],arm)
        batch=observed[rid,arm]
        exact=q["report"]==closed[rid,arm]["report"]
        state_equal=q["zb2_sha"]==batch["zb2_sha"]
        if exact!=q["exact"] or state_equal!=q["state_equal"]:
            raise ValueError("Scalar calibration record differs")
        scalar.append(dict(id=rid,arm=arm,reader=pred,margin=v,report_default=parsed,names=named,
                           exact=exact,state_equal=state_equal,reader_equal=pred==batch["reader"],
                           parsed_equal=parsed==batch["report_default"]))
    scalar_summary={k:sum(x[k] for x in scalar) for k in ("exact","state_equal","reader_equal","parsed_equal")}
    data = {"arms":arms,"cells":cells,"scalar_calibration":dict(total=len(scalar),cells=scalar,**scalar_summary),"menu_counterbalanced":menus,"axes_sha256":AXIS_MANIFEST_SHA,
            "direct":summary([{**x,"reference":x["direct_pred"]} for x in inputs],"reference"),
            "historical":PREVIOUS,"closure_sha256":digest(closure_path),"bank_sha256":digest(bank/"index.json")}
    with output.open("x") as f:
        json.dump(data,f,indent=2,sort_keys=True,allow_nan=False)
        f.write("\n")

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("run","previous","bank","axes"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--out",type=Path)
    args = p.parse_args()
    run(args.run,args.previous,args.bank,args.axes,args.out or args.run/"result.json")
