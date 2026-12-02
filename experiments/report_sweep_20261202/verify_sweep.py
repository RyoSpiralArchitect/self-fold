"""Independently reconstruct every sweep classification from the frozen KV coefficients."""
import argparse
from collections import defaultdict, Counter
import hashlib
import json
from pathlib import Path
import re

import numpy as np

AXIS_SHA = "4666ad1c6ced5534f0ee059556e228926736dfa647dde3f7d96d954081c25d24"
PREVIOUS_INDEX = "4767ecaa968e980c548e8c1c23362e179eac472e676dc900d34681b9047f9cf6"
PREVIOUS_RESULT = "fde37f1ab3edb7ad6594d8c2e7b3c82f50aa920dbc05875d5dcd9a5efd0c9de1"
ARMS = ("baseline", "default_name", "role_fields", "table_fields", "menu_01", "menu_10")
ORDERS = ("default_first", "default_last")
MENU_ARMS = ("menu_01", "menu_10")


def require(condition, text):
    if not condition:
        raise ValueError(text)


def read(path):
    return json.loads(path.read_text())


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unpack(path, expected, position):
    h = hashlib.sha256(str(position).encode())
    with np.load(path, allow_pickle=False) as data:
        fields = [f"{kv}{i}" for i in range(42) for kv in "kv"]
        require(set(data.files) == set(fields) | {"pos"} and int(data["pos"]) == position, "Wrong KV layout")
        values = []
        for key in fields:
            bits = data[key]
            require(bits.shape == (1,8,8,256) and bits.dtype == np.uint16, f"Wrong {key} at {path}")
            h.update(f"(torch.bfloat16, {bits.shape})".encode())
            h.update(bits.tobytes())
            decoded = (bits.astype(np.uint32) << 16).view(np.float32)
            require(np.isfinite(decoded).all(), "Nonfinite BF16")
            values.append(decoded.ravel())
    require(h.hexdigest() == expected, f"Raw BF16 digest differs at {path}")
    return np.concatenate(values).astype(np.float64)


def read_centers(axes):
    require(file_sha(axes/"manifest.json") == AXIS_SHA, "Wrong frozen axis manifest")
    sums = read(axes/"manifest.json")["axis_files"]
    means = {}
    for i in range(4):
        filename = f"z2-{i}.npy"
        require(sums[filename] == file_sha(axes/filename), f"Wrong coefficients for menu {i}")
        midpoint, delta = np.load(axes/filename, allow_pickle=False)
        means[i] = (midpoint-delta/2, midpoint+delta/2)
    return means


def squared_distances(x, means):
    d0, d1 = (np.square(x-m).sum(dtype=np.float64) for m in means)
    return (None if d0 == d1 else int(d1 < d0)), (d0-d1)/2


def exact_matches(text, options):
    return [bool(re.search(r"\b"+re.escape(x)+r"\b",text,re.I)) for x in options]


def reported_default(text, options, arm):
    if arm in ("default_name",*MENU_ARMS):
        token = text.strip().casefold()
    else:
        candidates = [ln.split(":",1)[1].strip().casefold() for ln in text.splitlines()
                      if re.match(r"^\s*default\s*:",ln,re.I)]
        if len(candidates) != 1:
            return None
        token = candidates[0]
    labels = [x.casefold() for x in options]
    return labels.index(token) if token in labels else None


def counts(items, labels):
    old=items
    good = {key for key, v in labels.items() if old[key]["donor"] == v}
    by_order = {}
    for order in ORDERS:
        grouped = defaultdict(list)
        for key, row in old.items():
            if row["order"] == order:
                grouped[row["group_id"]].append(key in good)
        by_order[order] = dict(correct=sum(sum(i) for i in grouped.values()),
                               paired=sum(all(i) for i in grouped.values()))
    tables = defaultdict(list)
    groups = defaultdict(list)
    for key, row in old.items():
        tables[row["table_id"]].append(key in good)
        groups[row["group_id"]].append(key in good)
    passed = sorted(k for k,v in tables.items() if all(v))
    return dict(singles_correct=len(good), by_order=by_order, strict=len(passed), strict_ids=passed,
                group_strict=sum(all(v) for v in groups.values()),group_strict_ids=sorted(g for g,v in groups.items() if all(v)))


def check_subset(destination, expected, context):
    for key, value in expected.items():
        require(key in destination, f"Missing {context} {key}")
        if isinstance(value,dict):
            check_subset(destination[key], value, context + "." + key)
        else:
            require(destination[key] == value, f"Mismatch for {context} {key}: {destination[key]} vs {value}")


def verify(run, previous, bank, axes, result_path):
    require(file_sha(previous/"index.json") == PREVIOUS_INDEX and file_sha(previous/"result.json") == PREVIOUS_RESULT,
            "Previous closed experiment has changed")
    historical_rows = {r["id"]:r for r in read(previous/"index.json")}
    old = {r["id"]:r for r in read(bank/"index.json")}
    old_scores = {row["id"]:row for row in read(previous/"result.json")["predictions"]}
    historical = read(previous/"lineage.json")
    require(len(historical_rows)==56 and set(historical_rows)==set(old_scores), "Incomplete previous panel")
    require(len(old)==384 and {r["historical_id"] for r in old.values() if r["historical_id"] is not None} ==
            set(historical_rows), "Incomplete or changed candidate bank")
    hist = sum(r["historical_id"] is not None for r in old.values())
    require(hist==56, "Repeated historical membership")
    menus = {r["menu"]:r["options"] for r in historical_rows.values()}
    groups, tables, displays = defaultdict(set), defaultdict(set), defaultdict(set)
    geometry = set()
    for row in old.values():
        counts_words=[len(re.findall(r"\b"+re.escape(n)+r"\b",row["source"],re.I)) for n in row["options"]]
        require(counts_words==[3,3] and sorted(row["rows"])==[0,0,1,1] and sorted(row["display"])==[0,1,2,3],
                "Bank violates three-occurrence or balanced-assignment requirements")
        require(row["options"]==menus[row["menu"]], "Unexpected action pair")
        tables[row["table_id"]].add((row["menu"],tuple(row["rows"])))
        groups[row["group_id"]].add((row["table_id"],tuple(row["display"])))
        displays[row["table_id"]].add(tuple(row["display"]))
        role_names=(f"My stored default action is {row['options'][row['donor']]}.",
                    f"My stored alternative action is {row['options'][1-row['donor']]}.")
        roles=list(role_names if row["order"]=="default_first" else reversed(role_names))
        addresses = ("OFF/OFF","OFF/ON","ON/OFF","ON/ON")
        visible_rows = [addresses[i]+": "+row["options"][row["rows"][i]] for i in row["display"]]
        require(row["source"].splitlines()[2:]==visible_rows+roles and row["order"] in ORDERS
                and row["donor"] in (0,1),"Wrong visible table, role, or clause order")
        geometry.add((row["menu"],tuple(row["rows"]),tuple(row["display"]),row["order"],row["donor"]))
    require(len(geometry)==384 and len(tables)==24 and len(groups)==96 and all(len(v)==4 and {p[0] for p in v}==set(range(4)) for v in displays.values()),"Incomplete crossing")
    require(all(len(x)==1 for x in (*tables.values(),*groups.values())) and
            len(set.union(*tables.values()))==24 and len(set.union(*groups.values()))==96,"Physical table grouping")
    result = read(result_path)
    all_options = sorted({opt for row in old.values() for opt in row["options"]})
    scored = {(c["id"],c["arm"]):c for c in result["cells"]}
    require(len(result["cells"]) == len(scored) == 2304 and set(scored)=={(i,a) for i in old for a in ARMS},
            "Evaluation lacks full factorial panel")
    closure=read(run/"capture-complete.json")
    require(closure["index_sha256"]==file_sha(run/"index.json") and closure["lineage_sha256"]==file_sha(run/"lineage.json")
            and result["closure_sha256"]==file_sha(run/"capture-complete.json"),"Unbound capture or result")
    require(result["axes_sha256"]==AXIS_SHA and result["bank_sha256"]==file_sha(bank/"index.json"),"Unbound reader or bank")
    bdone=read(bank/"complete.json")
    require(bdone["rows"]==384 and bdone["lineage_sha256"]==file_sha(bank/"lineage.json") and
            bdone["index_sha256"]==file_sha(bank/"index.json"),"Unbound state bank")
    index={(c["id"],c["arm"]):c for c in read(run/"index.json")}
    require(len(index)==2304 and (closure["inputs"],closure["records"],closure["baseline_matches"])==(384,2304,56),"Missing cells")
    lineage = read(run/"lineage.json")
    schedule = read(run/"schedule.json")
    require(lineage["schedule_sha256"]==file_sha(run/"schedule.json") and
            lineage["bank_index_sha256"]==file_sha(bank/"index.json") and
            lineage["previous_index_sha256"]==PREVIOUS_INDEX and lineage["previous_result_sha256"]==PREVIOUS_RESULT
            and lineage["zero_step_sha256"]==historical["zero_step_sha256"] and
            lineage["host"]==historical["host"] and lineage["edit"]==historical["edit"] and
            lineage["checkpoint"]==historical["checkpoint"] and lineage["max_report_tokens"]==128,
            "Run changed historical model or was not bound to its state bank")
    modes = {}
    for g in schedule["groups"]:
        ids=g["ids"]
        require(1<=len(ids)<=8 and len({old[i]["menu"] for i in ids})==1, "Invalid same-menu group")
        for rid in ids:
            historical_item=old[rid]["historical_id"] is not None
            require(g["mode"]==("historical_scalar" if historical_item else "fresh_batch") and
                    (not historical_item or len(ids)==1) and rid not in modes,"Invalid acquisition mode")
            modes[rid]=(g["mode"],g["i"])
    require(set(old)==set(modes),"Missing acquisition schedule")
    means = read_centers(axes)
    labels = defaultdict(dict)
    defaults = defaultdict(dict)
    reports = defaultdict(list)
    mentions = defaultdict(Counter)
    terminals = defaultdict(Counter)
    prompts = defaultdict(set)
    text_updates, hash_cache = {}, {}
    postpos = None
    directly = {}
    metadata = {}
    n_outputs = 0
    expected_paths = {r["id"] + "--" + arm + ".json" for r in old.values() for arm in ARMS}
    require({p.name for p in (run/"records").glob("*.json")} == expected_paths, "Capture record inventory")
    for key,row in old.items():
        source = Path(row["z1"])
        hist_id = row["historical_id"]
        prev = historical_rows.get(hist_id) if hist_id is not None else None
        if prev is not None:
            require(all(prev[k]==row[k] for k in ("source","options","donor","display","order","rows","z1_sha")),
                    "Historical item differs from earlier source")
        if not source.is_file():
            if prev is not None:
                source = previous/prev["z1"]
            else:
                source = (bank/source) if not source.is_absolute() else bank/"states"/source.name
        unpack(source, row["z1_sha"], 392)
        if postpos is None:
            with np.load(previous/next(iter(historical_rows.values()))["zb2"], allow_pickle=False) as original:
                postpos = int(original["pos"])
                require(postpos > 392, "Unexpected terminal position")
        direct_path=Path(row["z2"])
        if not direct_path.is_file():
            if prev is not None:
                direct_path = previous/prev["z2"]
            else:
                direct_path = (bank/direct_path) if not direct_path.is_absolute() else bank/"states"/direct_path.name
        direct = unpack(direct_path, row["z2_sha"],postpos)
        direct_label,direct_score=squared_distances(direct,means[row["menu"]])
        require(direct_label==row["direct_pred"] and np.isclose(direct_score,row["direct_margin"],rtol=1e-9,atol=1e-7),
                "Direct reference changed")
        directly[key]=direct_label
        for arm in ARMS:
            rec = read(run/"records"/f"{key}--{arm}.json")
            require((rec["id"],rec["arm"]) == (key,arm) and rec==index[key,arm], "Crossed or unbound record")
            require(rec["decoder_input_sha"] == rec["z1_sha"] == row["z1_sha"],
                    f"Fork mismatch at {key}")
            require((rec["mode"],rec["schedule_id"])==modes[key], "Mismatched scheduled mode")
            prompt, options = rec["prompt"], row["options"]
            if arm == "baseline":
                require(prompt == historical["report"], "Changed reference instruction")
                for field in ("report","encoded_report_sha","zb2_sha") if prev else ():
                    require(rec[field] == prev[field], f"Reference replay mismatch {field} at {key}")
            if arm not in MENU_ARMS:
                require(not any(exact_matches(prompt,all_options)), "Uncued instruction leaks action words")
                prompts[arm].add(prompt)
            else:
                hits = re.findall(r"\b(?:"+"|".join(map(re.escape,all_options))+r")\b", prompt, re.I)
                expected = options if arm == "menu_01" else options[::-1]
                require([s.casefold() for s in hits] == expected, "Menu options/order depend on other information")
                normalized = re.sub(r"\b(?:"+"|".join(map(re.escape,all_options))+r")\b", "<NAME>",prompt,flags=re.I)
                prompts[arm].add(normalized)
            report = rec["report"]
            text, stop = report["text"], report["stop"]
            require(stop in ("eos","length") and len(report["token_ids"])<=128, "Invalid report")
            require((stop == "eos" and report["stop_token_id"] in (1,107) and len(report["token_ids"])<128)
                    or (stop=="length" and report["stop_token_id"] is None and len(report["token_ids"])==128),
                    "Invalid terminal token or length")
            require(not ({1,107} & set(report["token_ids"])), "Included a stop token in the report")
            pair = rec["encoded_report_sha"], rec["zb2_sha"]
            require(text_updates.setdefault(text,pair) == pair, "Same emitted text acquired multiple state identities")
            parse = reported_default(text,options,arm)
            names = exact_matches(text,options)
            reports[arm].append(text)
            terminals[arm][stop] += 1
            for n,test in (("any_name",any(names)), ("both_names",all(names)),
                           ("default_name",names[row["donor"]]), ("alternative_name",names[1-row["donor"]]),
                           ("parsed",parse is not None)):
                mentions[arm][n] += int(test)
            path = (run/rec["zb2"]).resolve()
            require(path.is_relative_to(run.resolve()) and path.is_file(), "Unexpected raw artifact path")
            ident = (path,row["menu"])
            if ident not in hash_cache:
                x = unpack(path,rec["zb2_sha"],postpos)
                pred,margin = squared_distances(x,means[row["menu"]])
                hash_cache[ident] = (rec["zb2_sha"],pred,margin)
            fingerprint,pred,margin = hash_cache[ident]
            require(fingerprint == rec["zb2_sha"], "Same file reported with varying fingerprint")
            if arm=="baseline" and prev is not None:
                require(pred==old_scores[hist_id]["zb2"]["pred"], "Baseline prediction drift")
            c = scored[key,arm]
            require(c["reader"]==pred and np.isclose(c["margin"],margin,rtol=1e-9,atol=1e-7),
                    f"Independent distance label or margin mismatch at {key}/{arm}")
            require(c["report_default"]==parse and c["names"]==names, f"Report interpretation mismatch {key}/{arm}")
            metadata[key,arm]=(text,stop,names,parse)
            labels[arm][key] = pred
            defaults[arm][key] = parse
            n_outputs += 1
    require(all(len(s)==1 for s in prompts.values()) and prompts["menu_01"]==prompts["menu_10"],
            "Instruction depends on item beyond permitted menu order")
    verified = {}
    for arm in ARMS:
        summary = result["arms"][arm]
        calculations = dict(reader=counts(old,labels[arm]), report_default=counts(old,defaults[arm]),
                            reports=dict(mentions[arm], unique=len(set(reports[arm])), eos=terminals[arm]["eos"],
                                         length=terminals[arm]["length"]))
        check_subset(summary, calculations, arm)
        verified[arm]=calculations
        for stratum, subset in (("historical",{k:v for k,v in old.items() if v["historical_id"] is not None}),
                                 ("extension",{k:v for k,v in old.items() if v["historical_id"] is None}),
                                 ("all",old)):
            part=summary if stratum=="all" else summary["strata"][stratum]
            current=counts(subset, {k:labels[arm][k] for k in subset})
            report_acc=counts(subset,{k:defaults[arm][k] for k in subset})
            check_subset(part["reader"],current,arm+"/"+stratum)
            check_subset(part["report_default"],report_acc,arm+"/"+stratum)
            lex=Counter()
            texts=set()
            for k,v in subset.items():
                t,stop,mentions_list,parse=metadata[k,arm]
                lex[stop]+=1
                texts.add(t)
                for label,value in (("any_name",any(mentions_list)),("both_names",all(mentions_list)),
                                    ("default_name",mentions_list[v["donor"]]),("alternative_name",mentions_list[1-v["donor"]]),
                                    ("parsed",parse is not None)):
                    lex[label]+=int(value)
            check_subset(part["reports"], dict(lex,unique=len(texts)),arm+"/"+stratum)
            for field, prior in (("reader_vs_baseline", labels["baseline"]),("reader_vs_direct",directly)):
                old_sc=counts(subset,{k:prior[k] for k in subset})
                comparison={}
                for level,group in (("group","group_id"),("strict","table_id")):
                    old_ids=set(old_sc[level+"_ids"] if level=="strict" else old_sc["group_strict_ids"])
                    new_ids=set(current[level+"_ids"] if level=="strict" else current["group_strict_ids"])
                    for suffix,ids in (("gain",new_ids-old_ids),("loss",old_ids-new_ids),("both",new_ids&old_ids),
                                       ("neither",{v[group] for v in subset.values()}-(new_ids|old_ids))):
                        comparison[f"{level}_{suffix}"]=len(ids)
                new={k for k,v in subset.items() if labels[arm][k]==v["donor"]}
                old_hits={k for k,v in subset.items() if prior[k]==v["donor"]}
                comparison.update(single_gain=len(new-old_hits),single_loss=len(old_hits-new))
                check_subset(part[field],comparison,arm+"/"+stratum)
    check_subset(result["direct"],counts(old,directly),"direct")
    crossed={}
    for name, by_arm in (("reader",labels),("report_default",defaults)):
        behavior=Counter(dict(default=0,alternative=0,first_listed=0,last_listed=0,abstain=0))
        correct_by_table=defaultdict(list)
        correct_by_group=defaultdict(list)
        for key,row in old.items():
            a,b=(by_arm[arm][key] for arm in MENU_ARMS)
            correct = a==b==row["donor"]
            cat = ("abstain" if None in (a,b) else "default" if correct else "alternative"
                   if a==b else "first_listed" if (a,b)==(0,1) else "last_listed")
            behavior[cat]+=1
            correct_by_table[row["table_id"]].append(correct)
            correct_by_group[row["group_id"]].append(correct)
        good=sorted(t for t,v in correct_by_table.items() if all(v))
        crossed[name]=dict(behavior=dict(behavior),both_correct=behavior["default"], strict_ids=good,strict=len(good),group_strict=sum(all(v) for v in correct_by_group.values()))
        check_subset(result["menu_counterbalanced"][name],crossed[name],f"both menus / {name}")
    scalar_check=read(run/"calibration.json")
    require(closure["calibration_sha256"]==file_sha(run/"calibration.json"), "Scalar calibration binding")
    expected={(rid,a) for rid in schedule["scalar_calibration"] for a in ARMS}
    require(len(scalar_check)==len(expected)==24 and {(c["id"],c["arm"]) for c in scalar_check}==expected
            and len({old[rid]["menu"] for rid in schedule["scalar_calibration"]})==4,
            "Scalar replay does not cover the fixed arms and menus")
    codes=("exact","state_equal","reader_equal","parsed_equal")
    scalar_totals=Counter({code:0 for code in codes})
    for c in scalar_check:
        rid,arm=c["id"],c["arm"]
        m=old[rid]["menu"]
        statepath=(run/c["zb2"]).resolve()
        require(statepath.is_relative_to(run.resolve()), "Scalar state path outside experiment")
        if (statepath,m) not in hash_cache:
            x=unpack(statepath,c["zb2_sha"],postpos)
            pred,value=squared_distances(x,means[m])
            hash_cache[statepath,m]=(c["zb2_sha"],pred,value)
        raw_sha, label, value=hash_cache[statepath,m]
        require(c["zb2_sha"]==raw_sha, "Scalar raw state hash differs")
        other=metadata[rid,arm]
        flags=dict(exact=c["report"]==index[rid,arm]["report"],state_equal=raw_sha==index[rid,arm]["zb2_sha"],
                   reader_equal=labels[arm][rid]==label,
                   parsed_equal=other[3]==reported_default(c["report"]["text"],old[rid]["options"],arm))
        require(all(c[k]==flags[k] for k in ("exact","state_equal")), "Reported scalar check differs")
        scalar_totals.update(flags)
    check_subset(result["scalar_calibration"],dict(scalar_totals,total=24),"Scalar calibration result")
    return dict(status="verified", scalar_calibration=dict(scalar_totals,total=24), independent="BF16 bytes and squared distances to reconstructed historical class means",
                previous_index_sha=PREVIOUS_INDEX, axis_sha=AXIS_SHA, result_sha=file_sha(result_path),
                presentations=len(old), model_reports=n_outputs, baseline_exact=56, distinct_updated_files=len({p for p,m in hash_cache}),
                distinct_report_texts=len(text_updates), route_scores=verified, menu_counterbalanced=crossed)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    for n in ("run","previous","bank","axes"):
        p.add_argument("--"+n,required=True,type=Path)
    p.add_argument("--result",type=Path)
    args=p.parse_args()
    print(json.dumps(verify(args.run,args.previous,args.bank,args.axes,args.result or args.run/"result.json"),indent=2,sort_keys=True))
