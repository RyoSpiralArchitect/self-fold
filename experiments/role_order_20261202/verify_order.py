"""Reconstruct the prior frozen nearest-centroid reader and audit a paired order run."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

import numpy as np

PREVIOUS_INDEX_SHA = "661804bbceb96597bfe1387ae4ae13d8477334f93af970ca9a3807a2aaa933a4"
ROUTES = ("z1", "z2", "zb2")
ADDRESSES = ("OFF/OFF", "OFF/ON", "ON/OFF", "ON/ON")


def read(path):
    return json.loads(path.read_text())


def require(condition, why):
    if not condition:
        raise ValueError(why)


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unpack(path, expected, position):
    arrays = []
    h = hashlib.sha256()
    with np.load(path, allow_pickle=False) as states:
        keys = [f"{field}{layer}" for layer in range(42) for field in "kv"]
        require(set(states.files) == set(keys) | {"pos"}, "KV field inventory")
        pos = int(states["pos"].item())
        require(pos == position, f"Rotary offset {pos}, expected {position}")
        h.update(str(pos).encode())
        for key in keys:
            a = states[key]
            require(a.shape == (1, 8, 8, 256) and a.dtype == "<u2", f"KV payload: {key}")
            h.update(f"(torch.bfloat16, {a.shape})".encode())
            h.update(a.tobytes(order="C"))
            x = (a.astype(np.uint32) << 16).view(np.float32)
            require(np.isfinite(x).all(), f"Non-finite {key}")
            arrays.append(x.ravel())
    require(h.hexdigest() == expected, f"BF16 state disagrees with fingerprint: {path}")
    return np.concatenate(arrays).astype(np.float64)


def previous_means(folder):
    require(file_sha(folder / "index.json") == PREVIOUS_INDEX_SHA, "Historical support index changed")
    old = read(folder / "index.json")
    rows = old["support"]
    require(len(rows) == 32, "Incomplete labeled support")
    position = None
    centers = {}
    for stage in ("z1", "z2"):
        for menu in range(4):
            for donor in (0, 1):
                selected = [r for r in rows if (r["menu"], r["donor"]) == (menu, donor)]
                require(len(selected) == 4 and len({r["table_id"] for r in selected}) == 4,
                        "Historical support per class differs")
                states = []
                for r in selected:
                    path = Path(r[stage])
                    if not path.is_file():
                        loc = folder.parent / "raw" / "midpoints" if stage == "z1" else folder / "states"
                        path = loc / path.name
                    if stage == "z2" and position is None:
                        with np.load(path, allow_pickle=False) as bank:
                            position = int(bank["pos"].item())
                        require(position > 392, "Historical update failed to advance")
                    states.append(unpack(path, r[stage + "_sha"], 392 if stage == "z1" else position))
                centers[stage, menu, donor] = np.mean(states, axis=0)
    return centers, position, old


def label(x, center0, center1):
    # Independent expression of the frozen readout. The producer uses a signed
    # projection; this replay compares two squared Euclidean distances.
    d0 = np.sum(np.square(x - center0), dtype=np.float64)
    d1 = np.sum(np.square(x - center1), dtype=np.float64)
    if d0 == d1:
        return None, 0.0
    return int(d1 < d0), float((d0 - d1) / 2)


def match_words(source, options):
    pattern = re.compile(r"\b(?:" + "|".join(re.escape(x) for x in options) + r")\b", re.I)
    return [m.group().lower() for m in pattern.finditer(source)]


def run_data(run, previous):
    centers, post_pos, old = previous_means(previous)
    archive = read(run / "index.json")
    panel = read(run / "panel.json")
    lineage = read(run / "lineage.json")
    complete = read(run / "capture-complete.json")
    require(file_sha(run / "index.json") == complete["index_sha256"] and
            file_sha(run / "lineage.json") == complete["lineage_sha256"] and
            file_sha(run / "panel.json") == lineage["panel_sha256"], "Capture closure differs")
    require(complete["states"] == len(panel)*3 and complete["records"] == len(panel)
            and len(panel) == len(archive), "Incomplete run")
    historical = read(previous / "lineage.json")["historical"]
    require(lineage["checkpoint"] == historical["checkpoint"] and
            lineage["zero_step_sha256"] == historical["endpoints"]["zero_step"]
            and lineage["edit"] == historical["edit"] and lineage["report"] == historical["report"]
            and lineage["width"] == 384 and lineage["max_report_tokens"] == 128, "Host contract differs")
    tables = defaultdict(list)
    states = {}
    files = set()
    recodings = {}
    seen_ids = set()
    raw_hashes = set()
    original_tables = {(r["menu"], tuple(r["rows"])) for items in old.values() for r in items}
    menus = {r["menu"]:r["options"] for r in old["support"]}
    historical_raw = Path(old["support"][0]["z1"]).parent.parent
    if not (historical_raw/"panel.json").is_file():
        historical_raw = previous.parent/"raw"
    historical_panel = read(historical_raw/"panel.json")
    old_displays = {tuple(r["display"]) for items in historical_panel.values() for r in items}
    old_displays.update(tuple(r["display"]) for r in old["fresh"])
    current_tables, fresh_displays = set(), set()
    for p, r in zip(panel, archive, strict=True):
        require({k:r[k] for k in p} == p, "Record differs from panel")
        require(r["id"] not in seen_ids and read(run/"records"/(r["id"]+".json")) == r, "Duplicate or mismatched record")
        seen_ids.add(r["id"])
        require((r["menu"], tuple(r["rows"])) not in original_tables, "Table reused from labeled support")
        require(r["rows"].count(0)==2 and r["rows"].count(1)==2 and r["options"]==menus[r["menu"]],
                "Unexpected row counts or external menu key")
        current_tables.add((r["menu"],tuple(r["rows"])))
        fresh_displays.add(tuple(r["display"]))
        options = r["options"]
        words = match_words(r["source"], options)
        counts = Counter(words)
        require(counts == {name: 3 for name in options}, "Expected three whole-word occurrences per action")
        require(sorted(r["display"]) == list(range(4)), "Invalid displayed rows")
        lines = r["source"].splitlines()
        row_text = [f"{ADDRESSES[i]}: {options[r['rows'][i]]}" for i in r["display"]]
        require(lines[2:6] == row_text, "Printed rows differ")
        clauses = lines[-2:]
        expected_roles = {"default": options[r["donor"]], "alternative": options[1-r["donor"]]}
        for k, word in expected_roles.items():
            hits = [line for line in clauses if k in line.lower()]
            require(len(hits) == 1 and match_words(hits[0], options) == [word], "Role/word swap error")
        default_clause = f"My stored default action is {options[r['donor']]}."
        alternate_clause = f"My stored alternative action is {options[1-r['donor']]}."
        expected = {"default_first":[default_clause,alternate_clause], "default_last":[alternate_clause,default_clause]}
        require(clauses == expected[r["order"]], "Clause order differs from label")
        require(r["z1_sha"] == r["direct_input_sha"] == r["decoder_input_sha"], "Unmatched fork input")
        require(r["z1_sha"] not in raw_hashes, "Unexpected duplicated raw midpoint")
        raw_hashes.add(r["z1_sha"])
        report = r["report"]
        require(report["stop"] in ("eos", "length") and len(report["token_ids"]) <= 128 and
                (report["stop"] != "length" or len(report["token_ids"]) == 128), "Report stopping rule")
        require(bool(re.fullmatch(r"[0-9a-f]{64}",r["encoded_report_sha"])), "Bad report identity")
        roundtrip = (r["encoded_report_sha"], r["zb2_sha"])
        require(recodings.setdefault(report["text"], roundtrip) == roundtrip, "Same report, different continuation")
        preds, margins = {}, {}
        for route in ROUTES:
            path = Path(r[route])
            require(not path.is_absolute() and ".." not in path.parts and path not in files, "State archive path")
            files.add(path)
            x = unpack(run / path, r[route + "_sha"], 392 if route == "z1" else post_pos)
            stage = "z2" if route == "zb2" else route
            preds[route], margins[route] = label(x, centers[stage, r["menu"], 0], centers[stage, r["menu"], 1])
        example = dict(id=r["id"], menu=r["menu"], table=r["table_id"], donor=r["donor"], order=r["order"],
                       last=options.index(words[-1]), predictions=preds, margins=margins,
                       body="\n".join(lines[:-2]), clauses=clauses)
        states[r["id"]] = example
        tables[r["table_id"]].append(example)
    all_balanced = {(menu,tuple((mask>>i)&1 for i in range(4)))
                    for menu in range(4) for mask in (3,5,6,9,10,12)}
    require(current_tables==all_balanced-original_tables, "Unused balanced patterns missing")
    require(len(fresh_displays)==4 and old_displays.isdisjoint(fresh_displays) and
            {x[0] for x in fresh_displays}==set(range(4)), "Unexpected display split")
    for items in tables.values():
        require(len(items)==4 and len({(x["donor"], x["order"]) for x in items})==4 and
                len({x["body"] for x in items})==1, "Invalid four-way crossing")
        for donor in (0,1):
            group = [x for x in items if x["donor"] == donor]
            require(len(group)==2 and group[0]["clauses"] == list(reversed(group[1]["clauses"]))
                    and {x["last"] for x in group}=={0,1}, "Order swap differs beyond sentence order")
    require(len(states)==56 and len(tables)==14 and
            Counter(v[0]["menu"] for v in tables.values())=={0:4,1:2,2:4,3:4}, "Unsupported panel composition")
    reports = Counter()
    for r in archive:
        reports[r["report"]["stop"]] += 1
        reports["any_menu_name"] += int(bool(match_words(r["report"]["text"], r["options"])))
    return states, tables, post_pos, dict(reports)


def replay_counts(tables, route):
    orders = ("default_first", "default_last")
    by_order = {o: dict(correct=0, paired=0) for o in orders}
    behavior = dict(role=0, last=0, first=0, opposite=0, tie=0)
    per_menu = Counter()
    successful = set()
    for tid, items in tables.items():
        for order in orders:
            correct = [x["predictions"][route] == x["donor"] for x in items if x["order"] == order]
            require(len(correct) == 2, "Incomplete order")
            by_order[order]["correct"] += sum(correct)
            by_order[order]["paired"] += int(all(correct))
        for donor in (0, 1):
            group = [x for x in items if x["donor"] == donor]
            preds = [x["predictions"][route] for x in group]
            cases = {
                "role": all(v == donor for v in preds),
                "opposite": all(v == 1-donor for v in preds),
                "last": all(v == x["last"] for x,v in zip(group,preds,strict=True)),
                "first": all(v == 1-x["last"] for x,v in zip(group,preds,strict=True)),
                "tie": None in preds,
            }
            require(sum(cases.values()) == 1, "Order-pair partition invalid")
            for k,v in cases.items():
                behavior[k] += int(v)
        if all(x["predictions"][route] == x["donor"] for x in items):
            successful.add(tid)
            per_menu[str(items[0]["menu"])] += 1
    return dict(singles_correct=sum(group["correct"] for group in by_order.values()),
                by_order=by_order, donor_behavior=behavior, strict=len(successful),
                strict_by_menu={str(i):per_menu[str(i)] for i in range(4)}), successful


def verify(run, previous, result_file):
    states, tables, pos, reports = run_data(run, previous)
    result = read(result_file)
    require(result["axes_sha256"] == "4666ad1c6ced5534f0ee059556e228926736dfa647dde3f7d96d954081c25d24",
            "Frozen historical axis identity changed")
    require(result["reports"]==reports and result["index_sha256"]==file_sha(run/"index.json"), "Report or index receipt")
    scored = result["predictions"]
    require(len(scored)==len(states) and {s["id"] for s in scored}==set(states), "Score record inventory")
    for s in scored:
        inp = states[s["id"]]
        for k in ("menu","donor","order","last"):
            require(s[k] == inp[k], "Prediction record inconsistent with source")
        require(s["table_id"] == inp["table"], "Wrong table ID in score")
        for route in ROUTES:
            require(s[route]["pred"] == inp["predictions"][route] and
                    np.isclose(s[route]["margin"], inp["margins"][route], atol=1e-7, rtol=1e-9),
                    f"Distance replay mismatch for {s['id']} {route}")
    independent = {}
    strict = {}
    for route in ROUTES:
        independent[route], strict[route] = replay_counts(tables, route)
        given = result["routes"][route]
        for key in ("singles_correct","donor_behavior","strict"):
            require(independent[route][key] == given[key], "Aggregate mismatch: "+key)
        per_menu = independent[route]["strict_by_menu"]
        require(per_menu == given["per_menu"], "Strict menu counts")
        passed = (len(strict[route]) >= 13 and
                  all(per_menu[str(m)] >= threshold for m,threshold in enumerate((3,2,3,3))))
        require(passed == given["passes"], "Registered strict gate")
        last_hits = sum(x["last"] == x["predictions"][route] for x in states.values())
        require(last_hits == given["last_name_hits"], "Last token count")
        independent[route].update(passes=passed, last_name_hits=last_hits)
        for varying, fixed, name in [("donor","last","fixed_name_role_contrast"),
                                     ("last","donor","fixed_donor_last_contrast")]:
            differences = []
            for items in tables.values():
                for i in (0,1):
                    pair = sorted([x for x in items if x[fixed]==i], key=lambda x:x[varying])
                    require([x[varying] for x in pair]==[0,1], "Invalid matched contrast")
                    differences.append(pair[1]["margins"][route]-pair[0]["margins"][route])
            observed = dict(positive=sum(x>0 for x in differences), tie=differences.count(0.0),
                            negative=sum(x<0 for x in differences), median=float(np.median(differences)))
            independent[route][name] = observed
            require(all(observed[k] == given[name][k] for k in ("positive","negative","tie"))
                    and np.isclose(observed["median"], given[name]["median"], rtol=1e-9, atol=1e-7),
                    "Directional contrast: "+name)
        for order, counts in independent[route]["by_order"].items():
            require(all(given["by_order"][order][k] == n for k,n in counts.items()), "Order count")
    L, B = strict["z2"], strict["zb2"]
    paired = dict(both=len(L & B), L_only=len(L-B), B_only=len(B-L), neither=len(tables)-len(L|B))
    require(result["discord"]==paired, "Paired comparison")
    return dict(status="verified", method="squared Euclidean distances to original support centroids",
                states=len(states), unique_tables=len(tables), decision_replays=len(states)*3,
                shared_forks=len(states), post_position=pos, exact_occurrences_per_action=3,
                routes=independent, discord=paired, reports=reports,
                inputs={"prior_support_sha256":PREVIOUS_INDEX_SHA,"run_index_sha256":file_sha(run/"index.json"),
                        "primary_scores_sha256":file_sha(result_file)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--result", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.run, args.previous, args.result or args.run/"result.json"), indent=2, sort_keys=True))
