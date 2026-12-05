"""Verify retained spans, frozen anchors, strict donor choices and paired transitions."""
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
from itertools import product
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "report_boundary_20261205"
MODES = ("learned", "zero")
METHODS = ("early8", "late8", "early_suffix", "late_suffix", "restored", "full")
CONTRASTS = (("early8", "late8"), ("early_suffix", "late_suffix"), ("late_suffix", "full"),
             ("late8", "late_suffix"), ("early8", "early_suffix"), ("early8", "full"),
             ("early_suffix","restored"), ("restored","full"))
OPS = tuple(f"set{i}" for i in range(4))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def json_rows(path):
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f]


def signed(x):
    return (x > 0) - (x < 0)


def replay():
    raw = HERE / "native/records.jsonl.gz"
    runtime = json.loads((raw.parent / "runtime.json").read_bytes())
    closed = json.loads((raw.parent / "closed.json").read_bytes())
    panel_path = OLD / "panel.json"
    previous_path = OLD / "reuse/records.jsonl.gz"
    writer_path = OLD / "prefix/prefix-reports.jsonl.gz"
    for path, target in [(raw, closed["records_sha256"]), (raw.parent/"runtime.json",closed["runtime_sha256"]),
                         (panel_path, runtime["panel_sha256"]), (previous_path,runtime["reference_sha256"]),
                         (writer_path,runtime["writer_sha256"]), (HERE/"PROTOCOL.md",runtime["protocol_sha256"])]:
        check(digest(path) == target, f"Unexpected bytes in {path}")
    root = HERE.parents[1]
    sealed_sources = {}
    for path in (HERE/"PROTOCOL.md", HERE/"QUERY_RESTORATION.md",
                 root/"experiments/relay_distillation/report_cut_timing.py"):
        relative = path.relative_to(root)
        sealed = subprocess.check_output(["git", "show", runtime["seal"]+":"+str(relative)], cwd=root)
        check(sealed==path.read_bytes(), f"Local experiment differs from native revision: {relative}")
        sealed_sources[str(relative)] = sha256(sealed).hexdigest()
    bank = {r["id"]:r for r in json.loads(panel_path.read_bytes())["cases"]}
    # Selection is independent of every output. Confirm the original case list and the retained style.
    chosen_tables = {min(c["table"] for c in bank.values() if c["menu"] == m) for m in range(8)}
    cases = {i:r for i,r in bank.items() if r["table"] in chosen_tables and r["display"] == 0}
    expected = set(product(cases, range(2)))
    reports = {(r["id"],j):g["text"] for r in json_rows(writer_path) for j,g in enumerate(r["generations"])}
    previous = {(r["id"],r["menu_order"]):r for r in json_rows(previous_path)}
    check(len(cases)==32 and len(expected)==64 and expected==set(reports)==set(previous), "Wrong source panel")

    results = json_rows(raw)
    seen = set()
    correct = defaultdict(dict)
    repeats = {}
    geometry = Counter()
    sensitivity = defaultdict(Counter)
    measurements = Counter()
    lengths = defaultdict(set)
    unique_bodies = set()
    for rec in results:
        k = rec["id"], rec["menu_order"]
        check(k not in seen and k in expected, "Malformed case/cue")
        seen.add(k)
        case, history, text = cases[k[0]],previous[k],reports[k]
        unique_bodies.add(text)
        check(rec["text"]==text==history["text"], "Writer output changed")
        check(rec["text_sha256"]==sha256(text.encode()).hexdigest()==history["text_sha256"], "Body digest mismatch")
        check(rec["runtime_sha256"]==closed["runtime_sha256"], "Per-case runtime mismatch")
        check(set(rec["settings"])==set(MODES), "Coefficient experiment incomplete")
        for mode, views in rec["settings"].items():
            check(set(views)==set(METHODS), "Wrong view inventory")
            histkey, anchor = ("compact","early8") if mode=="learned" else ("full","full")
            old = history["routes"][histkey]
            check(old["judgments"]==views[anchor]["judgments"] and
                  old["initial_sha256"]==views[anchor]["initial_sha256"] and
                  old["updated_sha256"]==views[anchor]["updated_sha256"], "Historical native output changed")
            measurements["exact_historical_choices"] += len(old["judgments"])
            p = history["routes"]["full"]["physical"]-8
            start = case["source_pre_next_position"]
            check(p>0 and start==history["routes"]["full"]["next_position"]==392, "Bad starting rotary position")
            lengths["report_and_wrapper_tokens"].add(p)
            answers = {}
            for method, v in views.items():
                early_edit = method.startswith("early") or method == "restored"
                ref = "early8" if early_edit else "full"
                check(v["initial_sha256"]==views[ref]["initial_sha256"], "A common source fork diverged")
                check(v["initial_physical"]==(8 if early_edit else p+8) and
                      v["initial_next_position"]==start, "Initial span/rotary mismatch")
                for op in OPS:
                    end = case[f"source_{op}_next_position"]
                    edit_len = end-start  # instruction plus the new eight relay positions
                    check(edit_len>8, "Unexpected edit length")
                    want = 8 if method.endswith("8") else 8+edit_len+(p if method in ("restored","full") else 0)
                    check(v["physical"][op]==want and v["next_position"][op]==end, "Post-edit cut mismatch")
                    geometry["matched_edit_views"] += 1
                    lengths["instruction_tokens"].add(edit_len-8)
                    lengths["query_rotary_start"].add(end)
                qs = {}
                for q in v["judgments"]:
                    op, row, order = q["op"],q["row"],q["order"]
                    key = (op,row,order)
                    check(key not in qs, "Repeated query")
                    actual = case["donor"] if op == f"set{row}" else case["rows"][row]
                    gold = "A" if actual == order else "B"
                    margin = q["a"]-q["b"]
                    check(q["gold"]==gold and q["margin"]==margin, "Target or logit mismatch")
                    qa = qs[key] = (q["a"],q["b"],q["greedy"],q["prompt_sha256"])
                    cell = (case["table"],case["clause"],k[1],op)
                    correct[mode,method,cell][case["donor"],row,order] = margin * (1 if gold=="A" else -1)>0
                    measurements["unique_judgments"] += 1
                check(set(qs)==set(product(OPS,range(4),range(2))), "Incomplete native choices")
                answers[method] = qs
                repkey = (case["menu"],text,mode,method)
                fingerprint = (v["initial_sha256"],v["updated_sha256"],qs)
                if repkey in repeats:
                    check(repeats[repkey]==fingerprint, "Identical menu, report, view and offsets diverged")
                    measurements["exact_repeat_routes"] += 1
                else:
                    repeats[repkey] = fingerprint
            for src,dst in CONTRASTS:
                tally = sensitivity[f"{mode}/{src}_to_{dst}"]
                for op in OPS:
                    tally["updated_states"] += 1
                    if views[src]["physical"][op] == views[dst]["physical"][op]:
                        tally["same_width_states"] += 1
                        tally["different_state_hash_at_same_width"] += (
                            views[src]["updated_sha256"][op] != views[dst]["updated_sha256"][op]
                        )
                for key, a in answers[src].items():
                    b=answers[dst][key]
                    check(a[3]==b[3], "Mismatched paired question")
                    if key[0]!=f"set{key[1]}":
                        continue
                    tally["addressed_choices"] += 1
                    tally["different_logit_pairs"] += a[:2]!=b[:2]
                    tally["different_forced_sign"] += signed(a[0]-a[1])!=signed(b[0]-b[1])
    check(seen==expected and measurements["unique_judgments"]==24576 and
          measurements["exact_historical_choices"]==4096, "Short or extra record file")

    scores = defaultdict(Counter)
    for (mode,method,cell), flags in correct.items():
        check(set(flags)==set(product(range(2),range(4),range(2))), "Incomplete donor unit")
        target=int(cell[-1][-1])
        target_ok=all(v for (_,row,_),v in flags.items() if row==target)
        others_ok=all(v for (_,row,_),v in flags.items() if row!=target)
        scores[f"{mode}/{method}"].update(units=1,target=target_ok,retained=others_ok,joint=target_ok and others_ok)
    check(all(v["units"]==128 for v in scores.values()) and len(scores)==12, "Incomplete margins")
    return dict(raw_sha256=digest(raw), native_seal=runtime["seal"], sealed_sources=sealed_sources,
                reports=len(results), verbatim_report_types=len(unique_bodies),
                counts=measurements,geometry=geometry,length_ranges={k:[min(v),max(v)] for k,v in lengths.items()},
                strict=scores, numerical_changes=sensitivity)


if __name__=="__main__":
    print(json.dumps(replay(), sort_keys=True, indent=2))
