"""Compare two donors' text, state identity, and native choices on the identical question."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import median


OPS = [f"set{i}" for i in range(4)]
ROUTES = ("direct", "faithful", "full_faithful", "generated_01", "generated_10")
HERE = Path(__file__).resolve().parent


def signed(x):
    return (x > 0) - (x < 0)


def decode_questions(route, example):
    keys = {}
    for q in route["judgments"]:
        op, row, order = q["op"], q["row"], q["order"]
        a, b = q["a"], q["b"]
        if not math.isfinite(a) or not math.isfinite(b):
            raise ValueError("Nonfinite choice")
        margin = a - b
        if not math.isclose(margin, q["margin"], abs_tol=1e-6, rel_tol=0):
            raise ValueError("Margin differs from A/B logits")
        key = (op, row, order)
        if key in keys or q["gold"] != example["expected_ab"][op][row*2+order]:
            raise ValueError("Duplicate or mislabelled query")
        keys[key] = (a, b, q["greedy"], q["prompt_sha256"])
    if set(keys) != {(op, r, o) for op in OPS for r in range(4) for o in (0, 1)}:
        raise ValueError("Missing query")
    return keys


def load_rows(raw, plan):
    cases = {x["id"]: x for x in json.loads(plan.read_text())["cases"]}
    groups = {}
    menu_cue_changed = Counter()
    source_reports = {}
    with gzip.open(raw, "rt") as f:
        for line in f:
            r = json.loads(line)
            case = cases[r["id"]]
            if case["source_state_sha256"] != r["source_state_sha256"]:
                raise ValueError("Different source midpoint")
            for k in ("table", "menu", "donor", "clause", "permutation"):
                if r[k] != case[k]:
                    raise ValueError(f"Unmatched coordinate {k}")
            unit = (r["table"], case["display"], r["clause"])
            sides = groups.setdefault(unit, {})
            if r["donor"] in sides or set(r["routes"]) != set(ROUTES):
                raise ValueError("Missing route or duplicate donor")
            data = {}
            for route, branch in r["routes"].items():
                if route.startswith("generated") and branch["source_state_sha256"] != r["source_state_sha256"]:
                    raise ValueError("Writer detached from the assigned source")
                data[route] = (branch, decode_questions(branch, case))
            sides[r["donor"]] = (case, data)
            texts = [data[k][0]["text"] for k in ROUTES[-2:]]
            menu_cue_changed["total"] += 1
            menu_cue_changed["text_changed"] += texts[0] != texts[1]
            for text in texts:
                key = hashlib.sha256(text.encode()).hexdigest()
                source_reports[key] = source_reports.get(key, 0) + 1
    if len(groups) != 64 or any(set(g) != {0, 1} for g in groups.values()):
        raise ValueError("Incomplete pair panel")
    return groups, dict(menu_cue_changed), source_reports


def check(groups):
    routes = {}
    for name in ROUTES:
        counts = Counter()
        by_text = {"same": Counter(), "different": Counter()}
        deltas = []
        for unit, sides in sorted(groups.items()):
            base, a = sides[0]
            foil, b = sides[1]
            x, qx = a[name]
            y, qy = b[name]
            same_text = x["text"] == y["text"]
            same_state = x["initial_sha256"] == y["initial_sha256"]
            bucket = by_text["same" if same_text else "different"]
            bucket["report_pairs"] += 1
            bucket["initial_states_equal"] += same_state
            counts["pairs"] += 1
            counts["identical_text"] += same_text
            counts["identical_initial_state"] += same_state
            if name.startswith("generated"):
                if x["request"] != y["request"]:
                    raise ValueError("Donors received different writing prompts")
                if x["source_state_sha256"] == y["source_state_sha256"]:
                    raise ValueError("Donor pair has identical starting state")
            if same_text and not same_state:
                raise ValueError("Identical text recaptured to different states")
            for i, op in enumerate(OPS):
                same_post = x["updated_sha256"][op] == y["updated_sha256"][op]
                exact = native_equal = True
                strengths = []
                recovered = True
                for order in (0, 1):
                    key = (op, i, order)
                    v, w = qx[key], qy[key]
                    if v[3] != w[3]:
                        raise ValueError("Paired target questions differed")
                    exact &= v[:2] == w[:2]
                    factor = 1 if order else -1
                    mx, my = factor*(v[0]-v[1]), factor*(w[0]-w[1])
                    native_equal &= signed(mx) == signed(my)
                    recovered &= mx < 0 < my
                    strengths.append(my-mx)
                if same_post:
                    for key in [key for key in qx if key[0] == op]:
                        if qx[key] != qy[key]:
                            raise ValueError("Identical state yielded different native outputs")
                if same_state and not same_post:
                    raise ValueError("Identical state updated differently")
                bucket["paired_edits"] += 1
                bucket["post_states_equal"] += same_post
                bucket["both_target_logit_pairs_equal"] += exact
                bucket["same_forced_signs_both_answer_orders"] += native_equal
                bucket["strict_target_reversal"] += recovered
                bucket["positive_margin_shift_both_orders"] += min(strengths) > 0
                deltas.extend(strengths)
        routes[name] = dict(overall=dict(counts), conditional={k: dict(v) for k,v in by_text.items()},
                            median_opposed_margin_change_toward_donor1=median(deltas))
    return routes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    args = parser.parse_args()
    groups, cue, texts = load_rows(args.raw, HERE / "panel.json")
    result = dict(native_sha256=hashlib.sha256(args.raw.read_bytes()).hexdigest(),
                  different_verbatim_texts=len(texts), menu_prompt_pairs=cue, routes=check(groups))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
