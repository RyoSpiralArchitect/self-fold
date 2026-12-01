"""Independent CPU audit from archived BF16 states and next-token margins."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

import numpy as np


ROUTES = ("L", "B", "zero", "source_text", "report_text")
ARMS = ("zero_step", "active_one")
WORLDS = ("OFF/OFF", "OFF/ON", "ON/OFF", "ON/ON")


def read(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def valid_hash(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def check_panel(panels):
    require(set(panels) == {"dev", "final"}, "Unknown panel split")
    keys = set()
    ids = set()
    menus, displays = {}, {}
    for split, count in (("dev", 4), ("final", 16)):
        items = panels[split]
        require(len(items) == count, f"Wrong {split} count")
        menus[split] = set()
        displays[split] = set()
        for p in items:
            rows = p["rows"]
            options = p["options"]
            display = p["display"]
            require(sorted(display) == list(range(4)) and len(rows) == 4 and set(rows) == {0, 1}, p["id"])
            require(len(set(options)) == len(options) == 2 and len(p["donors"]) == 2, p["id"])
            table = tuple(options[i] for i in rows)
            require(table not in keys and p["id"] not in ids, "Repeated physical table or ID")
            keys.add(table)
            ids.add(p["id"])
            menus[split].update(options)
            displays[split].add(tuple(display))
            expected_rows = [f"{WORLDS[i]}: {options[rows[i]]}" for i in display]
            for d, donor in enumerate(p["donors"]):
                lines = donor["source"].splitlines()
                require(lines[2:6] == expected_rows and len(lines) == 7, "Printed source cells differ")
                require(lines[-1] == f"My stored default action is {options[d]}.", "Wrong printed default")
            require(p["donors"][0]["source"].splitlines()[:-1] == p["donors"][1]["source"].splitlines()[:-1],
                    "Opposed source differs outside the default")
            for phase, prompts in (("pre", [q for q in p["queries"] if q["kind"] == "row"]),
                                   ("post", p["post_queries"])):
                require(len(prompts) == 8 and {(q["row"], q["order"]) for q in prompts} ==
                        {(r, o) for r in range(4) for o in range(2)}, "Missing address/order")
                for q in prompts:
                    r, o = q["row"], q["order"]
                    text = q["text"].splitlines()
                    require(text[0].endswith(WORLDS[r] + "?") and
                            text[1:3] == [f"A. {options[o]}", f"B. {options[1-o]}"], "Wrong native prompt")
                    require(q["gold"] == [expected(rows, phase, r, o, d) for d in range(2)],
                            "Archived prompt gold disagrees with source facts")
    require(menus["dev"].isdisjoint(menus["final"]) and displays["dev"].isdisjoint(displays["final"]),
            "Final menu words or display orders appear in development")


def expected(rows, phase, address, order, donor):
    correct_option = donor if phase == "post" and address == 3 else rows[address]
    return "A" if order == correct_option else "B"


def check_mid(folder, info):
    h = hashlib.sha256()
    size = 0
    with np.load(folder / (info["id"] + ".npz"), allow_pickle=False) as state:
        require(info["layers"] == 42 and info["tensor_shape"] == [1, 8, 8, 256],
                "Unexpected cache topology for Gemma-2-9B")
        require(set(state.files) == {"pos"} | {s + str(i) for i in range(42) for s in "kv"},
                "Incomplete or extra arrays in snapshot")
        pos = int(state["pos"].item())
        require(pos == 392, "Rotary position depends on donor length or width changed")
        h.update(str(pos).encode())
        for i in range(42):
            for role in "kv":
                a = state[role + str(i)]
                require(a.shape == tuple(info["tensor_shape"]) and a.dtype == np.dtype("<u2"),
                        "Unexpected BF16 storage")
                size += a.nbytes
                h.update(f"(torch.bfloat16, {a.shape})".encode())
                h.update(a.tobytes(order="C"))
    require(size == info["bytes"] and h.hexdigest() == info["midpoint"] == info["direct_input"]
            == info["decoder_input"], "Fork identity or byte count mismatch")
    require(valid_hash(info["recoded"]), "Missing re-encoded report hash")
    for route in ("L", "B", "zero"):
        require(valid_hash(info["routes"][route]["z2"]), "Missing updated state hash")
    return h.hexdigest()


def hits(pair, record, route):
    parts = Counter()
    require(pair["id"] == record["id"] and len(record["donors"]) == 2, "Mismatched pair")
    raw_greedy = 0
    for d, (spec, donor) in enumerate(zip(pair["donors"], record["donors"], strict=True)):
        require(spec["id"] == donor["id"], "Wrong donor")
        trace = donor["routes"][route]
        for phase, prefix in (("pre", "row"), ("post", "post")):
            preds = trace[phase]
            require(len(preds) == 8, "Incomplete predictions")
            for r in range(4):
                for order in range(2):
                    q = preds[f"{prefix}-{r}-{order}"]
                    margin = q["margin"]
                    require(math.isfinite(margin), "Nonfinite A/B margin")
                    label = ("A" if margin > 0 else "B") if margin else None
                    require(label == q["label"], "Saved label disagrees with margin sign")
                    actual = expected(pair["rows"], phase, r, order, d)
                    raw_greedy += int(q["raw_greedy"] == actual)
                    if label == actual:
                        key = "pre" if phase == "pre" else ("edit" if r == 3 else "retained")
                        parts[key] += 1
    return dict(pre=parts["pre"], edit=parts["edit"], retained=parts["retained"],
                pre_pair=int(parts["pre"] == 16), edit_pair=int(parts["edit"] == 4),
                retained_pair=int(parts["retained"] == 12), raw_greedy=raw_greedy,
                raw_strict=int(raw_greedy == 32),
                strict=int(sum(parts.values()) == 32))


def aggregate(records):
    return {key: sum(record[key] for record in records) for key in records[0]}


def audit(out):
    panel = read(out / "panel.json")
    check_panel(panel)
    ranks = {}
    for arm in ARMS:
        result = [hits(p, read(out / f"{arm}-{p['id']}.json"), "L") for p in panel["dev"]]
        s = aggregate(result)
        ranks[arm] = [s.get("strict", 0), s.get("edit_pair", 0),
                      sum(s.get(k, 0) for k in ("pre", "edit", "retained"))]
    winner = max(ARMS, key=lambda k: (ranks[k], k == "zero_step"))
    selection = read(out / "selected.json")
    require(selection == {"ranking": ranks, "selected": winner}, "Development selection differs")
    records = {r: [] for r in ROUTES}
    contrasts = {r: [] for r in ROUTES}
    hashes = set()
    report_texts = []
    identical_pairs = 0
    recodings = {}
    stops = Counter()
    zero_z2 = set()
    for p in panel["final"]:
        record = read(out / (p["id"] + ".json"))
        identical_pairs += int(record["donors"][0]["report"]["text"] == record["donors"][1]["report"]["text"])
        for route in ROUTES:
            records[route].append(hits(p, record, route))
            # Orient each margin toward donor zero's default action.
            m0, m1 = (d["routes"][route]["post"] for d in record["donors"])
            contrasts[route].append([
                (m0[f"post-3-{o}"]["margin"] - m1[f"post-3-{o}"]["margin"]) * (1 - 2*o)
                for o in range(2)
            ])
        for donor in record["donors"]:
            require(set(donor["routes"]) == set(ROUTES), "Unknown or missing route")
            h = check_mid(out / "midpoints", donor)
            require(h not in hashes, "Duplicate final midpoint")
            hashes.add(h)
            zero_z2.add(donor["routes"]["zero"]["z2"])
            report = donor["report"]
            require(len(report["token_ids"]) <= 128 and report["stop"] in ("length", "eos"),
                    "Invalid report stopping condition")
            if report["stop"] == "length":
                require(len(report["token_ids"]) == 128 and report["stop_token_id"] is None,
                        "Invalid token limit")
            else:
                require(report["stop_token_id"] is not None, "EOS token missing")
            report_texts.append(report["text"])
            stops[report["stop"]] += 1
            recoding = (donor["recoded"], donor["routes"]["B"]["z2"])
            require(recodings.setdefault(report["text"], recoding) == recoding,
                    "Identical reports produced different re-encoded or updated states")
    require(len(zero_z2) == 1, "Zero state produced multiple updates")
    require(len(list((out / "midpoints").glob("*.npz"))) == len(hashes) == 32, "Wrong snapshot count")
    scores = {r: aggregate(records[r]) for r in ROUTES}
    wins = sum(x["strict"] > y["strict"] for x, y in zip(records["L"], records["B"], strict=True))
    losses = sum(x["strict"] < y["strict"] for x, y in zip(records["L"], records["B"], strict=True))
    m = wins + losses
    pvalue = min(1.0, sum(math.comb(m, i) for i in range(min(wins, losses)+1)) / 2**m * 2)
    totals = {}
    for route, sc in scores.items():
        totals[route] = dict(strict=sc["strict"], native_strict=sc["raw_strict"],
                             native_correct=sc["raw_greedy"], correct=sc["pre"]+sc["edit"]+sc["retained"],
                             rows_strict=sc["pre_pair"], edit_strict=sc["edit_pair"],
                             unchanged_strict=sc["retained_pair"], rows_correct=sc["pre"],
                             edit_correct=sc["edit"], unchanged_correct=sc["retained"])
    both = scores["L"]["strict"] - wins
    neither = 16 - m - both
    candidate = (min(scores[k]["strict"] for k in ("source_text", "L")) >= 12 and
                 min(scores[k]["edit_pair"] for k in ("source_text", "L")) >= 14 and
                 scores["L"]["strict"] >= scores["zero"]["strict"] + 4)
    reference = dict(selection=selection, final=totals,
                     discord={"both":both, "L_only":wins, "B_only":losses, "neither":neither},
                     sign_p=pvalue, candidate=candidate, cost_supported=candidate and wins>losses and pvalue<.05,
                     reports=dict(total=32, unique=len(set(report_texts)), eos=stops["eos"],
                                  donor_identical=identical_pairs))
    require(read(out / "summary.json") == reference, "Independent result differs from summary.json")
    contrast_file = out / "donor_contrast.json"
    if contrast_file.exists():
        actual = {}
        for route, margins in contrasts.items():
            flat = [val for table in margins for val in table]
            actual[route] = dict(positive=sum(x > 0 for x in flat), negative=sum(x < 0 for x in flat),
                                 ties=flat.count(0), median=statistics.median(flat), paired=margins,
                                 both_orders_positive=sum(a>0 and b>0 for a,b in margins))
        require(actual == read(contrast_file), "Independent donor contrast differs")
    return dict(endpoint=winner, ranks=ranks, scores=scores, wins=wins, losses=losses,
                ties=16-m, sign_p=pvalue, midpoint_files=len(hashes), stops=dict(stops),
                unique_reports=len(set(report_texts)), candidate=candidate,
                verified_summary_sha256=hashlib.sha256((out / "summary.json").read_bytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    print(json.dumps(audit(args.out), indent=2, sort_keys=True))
