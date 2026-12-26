"""Second recount from the literal strings and raw score triples. No experiment imports."""
import argparse
from collections import Counter
import csv
import gzip
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent/"row_order_20261226"
BLOCKS = ("reed", "fern", "moss", "pine")
TWO, FOUR = range(2), range(4)
ADDRESSES = ("OFF/OFF", "OFF/ON", "ON/OFF", "ON/ON")
CYCLE = (2, 0, 1, 3)
MASKS = (3, 5, 6, 9, 10, 12)
KINDS = ("given", "written")


def check(ok, where):
    if not ok:
        raise ValueError(where)


def load(path):
    return json.loads(path.read_bytes())


def rows(name):
    with (HERE/name).open(newline="") as stream:
        yield from csv.DictReader(stream)


def digest(value):
    return sha256(value).hexdigest()


def packed(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n").encode()


def archive(folder, name):
    info, runtime = load(folder/"closed.json"), load(folder/"runtime.json")
    path = folder/(name+".jsonl.gz")
    check(info["records_sha256"][name] == digest(path.read_bytes())
          and info["runtime_sha256"] == digest((folder/"runtime.json").read_bytes())
          and info["archive_control_sha256"] == digest((folder/"archive_control.json").read_bytes())
          and runtime["model"] == load(OLD/"evaluate/runtime.json")["model"]
          and not info["final_opened"] and not info["model_updates"], folder)
    data = {}
    with gzip.open(path) as stream:
        for raw in stream:
            value = json.loads(raw)
            rid = value["id"]
            check(raw == packed(value) and rid not in data and
                  value["runtime_sha256"] == info["runtime_sha256"], rid)
            data[rid] = value
    return data


def order(k):
    return tuple(CYCLE[(k+i)%4] for i in FOUR)


def render(names, mask, k):
    return "\n".join(f"{names[mask >> i & 1]} applies at {ADDRESSES[i]}." for i in order(k))


def identity(prefix, mask, c, d):
    return f"{prefix}-{mask:02}-c{c}-d{d}"


def writing_check():
    exported = {(x["id"], int(x["s"])): x for x in rows("writing.csv")}
    totals = Counter()
    for bank in BLOCKS:
        prior, current = archive(OLD/"transfer", bank), archive(HERE/"write", bank)
        cases = load(OLD/"fresh"/(bank+".json"))["cases"]
        check(set(current) == set(prior) == {x["id"] for x in cases} and len(cases) == 288, bank)
        replays = set()
        for case in cases:
            rid = case["id"]
            names, m = case["options"], case["mask"]
            value = current[rid]
            for s in FOUR:
                source = render(names, m, s)+"\n"+"\n".join(case["text"].split("\n")[4:])
                state = value["captures"][str(s)]
                out = value["reports"][str(s)]
                text = out["text"]
                instructions = out["request"].split("\n")
                check(value["source_sha256"][str(s)] == digest(source.encode())
                      and state["sha256"] == out["start_sha256"] and out["text_sha256"] == digest(text.encode())
                      and instructions[0] == prior[rid]["reports"]["next"]["request"].split("\n")[0]
                      and instructions[1:] == [f"[NAME] applies at {ADDRESSES[j]}." for j in order(s+1)], rid)
                token_ids = out["token_ids"]
                check(not set(token_ids) & {1, 107} and
                      ((out["stop"] == "eos" and len(token_ids) < 128 and out["stop_token_id"] in (1, 107))
                       or (out["stop"] == "length" and len(token_ids) == 128 and out["stop_token_id"] is None)), rid)
                archived = s == 0 or (s == 2 and case["pair"] in ("large small", "green yellow"))
                if archived:
                    tag = "advance" if s else "next"
                    check(prior[rid]["captures"][str(s)] == state and prior[rid]["reports"][tag] == out
                          and value["archive"][str(s)] == tag, rid)
                    totals["archived"] += 1
                else:
                    totals["generated"] += 1
                if s in value["replays"]:
                    check(archived and s not in replays, rid)
                    replays.add(s)
                row = exported.pop((rid, s))
                check(int(row["exact"]) == (text == render(names, m, s+1)) and int(row["archived"]) == archived,
                      "Exported writer differs")
                totals[s] += int(row["exact"])
            check(len(set(value["source_sha256"].values())) == 4, "Source rotation missing")
        check(replays == {0, 2}, "Missing parity check")
    check(not exported and totals["archived"] == 1536 and totals["generated"] == 3072, totals)
    print("Writing, all starts", dict(totals))


def table_text(case, records, mask, s, r, kind):
    if kind == "given":
        return render(case["options"], mask, r)
    rid = identity(case["table"].rsplit("-", 1)[0], mask, case["clause"], case["donor"])
    raw = records[rid]["reports"][str(s)]["text"]
    parts = raw.split("\n")
    # Index by the requested address cycle, not by inspecting the contents.
    return "\n".join(parts[(i+r-s-1) % 4] for i in FOUR) if len(parts) == 4 else raw


def verify_inputs(bank, cases, writer, data):
    calls = 0
    before = archive(OLD/"evaluate", bank)
    for case in cases:
        rid, m = case["id"], case["mask"]
        for s in FOUR:
            row = data[f"{rid}-s{s}"]
            check(row["source"] == writer[rid]["captures"][str(s)] and row["s"] == s
                  and row["questions"] == before[rid]["questions"], rid)
            inputs = {"hidden": ("tail", "")}
            for h, r in product(KINDS, FOUR):
                name = f"{h}{r}"
                for side, mask in (("own", m), ("opposite", 15-m)):
                    text = table_text(case, writer, mask, s, r, h)
                    k = f"{name}.{side}"
                    check(row["text_sha256"][k] == digest(text.encode()), (rid, s, k))
                    inputs[k] = ("join", text)
                    if mask == m:
                        inputs[name+".text"] = ("only", text)
            alias = row["aliases"]
            check(alias.keys() == inputs.keys() and len(set(alias.values())) == len(set(inputs.values()))
                  and all(inputs[k] == inputs[v] and alias[v] == v for k, v in alias.items()), "Reuse")
            for j in FOUR:
                op = row["edits"][f"set{j}"]
                cells = op["cells"]
                check(set(alias.values()) == cells.keys() and
                      all(cells["hidden"][f] == x for f, x in op["tail"].items()), "Edit identity")
                calls += len(cells)*8
                if s == 0:
                    old = before[rid]
                    old_op = old["edits"][f"set{j}"]
                    modes = {"written0": "reset", "written1": "next", "given0": "supplied", "given1": "supplied_next"}
                    for key in inputs:
                        mode, _, side = key.partition(".")
                        if mode in modes or key == "hidden":
                            previous = "hidden" if key == "hidden" else modes[mode]+"."+side
                            check(packed(cells[alias[key]]) == packed(old_op["cells"][old["aliases"][previous]]),
                                  (rid, key, j))
    return calls


def scores(row, j, route, mask, owner, labels):
    votes = row["edits"][f"set{j}"]["cells"][row["aliases"][route]]["votes"]
    check(len(votes) == 8, "Missing question")
    top = True
    correct = True
    actions = []
    for h, (a, b, first) in enumerate(votes):
        address, order_num = divmod(h, 2)
        check(math.isfinite(a) and math.isfinite(b), "Nonfinite choice")
        answer = owner if address == j else (mask >> address) & 1
        chosen = None if a == b else int(a < b) ^ order_num
        top &= first == labels[answer ^ order_num]
        correct &= chosen == answer
        actions.append("?" if chosen is None else str(chosen))
    return "".join(actions), correct, top


def verify_pair(case, writer, data, ref, labels):
    c, j, s, r = (int(ref[k]) for k in ("clause", "j", "s", "r"))
    a, prefix, kind = case["mask"], case["table"].rsplit("-", 1)[0], ref["kind"]
    mode = kind+str(r)
    exact = controls = greedy = True
    sequence = []
    for origin in (a, 15-a):
        for flip in TWO:
            current = origin if not flip else 15-origin
            hidden_all = hidden_top = words_all = words_top = True
            for d in TWO:
                rid = identity(prefix, origin, c, d)
                row = data[f"{rid}-s{s}"]
                if kind == "written":
                    raw = writer[rid]["reports"][str(s)]["text"]
                    exact &= raw == render(case["options"], origin, s+1)
                route = mode+(".opposite" if flip else ".own")
                answers, _, top = scores(row, j, route, current, d, labels)
                sequence.append(answers)
                greedy &= top
                _, success, top = scores(row, j, "hidden", current, d, labels)
                hidden_all &= success
                hidden_top &= top
                if not flip:
                    _, success, top = scores(row, j, mode+".text", current, d, labels)
                    words_all &= success
                    words_top &= top
            controls &= not hidden_all and (flip or not words_all)
            greedy &= not hidden_top and (flip or not words_top)
    check("".join(sequence) == ref["answers"], "Native choices differ")
    target = ""
    protection = 0
    for origin, d, o, flip in product(TWO, repeat=4):
        seq = sequence[4*origin+2*flip+d]
        target += seq[2*j+o]
        for h in FOUR:
            if h != j:
                protection += seq[2*h+o] == str((a >> h & 1) ^ origin ^ flip)
    hits = sum(x == truth for x, truth in zip(target, "0000111100001111", strict=True))
    check(ref["choices"] == target and int(ref["target_hits"]) == hits and int(ref["kept_hits"]) == protection
          and int(ref["target"]) == (hits == 16) and int(ref["kept"]) == (protection == 48)
          and int(ref["coherent"]) == (target in ("00001111"*2, "11110000"*2))
          and int(ref["exact"]) == exact and int(ref["controls"]) == controls and int(ref["greedy"]) == (exact and greedy)
          and int(ref["passed"]) == (exact and controls and hits == 16 and protection == 48), (ref["key"], s, r))
    follow = sum(target[i:i+2] == ("10" if (a >> j & 1) ^ (i >= 8) else "01") for i in range(0, 16, 2))
    check(follow == int(ref["follow"]), "Direction of switching differs")


def reading_check():
    info = load(HERE/"read/closed.json")
    labels = load(HERE/"read/runtime.json")["model"]["label_ids"]
    exported = {(x["key"], x["kind"], int(x["s"]), int(x["r"])): x for x in rows("pairs.csv")}
    check(len(exported) == 36864, "Wrong pair count")
    calls = 0
    for bank in BLOCKS:
        writer, data = archive(HERE/"write", bank), archive(HERE/"read", bank)
        cases = load(OLD/"fresh"/(bank+".json"))["cases"]
        check(len(data) == 1152, "Read support")
        calls += verify_inputs(bank, cases, writer, data)
        for case in cases:
            if case["donor"] or case["mask"] > 7:
                continue
            for j, kind, s, r in product(FOUR, KINDS, FOUR, FOUR):
                k = f"{case['table']}-c{case['clause']}-j{j}"
                verify_pair(case, writer, data, exported.pop((k, kind, s, r)), labels)
    check(calls == info["native_judgments"] and calls+info["reused"] == 3686400 and not exported,
          "Missing or extra choices")
    print("All 36,864 pair records verified from", calls, "executed choices")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--through", choices=("write", "read"), default="read")
    writing_check()
    if cli.parse_args().through == "read":
        reading_check()
