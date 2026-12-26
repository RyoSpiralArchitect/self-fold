"""Independent recount from native triples, emitted strings and paired IDs. No project imports."""
import argparse
from collections import Counter
import csv
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent/"role_sources_20261226"
STEMS = ("reed", "fern", "moss", "pine")
MASKS = (3, 5, 6, 9, 10, 12)
R = range(4)
TWO = (0, 1)
ORDER = (2, 0, 1, 3)
WORLDS = ("OFF/OFF", "OFF/ON", "ON/OFF", "ON/ON")


def check(ok, where):
    if not ok:
        raise ValueError(where)


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_bank(folder, stem):
    path = folder/f"{stem}.jsonl.gz"
    closed = load(folder/"closed.json")
    runtime = digest(folder/"runtime.json")
    check(runtime == closed["runtime_sha256"] and digest(path) == closed["records_sha256"][stem]
          and digest(folder/"archive_control.json") == closed["archive_control_sha256"]
          and not closed["model_updates"] and not closed["final_opened"], folder)
    rows = {}
    with gzip.open(path) as stream:
        for line in stream:
            row = json.loads(line)
            key = row["id"]
            check(key not in rows and row["runtime_sha256"] == runtime, key)
            rows[key] = row
    return rows


def surface(case, left, flip=False):
    indices = ORDER[left:]+ORDER[:left]
    return "\n".join(f"{case['options'][case['rows'][i]^int(flip)]} applies at {WORLDS[i]}." for i in indices)


def hit(votes, m, j, labels):
    """Both origins are handled by the caller. A tie fails even if the native ID won."""
    good = [0]*4
    chosen = 0
    n = 0
    for d, row, order in product(TWO, R, TWO):
        a, b, top = votes[d][row*2+order]
        action = d if row == j else (m >> row) & 1
        wanted = action if order == 0 else 1-action
        good[row] += (a, b)[wanted] > (b, a)[wanted]
        chosen += top == labels[wanted]
        n += 1
    check(n == 16, "Support")
    return (good[j] == 4, sum(good)-good[j] == 12, sum(good) == 16, chosen == 16)


def original_writing():
    counts = Counter()
    interactions = Counter()
    stats = load(HERE/"writer.json")["arms"]
    left = {"original": 0, "menu": 0}
    left.update({f"{name}{k}": k if name != "input" else 0
                 for name, k in product(("input", "output", "both"), (1, 2, 3))})
    all_ids = set()
    for block in STEMS:
        archived = read_bank(OLD/"write", block)
        rows = read_bank(HERE/"write", block)
        cases = load(OLD/block/"candidates.json")["cases"]
        common = set()
        for case in cases:
            rid = case["id"]
            output = dict(rows[rid]["reports"], original=archived[rid]["reports"]["P4"])
            check(rid not in all_ids and set(output) == set(left), rid)
            all_ids.add(rid)
            initial = case["rows"][2]
            for arm, k in left.items():
                answer = output[arm]["text"]
                gold = surface(case, k)
                exact = answer.splitlines() == gold.splitlines()
                counts[arm, "exact"] += exact
                if exact:
                    common.add((rid, arm, answer))
                    if (case["partner_id"], arm, answer) in common:
                        counts[arm, "common"] += 1
                if arm in ("original", "menu"):
                    wrong = answer.splitlines()[0] != gold.splitlines()[0]
                    interactions[int(arm == "menu") ^ initial, initial ^ case["donor"]] += wrong
    check(len(all_ids) == 384, "Missing input")
    for arm in left:
        check(counts[arm, "exact"] == stats[arm]["groups"]["all"]["exact"]
              and counts[arm, "common"] == stats[arm]["common"], arm)
    actual = load(HERE/"first_line.json")["orders"]["factorial_all"]
    for (m, d), val in interactions.items():
        check(val == actual[f"menu{m}_owner{d}"]["first_error"], (m, d))
    print("Original writing", len(all_ids)*len(left), "including archived originals", dict(interactions))


def coordinates(table, c, d):
    return f"{table}-c{c}-d{d}"


def original_reading():
    after = load(HERE/"reader.json")["by_type"]
    calls = 0
    cells = Counter()
    for block in STEMS:
        new = read_bank(HERE/"read", block)
        old = read_bank(OLD/"read", block)
        cases = load(OLD/block/"candidates.json")["cases"]
        labels = load(HERE/"read/runtime.json")["model"]["label_ids"]
        for case in cases:
            if case["donor"]:
                continue
            t, c, base = case["table"], case["clause"], case["mask"]
            for j in R:
                op = f"set{j}"
                data = []
                for d in TWO:
                    rid = coordinates(t, c, d)
                    edit = new[rid]["edits"][op]
                    prior = old[rid]["edits"][op]
                    check(edit["tail"] == prior["tails"]["P"] and new[rid]["source"] == old[rid]["captures"]["P"],
                          (rid, op))
                    answers = dict(edit["cells"])
                    for m, archive in ((base, "S4.late"), (15-base, "S4.cross")):
                        name = f"{m:02d}.0"
                        check(answers.setdefault(name, prior["cells"][archive]) == prior["cells"][archive], rid)
                    check(len(answers) == 24, rid)
                    calls += 8*len(edit["cells"])
                    data.append(answers)
                for m, shift in product(MASKS, R):
                    name = f"{m:02d}.{shift}"
                    values = hit([row[name]["votes"] for row in data], m, j, labels)
                    changed = [i for i in R if (base >> i) % 2 != (m >> i) % 2]
                    cat = ("same" if not changed else "complement" if len(changed) == 4
                           else "touch" if j in changed else "avoid")
                    slot = (ORDER.index(j)-shift) % 4
                    for k, x in enumerate(values):
                        cells[cat, j, slot, k] += x
    for cat, j, slot in product(after, R, R):
        values = after[cat][f"address_slot.{j}.{slot}"]
        for i, key in enumerate(("target", "protected", "complete", "greedy_complete")):
            check(cells[cat, j, slot, i] == values[key], (cat, j, slot, key))
    check(calls == 270336+256, calls)
    print("Display choices", calls, "including 256 parity judgments")



def fresh_writing():
    per_arm = Counter()
    n = 0
    for block in STEMS:
        writer = read_bank(HERE/"transfer", block)
        cases = load(HERE/"fresh"/f"{block}.json")["cases"]
        all_ok = {}
        for case in cases:
            rid = case["id"]
            valid = writer[rid]["reports"]
            n += len(valid)
            for name, shift in (("original", 0), ("next", 1), ("matched", 2), ("advance", 3), ("fixed", 1)):
                if name in valid:
                    good = surface(case, shift) == valid[name]["text"]
                    per_arm[name] += good
                    all_ok[rid, name] = good
        for case in cases:
            if case["donor"] or case["mask"] > 7:
                continue
            prefix = case["table"].rsplit("-", 1)[0]
            c = case["clause"]
            for name in ("next", "original"):
                ids = [coordinates(f"{prefix}-{m:02}", c, d)
                       for m, d in product((case["mask"], 15-case["mask"]), TWO)]
                per_arm[name+"_quartets"] += all(all_ok[k, name] for k in ids)
    summary = load(HERE/"fresh_writer.json")
    for name in ("next", "original"):
        check(summary["individuals"]["groups"]["all"][name] == per_arm[name], name)
        check(summary["quartets"]["groups"]["all"][name] == per_arm[name+"_quartets"], name)
    check(n == 3456, n)
    print("New writing", n, dict(per_arm))


def expected_text(case, mode, flip, reports):
    mask = 15-case["mask"] if flip else case["mask"]
    table = case["table"].rsplit("-", 1)[0]+f"-{mask:02d}"
    rid = coordinates(table, case["clause"], case["donor"])
    if mode.startswith("supplied"):
        return surface(case, int(mode.endswith("next")), flip)
    name = "next" if mode == "reset" else mode
    text = reports[rid]["reports"][name]["text"]
    if mode == "reset" and text.count("\n") == 3:
        head, last = text.rsplit("\n", 1)
        return last+"\n"+head
    return text


def fresh_reading():
    with (HERE/"fresh_pairs.csv").open(newline="") as stream:
        index = {(x["noun"], x["adjectives"], int(x["mask"]), int(x["clause"]), int(x["j"])): x
                 for x in csv.DictReader(stream)}
    labels = load(HERE/"evaluate/runtime.json")["model"]["label_ids"]
    stats, actual = Counter(), 0
    for block in STEMS:
        writer = read_bank(HERE/"transfer", block)
        native = read_bank(HERE/"evaluate", block)
        cases = load(HERE/"fresh"/f"{block}.json")["cases"]
        by_id = {x["id"]: x for x in cases}
        for rid, row in native.items():
            case = by_id[rid]
            check(row["source"] == writer[rid]["captures"]["0"], rid)
            texts = {}
            for name in ("supplied", "supplied_next", "original", "next", "reset"):
                for flip, pos in enumerate(("own", "opposite")):
                    s = expected_text(case, name, flip, writer)
                    route = f"{name}.{pos}"
                    texts[route] = s
                    check(row["text_sha256"][route] == sha256(s.encode()).hexdigest(), (rid, route))
            physical = {k: ("join", val) for k, val in texts.items()}
            physical.update({k.split(".")[0]+".text": ("alone", val)
                             for k, val in texts.items() if k.endswith(".own")})
            physical["hidden"] = ("none", None)
            for k, alias in row["aliases"].items():
                check(physical[k] == physical[alias], (rid, k, alias))
            for edit in row["edits"].values():
                check(len(edit["cells"]) == len(set(physical.values())), "Duplicate or missing calls")
                actual += 8*len(edit["cells"])
        for case in cases:
            if case["mask"] > 7 or case["donor"] != 0:
                continue
            prefix, c = case["table"].rsplit("-", 1)[0], case["clause"]
            for j in R:
                k = (case["menu"], case["pair"], case["mask"], c, j)
                saved = index.pop(k)
                for name in ("supplied", "supplied_next", "original", "next", "reset"):
                    correct, top, exact = True, True, True
                    for m in (case["mask"], 15-case["mask"]):
                        ids = [coordinates(f"{prefix}-{m:02}", c, d) for d in TWO]

                        def outcome(route, expected):
                            inputs = []
                            for rid in ids:
                                row = native[rid]
                                cell = row["edits"][f"set{j}"]["cells"][row["aliases"][route]]
                                inputs.append(cell["votes"])
                            return hit(inputs, expected, j, labels)

                        for rid in ids:
                            if not name.startswith("supplied"):
                                mode = "original" if name == "original" else "next"
                                exact &= writer[rid]["reports"][mode]["text"] == surface(
                                    by_id[rid], int(mode == "next"))
                        own = outcome(name+".own", m)
                        other = outcome(name+".opposite", 15-m)
                        h, h2 = outcome("hidden", m), outcome("hidden", 15-m)
                        isolated = outcome(name+".text", m)
                        correct &= own[2] and other[2] and not (h[2] or h2[2] or isolated[2])
                        top &= own[3] and other[3] and not (h[3] or h2[3] or isolated[3])
                    check(saved[name] == str(correct and exact) and saved[name+"_top"] == str(top and exact),
                          (k, name))
                    stats[name] += correct and exact
                    stats[name+"_top"] += top and exact
    check(not index, "Extra pairs")
    summary = load(HERE/"fresh_reader.json")["pairs"]["all"]
    check(all(summary[k] == v for k, v in stats.items()), stats)
    check(actual == load(HERE/"fresh_writer.json")["cost"]["native_judgments"], "Unexpected read budget")
    print("New decisions", actual, dict(stats))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    checks = {"write": original_writing, "read": original_reading, "transfer": fresh_writing,
              "evaluate": fresh_reading}
    cli.add_argument("stage", nargs="?", choices=[*checks, "all"], default="all")
    args = cli.parse_args()
    for stage, count in checks.items():
        if args.stage in ("all", stage):
            count()
