"""Independently count strict physical choices from native A/B triples.

Run after both scorers. No imports from the collectors or their scorers.
"""

from collections import Counter
import gzip
from itertools import product
import json
from pathlib import Path


D = Path(__file__).resolve().parent
BANKS = ("reed", "fern", "moss", "pine")


def load(path):
    return json.loads((D / path).read_bytes())


def rows(path):
    with gzip.open(D / path, "rb") as stream:
        yield from map(json.loads, stream)


def check(test, note):
    if not test:
        raise ValueError(note)


def strict(pair, mask, j):
    """Use margins for the expected label in each order. Ties remain failures."""
    check(len(pair) == 2 and all(len(votes) == 8 for votes in pair), "Unexpected ballots")
    actions = [[d if row == j else (mask >> row) & 1 for row in range(4)] for d in (0, 1)]
    by_row = []
    for row in range(4):
        ok = 0
        for d in (0, 1):
            ab, ba = pair[d][2*row:2*row+2]
            expected = actions[d][row]
            ok += ab[expected] > ab[1-expected]
            ok += ba[1-expected] > ba[expected]
        by_row.append(ok)
    retained = sum(by_row) - by_row[j]
    return dict(n=1, complete=sum(by_row) == 16, protected=retained == 12, target=by_row[j] == 4,
                target_hits=by_row[j], protected_hits=retained)


def verify_count(stats, target, label):
    for k, expected in stats.items():
        check(expected == target[k], f"Different {label} {k}")


def panel(block):
    cases = load(f"{block}/candidates.json")["cases"]
    groups = {(c["table"], c["clause"]): [c["partner_id"], c["id"]] for c in cases if c["donor"] == 1}
    check(len(groups) == 48, block)
    return groups, {c["id"]: c for c in cases}


def check_screen():
    eligible, intact = set(), Counter()
    for block in BANKS:
        groups, _ = panel(block)
        source = {r["id"]: r["cells"] for r in rows(f"{block}/qualification/records.jsonl.gz")}
        for (t, c), ids in groups.items():
            success = []
            for j in range(4):
                votes = [[[x["a"], x["b"]] for x in source[rid][f"set{j}"]["judgments"]] for rid in ids]
                scores = strict(votes, int(t[-2:]), j)
                intact.update(scores)
                if scores["complete"]:
                    success.append(j)
            eligible.update((t, c, i, j) for i in success for j in success if i != j)
    check(intact["n"] == 768 and len(eligible) == 114 and all(c == 1 for _, c, _, _ in eligible),
          "Unexpected screen")
    return eligible, intact


def check_exchanges(eligible, intact):
    result = load("exchange.json")
    verify_count(intact, result["intact"]["all"], "qualification")
    counts = {}
    seen = set()
    for block in BANKS:
        for record in rows(f"move/{block}.jsonl.gz"):
            table, i, j = (record[k] for k in ("table", "i", "j"))
            raw = record["moves"]
            for c, gain in product((0, 1), ("copy", "four")):
                key = (table, c, i, j)
                check((key, gain) not in seen and i != j, "Duplicate exchange")
                seen.add((key, gain))
                samples = ("all", "qualified") if key in eligible else ("all",)
                # Reconstruct the numeric flips from the absolute actor names in the raw log.
                for code in result["all"][gain]["routes"]:
                    pair = []
                    for owner in (0, 1):
                        actor = f"c{c}d{owner}"
                        if code.startswith("neutral_"):
                            move = "rows-rows"
                            prefix = ("rows" if code == "neutral_rows" else
                                      f"c{(c+int(code[-1]))%2}d{(owner+int(code[-2]))%2}")
                        elif "/" in code:
                            prefix, sd = code.split("/")
                            move = actor + f"-c{c}d{(owner+int(sd[0]))%2}"
                        else:
                            sd, sc, vd, vc = map(int, code)
                            move = actor + f"-c{(c+sc)%2}d{(owner+sd)%2}"
                            prefix = f"c{(c+vc)%2}d{(owner+vd)%2}"
                        pair.append(raw[move]["arms"][gain]["answers"][prefix])
                    mask = int(table[-2:])
                    stats = strict(pair, 15-mask if code.endswith(".visible") else mask, j)
                    for sample in samples:
                        for part in ("all", f"clause{c}"):
                            counts.setdefault((sample, gain, code, part), Counter()).update(stats)
    check(len(seen) == 4608, "Missing exchange")
    for (sample, gain, code, part), stats in counts.items():
        verify_count(stats, result[sample][gain]["routes"][code][part], sample + gain + code + part)
    return len(counts)


def check_readout(intact):
    result = load("readout.json")
    verify_count(intact, result["routes"]["opposed"]["all"], "opposed intact")
    counts, matched, crossed, different = {}, {}, {}, {}
    for block in BANKS:
        groups, cases = panel(block)
        written = {w["id"]: w["reports"]["P4"]["text"] for w in rows(f"write/{block}.jsonl.gz")}
        raw = {x["id"]: x["edits"] for x in rows(f"read/{block}.jsonl.gz")}
        for (table, c), ids in groups.items():
            mask = int(table[-2:])
            for j in range(4):
                key = (table, c, j)
                decisions = [raw[rid][f"set{j}"]["cells"] for rid in ids]
                hits = {}
                for code in result["routes"]:
                    if code == "opposed":
                        continue
                    data = [arm[code.removesuffix(".visible")]["votes"] for arm in decisions]
                    stats = strict(data, 15-mask if code.endswith(".visible") else mask, j)
                    hits[code] = stats["complete"]
                    for group in ("all", f"clause{c}"):
                        counts.setdefault((code, group), Counter()).update(stats)
                check(hits["L"] == hits["S6.cut"], "Supplied roundtrip changed")
                left, right = (written[rid] for rid in ids)
                exact = left == right and left.splitlines() == cases[ids[0]]["text"].splitlines()[:4]
                matched[key] = exact and hits["P4.late"] and not hits["P.none"] and not hits["P4.text"]
                crossed[key] = hits["P4.cross.visible"]
                different[key] = not hits["P.none.visible"]
    for (code, group), stats in counts.items():
        verify_count(stats, result["routes"][code][group], code + group)
    pairs, strict_pairs = [], []
    for key in matched:
        t, c, j = key
        other = (t[:-2] + f"{15-int(t[-2:]):02}", c, j)
        if key < other and all(matched[k] and crossed[k] for k in (key, other)):
            pairs.append(list(key))
            if different[key] and different[other]:
                strict_pairs.append(key)
    expected = result["cooperation"]["P4.late"]["witness"]
    check(sorted(list(k) for k in matched if matched[k]) == expected["joint_only_ids"]
          and sorted(pairs) == expected["crossed_ids"]
          and len(strict_pairs) == expected["crossed_strict"]["total"], "Cooperation test differs")
    return len(counts)


if __name__ == "__main__":
    selected, endpoints = check_screen()
    print("B route and subgroup checks", check_readout(endpoints))
    print("A route and subgroup checks", check_exchanges(selected, endpoints))
