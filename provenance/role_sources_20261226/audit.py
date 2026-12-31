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


def switch_flags(raw, c, gain, mask, j, prefix):
    """Use absolute actor IDs throughout. The supplier, not the editor, sets j."""
    target = held = top = True
    ids = (235280, 235305)
    for editor, supplier in product((0, 1), repeat=2):
        visible = dict(own_report=f"c{c}d{editor}", opposed_report=f"c{c}d{1-editor}",
                       rows="rows", complement="opposite_rows")[prefix]
        patch = raw[f"c{c}d{editor}-c{c}d{supplier}"]["arms"][gain]
        votes = patch["answers"][visible]
        check(len(votes) == 8, "Short switch record")
        for q, (a, b, token) in enumerate(votes):
            row, order = divmod(q, 2)
            action = supplier if row == j else ((mask >> row) & 1) ^ (prefix == "complement")
            expected = (action + order) % 2
            correct = a > b if expected == 0 else b > a
            if row == j:
                target &= correct
            else:
                held &= correct
            top &= token == ids[expected]
    return target, held, top


def check_switches(eligible):
    """Recount joint supplier changes from native triples with no route codes."""
    reference, starts = load("reversal.json"), load("start_rows.json")
    groups = {name: set() for name in ("all", "half1", "half2", "clause0", "clause1", "qualified")}
    observed = {}
    prefixes = ("rows", "complement", "own_report", "opposed_report")
    for block in BANKS:
        for record in rows(f"move/{block}.jsonl.gz"):
            table, i, j = (record[k] for k in ("table", "i", "j"))
            for c in (0, 1):
                key = (table, c, i, j)
                check(key not in groups["all"], "Duplicate direction in switch audit")
                groups["all"].add(key)
                groups["half1" if block in BANKS[:2] else "half2"].add(key)
                groups[f"clause{c}"].add(key)
                if key in eligible:
                    groups["qualified"].add(key)
                for gain in ("copy", "four"):
                    flags = {name: switch_flags(record["moves"], c, gain, int(table[-2:]), j, name)
                             for name in prefixes}
                    for both, (a, b) in (("both_tables", prefixes[:2]), ("both_reports", prefixes[2:])):
                        flags[both] = tuple(x and y for x, y in zip(flags[a], flags[b], strict=True))
                    for name, (target, held, top) in flags.items():
                        observed.setdefault((name, gain), {})[key] = dict(
                            target=target, protected=held, complete=target and held, top=top,
                            also_top=top and target and held)
    check(groups["qualified"] == eligible and len(groups["all"]) == 2304, "Switch support differs")
    checked = 0
    for (name, gain), scores in observed.items():
        for group, keys in groups.items():
            summary = Counter()
            for k in keys:
                summary.update(scores[k])
            summary["n"] = len(keys)
            for x, label in (("complete", "matched_orders"), ("top", "top_matched_orders")):
                summary[label] = sum(c == 0 and (t, 1, i, j) in keys and scores[t, c, i, j][x]
                                     and scores[t, 1, i, j][x] for t, c, i, j in keys)
            verify_count(summary, reference[name][group][gain], name + gain + group)
            checked += 1
        if name in starts:
            for metric, breakdown in starts[name][gain].items():
                for order, expected in breakdown.items():
                    hist = Counter()
                    for t, c, i, j in groups["all"]:
                        if order == "both_orders" and c == 1:
                            continue
                        k = (t, c, j)
                        hist[k] += scores[t, c, i, j][metric] and (
                            order != "both_orders" or scores[t, 1, i, j][metric])
                    check([sum(n == i for n in hist.values()) for i in range(4)] == expected["by_starts"],
                          "Starting-row distribution differs")
                    checked += 1
    return checked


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
    print("Paired switches and starting-row distributions", check_switches(selected))
