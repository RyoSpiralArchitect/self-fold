"""Recompute the two-report decisions by enumerating legal strings, then rescore votes."""
from collections import Counter
from itertools import product

from provenance.row_order_20261226.audit import (
    HERE, ORDER, R, STEMS, TWO, WORLDS, check, coordinates, hit, load, read_bank, surface,
)


def legal(names, shift):
    order = ORDER[shift:] + ORDER[:shift]
    return {"\n".join(f"{names[actions[j]]} applies at {WORLDS[j]}." for j in order): actions
            for actions in product(TWO, repeat=4)}


def select(public, a, b):
    first, other = legal(public, 0).get(a), legal(public, 1).get(b)
    result = {"original": 0, "reset": 1, "syntax": int(not first or bool(other))}
    for test, name in enumerate(("cue", "mirror")):
        take = result["syntax"]
        if first and other:
            x = first[2] == test and other[2] == 1-test
            y = other[0] == test and first[0] == 1-test
            take = int(x or not y)
        result[name] = take
    return result


def verify():
    selected = load(HERE/"fresh_choices.json")["predictions"]
    known = load(HERE/"fresh_selected_writing.json")
    final = load(HERE/"selected_reading.json")
    labels = load(HERE/"evaluate/runtime.json")["model"]["label_ids"]
    writes, groups, correct, preserved = Counter(), Counter(), Counter(), Counter()
    seen = set()
    for block in STEMS:
        choices, grade = {}, {}
        cases = load(HERE/"fresh"/f"{block}.json")["cases"]
        writer = read_bank(HERE/"transfer", block)
        readings = read_bank(HERE/"evaluate", block)
        for case in cases:
            rid = case["id"]
            texts = writer[rid]["reports"]
            a, b = texts["original"]["text"], texts["next"]["text"]
            choices[rid] = select(case["options"], a, b)
            for name in ("syntax", "cue", "mirror"):
                check(choices[rid][name] == selected[rid][name], ("Choice", rid, name))
            check(rid not in seen, "Duplicate")
            seen.add(rid)
            grade[rid] = a == surface(case, 0), b == surface(case, 1)
            for name, which in choices[rid].items():
                writes[name] += grade[rid][which]

        for case in cases:
            if case["donor"] or case["mask"] > 7:
                continue
            stem = case["table"].rsplit("-", 1)[0]
            m, clause = case["mask"], case["clause"]
            ids = {x: [coordinates(f"{stem}-{x:02}", clause, d) for d in TWO] for x in (m, 15-m)}
            for name in writes:
                exact = all(grade[k][choices[k][name]] for keys in ids.values() for k in keys)
                groups[name] += exact
                for j in R:
                    passed = exact
                    for start, keys in ids.items():
                        for show, producers in ids.items():
                            pos = "own" if start == show else "opposite"
                            inputs, texts, hidden = [], [], []
                            for rid, visible in zip(keys, producers, strict=True):
                                row = readings[rid]
                                cell = row["edits"][f"set{j}"]["cells"]

                                def vote(route):
                                    return cell[row["aliases"][route]]["votes"]

                                mode = "reset" if choices[visible][name] else "original"
                                inputs.append(vote(mode+"."+pos))
                                hidden.append(vote("hidden"))
                                if start == show:
                                    texts.append(vote(mode+".text"))
                            _, kept, good, _ = hit(inputs, show, j, labels)
                            preserved[name, pos] += kept
                            passed &= good and not hit(hidden, show, j, labels)[2]
                            if start == show:
                                passed &= not hit(texts, show, j, labels)[2]
                    correct[name] += passed
    check(seen == selected.keys(), "Choice support")
    for name in writes:
        check(known["cases"]["all"][name] == writes[name], (name, "individual"))
        check(known["quartet"]["all"][name] == groups[name], (name, "quartet"))
        check(final["counts"]["all"][name] == correct[name], (name, "joint"))
        for pos in ("own", "opposite"):
            check(final["unfiltered"][name][pos]["protected"] == preserved[name, pos], (name, pos))
    print("Selected writing", dict(writes))
    print("Selected joint", dict(correct))


if __name__ == "__main__":
    verify()
