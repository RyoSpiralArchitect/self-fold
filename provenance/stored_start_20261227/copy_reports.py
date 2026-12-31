"""Exploratory paired report check. Keep its replay apart from the raw arms."""
import argparse
from collections import Counter
from itertools import product

from experiments.relay_distillation import row_order_panel as q, stored_start_panel as plan
from experiments.relay_distillation import stored_start_summary as summary
from experiments.relay_distillation.active_edit_panel import require, save_once
from experiments.relay_distillation.stored_start_writing import export

K = range(4)
TWO = range(2)


def patterns(texts, names, order):
    """The two names and public template suffice. No gold mask or desired choice."""
    require(len(texts) == 4 and len(set(names)) == len(names) == 2 and set(order) == set(K), "Wrong request")
    patterns = []
    for i, t in enumerate(texts):
        lines = t.split("\n")
        if len(lines) != 4:
            patterns.append(None)
            continue
        key = []
        for line, j in zip(lines, order, strict=True):
            labels = {f"{name} applies at {q.p.WORLDS[j]}.": d for d, name in enumerate(names)}
            if line not in labels:
                break
            key.append(str(labels[line] ^ (i//2)))
        patterns.append("".join(key) if len(key) == 4 else None)
    return patterns


def act(texts, names, order):
    """Items 0/1 are the same table. Items 2/3 are its complement for the same people."""
    keys = patterns(texts, names, order)
    flags = dict(same=[keys[i] is None or keys[i] != keys[i+1] for i in (0, 2)],
                 opposite=[keys[i] is None or keys[i] != keys[i+2] for i in TWO],
                 quartet=None in keys or len(set(keys)) != 1)
    result = list(texts)
    at = -1
    if None not in keys and sorted(Counter(keys).values()) == [1, 3]:
        at = next(i for i, key in enumerate(keys) if keys.count(key) == 1)
        result[at] = texts[at ^ 1]
    return flags, at, result


def check(case, s, writer):
    m, c = case["mask"], case["clause"]
    prefix = case["table"].rsplit("-", 1)[0]
    ids = [f"{prefix}-{mask:02}-c{c}-d{d}" for mask, d in product((m, 15-m), TWO)]
    texts = [writer[rid]["reports"][str(s)]["text"] for rid in ids]
    start = plan.start_after(s)
    flags, at, after = act(texts, tuple(case["options"]), q.rotation(start))

    # From here on only: compare with the labels, including bytes and line order.
    expected = [q.visible(case, mask, start) for mask, _ in product((m, 15-m), TWO)]
    correct = [a == b for a, b in zip(texts, expected, strict=True)]
    new = [a == b for a, b in zip(after, expected, strict=True)]
    require(all(correct) == plan.quartet(case, s, writer), "Baseline differs")
    if all(new):
        for i, r in product(K, repeat=2):
            require(plan.order(after[i], s, r) == q.visible(case, m if i < 2 else 15-m, r),
                    "Correction cannot use the supplied reading")
    row = dict(key=f"{case['table']}-c{c}", s=s, before=int(all(correct)), after=int(all(new)),
               original_bad=4-sum(correct), outlier=at, flagged=int(flags["quartet"]),
               gained=int(not all(correct) and all(new)), lost=int(all(correct) and not all(new)),
               fixed=sum(y and not x for x, y in zip(correct, new, strict=True)),
               damaged=sum(x and not y for x, y in zip(correct, new, strict=True)))
    for label, edges in (("same", ((0, 1), (2, 3))), ("opposite", ((0, 2), (1, 3)))):
        bad = [not (correct[i] and correct[j]) for i, j in edges]
        flag = flags[label]
        row[label+"_bad"] = sum(bad)
        row[label+"_flagged"] = sum(flag)
        row[label+"_false"] = sum(f and not b for f, b in zip(flag, bad, strict=True))
    return row


def totals(rows):
    names = [name for name in rows[0] if name not in ("key", "outlier", "s")]
    counts = {name: sum(x[name] for x in rows) for name in names}
    return dict(n=len(rows), **counts, copied=sum(x["outlier"] >= 0 for x in rows),
                errors=dict(Counter(str(x["original_bad"]) for x in rows)),
                false_flags=sum(x["flagged"] and x["before"] for x in rows),
                missed=sum(not x["flagged"] and not x["before"] for x in rows))


def verify_writing():
    banks = plan.panels()
    writer = plan.written(banks)
    rows = [check(case, s, writer) for b in banks.values() for case in b["cases"]
            if case["mask"] < 8 and not case["donor"] for s in K]
    require(len(rows) == len({(x["key"], x["s"]) for x in rows}) == 1152, "Incomplete writing")
    out = {str(s): totals([x for x in rows if s in (x["s"], "all")]) for s in (*K, "all")}
    export("copy_reports.csv", rows)
    save_once(plan.HERE/"copy_reports.json", out)
    print("Writing checks", out["all"])
    return rows


def replay(rows):
    grid = summary.from_disk()
    report = {(x["key"], x["s"]): x for x in rows}
    trace = []
    for s, r in product(K, repeat=2):
        counts = Counter()
        for key, raw in grid["written", s, r].items():
            supplied = grid["given", s, r][key]
            note = report[key.rsplit("-j", 1)[0], s]
            before = raw["passed"]
            require(raw["exact"] == note["before"] and before == note["before"]*supplied["passed"],
                    "Source, report or control mismatch")
            after = note["after"]*supplied["passed"]
            counts.update(dict(n=1, before=before, after=after, supplied=supplied["passed"],
                               gain=after and not before, loss=before and not after,
                               newly_exact=note["gained"], new_targets=note["gained"]*supplied["target"],
                               new_protected=note["gained"]*supplied["kept"]))
        require(counts["n"] == 1152, "Missing crossing")
        trace.append(dict(s=s, r=r, **counts))
    export("copy_replay.csv", trace)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--through", choices=("write", "read"), default="read")
    if cli.parse_args().through == "write":
        verify_writing()
    else:
        replay(verify_writing())
