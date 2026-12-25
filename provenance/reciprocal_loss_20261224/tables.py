"""Small, reproducible exports and type-safe loading of the directional scores."""

import csv
from fractions import Fraction
from io import StringIO
from itertools import groupby
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STAGES = ("copy", "start", "uniform6", "paired6", "uniform8", "paired8")
FRESH = ("cove", "reef")
FULL = "4444"


def require(value, tag):
    if not value:
        raise ValueError(tag)


def export(name, values, columns=None):
    rows = list(values)
    if columns is None:
        require(rows, f"Missing header for empty {name}")
        columns = list(rows[0])
    text = StringIO()
    w = csv.DictWriter(text, columns, lineterminator="\n")
    w.writeheader()
    for row in rows:
        require(set(columns) == set(row), (name, list(row)))
        w.writerow(row)
    path = HERE / name
    data = text.getvalue().encode("utf-8")
    if path.exists():
        require(path.read_bytes() == data, f"Prior export changed at {name}")
    else:
        with path.open("xb") as f:
            f.write(data)


def read_csv(name):
    with (HERE / name).open(newline="") as f:
        return list(csv.DictReader(f))


def paired_rows(panel):
    """Keep all counts as four-character strings, even for a zero in the first row."""
    from experiments.relay_distillation.reciprocal_loss_score import Move

    def move(r):
        require(tuple(r) == Move._fields, "Move columns or order")
        return Move(**(r | {k: int(r[k]) for k in ("clause", "i", "j")}))

    data = read_csv(f"{panel}_moves.csv")
    pairs = []
    seen = set()
    for a, b in zip(data[::2], data[1::2], strict=True):
        u, v = move(a), move(b)
        key = (u.uid, u.fit)
        require(key not in seen and panel == u.panel == v.panel and u.i == v.j and u.j == v.i and u.i < u.j
                and u.fit == v.fit and u.table == v.table and u.clause == v.clause
                and u.uid.rsplit(":", 2)[0] == v.uid.rsplit(":", 2)[0], "Pair alignment")
        seen.add(key)
        pairs.append((u, v))
    return pairs


def groups(items, key):
    for k, batch in groupby(sorted(items, key=key), key=key):
        yield k, list(batch)


def noun(table):
    return table.removeprefix("word-transfer-").rsplit("-", 1)[0]


def fraction(n, d):
    return str(Fraction(n, d)) if d else ""
