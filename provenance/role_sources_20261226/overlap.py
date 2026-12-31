"""Post-hoc overlap of two interventions on the same pair of initial tables.

Read A directly from absolute supplier indices. Compare each original and
incoming edit to B before examining answers. No outcome is used to choose
a starting row, an order, a coefficient or a report.
"""

from itertools import product

from experiments.relay_distillation import role_sources_cross as cross, role_sources_panel as p
from experiments.relay_distillation import role_sources_receipts as r, role_sources_routes as routes
from experiments.relay_distillation import role_sources_units as u
from experiments.relay_distillation.active_edit_panel import require


def counts(readings):
    """A reading has eight native triples, one original mask, and a known supplier."""
    margins = []
    top = 0
    for votes, mask, j, supplier in readings:
        require(len(votes) == 8, "Short question list")
        for n, (a, b, token) in enumerate(votes):
            row, order = divmod(n, 2)
            action = supplier if row == j else (mask >> row) & 1
            label = order ^ action
            margins.append(b-a if label else a-b)
            top += token == u.LABELS[label]
    return dict(n=len(margins), signed=sum(m > 0 for m in margins), top=top, weakest=min(margins))


def source(raw, table, c, d):
    return raw[f"{table}-c{c}-d{d}"]


def edited(raw, table, c, d, j):
    return source(raw, table, c, d)["edits"][p.OPS[j]]


def full_reports(record, arm, mask):
    """Both donor identities and both clause orders at all three sources."""
    readings = []
    for c, s, v, editor, supplier, viewer in product(p.ORDERS, repeat=6):
        move = record["moves"][f"c{c}d{editor}-c{s}d{supplier}"]
        votes = move["arms"][arm]["answers"][f"c{v}d{viewer}"]
        readings.append((votes, mask, record["j"], supplier))
    return counts(readings)


def moves(panels, raw):
    result, full = {}, {}
    for record, _ in cross.verified(panels):
        t, i, j = (record[k] for k in ("table", "i", "j"))
        mask = int(t[-2:])
        full[t, i, j] = {arm: full_reports(record, arm, mask) for arm in p.GAINS}
        for c, arm in product(p.ORDERS, p.GAINS):
            readings = []
            for editor, supplier in product(p.ORDERS, repeat=2):
                move = record["moves"][f"c{c}d{editor}-c{c}d{supplier}"]
                left = edited(raw, t, c, editor, i)
                right = edited(raw, t, c, supplier, j)
                require(move["from_sha256"] == left["tails"]["P"]["sha256"]
                        and move["incoming_sha256"] == right["tails"]["P"]["sha256"],
                        "A and B started with different edits")
                for name, prefix, visible in (("S4", "rows", mask), ("S4.twin", "opposite_rows", 15-mask)):
                    require(record["inputs"]["captures"][prefix] == source(raw, t, c, editor)["captures"][name],
                            "The visible captures differ")
                    readings.append((move["arms"][arm]["answers"][prefix], visible, j, supplier))
            result[arm, t, c, i, j] = counts(readings)
    require(len(result) == 4608 and all(v["n"] == 64 for v in result.values()), "Missing starting row")
    require(len(full) == 1152 and all(v["n"] == 512 for item in full.values() for v in item.values()),
            "Missing full-report transfer")
    return result, full


def unpatched(raw, pair, mode):
    """Both assignments, both prefixes, both people, all questions."""
    readings = []
    for (t, c, j), d in product(pair, p.ORDERS):
        mask = int(t[-2:])
        rec = source(raw, t, c, d)
        cells = edited(raw, t, c, d, j)["cells"]
        for label, route, visible in (("", ".late", mask), (".twin", ".cross", 15-mask)):
            require(rec["text_sha256"][mode+label] == rec["text_sha256"]["S4"+label]
                    and rec["captures"][mode+label] == rec["captures"]["S4"+label]
                    and cells[mode+route] == cells["S4"+route],
                    "Different text or read despite an exact four-line report")
            readings.append((cells[mode+route]["votes"], visible, j, d))
    return counts(readings)


def twin(key):
    t, c, j = key
    return (t[:-2] + f"{15-int(t[-2:]):02}", c, j)


def all_starts(patched, key, arm):
    parts = [patched[arm, t, c, i, j] for t, c, j in (key, twin(key)) for i in range(4) if i != j]
    require(len(parts) == 6 and all(item["n"] == 64 for item in parts), "Incomplete table pair")
    return dict(n=384, signed=sum(item["signed"] for item in parts), top=sum(item["top"] for item in parts),
                weakest=min(item["weakest"] for item in parts))


def intersection(a, b):
    overlap = a & b
    return dict(a=len(a), b=len(b), both=len(overlap),
                both_orders=sum(c == 0 and (t, 1, j) in overlap for t, c, j in overlap),
                ids=[list(k) for k in sorted(overlap)])


def summarize(measured, raw, crossed):
    patched, full = measured
    keys = {(t, c, j) for arm, t, c, i, j in patched if (t, c, j) < twin((t, c, j))}
    require(len(keys) == 384, "Missing complementary pair")
    a = {arm: {k: all_starts(patched, k, arm) for k in keys} for arm in p.GAINS}
    all_orders = {arm: {rule: [list(k) for k in sorted(full) if full[k][arm][rule] == 512]
                        for rule in ("signed", "top")} for arm in p.GAINS}
    passed = {tuple(k) for v in all_orders.values() for group in v.values() for k in group}
    result = dict(n=len(keys), full_reports=dict(
        n=len(full), ids=all_orders, examples=[dict(key=list(k), **full[k]) for k in sorted(passed)]))
    for mode in ("S4", "P4"):
        selected = {}
        paired = {}
        for rule, where in (("signed", "signed_strict_ids"), ("top", "top_crossed_ids")):
            b = {tuple(x) for x in crossed[mode][where]}
            require(b <= keys, "Mismatched direction for a table pair")
            selected[rule] = {
                arm: intersection({k for k in keys if a[arm][k][rule] == 384}, b)
                for arm in p.GAINS}
            for k in b:
                reading = unpatched(raw, (k, twin(k)), mode)
                require(reading["n"] == reading[rule] == 64, "Different unpatched result")
                paired[k] = dict(key=list(k), unpatched=reading, **{arm: a[arm][k] for arm in p.GAINS})
        result[mode] = dict(by_rule=selected, witnesses=[paired[k] for k in sorted(paired)])
    return result


if __name__ == "__main__":
    panels = r.banks()
    raw = routes.verified(panels, r.written(panels))
    result = summarize(moves(panels, raw), raw, p.read(p.HERE / "crossed_reports.json"))
    p.save_once(p.HERE / "overlap.json", result)
    for mode in ("S4", "P4"):
        for rule, stats in result[mode]["by_rule"].items():
            print(mode, rule, stats["four"])
