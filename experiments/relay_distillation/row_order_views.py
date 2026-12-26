"""Source and report identities for the independent reader intervention. No model imports."""
from itertools import product

from experiments.relay_distillation import role_sources_panel as p, role_sources_receipts as r
from experiments.relay_distillation import role_sources_routes as routes, role_sources_views as v
from experiments.relay_distillation import row_order_panel as q
from experiments.relay_distillation.active_edit_panel import file_hash, require

VIEWS = {f"{m:02}.{k}": (m, k) for m, k in product(q.MASKS, q.SHIFTS)}
COUNTS = dict(records=384, generations=0, judgments=384*4*22*8,
              reused_judgments=384*4*2*8, parity_judgments=4*4*2*8)


def settings():
    return dict(views={key: list(value) for key, value in VIEWS.items()},
                operations=list(p.OPS), capture="P", suffix=30, question_start=414,
                old_sha256=file_hash(p.HERE/"read/closed.json"))


def strings(case):
    return {key: q.visible(case, m, k) for key, (m, k) in VIEWS.items()}


def archived(case):
    return {f"{case['mask']:02}.0": "S4", f"{15-case['mask']:02}.0": "S4.twin"}


def previous(case, old, op):
    cells = old["edits"][op]["cells"]
    return {key: cells["S4.late" if kind == "S4" else "S4.cross"] for key, kind in archived(case).items()}


def old_readouts(panels):
    return routes.verified(panels, r.written(panels))


def verify(row, case, old, signature, replay, observed):
    names = strings(case)
    require(row["id"] == old["id"] == case["id"] and row["runtime_sha256"] == signature
            and row["questions"] == v.prompt_hashes(case) == old["questions"]
            and row["source"] == old["captures"]["P"]
            and row["text_sha256"] == {key: r.sha(s.encode()) for key, s in names.items()},
            "Original edit or questions changed")
    caps = row["prefix"]
    require(set(caps) == set(VIEWS) and len({s["sha256"] for s in caps.values()}) == 24,
            "Missing or indistinguishable visible captures")
    for key, state in caps.items():
        require(8 < state["physical"] <= 392, "Missing or oversized prefix")
        v.check_state(state, state["physical"], 392)
        v.same(observed, names[key], state, "Visible rows depend on hidden assignment")
    for key, kind in archived(case).items():
        require(caps[key] == old["captures"][kind], "Unrotated prefix mismatch")
    require(set(row["edits"]) == set(p.OPS), "Incomplete edit panel")
    edits = {}
    for op, edit in row["edits"].items():
        require(edit["tail"] == old["edits"][op]["tails"]["P"], "Changed the 30-position edit")
        prior = previous(case, old, op)
        cells = edit["cells"]
        need = set(VIEWS) if replay else set(VIEWS) - prior.keys()
        require(set(cells) == need, "Missing, substituted or unplanned read")
        if replay:
            require({key: cells[key] for key in prior} == prior, "Original read did not replay")
        merged = {**cells, **prior}
        for key, cell in merged.items():
            v.check_state(cell, caps[key]["physical"] + 22)
            v.validate_votes(cell["votes"])
        require(len({cell["sha256"] for cell in merged.values()}) == 24, "Prefix ignored in cache")
        edits[op] = merged
    return edits


def verified(panels, old):
    signature = q.closed("read", settings(), panels, COUNTS)
    observed, data = {}, {}
    for bank, panel in panels.items():
        records = r.records(q.HERE/"read", bank)
        for n, (case, row) in enumerate(zip(panel["cases"], records, strict=True)):
            rid = case["id"]
            data[rid] = verify(row, case, old[rid], signature, n == 0, observed)
    require(len(data) == 384 and len(observed) == 16*24, "Incomplete edit or view inventory")
    return data
