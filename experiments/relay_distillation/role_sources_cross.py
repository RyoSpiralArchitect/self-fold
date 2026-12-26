"""Inventory and model-independent validation of all three-source interventions (part A)."""

from itertools import islice, product

from experiments.relay_distillation import active_edit_panel as old
from experiments.relay_distillation import role_sources_panel as p, role_sources_receipts as r
from experiments.relay_distillation import role_sources_views as v
from experiments.relay_distillation.active_edit_panel import file_hash, require

ARCHIVE = old.HERE / "replicate"
OLD_PANEL = old.HERE / "rep1/candidates.json"
HISTORY = "f56840a4414a270c40c7a147200c26e2a4d893fc81baa43aa08ee096f57da335"
OLD_INPUT = "268133bac85f267586d361ba9dcddf58a81f0e4fc9c3b397b4a9afcf3a3b7cc0"
POSITIONS = (396, 398, 399, 403)
SLOTS = [pos - 384 for pos in POSITIONS]
ROLE = {(c, d): f"c{c}d{d}" for c, d in product(p.ORDERS, repeat=2)}
FULL = tuple(ROLE.values())
EDITS = (*FULL, "rows")
REPORTS = (*EDITS, "opposite_rows")
# One record includes both original orders, both owners and every supplying and visible variant.
COUNTS = dict(records=96 * 12, judgments=1_714_176, generations=0, replay_judgments=32)


def patch_pairs():
    yield from product(FULL, FULL)
    yield "rows", "rows"


def prefixes(own, source):
    if own == "rows":
        require(source == "rows", "The role-free control requires both edits to lack roles")
        return EDITS
    require(own in FULL and source in FULL, "Unknown supplier")
    return (*FULL, *p.PROBES) if own[:2] == source[:2] else FULL


def control():
    require(file_hash(ARCHIVE / "records.jsonl.gz") == HISTORY and file_hash(OLD_PANEL) == OLD_INPUT,
            "Previous four-update evidence changed")
    result = {}
    for d, row in enumerate(islice(r.records(ARCHIVE, "records"), 2)):
        rid = f"word-transfer-bags-06-c1-d{d}"
        require(row["id"] == rid and (row["recipient_op"], row["source_op"]) == ("set1", "set2"),
                "Unexpected old move")
        result[rid] = {label: row["cells"][key] for label, key in
                       (("copy", "copy"), ("four", "layerwise_4"))}
    require(len(result) == 2, "Incomplete replay control")
    return result


def settings():
    fit = old.old_traces()["layerwise"][3]
    require(fit["step"] == 4 and len(fit["gain"]) == 42, "Wrong fit")
    count = sum(len(prefixes(*pair)) for pair in patch_pairs()) * len(p.GAINS) * 8
    require(count * COUNTS["records"] == COUNTS["judgments"], "Invalid question budget")
    return dict(control_sha256=r.sha(r.canonical(control())), archive_sha256=HISTORY,
                old_panel_sha256=OLD_INPUT, fit_sha256=old.OLD_TRACES_SHA, layerwise_step=4,
                gain_sha256=r.sha(r.canonical(fit["gain"])), absolute_positions=list(POSITIONS),
                suffix_indices=SLOTS, retained=30, question_start=414, state_rejoins=1536,
                gains=list(p.GAINS), full=list(FULL), probes=list(p.PROBES),
                vote_fields=["a", "b", "greedy_id"])


def material(grid):
    sample = grid[0, 0]
    require(all(v.prompt_list(row) == v.prompt_list(sample) for row in grid.values()),
            "Menu questions changed")
    return {**{code: grid[key]["text"] for key, code in ROLE.items()},
            "rows": p.rows_only(sample), "opposite_rows": p.rows_only(sample, True)}


def verify_inputs(header, grid, intact):
    texts = material(grid)
    sources, starts = header["captures"], header["updates"]
    require(header["questions"] == v.prompt_hashes(grid[0, 0]) and set(sources) == set(REPORTS)
            and header["texts"] == {k: r.sha(s.encode()) for k, s in texts.items()},
            "Input or prompt changed")
    require(set(starts) == set(EDITS) and all(set(e) == set(p.OPS) for e in starts.values()),
            "Missing edit inputs")
    width, shorter = sources[FULL[0]]["physical"], sources["rows"]["physical"]
    require(8 < shorter < width <= 392, "Unexpected report lengths")
    for mode, state in sources.items():
        v.check_state(state, width if mode in FULL else shorter, 392)
    for (c, d), code in ROLE.items():
        for op, state in starts[code].items():
            v.check_state(state, 30)
            old_cell = intact[grid[c, d]["id"]][op]
            require(state["rejoined_sha256"] == old_cell["state_sha256"]
                    and width + 22 == old_cell["physical"], "Endpoint cache differs")
    for state in starts["rows"].values():
        v.check_state(state, 30)


def verify_move(row, signature, name, i, j, header):
    require((row["table"], row["i"], row["j"]) == (name, i, j)
            and row["runtime_sha256"] == signature and row["inputs"] == header, "Move changed")
    cells = row["moves"]
    require(set(cells) == {a+"-"+b for a, b in patch_pairs()}, "Incomplete source crossing")
    states = header["updates"]
    for own, source in patch_pairs():
        pair = cells[own+"-"+source]
        require(pair["from_sha256"] == states[own][p.OPS[i]]["sha256"]
                and pair["incoming_sha256"] == states[source][p.OPS[j]]["sha256"]
                and set(pair["arms"]) == set(p.GAINS), "Wrong donor or patch")
        for arm in pair["arms"].values():
            v.check_state(arm, 30)
            require(set(arm["answers"]) == set(prefixes(own, source)),
                    "Missing a question-time prefix or an ablation")
            for votes in arm["answers"].values():
                v.validate_votes(votes)


def verified(panels):
    folder = p.HERE / "move"
    params = settings()
    signature = r.check_run(folder, "move", params, COUNTS)
    require(file_hash(folder / "splice_control.json") == params["control_sha256"],
            "Archived move replay changed")
    for bank, panel in panels.items():
        intact = v.intact_records(bank)
        inputs = {}
        expected = ((name, grid, i, j) for name, grid in p.tables(panel).items() for i, j in p.MOVES)
        for row, (name, grid, i, j) in zip(r.records(folder, bank), expected, strict=True):
            if name not in inputs:
                verify_inputs(row["inputs"], grid, intact)
                inputs[name] = row["inputs"]
            verify_move(row, signature, name, i, j, inputs[name])
            yield row, grid


if __name__ == "__main__":
    print(sum(1 for _ in verified(r.banks())), "verified move records")
