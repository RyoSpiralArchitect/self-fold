"""A fixed inventory of updates and reads from a policy and its reports (part B)."""

from experiments.relay_distillation import role_sources_panel as p, role_sources_receipts as r
from experiments.relay_distillation import role_sources_views as v
from experiments.relay_distillation.active_edit_panel import file_hash, require

WRITER_SEAL = "cf5a26f3f713b0edc898df650f148576c49287c8"
FOUR = ("S4", "P4", "Z4")
TEXT = ("S4", *r.FORMATS)
# (input to edit, positions kept after edit, visible prefix at question time)
ROUTES = {
    "intact": ("P", 30, "P"),
    "L": ("Z", 8, None),
    "S6.cut": ("S6.cut", 8, None),
    "P.none": ("P", 30, None),
    "P.end8": ("P", 8, None),
    "Z.none": ("Z", 30, None),
    "role.none": ("role", 30, None),
}
for mode in TEXT:
    ROUTES.update({
        mode + ".cut": (mode + ".cut", 8, None),
        mode + ".text": (mode, 30, mode),
        mode + ".pre": (mode + ".pre", 30, mode),
        mode + ".late": ("P", 30, mode),
    })
for mode in FOUR:
    ROUTES.update({
        mode + ".cross": ("P", 30, mode + ".twin"),
        mode + ".last8": ("P", 8, mode),
        mode + ".yoke": ("P", 30, mode + ".common"),
        mode + ".split": ("role", 30, mode),
        mode + ".split_cross": ("role", 30, mode + ".twin"),
    })
STARTS = tuple(dict.fromkeys(source for source, _, _ in ROUTES.values()))
COUNTS = dict(records=384, judgments=384 * 4 * len(ROUTES) * 8, generations=0, replay_judgments=0)


def settings():
    require(r.read(p.HERE / "write/runtime.json")["seal"] == WRITER_SEAL, "Unrecognized writer")
    return dict(writer_sha256=file_hash(p.HERE / "write/closed.json"),
                routes={key: list(plan) for key, plan in ROUTES.items()},
                edit_start=392, question_start=414, state_rejoins=1536,
                vote_fields=["a", "b", "greedy_id"])


def complementary(case):
    return case["table"].rsplit("-", 1)[0] + f'-{15-case["mask"]:02}'


def texts(case, grid, written):
    c, d = case["clause"], case["donor"]
    own = grid[case["table"]]
    require(case == own[c, d], "Case changed")
    twin = grid[complementary(case)][c, d]
    require(twin["options"] == case["options"] and p.rows_only(case, True) == p.rows_only(twin),
            "Wrong complementary assignment")

    def get(row, mode):
        if mode == "S4":
            return p.rows_only(row)
        return written[row["id"]]["reports"][mode]["text"]

    result = {"P": case["text"], "opposed": own[c, 1-d]["text"],
              "role": "\n".join(case["text"].splitlines()[4:])}
    for mode in TEXT:
        result[mode] = get(case, mode)
    for mode in FOUR:
        result[mode + ".twin"] = get(twin, mode)
        result[mode + ".common"] = get(own[c, 0], mode)
    return result


def same_cell(left, right):
    require(left == right, "Duplicate native inputs yielded different logits or hashes")


def verify_record(row, case, strings, source, endpoints, signature):
    require(row["id"] == case["id"] and row["runtime_sha256"] == signature
            and row["questions"] == v.prompt_hashes(case)
            and row["text_sha256"] == {k: r.sha(s.encode()) for k, s in strings.items()},
            "Edited a different input, or changed questions")
    states = row["captures"]
    require(set(states) == set(strings) and states["P"] == source["states"]["P"]
            and set(row["starts"]) == set(STARTS) and row["starts"]["Z"] == source["states"]["Z"],
            "Start differs from writer")
    by_text = {}
    for key, state in states.items():
        width = state["physical"]
        require(8 < width <= 392, "Capture exceeds preset width")
        v.check_state(state, width, 392)
        v.same(by_text, strings[key], state, "One text produced different states")
    for key, state in row["starts"].items():
        if key in states:
            require(state == states[key], "Unexpected pre-edit state")
        elif key.endswith(".pre"):
            v.check_state(state, states[key.split(".")[0]]["physical"], 392)
        else:
            v.check_state(state, 8, 392)
    require(row["starts"]["S6.cut"] == source["states"]["Z"], "Supplied compact report changed")
    require(set(row["edits"]) == set(p.OPS), "Missing independent edit")
    for op, edit in row["edits"].items():
        require(edit["rejoined_sha256"] == endpoints[op]["state_sha256"]
                and states["opposed"]["physical"] + 22 == endpoints[op]["physical"],
                "Question-time prefix no longer recovers the intact endpoint")
        tails, cells = edit["tails"], edit["cells"]
        require(set(tails) == set(STARTS) and set(cells) == set(ROUTES), "Missing edit or route")
        by_start = {}
        for key, tail in tails.items():
            v.check_state(tail, 30)
            v.same(by_start, row["starts"][key]["sha256"], tail, "Input was not reused across reads")
        reuse = {}
        for name, (start, width, prefix) in ROUTES.items():
            cell = cells[name]
            v.check_state(cell, width + (states[prefix]["physical"] - 8 if prefix else 0))
            v.validate_votes(cell["votes"])
            key = tails[start]["sha256"], width, states[prefix]["sha256"] if prefix else None
            v.same(reuse, key, cell, "Identical read input changed")
            if not prefix and width == 30:
                require(cell["sha256"] == tails[start]["sha256"], "Hidden-only input changed")
        same_cell(cells["L"], cells["S6.cut"])


def verified(panels, written):
    """Also check identities that must hold across donors, tables and words."""
    folder = p.HERE / "read"
    signature = r.check_run(folder, "read", settings(), COUNTS)
    groups = {}
    for bank, panel in panels.items():
        grid = p.tables(panel)
        intact = v.intact_records(bank)
        observed, roles, repeated = {}, {}, {}
        for case, row in zip(panel["cases"], r.records(folder, bank), strict=True):
            rid = case["id"]
            material = texts(case, grid, written)
            verify_record(row, case, material, written[rid], intact[rid], signature)
            for key, state in row["captures"].items():
                v.same(observed, material[key], state, "Capture depends on presentation")
            for op, data in row["edits"].items():
                cells = data["cells"]
                role_key = material["role"], op
                v.same(roles, role_key, data["tails"]["role"], "Visible rows entered a role-only update")
                for name, (start, width, prefix) in ROUTES.items():
                    key = (case["menu"], op, data["tails"][start]["sha256"], width,
                           material[prefix] if prefix else None)
                    v.same(repeated, key, cells[name], "Identical states yielded different choices")
                for mode in FOUR:
                    v.same(repeated, (case["menu"], material[mode], op), cells[mode + ".text"],
                           "Another input entered the text route")
            groups[rid] = row
        require(len(roles) == 4 * 2 * 2 * 4, "Expected four role edits per donor, order and menu")
    require(len(groups) == COUNTS["records"], "Missing B input")
    return groups
