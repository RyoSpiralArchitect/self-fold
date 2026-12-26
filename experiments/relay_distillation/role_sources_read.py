"""Part B. Never supply an independently completed destination edit to these routes."""

from experiments.relay_distillation import role_sources_native as native, role_sources_panel as p
from experiments.relay_distillation import role_sources_receipts as r, role_sources_routes as routes
from experiments.relay_distillation import role_sources_views as v
from experiments.relay_distillation.active_edit_panel import require
from experiments.relay_distillation.report_cut_timing import append, restore_prefix, suffix


def ask(host, state, prompts):
    require(state.next_pos == 414 and len(prompts) == 8, "Unexpected readout")
    logits, greedy = host.read(state, prompts)
    votes = [[a, b, t] for (a, b), t in zip(logits.tolist(), greedy.tolist(), strict=True)]
    v.validate_votes(votes)
    return votes


def initial_states(host, full, text):
    z = suffix(full["P"], 8)
    # Re-encode the supplied report independently. Its compressed state must equal Z.
    starts = {"P": full["P"], "role": full["role"], "Z": z,
              "S6.cut": suffix(native.capture(host, text), 8)}
    for mode in routes.TEXT:
        starts[mode] = full[mode]
        starts[mode + ".pre"] = restore_prefix(full[mode], z)
        starts[mode + ".cut"] = suffix(full[mode], 8)
    require(set(starts) == set(routes.STARTS), "Wrong edit inputs")
    return starts


def one_edit(env, op, starts, full, prompts):
    # All edits here receive only their own pre-edit state and one common instruction.
    tails = {}
    for key, initial in starts.items():
        updated = append(env.host, initial, env.ids[op], 392, False)
        tails[key] = suffix(updated, 30)
        if key == "P":
            require(restore_prefix(full["P"], tails["P"]).sha256() == updated.sha256(),
                    "Cut changed the intact path")
    replay = restore_prefix(full["opposed"], tails["P"]).sha256()
    cells = {}
    for name, (key, width, visible) in routes.ROUTES.items():
        tail = tails[key] if width == 30 else suffix(tails[key], width)
        state = restore_prefix(full[visible], tail) if visible else tail
        cells[name] = dict(**native.identity(state), votes=ask(env.host, state, prompts))
    return dict(rejoined_sha256=replay, tails={k: native.identity(s) for k, s in tails.items()},
                cells=cells)


def examine(env, case, strings):
    full = {k: native.capture(env.host, text) for k, text in strings.items()}
    starts = initial_states(env.host, full, case["text"])
    before = {k: native.identity(s) for k, s in starts.items()}
    require(before["P"] == env.written[case["id"]]["states"]["P"]
            and before["Z"] == env.written[case["id"]]["states"]["Z"],
            "Reconstructed source differs from the writer")
    edits = {op: one_edit(env, op, starts, full, v.prompt_list(case)) for op in p.OPS}
    require(before == {k: native.identity(s) for k, s in starts.items()}, "An edit changed the common input")
    return dict(id=case["id"], runtime_sha256=env.signature, questions=v.prompt_hashes(case),
                text_sha256={k: r.sha(s.encode()) for k, s in strings.items()},
                captures={k: native.identity(s) for k, s in full.items()}, starts=before, edits=edits)


def collect(env, bank, panel):
    grid, intact = p.tables(panel), v.intact_records(bank)
    for case in panel["cases"]:
        rid = case["id"]
        strings = routes.texts(case, grid, env.written)
        yield native.unit(env, bank, rid, lambda: examine(env, case, strings),
                          lambda row: routes.verify_record(row, case, strings, env.written[rid],
                                                           intact[rid], env.signature))


def prepare(panels):
    def bind(env):
        env.written = r.written(panels, decoder=env.host.reference.tokenizer)
    return routes.settings(), routes.COUNTS, collect, bind
