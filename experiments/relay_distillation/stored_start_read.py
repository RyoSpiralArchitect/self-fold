"""One edit per source and command. Vary only the independently encoded visible words."""

from experiments.relay_distillation import role_sources_native as base, role_sources_panel as p
from experiments.relay_distillation import role_sources_read as read, role_sources_receipts as r
from experiments.relay_distillation import role_sources_views as v
from experiments.relay_distillation import row_order_fresh as f, row_order_native as native, row_order_panel as q
from experiments.relay_distillation import stored_start_native, stored_start_panel as plan, stored_start_views as design
from experiments.relay_distillation.active_edit_panel import require
from experiments.relay_distillation.report_cut_timing import append, restore_prefix, suffix


def examine(env, case, s):
    host, rid = env.host, case["id"]
    source = base.capture(host, q.source(case, s))
    before = base.identity(source)
    require(before == env.writer[rid]["captures"][str(s)], "Source changed after writing")
    prompts = v.prompt_list(case)
    texts = design.materials(case, s, env.writer)
    names = design.representative(texts)
    states = {text: base.capture(host, text) for text in sorted(set(texts.values()))}
    captures = {t: base.identity(state) for t, state in states.items()}
    edits = {}
    for op in p.OPS:
        tail = suffix(append(host, source, env.ids[op], 392, False), 30)
        keep = base.identity(tail)
        cells = {}
        for key in design.ROUTES:
            if key != names[key]:
                continue
            if key == "hidden":
                joint = tail
            elif key in design.ISOLATED:
                start = states[texts[key.split(".")[0]+".own"]]
                joint = append(host, start, env.ids[op], 392, False)
            else:
                joint = restore_prefix(states[texts[key]], tail)
            cells[key] = dict(**base.identity(joint), votes=read.ask(host, joint, prompts))
        require(base.identity(tail) == keep, "Question altered edit")
        edits[op] = dict(tail=keep, cells=cells)
    require(base.identity(source) == before and captures == {t: base.identity(z) for t, z in states.items()},
            "Inputs changed during read")
    return dict(id=design.key(case, s), s=s, runtime_sha256=env.signature, source=before,
                questions=v.prompt_hashes(case), text_sha256={k: r.sha(t.encode()) for k, t in texts.items()},
                captures={k: captures[t] for k, t in texts.items()}, aliases=names, edits=edits)


def collect(env, bank, panel):
    if not hasattr(env, "writer"):
        env.writer = plan.written(env.banks, env.host.reference.tokenizer)
        env.original = f.written(env.banks)
        env.before = design.check_prior(env.banks)
    seen = {}
    for case, prior in design.prior_cases(panel, bank, env.original, env.before):
        for s in plan.STARTS:
            yield base.unit(env, bank, design.key(case, s), lambda: examine(env, case, s),
                            lambda row: design.verify(row, case, s, env.writer, prior, env.signature, seen))


if __name__ == "__main__":
    args = native.cli("read")
    banks = plan.panels()
    counts = design.cost(banks, plan.written(banks))
    stored_start_native.run(args, banks, design.settings(), counts, collect)
