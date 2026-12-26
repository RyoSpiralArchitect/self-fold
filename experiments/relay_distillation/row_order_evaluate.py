"""Join prewritten reports to each independently computed native edit on fresh nouns."""
from experiments.relay_distillation import role_sources_native as base, role_sources_panel as p
from experiments.relay_distillation import role_sources_read as read, role_sources_receipts as r
from experiments.relay_distillation import role_sources_views as v
from experiments.relay_distillation import row_order_crossing as plan, row_order_fresh as f
from experiments.relay_distillation import row_order_native as native
from experiments.relay_distillation.active_edit_panel import require
from experiments.relay_distillation.report_cut_timing import append, restore_prefix, suffix


def examine(env, case):
    host = env.host
    rid = case["id"]
    source = base.capture(host, case["text"])
    before = base.identity(source)
    require(before == env.writer[rid]["captures"]["0"], "Writer and edit did not share the source")
    prompts = v.prompt_list(case)
    texts = plan.materials(case, env.writer)
    names = plan.representatives(texts)
    states = {s: base.capture(host, s) for s in sorted(set(texts.values()))}
    captures = {s: base.identity(z) for s, z in states.items()}
    edits = {}
    for op in p.OPS:
        # Construct this command's edit only once per source. Never read a completed
        # edit from any other table or another owner.
        tail = suffix(append(host, source, env.ids[op], 392, False), 30)
        keep = base.identity(tail)
        cells = {}
        for key in plan.READS:
            if key != names[key]:
                continue
            if key == "hidden":
                joint = tail
            elif key in plan.TEXT:
                start = states[texts[key.split(".")[0]+".own"]]
                joint = append(host, start, env.ids[op], 392, False)
            else:
                joint = restore_prefix(states[texts[key]], tail)
            cells[key] = dict(**base.identity(joint), votes=read.ask(host, joint, prompts))
        require(base.identity(tail) == keep, "Question altered edit")
        edits[op] = dict(tail=keep, cells=cells)
    require(base.identity(source) == before and captures == {t: base.identity(z) for t, z in states.items()},
            "Inputs changed during read")
    return dict(id=rid, runtime_sha256=env.signature, source=before, questions=v.prompt_hashes(case),
                text_sha256={k: r.sha(s.encode()) for k, s in texts.items()},
                captures={k: captures[s] for k, s in texts.items()}, aliases=names, edits=edits)


def collect(env, bank, panel):
    if not hasattr(env, "writer"):
        env.writer = f.written(env.banks, env.host.reference.tokenizer)
    seen = {}
    for case in panel["cases"]:
        yield base.unit(env, bank, case["id"], lambda: examine(env, case),
                        lambda row: plan.check_record(case, row, env.writer, env.signature, seen))


if __name__ == "__main__":
    args = native.cli("evaluate")
    panels = f.panels()
    native.run(args, panels, plan.settings(), plan.COUNTS, collect, banks=panels)
