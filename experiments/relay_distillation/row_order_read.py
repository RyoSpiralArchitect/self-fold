"""Rotate supplied rows at the question boundary after one unchanged full edit."""
from experiments.relay_distillation import role_sources_native as base, role_sources_panel as p
from experiments.relay_distillation import role_sources_read as read, role_sources_receipts as r
from experiments.relay_distillation import role_sources_views as v
from experiments.relay_distillation import row_order_native as native, row_order_views as plan
from experiments.relay_distillation.active_edit_panel import require
from experiments.relay_distillation.report_cut_timing import append, restore_prefix, suffix


def examine(env, case, old, prefixes, replay):
    host = env.host
    full = base.capture(host, case["text"])
    source = base.identity(full)
    require(source == old["captures"]["P"], "Wrong source")
    prompts = v.prompt_list(case)
    names = plan.strings(case)
    caps = {k: base.identity(prefixes[text]) for k, text in names.items()}
    edits = {}
    for op in p.OPS:
        tail = suffix(append(host, full, env.ids[op], 392, False), 30)
        before = base.identity(tail)
        require(before == old["edits"][op]["tails"]["P"], "Original edit changed")
        prior = plan.previous(case, old, op)
        cells = {}
        for key, text in names.items():
            state = restore_prefix(prefixes[text], tail)
            identity = base.identity(state)
            if key in prior:
                require(identity == {k: prior[key][k] for k in identity}, "Rejoined state changed")
                if not replay:
                    continue
            cells[key] = dict(**identity, votes=read.ask(host, state, prompts))
        require(before == base.identity(tail), "Read changed a shared edit")
        edits[op] = dict(tail=before, cells=cells)
    require(base.identity(full) == source and all(base.identity(prefixes[s]) == caps[k]
                                                for k, s in names.items()), "Read changed a capture")
    return dict(id=case["id"], runtime_sha256=env.signature, source=source,
                questions=v.prompt_hashes(case), prefix=caps,
                text_sha256={k: r.sha(s.encode()) for k, s in names.items()}, edits=edits)


def collect(env, bank, panel):
    prefixes, seen = {}, {}
    for n, case in enumerate(panel["cases"]):
        rid = case["id"]
        texts = set(plan.strings(case).values())
        if prefixes.keys() != texts:
            prefixes.clear()
            for text in sorted(texts):
                prefixes[text] = base.capture(env.host, text)
        old = env.old[rid]
        yield base.unit(env, bank, rid, lambda: examine(env, case, old, prefixes, n == 0),
                        lambda row: plan.verify(row, case, old, env.signature, n == 0, seen))


if __name__ == "__main__":
    args = native.cli("read")
    panels = r.banks()
    native.run(args, panels, plan.settings(), plan.COUNTS, collect, old=plan.old_readouts(panels))
