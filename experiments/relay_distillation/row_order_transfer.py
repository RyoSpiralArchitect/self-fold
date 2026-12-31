"""Generate two reports from exactly the same pre-edit source on each fresh crossing."""
from experiments.relay_distillation import role_sources_native as base
from experiments.relay_distillation import role_sources_receipts as r
from experiments.relay_distillation import row_order_fresh as plan, row_order_native as native
from experiments.relay_distillation.active_edit_panel import require


def produce(env, case):
    text = plan.sources(case)
    states = {k: base.capture(env.host, s) for k, s in text.items()}
    captured = {k: base.identity(state) for k, state in states.items()}
    prompts = plan.prompts(case)
    reports = {a: native.generate(env, states[str(i)], prompts[a])
               for a, (i, _) in plan.arms(case).items()}
    require(captured == {k: base.identity(state) for k, state in states.items()}, "Writer changed the policy")
    return dict(id=case["id"], runtime_sha256=env.signature, captures=captured, reports=reports,
                source_sha256={k: r.sha(s.encode()) for k, s in text.items()})


def collect(env, bank, panel):
    for case in panel["cases"]:
        yield base.unit(env, bank, case["id"], lambda: produce(env, case),
                        lambda row: plan.verify(row, case, env.signature, env.host.reference.tokenizer))


if __name__ == "__main__":
    args = native.cli("transfer")
    native.run(args, plan.panels(), plan.writer_settings(), plan.COUNTS, collect)
