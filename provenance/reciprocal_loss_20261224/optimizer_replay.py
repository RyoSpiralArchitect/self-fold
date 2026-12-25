"""Verify each fit's two trajectories with uninterrupted Adam. Requires torch, never Gemma."""

from argparse import ArgumentParser
import json

import torch

from experiments.relay_distillation import reciprocal_loss_evidence as evidence
from experiments.relay_distillation.reciprocal_loss_panel import TRAIN, require


def replay(device):
    uniform, paired = (evidence.checked(arm) for arm in TRAIN)
    require(len(uniform) == 24 and paired.keys() == uniform.keys(), "Need 24 matched fits")
    checks = steps = 0
    for model in uniform:
        for arm, trace in (("uniform", uniform[model]), ("paired", uniform[model][:2]+paired[model])):
            require(len(trace) == 8, "Need both trajectories through step eight")
            x = torch.nn.Parameter(torch.ones((42, 2, 4), dtype=torch.float32, device=device))
            adam = torch.optim.Adam([x], lr=.1, foreach=False, betas=(.9, .999), eps=1e-8, weight_decay=0)
            for n, item in enumerate(trace, 1):
                adam.zero_grad(set_to_none=True)
                x.grad = x.new_tensor(item["grad"])
                require(torch.isfinite(x.grad).all() and item["step"] == n == item["adam_step"],
                        f"Bad gradient or order for {model} at update {n}")
                adam.step()
                steps += 1
                with torch.no_grad():
                    x.clamp_(0, 3)
                state = adam.state[x]
                require(int(state["step"].item()) == n, "Wrong optimizer counter")
                for k, v in (("gain", x), ("m", state["exp_avg"]), ("v", state["exp_avg_sq"])):
                    require(torch.equal(v, x.new_tensor(item[k])),
                            f"{model} {arm} at step {n}, {k} differs from uninterrupted Adam")
                    checks += v.numel()
    return dict(device=str(device), pytorch=str(torch.__version__), fits=len(uniform),
                trajectories=2*len(uniform), replayed_steps=steps, distinct_steps=steps-2*len(uniform),
                identical_fp32_entries=checks, model_forwards=0,
                trace_digests={a: evidence.digest(evidence.checked(a)) for a in TRAIN})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--device", default="cuda")
    print(json.dumps(replay(cli.parse_args().device), indent=2))
