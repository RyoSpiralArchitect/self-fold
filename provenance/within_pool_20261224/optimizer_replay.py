"""Replay the released gradients without a model, using a single uninterrupted Adam instance per fit."""

from argparse import ArgumentParser
import json
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent


def replay(device):
    segments = [json.loads((HERE / name / "traces.json").read_bytes()) for name in ("first", "second", "spend", "finish")]
    first, second, spent, rest = segments
    if not (len(first) == len(second) == len(rest) == 24 and len(spent) == 12 and
            first.keys() == second.keys() == rest.keys() and spent.keys() <= first.keys()):
        raise ValueError("Missing or repeated optimizer trajectories")
    checks = 0
    for model in first:
        x = torch.nn.Parameter(torch.ones((42, 2, 4), dtype=torch.float32, device=device))
        adam = torch.optim.Adam([x], lr=.1, foreach=False, betas=(.9, .999), eps=1e-8, weight_decay=0)
        trace = first[model] + second[model] + spent.get(model, []) + rest[model]
        if len(trace) != 8:
            raise ValueError(model)
        for n, item in enumerate(trace, 1):
            adam.zero_grad(set_to_none=True)
            x.grad = x.new_tensor(item["grad"])
            if not torch.isfinite(x.grad).all() or item["step"] != n or item["adam_step"] != n:
                raise ValueError(f"Bad gradient or order for {model} at update {n}")
            adam.step()
            with torch.no_grad():
                x.clamp_(0, 3)
            for k, v in (("gain", x), ("m", adam.state[x]["exp_avg"]), ("v", adam.state[x]["exp_avg_sq"])):
                if not torch.equal(v, x.new_tensor(item[k])):
                    raise ValueError(f"{model} at step {n}, {k} differs from uninterrupted Adam")
                checks += v.numel()
    return dict(device=str(device), pytorch=str(torch.__version__), fits=len(first), steps=192,
                identical_fp32_entries=checks, model_forwards=0)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--device", default="cuda")
    print(json.dumps(replay(cli.parse_args().device), indent=2))
