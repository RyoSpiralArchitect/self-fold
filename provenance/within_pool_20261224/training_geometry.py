"""Descriptive training-side differences. These summaries never enter the selector."""

from argparse import ArgumentParser
from math import fsum, sqrt
from statistics import median

from .audit import HERE, SEEDS, SIDES, SOURCE, check, read
from .tables import export


def flatten(tensor):
    check(len(tensor) == 42 and all(len(row) == 2 and all(len(col) == 4 for col in row)
                                    for row in tensor), "gain or gradient shape")
    return [v for layer in tensor for channel in layer for v in channel]


def norm(xs):
    return sqrt(fsum(x*x for x in xs))


def compare(a, b):
    g, h = [flatten(x["grad"]) for x in (a, b)]
    m, n = [flatten(x["gain"]) for x in (a, b)]
    check(a["step"] == b["step"] and norm(g) > 0 and norm(h) > 0, "Incomparable gradients")
    diff = [u-v for u, v in zip(m, n, strict=True)]
    return dict(step=a["step"], loss_a=a["loss_before"], loss_b=b["loss_before"],
                grad_cosine=fsum(x*y for x, y in zip(g, h, strict=True))/(norm(g)*norm(h)),
                grad_sign_opposed=sum(x*y < 0 for x, y in zip(g, h, strict=True)),
                gain_different=sum(d != 0 for d in diff), gain_rms=norm(diff)/sqrt(len(diff)),
                gain_max=max(map(abs, diff)))


def run(through):
    current = read(HERE / "selection.json")["draws"]
    previous = read(SOURCE / "first/traces.json")
    first = read(HERE / "first/traces.json")
    old = [dict(trial="between", seed=n, pool="cedar_birch", template="mixed",
                **compare(previous[f"cedar_{n}_uniform"][0], previous[f"birch_{n}_uniform"][0]))
           for n in range(121711, 121723)]
    steps = {1: {k: v[0] for k, v in first.items()}}
    if through >= 2:
        steps[2] = {k: v[0] for k, v in read(HERE / "second/traces.json").items()}
    if through >= 6:
        spend = read(HERE / "spend/traces.json")
        finish = read(HERE / "finish/traces.json")
        for t in (6, 8):
            steps[t] = {k: next(r for r in spend.get(k, []) + finish[k] if r["step"] == t) for k in first}
    for t, traces in steps.items():
        current_rows = []
        for n in SEEDS:
            info = current[str(n)]
            data = compare(*(traces[f"{p}_{n}_uniform"] for p in SIDES))
            check(data["step"] == t, (t, n))
            current_rows.append(dict(trial="within", seed=n, pool=info["pool"], template=info["template"], **data))
        export(f"training_step{t}", (old if t == 1 else []) + current_rows)
        for group in ([old, current_rows] if t == 1 else [current_rows]):
            print(group[0]["trial"], t, {k: median(r[k] for r in group)
                                        for k in ("grad_cosine", "grad_sign_opposed", "gain_rms")})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--through", choices=(1, 2, 8), default=8, type=int)
    run(cli.parse_args().through)
