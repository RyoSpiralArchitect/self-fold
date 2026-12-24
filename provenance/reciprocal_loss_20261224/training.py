"""Describe the hard side, gradients, training decisions and changes before each update."""

from collections import Counter
import math

from experiments.relay_distillation import reciprocal_loss_evidence as e
from .tables import export, groups, require


def norm(x):
    return math.sqrt(sum(v*v for v in x))


def combine(a, b, alpha=1, beta=1):
    return [alpha*x+beta*y for x, y in zip(a, b, strict=True)]


def cosine(a, b):
    scale = norm(a)*norm(b)
    return sum(x*y for x, y in zip(a, b, strict=True))/scale if scale else None


def fmt(x):
    return "" if x is None else f"{x:.8f}"


def errors(donors):
    return sum(s*(a-b) <= 0 for d in donors for s, (a, b) in zip(d["signs"], d["logits"], strict=True))


def analysis(arm):
    e.checked(arm)
    for record in e.rows(e.HERE / arm / "parts.jsonl.gz"):
        name, step, donors = record["fit"], record["step"], record["donors"]
        for k in range(6):
            first, second = donors[4*k:4*k+2], donors[4*k+2:4*k+4]
            x, y = record["direction_loss"][2*k:2*k+2]
            a, b = record["weights"][2*k:2*k+2]
            g, h = (combine(*(e.unpack_grad(item["grad"]) for item in pair)) for pair in (first, second))
            u, v = errors(first), errors(second)
            forward, reverse = (z[0]["direction"] for z in (first, second))
            prefix, i, j = forward.rsplit(":", 2)
            require(i < j and reverse == f"{prefix}:{j}:{i}", "Reciprocity in trace")
            yield dict(arm=arm, fit=name, pair_index=k, trained_steps=step-1, update=step, uid=forward,
                       pair=f"{i[-1]}-{j[-1]}", harder="f" if x > y else "r" if y > x else "=",
                       wf=a, wr=b, loss_f=x, loss_r=y, errors_f=u, errors_r=v, grad_cos=fmt(cosine(g, h)),
                       norm_f=fmt(norm(g)), norm_r=fmt(norm(h)))


def aggregate(batch):
    n = len(batch)
    hard = [r for r in batch if r["harder"] != "="]
    harder_errors = [r["errors_f"]-r["errors_r"] if r["harder"] == "f" else r["errors_r"]-r["errors_f"]
                     for r in hard]
    valid = [float(r["grad_cos"]) for r in batch if r["grad_cos"] != ""]
    return dict(pairs=n, directions=n*2, judgments=n*32,
                errors=sum(r["errors_f"]+r["errors_r"] for r in batch),
                both=sum(r["errors_f"] == r["errors_r"] == 0 for r in batch),
                exact_loss_tie=n-len(hard), harder_more_errors=sum(x > 0 for x in harder_errors),
                same_errors_unequal_loss=harder_errors.count(0),
                harder_fewer_errors=sum(x < 0 for x in harder_errors),
                negative_cos=sum(c < 0 for c in valid), defined_cos=len(valid),
                mean_loss=fmt(sum(r["loss_f"]+r["loss_r"] for r in batch)/(2*n)),
                mean_max=fmt(sum(max(r["loss_f"], r["loss_r"]) for r in batch)/n),
                mean_gap=fmt(sum(abs(r["loss_f"]-r["loss_r"]) for r in batch)/n))


def trajectories(rows):
    for (fit, index), batch in groups(rows, lambda r: (r["fit"], r["pair_index"])):
        order = sorted(batch, key=lambda r: r["update"])
        require([r["update"] for r in order] == list(range(3, 9)) and
                len({r["uid"] for r in order}) == 1, "Six updates on one pair")
        path = "".join(r["harder"] for r in order)
        strict = path.replace("=", "")
        flips = sum(a != b for a, b in zip(strict, strict[1:]))
        yield dict(fit=fit, pair_index=index, uid=order[0]["uid"], pair=order[0]["pair"],
                   higher_loss=path, strict_switches=flips, f_count=path.count("f"), r_count=path.count("r"),
                   equal=path.count("="), dose_f=sum(r["wf"] for r in order), dose_r=sum(r["wr"] for r in order))


def run():
    control, continued = [list(analysis(arm)) for arm in e.TRAIN]
    require((len(control), len(continued)) == (1152, 864), "Training doses")
    # Before update three the arms see precisely the same 144 training pairs.
    def shared(arm):
        return [{k: v for k, v in row.items() if k not in ("arm", "wf", "wr")} for row in arm if row["update"] == 3]

    require(shared(control) == shared(continued), "Step-two forward or gradient changed")
    first = {(r["fit"], r["step"]): r for r in e.rows(e.HERE / "uniform" / "parts.jsonl.gz") if r["step"] == 3}
    require(len(first) == 24, "Missing uniform state")
    for r in e.rows(e.HERE / "paired" / "parts.jsonl.gz"):
        if r["step"] == 3:
            require(r["donors"] == first[r["fit"], r["step"]]["donors"], "First fork differs")
    stats = [dict(arm=a, trained_steps=n-1, update=n, **aggregate(batch)) for (a, n), batch in
             groups(control+continued, lambda r: (r["arm"], r["update"]))]
    patterns = list(trajectories(continued))
    require(len(patterns) == 144 and all(r["dose_f"]+r["dose_r"] == 12 for r in patterns), "Pair dose")
    exposure = []
    for pair, batch in groups(patterns, lambda r: r["pair"]):
        exposure.append(dict(pair=pair, fits=len({r["fit"] for r in batch}), occurrences=len(batch),
                             switched=sum(r["strict_switches"] > 0 for r in batch),
                             uniform_each=6*len(batch), **{k: sum(r[k] for r in batch)
                             for k in ("f_count", "r_count", "equal", "dose_f", "dose_r")}))
    export("per_pair_training.csv", control+continued)
    export("training_by_step.csv", stats)
    export("harder_direction.csv", patterns)
    export("training_by_rows.csv", exposure)
    print("shared forecasts before update 3", len(first)*192, "paired switches", Counter(
        r["strict_switches"] for r in patterns))
    for r in stats:
        if r["update"] in (3, 6, 8):
            print(r["arm"], "after", r["trained_steps"], "updates", r["errors"], "errors",
                  r["both"], "round trips", r["mean_loss"], r["mean_max"])


if __name__ == "__main__":
    run()
