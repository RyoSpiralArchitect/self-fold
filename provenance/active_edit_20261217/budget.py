"""Separate scored choices, self-training examples, parity checks and intact replays."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(stage):
    return json.loads((HERE / stage / "closed.json").read_bytes())


def describe():
    intake = {
        label: [read(f"{prefix}{n}/qualification") for n in range(1, count+1)]
        for label, prefix, count in (("replicate", "rep", 4), ("screen", "pool", 6), ("evaluate", "test", 6))
    }
    transfers = {k: read(k) for k in intake}
    fit = read("fit")
    receipts = [v for group in intake.values() for v in group] + list(transfers.values()) + [fit]
    fits = list(fit["budgets"].values())
    trained = {(r["directions"], r["updates"], r["training_choices"]) for r in fits}
    if len(receipts) != 20 or len(fits) != 36 or trained != {(12, 4, 768)}:
        raise ValueError("Check acquisition coverage and per-fit budgets against this run")
    return dict(
        intake={k: sum(r["judgments"] for r in group) for k, group in intake.items()},
        transfers={k: r["judgments"] for k, r in transfers.items()},
        training=dict(fits=len(fits), directions_per_fit=12, updates_per_fit=4, choices_per_fit=768,
                      choices_with_repetition=sum(r["training_choices"] for r in fits)),
        checks=dict(archive_control=sum(r["calibration_judgments"] for r in receipts),
                    intact_replays={k: r["replay_judgments"] for k, r in {**transfers, "fit": fit}.items()},
                    native_forward_parity=sum(r["copy_parity_choices"] for r in fits)),
        backbone_updates=sum(r["model_updates"] for r in receipts),
        generations=sum(r["generations"] for r in receipts),
    )


if __name__ == "__main__":
    print(json.dumps(describe(), indent=2, sort_keys=True))
