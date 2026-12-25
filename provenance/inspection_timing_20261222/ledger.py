"""Reconcile per-stage cost, chronology and primary results from the eleven stage records."""

from datetime import datetime
import json

from provenance.six_updates_20261222.depth import read_csv
from .seals import BANKS, FITS, HERE, ROOT, STAGES, folders
from .tables import export


def require(ok, label):
    if not ok:
        raise ValueError(f"Ledger mismatch at {label}")


def read(path):
    return json.loads(path.read_bytes())


def costs():
    result = read(HERE / "result.json")
    expected = result["budget"]
    timings = read_csv(HERE / "stages.csv")
    require(tuple(r["stage"] for r in timings) == STAGES, "order")
    ledger = []
    end = None
    for row in timings:
        stage = row["stage"]
        start, stop = [datetime.fromisoformat(row[t]) for t in ("start_utc", "end_utc")]
        require(start.tzinfo and stop.tzinfo and start < stop and (end is None or end <= start) and
                (stop-start).total_seconds() == int(row["seconds"]), "times")
        end = stop
        runs = [ROOT / f for f in folders(stage)]
        records = [read(f / "closed.json") for f in runs]
        require(all(read(f / "runtime.json")["seal"] == row["input_commit"] for f in runs), "revision")
        require(all(r["model_updates"] == r["generations"] == 0 and not r["final_opened"]
                    and r["stage"] == ("qualify" if stage in BANKS else stage) for r in records), stage)
        chunks = [v for r in records for v in r.get("budgets", {}).values()]
        measured = sum(r.get("judgments", 0) for r in records)
        replay = sum(r["replay_judgments"] for r in records)
        calibration = sum(r["calibration_judgments"] for r in records)
        updates = sum(c["updates"] for c in chunks)
        training = sum(c["training_choices"] for c in chunks)
        parity = sum(c["copy_parity_choices"] for c in chunks)
        if stage in BANKS:
            require(measured == expected["qualification"][stage] == 3072*len(runs), "qualification")
        elif stage not in FITS:
            require(measured == expected["transfers"][stage], "transfer")
        else:
            require(measured == 0 and updates == {"first": 24, "second": 24, "spend": 48, "finish": 96}[stage], stage)
        require(replay == expected["replays"].get(stage, 0) and calibration == len(runs)*8 and
                training == 192*updates, "judgments")
        ledger.append(dict(stage=stage, runs=len(runs), seconds=int(row["seconds"]), updates=updates,
                           training=training, measured=measured, replay=replay, calibration=calibration, parity=parity,
                           total_judgments=training+measured+replay+calibration+parity))
    for k, name in (("training", "training_choices"), ("updates", "training_updates"), ("calibration", "calibration"),
                    ("parity", "copy_parity")):
        require(sum(r[k] for r in ledger) == expected[name], name)
    require(expected["training_updates"] == 192 and expected["training_choices"] == 36864 and
            expected["copy_parity"] == 4608 and expected["calibration"] == 352, "total")
    directions = {s: result["coverage"][s]["directions"] for s in BANKS}
    require(expected["transfers"] == dict(screen=16*directions["intake"], look1=25*16*directions["inspect"],
                                          look2=25*16*directions["inspect"], evaluate=97*16*directions["test"]), "panel support")
    require(expected["inspection_per_rule_per_draw"] == 32*directions["inspect"] and
            expected["training_per_draw"] == 1536 and expected["updates_per_draw"] == 8,
            "operational allocation")
    adam = read(HERE / "optimizer-replay.json")
    require(adam["fits"] == 24 and adam["steps"] == 192 and adam["identical_fp32_entries"] == 336*192*3
            and adam["model_forwards"] == 0, "optimizer check")
    audit = read(HERE / "audit-results.json")
    require(set(audit) == set(STAGES) and audit["evaluate"] == result["primary"], "audit decision")
    require(all(audit[s]["directions"] == n for s, n in directions.items()), "audit counts")
    require([audit[s]["cumulative_updates"] for s in FITS] == [24, 48, 96, 192], "audit steps")
    return ledger


if __name__ == "__main__":
    data = costs()
    export("costs", data)
    print({k: sum(row[k] for row in data) for k in data[0] if k != "stage"})
