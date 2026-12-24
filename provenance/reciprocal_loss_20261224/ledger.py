"""Reconcile training, fixed controls, measured choices and observed UTC stage clocks."""

from datetime import datetime

from provenance.active_edit_20261217.audit import read
from .seals import STAGES, BANKS, FITS, folders
from .tables import HERE, ROOT, export, read_csv, require


def clocks():
    previous = None
    for stage in STAGES:
        lines = (HERE / "clocks" / f"{stage}.txt").read_text().splitlines()
        start, name, commit = lines[0].split()
        stop, name2, result = lines[-1].split()
        require(name == stage == name2 and result == "complete" and len(commit) == 40, "Clock label")
        t, u = (datetime.fromisoformat(s) for s in (start, stop))
        require(t.tzinfo and u.tzinfo and t < u and (previous is None or previous <= t), "Overlapping stages")
        blocks = [entry.split() for entry in lines[1:-1]]
        require(tuple(b[1] for b in blocks) == BANKS.get(stage, ()), "Ordered native blocks")
        times = [t]+[datetime.fromisoformat(b[0]) for b in blocks]+[u]
        require(times == sorted(times), "Block times")
        previous = u
        yield dict(stage=stage, start_utc=start, end_utc=stop, seconds=int((u-t).total_seconds()), input_commit=commit)


def costs():
    raw = {r["panel"]: int(r["questions"]) for r in read_csv("answer_audit.csv")}
    for clock in clocks():
        stage = clock["stage"]
        runs = [ROOT / p for p in folders(stage)]
        records = [read(p / "closed.json") for p in runs]
        require(all(read(p / "runtime.json")["seal"] == clock["input_commit"] for p in runs), "Revision")
        require(all(r["model_updates"] == r["generations"] == 0 and not r["final_opened"] and
                    r["stage"] == stage for r in records), stage)
        chunks = [c for r in records for c in r.get("budgets", {}).values()]
        measured = sum(r.get("judgments", 0) for r in records)
        replay = sum(r["replay_judgments"] for r in records)
        calibration = sum(r["calibration_judgments"] for r in records)
        updates = sum(c["updates"] for c in chunks)
        training = sum(c["training_choices"] for c in chunks)
        parity = sum(c["copy_parity_choices"] for c in chunks)
        if stage in BANKS:
            require(measured == 3072*len(runs) == 73728 and replay == 0, "Qualification")
        elif stage in FITS:
            require(measured == 0 and len(chunks) == 24 and replay == 4608, "Training budget")
        else:
            require(measured == raw[stage], "Mismatch with answer audit")
        require(calibration == len(runs)*8 and training == 192*updates and
                updates == {"uniform": 192, "paired": 144}.get(stage, 0) and
                parity == (4608 if stage == "uniform" else 0), "Training, parity or calibration")
        yield dict(stage=stage, runs=len(runs), seconds=clock["seconds"], updates=updates, training=training,
                   measured=measured, replay=replay, calibration=calibration, parity=parity,
                   total_judgments=training+measured+replay+calibration+parity)


if __name__ == "__main__":
    data = list(costs())
    export("stages.csv", clocks())
    export("costs.csv", data)
    print({k: sum(row[k] for row in data) for k in data[0] if k != "stage"})
