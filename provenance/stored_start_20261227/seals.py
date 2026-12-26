"""Verify the collection history and per-stage clocks without modifying tracked results."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
D = HERE.relative_to(ROOT)
X = Path("experiments/relay_distillation")
BASE = "5177b430ba56a4d3a07b494ae26f1e381d6a55fd"
PLAN = "311d39f41addbd72269b90a71fdaaf2de76c5762"
ANALYSES = "db77feb2964e3a115efd9b3af3547d6af9550fa0"


def git(*args):
    return subprocess.check_output(["git", *map(str, args)], cwd=ROOT, text=True).strip()


def require(ok, label):
    if not ok:
        raise ValueError(label)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def same(revision, files):
    for path in files:
        git("cat-file", "-e", f"{revision}:{path}")
    git("diff", "--quiet", revision, "--", *files)


def check(stop):
    previous = PLAN
    git("merge-base", "--is-ancestor", BASE, PLAN)
    same(PLAN, [D/"PROTOCOL.md"])
    same(BASE, [Path("provenance/row_order_20261226"), Path("provenance/role_sources_20261226"),
                X/"report_cut_timing.py", X/"report_reentry_native.py", X/"word_transfer_panel.py",
                X/"pilot_panel.py", *sorted(X.glob("role_sources_*.py")), *sorted(X.glob("row_order_*.py"))])
    source = [D/"PROTOCOL.md", X/"stored_start_native.py", X/"stored_start_panel.py"]
    last = None
    for stage in ("write", "read"):
        folder = HERE/stage
        meta = json.loads((folder/"runtime.json").read_bytes())
        seal = meta["seal"]
        git("merge-base", "--is-ancestor", previous, seal)
        git("merge-base", "--is-ancestor", seal, "HEAD")
        if stage == "read":
            git("merge-base", "--is-ancestor", ANALYSES, seal)
            locked = [D/"DIAGNOSTICS.md", D/"reuse.py", X/"stored_start_read.py", X/"stored_start_views.py",
                      X/"stored_start_score.py", X/"stored_start_writing.py", X/"stored_start_summary.py",
                      X/"stored_start_effects.py"]
            same(ANALYSES, locked)
            source.extend([*locked, D/"REACH.md", D/"reach.py"])
        same(seal, source)
        require(not git("ls-tree", seal, "--", D/stage), "Results present before inference")
        require(meta["base"] == BASE and meta["stage"] == stage
                and meta["protocol_sha256"] == digest(HERE/"PROTOCOL.md"), "Study identity differs")
        events = (HERE/"clocks"/f"{stage}.txt").read_text().splitlines()
        begin, end = [datetime.fromisoformat(x.split()[0]) for x in (events[0], events[-1])]
        require(begin < end and events[0].split()[1:] == [stage, seal] and
                events[-1].split()[1:] == [stage, "complete"] and (last is None or last <= begin),
                "Stage timeline differs")
        log = (folder/"run.log").read_text().splitlines()
        stamps = [line for line in log if line.endswith((" complete", " calibrated")) or " closed " in line]
        count = {"write": 1152, "read": 4608}[stage]
        require(len(stamps) == count + 2 and stamps[0].endswith(f"{stage} {seal} calibrated")
                and stamps[-1].endswith(f"{stage} closed {count}"), "Incomplete stage")
        require(len({x.split()[2] for x in stamps[1:-1]}) == count, "Repeated unit")
        times = [datetime.fromisoformat(x.split()[0]) for x in stamps]
        require(times == sorted(times) and begin <= times[0] <= times[-1] <= end, "Unbound runtime")
        source.extend([D/stage, D/"clocks"/f"{stage}.txt"])
        same("HEAD", source)
        previous, last = seal, end
        print(stage, seal, count, end-begin)
        if stage == stop:
            break


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--through", choices=("write", "read"), default="read")
    check(cli.parse_args().through)
