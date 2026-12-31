"""Check the frozen study inputs against the recorded Git history."""
import argparse
from datetime import datetime
from pathlib import Path
import subprocess

from experiments.relay_distillation import row_order_panel as q
from experiments.relay_distillation.active_edit_panel import read, require

ROOT = q.HERE.parents[1]
D = q.HERE.relative_to(ROOT)
X = Path("experiments/relay_distillation")
PRIOR = Path("provenance/role_sources_20261226")
FRESH_LOCK = "51ee706022a62565adc48f5e0c8ae445708cbafa"
CHOICE_LOCK = "dfee7b8e47a00356f644d01f45f6c42582b6d4d1"
STAGES = ("write", "read", "transfer", "evaluate")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def pinned(sha, paths):
    git("diff", "--quiet", sha, "--", *paths)


def check(last):
    prior = q.BASE
    before = None
    originals = [*sorted(X.glob("role_sources_*.py")), X/"report_cut_timing.py",
                 X/"word_transfer_panel.py", PRIOR]
    pinned(q.BASE, originals)
    files = [D/"PROTOCOL.md", X/"row_order_panel.py", X/"row_order_native.py"]
    for stage in STAGES:
        if stage == "read":
            files.extend([X/"row_order_views.py", X/"row_order_read.py"])
        if stage == "transfer":
            files.extend([X/"row_order_fresh.py", X/"row_order_transfer.py",
                          X/"row_order_crossing.py", X/"row_order_evaluate.py",
                          D/"fresh", D/"TRANSFER.md", D/"history.csv", D/"history.json"])
            decisions = [D/"SELECTION.md", D/"selection.py", X/"row_order_selector.py",
                         D/"development_choices.json"]
            files.extend(decisions + [D/"selection_scores.py", D/"CROSS_ORDER.md", D/"SERIAL.md",
                                      D/"DECOMPOSITION.md", D/"FIRST_NAME.md", D/"COMPATIBILITY.md", D/"FOLLOWUP.md",
                                      D/"request_cost.py", X/"row_order_staged.py"])
            pinned(CHOICE_LOCK, decisions)
            git("merge-base", "--is-ancestor", FRESH_LOCK, prior)
            pinned(FRESH_LOCK, [D/"TRANSFER.md", D/"fresh", X/"row_order_fresh.py"])
        if stage == "evaluate":
            files.extend([X/"row_order_test_scores.py", D/"fresh_choices.json", D/"WITNESS.md", D/"witness.py"])
        meta = read(q.HERE/stage/"runtime.json")
        rev = meta["seal"]
        if stage == "transfer":
            git("merge-base", "--is-ancestor", CHOICE_LOCK, rev)
        if stage == "evaluate":
            require(git("cat-file", "-t", f"{rev}:{D/'fresh_choices.json'}") == "blob",
                    "Choices were not preserved before evaluation")
        git("merge-base", "--is-ancestor", prior, rev)
        pinned(rev, files)
        events = (q.HERE/"clocks"/f"{stage}.txt").read_text().splitlines()
        start, end = [datetime.fromisoformat(line.split()[0]) for line in (events[0], events[-1])]
        require(start < end and (not before or start >= before) and events[0].split()[1:] == [stage, rev]
                and events[-1].split()[1:] == [stage, "complete"], "Collection timeline")
        lines = (q.HERE/stage/"run.log").read_text().splitlines()
        n = read(q.HERE/stage/"closed.json")["records"]
        require(sum(line.endswith(" complete") for line in lines) == n
                and lines[-1].endswith(f"{stage} closed {n}"), "Incomplete source log")
        require(git("cat-file", "-t", f"{rev}:{D/('TRANSFER.md' if stage in STAGES[2:] else 'PROTOCOL.md')}")
                == "blob", "Plan missing from revision")
        files.extend([D/stage, D/"clocks"/f"{stage}.txt"])
        prior = rev
        before = end
        print(stage, rev, end-start)
        if stage == last:
            break
    git("merge-base", "--is-ancestor", prior, "HEAD")
    pinned("HEAD", files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through", default="evaluate", choices=STAGES)
    check(parser.parse_args().through)
