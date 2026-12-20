"""Check the staged Git ancestry and input hashes for all recorded native passes."""

from hashlib import sha256
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STUDY = HERE.relative_to(ROOT)
NATIVE = Path("experiments/relay_distillation")
INTAKE = tuple(f"{p}{i}" for p in ("hazel", "aspen", "beech") for i in range(1, 6))
FRESH = tuple(f"{p}{i}" for p in ("glen", "delta") for i in range(1, 7))


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def require(ok, label):
    if not ok:
        raise ValueError(f"Git provenance check failed at {label}")


def verify():
    passes = [("intake", [STUDY / b / "qualification" for b in INTAKE]),
              ("screen", [STUDY / "screen"]), ("fit", [STUDY / "fit"]),
              ("test intake", [STUDY / b / "qualification" for b in FRESH]),
              ("evaluate", [STUDY / "evaluate"])]
    result, previous, outputs = {}, None, []
    # Validate that all prerequisite bytes were committed, and the next output was absent.
    for phase, folders in passes:
        logs = [json.loads((ROOT / path / "runtime.json").read_bytes()) for path in folders]
        seals = {entry["seal"] for entry in logs}
        require(len(seals) == 1, phase)
        revision = seals.pop()
        require(git("rev-parse", "--verify", revision + "^{commit}").decode().strip() == revision, phase)
        if previous:
            require(previous != revision, phase)
            git("merge-base", "--is-ancestor", previous, revision)
        for folder in folders:
            require(not git("ls-tree", "-r", "--name-only", revision, "--", str(folder)), folder)
        intake = phase in ("intake", "test intake")
        check = [STUDY / "PROTOCOL.md", STUDY.parent / "reverse_selection_20261219/priority_check.py",
                 STUDY.parent / "reciprocal_selection_20261218/double_priority.py"]
        check.extend(NATIVE / (name+".py") for name in (
            "row_priority_panel", "row_priority_score", "row_priority_native",
            "reverse_selection_panel", "reciprocal_selection_panel", "reciprocal_selection_score",
            "donor_selection_panel", "donor_selection_score", "active_edit_panel", "active_edit_score",
            "word_transfer_panel", "word_transfer_native", "edit_learning_native", "edit_learning_panel",
            "edit_learning_score", "pilot_panel"))
        check.extend(STUDY / b / "candidates.json" for b in (*INTAKE, *FRESH))
        # The coarse command order is part of the design. Keep all later native
        # records and all decisions using them outside each earlier revision.
        for _, future in passes[len(result)+1:]:
            require(not git("ls-tree", "-r", "--name-only", revision, "--", *map(str, future)), phase)
        if phase in ("intake", "screen"):
            require(not git("ls-tree", revision, "--", str(STUDY / "selection.json")), phase)
        if phase in ("intake", "screen", "fit", "test intake"):
            require(not git("ls-tree", revision, "--", *(str(STUDY / b / "qualified.json") for b in FRESH)), phase)
        for entry, folder in zip(logs, folders, strict=True):
            require(entry["protocol_sha256"] == sha256((HERE / "PROTOCOL.md").read_bytes()).hexdigest(), folder)
            for input_name, digest in entry.get("input_sha256", {}).items():
                require(sha256((ROOT / input_name).read_bytes()).hexdigest() == digest, input_name)
                check.append(Path(input_name))
            if intake:
                check.append(folder.parent / "candidates.json")
        for path in set(check + outputs):
            require(git("show", f"{revision}:{path}") == (ROOT / path).read_bytes(), path)
        required = {"runtime.json", "closed.json", "run.log",
                    "archive_control.json" if intake else "replay.json",
                    "traces.json" if phase == "fit" else "records.jsonl.gz"}
        files = [folder / name for folder in folders for name in sorted(required)]
        outputs.extend(files)
        result[phase] = dict(seal=revision, runs=len(logs), outputs=len(files))
        previous = revision
    git("merge-base", "--is-ancestor", previous, "HEAD")
    for path in outputs:
        require(git("show", f"HEAD:{path}") == (ROOT / path).read_bytes(), path)
    return result


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
