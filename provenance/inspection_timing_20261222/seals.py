"""Verify the chronology from the frozen panels through both inspection decisions and the final read."""

import json
from hashlib import sha256
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STUDY = HERE.relative_to(ROOT)
START = "b77d242eecf5cc35d90c5722acebf96f78bab2b9"
INTAKE = tuple(f"{p}{i}" for p in ("cedar", "birch") for i in range(1, 7))
BROOK = tuple(f"brook{i}" for i in range(1, 13))
FIELD = tuple(f"field{i}" for i in range(1, 13))
STAGES = ("intake", "screen", "first", "inspect", "look1", "second", "look2", "spend", "finish", "test", "evaluate")
BANKS = {"intake": INTAKE, "inspect": BROOK, "test": FIELD}
FITS = ("first", "second", "spend", "finish")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def require(ok, label):
    if not ok:
        raise ValueError(f"Trial chronology or bytes changed at {label}")


def folders(stage):
    if stage in BANKS:
        return [STUDY / block / "qualification" for block in BANKS[stage]]
    return [STUDY / stage]


def outputs(stage):
    paths = []
    for path in folders(stage):
        extras = ("archive_control.json" if stage in BANKS else "replay.json",
                  "traces.json" if stage in FITS else "records.jsonl.gz")
        paths.extend(path / name for name in ("runtime.json", "closed.json", "run.log", *extras))
    if stage in BANKS:
        paths.extend(STUDY / block / "qualified.json" for block in BANKS[stage])
    if stage not in BANKS:
        paths.append(STUDY / stage / "unit_copy.json")
    if stage == "finish":
        paths.append(STUDY / "optimizer-replay.json")
    if stage == "screen":
        paths.append(STUDY / "selection.json")
    if stage in ("look1", "look2"):
        paths.append(STUDY / stage / "decision.json")
    return paths


def inventory(commit):
    return {path: parts.split()[2] for line in git(
        "ls-tree", "-r", commit, "--", "experiments", "src", "scripts", "provenance").splitlines()
            for parts, path in [line.split("\t", 1)]}


def oid(file):
    # Use the repository's own Git object format and attributes for comparison.
    return git("hash-object", str(file))


def code(tree):
    return {name: h for name, h in tree.items() if name.endswith(".py")
            and not name.startswith(str(STUDY) + "/")}


def verify(through="evaluate"):
    require(through in STAGES, through)
    prior = START
    must_exist = [STUDY / "PROTOCOL.md"] + [STUDY / b / "candidates.json" for b in (*INTAKE, *BROOK, *FIELD)]
    result, hashes = {}, {}
    initial_code = None
    frozen = "875e39c9039abc64b729d6bfdf2ebb183d31f8af"
    require(git("rev-parse", frozen + "^") == START, "starting checkout")
    require("tests/test_inspection_timing.py" in git("ls-tree", "-r", "--name-only", frozen, "--",
                                                        "tests/test_inspection_timing.py"), "tests")
    for i, stage in enumerate(STAGES):
        logs = [json.loads((ROOT / path / "runtime.json").read_bytes()) for path in folders(stage)]
        seals = {entry["seal"] for entry in logs}
        require(len(seals) == 1, stage)
        seal = seals.pop()
        require(prior != seal and git("rev-parse", "--verify", seal + "^{commit}") == seal, seal)
        git("merge-base", "--is-ancestor", prior, seal)
        prior = seal
        tree = inventory(seal)
        if initial_code is None:
            require(seal == frozen, "initial protocol seal")
            initial_code = code(tree)
        require(code(tree) == initial_code, "runner and scorer identity")
        for entry in logs:
            require(entry["protocol_sha256"] == sha256((HERE / "PROTOCOL.md").read_bytes()).hexdigest(), stage)
            for path, digest in entry.get("input_sha256", {}).items():
                require(sha256((ROOT / path).read_bytes()).hexdigest() == digest, path)
                require(path in tree and oid(path) == tree[path], path)
        for path in must_exist:
            if path not in hashes:
                hashes[path] = oid(path)
            require(tree.get(str(path)) == hashes[path], path)
        for pending in STAGES[i:]:
            require(not any(str(p) in tree for p in outputs(pending)), f"future {pending} at {stage}")
        must_exist.extend(outputs(stage))
        result[stage] = dict(seal=seal, runs=len(logs), outputs=len(outputs(stage)))
        if stage == through:
            break
    git("merge-base", "--is-ancestor", prior, "HEAD")
    current = inventory("HEAD")
    # Later studies may add code. The run revisions must agree on every module.
    for key in ("timing_panel", "timing_choice", "timing_native", "timing_evidence", "timing_score",
                "allocation_panel", "allocation_choice", "allocation_native", "allocation_evidence", "allocation_score"):
        name = f"experiments/relay_distillation/{key}.py"
        require(current[name] == initial_code[name] == oid(name), name)
    fix = "provenance/six_updates_20261222/unit_copy.py"
    require(current[fix] == initial_code[fix] == oid(fix), "Splice identity")
    for path in must_exist:
        require(current.get(str(path)) == oid(path), path)
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through", choices=STAGES, default="evaluate")
    print(json.dumps(verify(parser.parse_args().through), indent=2))
