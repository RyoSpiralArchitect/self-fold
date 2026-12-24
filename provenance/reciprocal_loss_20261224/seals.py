"""Verify the chronology from the two continuations through fresh scoring and historical replay."""

import json
from hashlib import sha256
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STUDY = HERE.relative_to(ROOT)
START = "db25a90bf0bad6852a8802b2b4a9ff35e603febd"
FROZEN = "67ce4e1cd9243e59329b875596c237040c54ee92"
BANKS = {"qualify": tuple(f"{p}{i}" for p in ("cove", "reef") for i in range(1, 13))}
STAGES = ("uniform", "paired", "qualify", "cove", "reef", "legacy")
FITS = ("uniform", "paired")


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
    paths = [STUDY / "clocks" / (stage+".txt")]
    for path in folders(stage):
        extras = ["archive_control.json" if stage in BANKS else "replay.json"]
        extras.extend(["traces.json", "parts.jsonl.gz"] if stage in FITS else ["records.jsonl.gz"])
        paths.extend(path / name for name in ("runtime.json", "closed.json", "run.log", *extras))
    if stage in BANKS:
        paths.extend(STUDY / block / "qualified.json" for block in BANKS[stage])
    if stage not in BANKS:
        paths.append(STUDY / stage / "unit_copy.json")
    if stage == "paired":
        paths.append(STUDY / "optimizer-replay.json")
    if stage == "reef":
        for panel in ("cove", "reef"):
            paths.extend((STUDY / f"{panel}_results.json", STUDY / f"{panel}_moves.csv"))
        paths.append(STUDY / "primary.json")
    return paths


def inventory(commit):
    return {path: parts.split()[2] for line in git(
        "ls-tree", "-r", commit, "--", "experiments", "src", "scripts", "provenance", "tests").splitlines()
            for parts, path in [line.split("\t", 1)]}


def oid(file):
    # Use the repository's own Git object format and attributes for comparison.
    return git("hash-object", str(file))


def code(tree):
    return {name: h for name, h in tree.items() if name.endswith(".py")
            and not name.startswith(str(STUDY) + "/")}


def verify(through="legacy"):
    require(through in STAGES, through)
    prior = START
    must_exist = [STUDY / "PROTOCOL.md", STUDY / "selection.json", STUDY / "legacy_cases.json",
                  STUDY / "optimizer_replay.py", Path("tests/test_reciprocal_loss.py")] + [
        STUDY / b / "candidates.json" for b in BANKS["qualify"]]
    result, hashes = {}, {}
    initial_code = None
    frozen = FROZEN
    require(git("rev-parse", frozen + "^") == START, "starting checkout")
    require("tests/test_reciprocal_loss.py" in git("ls-tree", "-r", "--name-only", frozen, "--",
                                                        "tests/test_reciprocal_loss.py"), "tests")
    for i, stage in enumerate(STAGES):
        logs = [json.loads((ROOT / path / "runtime.json").read_bytes()) for path in folders(stage)]
        seals = {entry["seal"] for entry in logs}
        require(len(seals) == 1, stage)
        seal = seals.pop()
        require(prior != seal and git("rev-parse", "--verify", seal + "^{commit}") == seal, seal)
        git("merge-base", "--is-ancestor", prior, seal)
        prior = seal
        tree = inventory(seal)
        if stage == "legacy":
            must_exist.extend([STUDY / "historical.py", STUDY / "FIRST_ATTEMPT.md"])
            require(git("rev-parse", seal+"^") == "e7c3634607fe02cd4b4e37254f1d2500bee7fd58",
                    "closed fresh comparison before historical preflight repair")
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
    for name, initial in initial_code.items():
        if name.startswith("experiments/relay_distillation/reciprocal_loss_"):
            require(current[name] == initial == oid(name), name)
    fix = "provenance/six_updates_20261222/unit_copy.py"
    require(current[fix] == initial_code[fix] == oid(fix), "Splice identity")
    for path in must_exist:
        require(current.get(str(path)) == oid(path), path)
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through", choices=STAGES, default="legacy")
    print(json.dumps(verify(parser.parse_args().through), indent=2))
