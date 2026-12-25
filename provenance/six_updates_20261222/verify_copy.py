"""Audit the signed-zero interruption, reproduction and unchanged partial screen."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FAIL = HERE / "copy-failure"
GAIN_STAGES = ("screen", "first", "look1", "spend", "finish", "evaluate")


def require(ok, label):
    if not ok:
        raise ValueError(f"Recovery check failed at {label}")


def read(path):
    return json.loads(path.read_bytes())


def hash_file(path):
    return sha256(path.read_bytes()).hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def check_screen():
    partial = read(FAIL / "runtime.json")
    current = read(HERE / "screen/runtime.json")
    interrupted = partial.pop("seal")
    retry = current.pop("seal")
    diagnostic = read(FAIL / "diagnosis.json")
    require(current == partial, "frozen screen inputs")
    git("merge-base", "--is-ancestor", interrupted, diagnostic["seal"])
    git("merge-base", "--is-ancestor", diagnostic["seal"], retry)
    for seal in (interrupted, diagnostic["seal"], retry):
        require(not git("ls-tree", "-r", seal, "--", str((HERE / "selection.json").relative_to(ROOT))),
                "premature draw")
    for path in (HERE / "inspect_copy.py", HERE / "PROTOCOL.md"):
        require(git("rev-parse", f"{diagnostic['seal']}:{path.relative_to(ROOT)}") == git("hash-object", str(path)),
                path.name)
    require(diagnostic["protocol_sha256"] == current["protocol_sha256"] and
            diagnostic["archive_control_sha256"] == current["archive_control_sha256"] and
            diagnostic["updates"] == diagnostic["transfer_judgments"] == 0, "diagnostic scope")
    raw = gzip.decompress((FAIL / "journals.jsonl.gz").read_bytes())
    original = read(FAIL / "interruption.json")
    require(sha256(raw).hexdigest() == original["raw_journals_sha256"], "old journals")
    frozen = gzip.decompress((HERE / "screen/records.jsonl.gz").read_bytes()).splitlines()
    n = 0
    for line in raw.splitlines(keepends=True):
        count = len(json.loads(line))
        require(b"[" + b",".join(frozen[n:n+count]) + b"]\n" == line, "donor bytes")
        n += count
    require(len(raw.splitlines()) == original["completed_journals"] == 93
            and n == original["donor_records"] == 720 and len(frozen) == 812, "screen counts")
    diffs = []
    for pos, probe in enumerate(diagnostic["results"]):
        row = json.loads(frozen[n+pos])
        require((probe["id"], probe["origin"], probe["destination"]) ==
                (row["id"], row["recipient_op"], row["source_op"]), "donor order")
        require(row["cells"]["copy"]["state_sha256"] == probe["direct"], "retry splice")
        if probe["computed"] != probe["direct"]:
            diffs.append((pos, probe["differences"]))
    require(len(diffs) == 1 and diffs[0][0] == 9 and len(diffs[0][1]) == 1, "difference count")
    r = diffs[0][1][0]
    require(r["computed_bits"] == 0 and r["direct_bits"] == 32768, "signed zero")
    return dict(preserved_journals=93, preserved_donors=n, direct_splices=len(diagnostic["results"]),
                differing_elements_before=1, differing_elements_after=0)


def verify(through):
    result = check_screen()
    files = None
    for stage in GAIN_STAGES[:GAIN_STAGES.index(through)+1]:
        record = read(HERE / stage / "unit_copy.json")
        rev = read(HERE / stage / "runtime.json")["seal"]
        require(record["seal"] == rev and record["stage"] == stage, "stage binding")
        require(record["sources"] == (files or record["sources"]) and len(record["sources"]) == 5,
                "changed correction")
        files = record["sources"]
        require({Path(p).name for p in files} ==
                {"COPY.md", "unit_copy.py", "edit_learning_native.py", "allocation_native.py", "six_native.py"},
                "source inventory")
        for path, digest in files.items():
            require(hash_file(ROOT / path) == digest and
                    git("rev-parse", f"{rev}:{path}") == git("hash-object", path), path)
    return dict(**result, through=through, files=files)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--through", choices=GAIN_STAGES, default="evaluate")
    print(json.dumps(verify(cli.parse_args().through), indent=2))
