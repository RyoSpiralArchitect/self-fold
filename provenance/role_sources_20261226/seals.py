"""Confirm protocol, stage order and receipt ancestry in a checkout with the input commits."""

import json
from pathlib import Path
import subprocess

from experiments.relay_distillation import role_sources_panel as p, role_sources_receipts as r

ROOT = p.ROOT
D = p.HERE.relative_to(ROOT)
X = Path("experiments/relay_distillation")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def pinned(seal, paths):
    for path in paths:
        name = path.relative_to(ROOT) if path.is_absolute() else path
        if git("rev-parse", f"{seal}:{name}") != git("hash-object", name):
            raise ValueError(f"{name} changed since {seal}")


def main():
    before = p.BASE
    inputs = [p.PROTOCOL, X/"role_sources_panel.py",
              *(D / b / "candidates.json" for b in p.BLOCKS)]
    for stage in ("qualify", "write", "read", "move"):
        folder = D / stage
        manifest = (D / p.BLOCKS[0] / "qualification" if stage == "qualify" else folder) / "runtime.json"
        seal = json.loads((ROOT / manifest).read_text())["seal"]
        if stage == "qualify":
            p.require(r.QUALIFY_SEAL == seal, "Wrong first input revision")
            code = [X / "word_transfer_native.py"]
        else:
            code = [X / ("role_sources_" + k + ".py") for k in ("native", "receipts")]
            if stage != "write":
                code.extend(X / ("role_sources_" + k + ".py") for k in ("views", "routes", "read"))
            if stage == "move":
                code.extend((X / "role_sources_move.py", X / "role_sources_cross.py",
                             Path("provenance/six_updates_20261222/unit_copy.py"),
                             Path("provenance/edit_learning_20261212/fit/traces.json")))
        git("merge-base", "--is-ancestor", before, seal)
        clock = (p.HERE / "clocks" / (stage + ".txt")).read_text().splitlines()
        p.require(clock[0].split()[1:] == [stage, seal] and clock[-1].split()[1:] == [stage, "complete"],
                  "Stage log disagrees with revision")
        pinned(seal, inputs + code)
        before = seal
        if stage == "qualify":
            for bank in p.BLOCKS:
                inputs.append(D / bank / "qualified.json")
                inputs.extend((p.HERE / bank / "qualification").glob("*"))
        else:
            inputs.extend(path for path in (ROOT / folder).iterdir() if path.is_file())
        print(stage, seal)
    git("merge-base", "--is-ancestor", before, "HEAD")
    pinned("HEAD", inputs)


if __name__ == "__main__":
    main()
