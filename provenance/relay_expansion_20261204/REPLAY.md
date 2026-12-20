# Replaying the expanded relay evaluation

The [raw archive](expanded-receipts.tgz) contains one `expansion/` directory. Each of the three routes has two display directories. One JSONL file holds the six initial or edited states, four row questions and two A/B orders for one assignment, rendering, donor and clause order. There are 48 judgments per file. The native A/B logits and the full-vocabulary greedy token ID support both scoring rules.

The 928,718-byte archive has SHA-256 `c8165b1f77fecc3748a97383f68d9a071fd30cf93a2c2202e0aeae84379765b5`. Its 768 raw forks contain 36,864 decisions. The same archive digest was verified on the inference host and after transfer.

The executor and its source revision, software versions, step-64 offsets, training artifact fingerprints and complete per-file manifest are under `expansion/package/`. The model notices are under `expansion/licenses/`. The route closure digests bind each raw fork. All paths in the manifest are relative to `expansion/`, and the manifest covers every other archived file.

From the repository root, extract into an empty directory and replay with the project dependencies installed.

```sh
stage=$(mktemp -d)
tar -xzf provenance/relay_expansion_20261204/expanded-receipts.tgz -C "$stage"
python3 - "$stage/expansion" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
manifest = json.loads((root / "package/manifest.json").read_bytes())
observed = {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}
if observed != set(manifest) | {"package/manifest.json"}:
    raise ValueError("Archive inventory differs")
for relative, expected in manifest.items():
    if hashlib.sha256((root / relative).read_bytes()).hexdigest() != expected:
        raise ValueError(f"Digest differs for {relative}")
PY
export PYTHONPATH=src:scripts:.
python3 -m experiments.relay_distillation.expanded_analysis "$stage/expansion" --out "$stage/replayed.json"
cmp "$stage/replayed.json" provenance/relay_expansion_20261204/result.json
```

Replaying the extracted archive reproduced [the saved analysis](result.json) byte for byte (SHA-256 `63a9d0152b152b2d81012e5100c513c2de44da3bc158a7a0165d90e28ac46f9f`).

### Cross-platform check

The exact comparison above passed on macOS with Python 3.12.6. On Linux with Python 3.14.4, two runs produced SHA-256 `9d2b2c627547465414e9c1aa1cb44e8962c73ae22d1ee4b6596de776fd5ee480`. A recursive comparison found exactly two differences, both in `menu_pairs.fitted.4.equal_stage_kl`. Each is one step between adjacent floating-point values.

| Route | Archived value | Linux replay |
| --- | ---: | ---: |
| Initial relay (`zero`) | 1.1448203553224372 | 1.144820355322437 |
| Step-64 relay (`trained`) | 0.6650694684790139 | 0.6650694684790138 |

The recorded counts, ties, paired outcomes and all other fields matched. The separate donor-contrast replay was byte-identical. If `cmp` reports a difference, inspect the complete diff with `diff -u provenance/relay_expansion_20261204/result.json "$stage/replayed.json"`. This observation only describes the two values shown here. It does not relax the comparison for other fields.

The earlier [CPU comparison archive](../relay_distillation_20261203/fitting/fitting-receipts.tgz) supplies the matched observations on the first four fitted tables. The training archive pins the weights and the 64-update lineage. [Original training evidence](../relay_distillation_20261203/training/REPLAY.md)
