# Reproduce the four-update study

## Verify the archived results without a GPU

Run from the repository root at the results revision. These commands need
the Python standard library (3.11 or later) and the committed evidence.
Each scoring command compares its output with the existing files, including
the order of directions and the training draws. The second audit parses the
six lines of each report and maps raw A/B logits back to names independently.

```bash
set -euo pipefail
study=provenance/active_edit_20261217
pkg=experiments.relay_distillation
python3 -S -m "$pkg.active_edit_panel" prepare
for stage in replicate screen evaluate
do
    python3 -S -m "$pkg.active_edit_panel" "$stage"
    python3 -S -m "$pkg.active_edit_score" "$stage"
    python3 -S "$study/audit.py" "$stage" | cmp - "$study/$stage/audit.json"
done
python3 -S -m "$pkg.active_edit_score" fit
python3 -S "$study/fallback.py" | cmp - "$study/fallback.json"
python3 -S -m unittest discover -s tests -p 'test_active_edit*.py'
```

The panel verifier recomputes all 16 blocks from the defined action names,
checks the archived native identity and calibration, and rebuilds the exact
set of intact endpoints and paired directions. The fit verifier checks the
per-model samples, endpoint replay hashes, optimizer trace lengths, gain
ranges and counts. Recover each four-update tensor from
`fit/traces.json` with `traces[model][3]["gain"]` as FP32. Its axes are
layer, key/value, then positions 396, 398, 399 and 403.

Do not use the intervention records' `gold` field as the label of the
transfer. It refers to the original edit i. The target map is the initial
table with the **editing** donor's default on j. Each direction CSV uses the
minimum signed margin over the two answer orders of the donor for whom
reverting i or writing j changes the required action.

## Repeat the native runs

Use the original CUDA environment and pinned local inputs from
[the preceding experiment](../edit_learning_20261212/REPLAY.md). Gemma 2
9B IT snapshot `11c9b309abf73637e4b6f9a3fa1e92e615547819`, PyTorch
2.13.0+cu132, Transformers 4.57.1. The endpoint loader checks the paired
training and evaluation artifacts as well as the checkpoint identity.
The reader is frozen and all relay offsets are zero. No new reports are
generated. The ledger, trained gains and outputs are in different commits
so each native stage can use the exact earlier state of the repository.

Set `checkpoint`, `training`, `evaluation` and a new absolute `output` directory
outside the checkout. For each stage below use a **clean** checkout of the
commit in the matching `runtime.json` field `seal`. Record these IDs from
the results revision first. To reproduce the original artifact bytes keep
the same compression runtime.

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
study=provenance/active_edit_20261217
pkg=experiments.relay_distillation
common=(--checkpoint "$checkpoint" --training "$training" --evaluation "$evaluation")
qualify_block() {
    local block="$1"
    python -u -m "$pkg.word_transfer_native" qualify "${common[@]}" \
      --candidates "$study/$block/candidates.json" --protocol "$study/PROTOCOL.md" \
      --out "$output/$block/qualification" --seal "$(git rev-parse HEAD)"
}
run_transfer_stage() {
    local stage="$1"
    python -u -m "$pkg.active_edit_native" "$stage" "${common[@]}" \
      --out "$output/$stage" --seal "$(git rev-parse HEAD)"
}
```

Apply the following sequence. Before advancing, compare the emitted
`records.jsonl.gz` (or `traces.json` for the fit), `closed.json` and
`runtime.json` with their counterparts in the results revision. Subsequent
stages read the sealed copies of earlier outputs from Git. If they differ,
retain the new run separately and investigate the difference.

| Order | Seal recorded in | Call |
| --- | --- | --- |
| 1 | rep1/qualification/runtime.json | `for b in rep{1..4}; do qualify_block "$b"; done` |
| 2 | replicate/runtime.json | `run_transfer_stage replicate` |
| 3 | pool1/qualification/runtime.json | `for b in pool{1..6}; do qualify_block "$b"; done` |
| 4 | screen/runtime.json | `run_transfer_stage screen` |
| 5 | fit/runtime.json | `run_transfer_stage fit` |
| 6 | test1/qualification/runtime.json | `for b in test{1..6}; do qualify_block "$b"; done` |
| 7 | evaluate/runtime.json | `run_transfer_stage evaluate` |

The per-donor qualification files and per-fit scratch traces contain the same
data as the compressed records and aggregate traces. The archives retain
the combined data. Replay checks consume extra inference outside the scored
examples. The original qualification holdout remains closed.

## Inspect individual choices and comparisons

After the offline checks above, export a table or a model of interest. The
choice export includes the actual names shown as A and B, the editing donor's
default, the initial and required actions, the selected action or tie, and the
signed logit margin (positive for the correct action). Without a filter it
prints every judgment in the stage.

```bash
python3 -S "$study/choices.py" replicate --table word-transfer-bags-06
python3 -S "$study/choices.py" replicate --arm layerwise_4 --errors-only | cmp - "$study/replicate/errors.csv"
python3 -S "$study/choices.py" evaluate --arm layerwise_4 --errors-only | cmp - "$study/evaluate/archived-errors.csv"
python3 -S "$study/choices.py" evaluate --arm north_121701_active --errors-only
python3 -S "$study/draws.py" | cmp - "$study/draws.csv"
python3 -S "$study/budget.py" | cmp - "$study/budget.json"
```

The paired draw CSV gives all 36 fits. The two loss fields refer to the
forward passes **before** the first and fourth updates. The held-out
decisions use the weights **after** the fourth update. To regenerate the
figures use a Python environment with Matplotlib (rendered with 3.10.6).

```bash
python "$study/plot.py" replication "$output/replication.png"
python "$study/plot.py" selection "$output/selection.png"
```
