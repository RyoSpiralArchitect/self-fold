# Reproducing the donor-selection comparison

The [protocol](PROTOCOL.md) fixes the panels, acquisition, fitting and scoring.
The [contrast note](CONTRASTS.md) explains the quota controls. All commands below
start in the repository root. Reconstruct the recorded results before attempting
a new native run. The independent challenge is separate and stays closed.

## Local verification without a model

Use Python 3.11 or later with the standard library, a complete copy of the
committed study, and its earlier linked archives. The panel and score commands
compare existing files byte for byte and refuse to replace different results.
The last check requires the local Git history with the original stage commits.

```bash
set -euo pipefail
study=provenance/donor_selection_20261217
pkg=experiments.relay_distillation
archive=provenance.donor_selection_20261217
python3 -S -m "$pkg.donor_selection_panel" prepare
for stage in screen fit evaluate
do
    if [ "$stage" != fit ]; then
        python3 -S -m "$pkg.donor_selection_panel" "$stage"
    fi
    python3 -S -m "$pkg.donor_selection_score" "$stage"
    python3 -S -m "$archive.audit" "$stage" | cmp - "$study/$stage/audit.json"
    if [ "$stage" != fit ]; then
        python3 -S -m "$archive.summaries" "$stage"
        python3 -S -m "$archive.directions" "$stage" | cmp - "$study/$stage/movements.csv"
        python3 -S -m "$archive.screen_cost" "$stage" | cmp - "$study/$stage/early.json"
    fi
done
python3 -S -m "$archive.donors"
python3 -S -m "$archive.retention"
python3 -S -m unittest discover -s tests -p 'test_donor_selection*.py'
python3 -S "$study/seals.py"
```

[The independent audit](audit.py) parses the report lines and recovers physical
actions from the displayed A/B options and raw logits. It recovers direction
eligibility, selection, the initial training loss for each draw, paired counts
and both decision rules. Its training check uses the sign of each correct intact
j choice together with the copy logits. These give the objective **before** the
first update. The fourth loss in the trace is also measured before its update,
while the evaluated parameters are from **after** it.

For each transfer, the raw field `gold` refers to the unmodified recipient
edit at i. For scoring use the action at j from the editing donor's default
and the other three actions from the original four rows. A tie is an error.
In `directions.csv` the column `from` is the old edit i. The intervention borrows four cached
positions from the separate edit at j, so its native field `source_op` is
the movement destination. Filter `block != boards` to reproduce the new panel.

In the shorter `movements.csv` each line is one movement, with both opposed defaults
and the actual two-order choices on the destination at copy. Among stable
collapses, `kept` means both selected the pre-edit destination value and `opposite`
means both selected its alternative. The acquisition file counts selection across
seeds. The evaluation file gives the fraction of eight draws with 16/16 correct
for each pool and method.

The [post-hoc retention check](retention.py) reconstructs the non-target decisions
from the archived logits. It restricts the risk set to directions where all 12
non-target answers were correct at copy. Each line in [damaged.csv](damaged.csv)
is one affected row in one fit and direction. The final three fields count choices
of the editing donor's default, choices of that donor's alternative and ties among
the four previously correct judgments on that row. The [row summary](protected.csv)
counts distinct directions per row separately from occurrences. A row's margin
is the smallest absolute A/B logit difference across its four copy judgments.
The medians weight each direction only once, grouping by whether that method
ever damaged the row. A minimum shared with another row counts for both rows.

[Allocation](allocation.csv) gives training slots summed across draws and mean
complete transfers for all twelve movement types. [Cases](cases.csv) reports
integer counts on the examples in [the panel note](PANEL.md) and on the older
boards table. The `protected` field counts fits in which all three non-target
rows pass on both donors and both answer orders.

## Native sequence

Use the same [local inputs and CUDA environment](../active_edit_20261217/REPLAY.md)
as the preceding work, including Gemma 2 9B IT snapshot
`11c9b309abf73637e4b6f9a3fa1e92e615547819`, PyTorch 2.13.0+cu132,
Transformers 4.57.1 and the archived paired training and evaluation inputs.
The loader checks file hashes, the frozen host and the calibration judgment.
Set `checkpoint`, `training`, `evaluation` and an unused absolute `output` outside
the checkout. Run each step in a **clean checkout** of the matching commit
recorded in `runtime.json` under `seal`. Obtain those IDs from the final results
revision first. Use the same Python compression runtime for byte comparisons.

```bash
set -euo pipefail
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
study=provenance/donor_selection_20261217
pkg=experiments.relay_distillation
common=(--checkpoint "$checkpoint" --training "$training" --evaluation "$evaluation")
qualify_donor_block() {
    local block="$1"
    python -u -m "$pkg.word_transfer_native" qualify "${common[@]}" \
      --candidates "$study/$block/candidates.json" --protocol "$study/PROTOCOL.md" \
      --out "$output/$block/qualification" --seal "$(git rev-parse HEAD)"
}
run_donor_stage() {
    local stage="$1"
    python -u -m "$pkg.active_edit_native" "$stage" --study donor "${common[@]}" \
      --out "$output/$stage" --seal "$(git rev-parse HEAD)"
}
```

| Order | Seal in | Command |
| --- | --- | --- |
| 1 | ash1/qualification/runtime.json | `for b in ash{1..5} elm{1..5} oak{1..5}; do qualify_donor_block "$b"; done` |
| 2 | screen/runtime.json | `run_donor_stage screen` |
| 3 | fit/runtime.json | `run_donor_stage fit` |
| 4 | east1/qualification/runtime.json | `for b in east{1..6} west{1..6}; do qualify_donor_block "$b"; done` |
| 5 | evaluate/runtime.json | `run_donor_stage evaluate` |

Between stages verify the generated closures, runtime records, replays and raw
outputs or training traces against the archived bytes before using the next
checkout. Later stages consume the committed data from earlier ones. Keep
different outcomes separately. Do not mix a changed qualification or selection
with an archived fit. The per-report, per-pair and per-fit scratch files are
redundant with the combined archives. The human-readable progress logs include
wall-clock dependent loading speeds and are excluded from equality checks.

To recover an evaluated tensor use `traces[model][3]["gain"]` from
[fit/traces.json](fit/traces.json) as FP32 with dimensions (42, 2, 4) in
layer, key/value, position order. The positions are 396, 398, 399 and 403.
The full model stayed frozen. Each arm started at gain 1. No learned comparator
was initialized from the historical reference.


## Figures

To regenerate the static figures, use a Python environment with Matplotlib
(original rendering with 3.10.6). The acquisition plot takes its category
counts from the movement export and verifies that the two directions of each
pair used the same tables.

```bash
study=provenance/donor_selection_20261217
python "$study/plot.py" reversal "$output/reversal.png"
python "$study/plot.py" paired "$output/paired.png"
```
