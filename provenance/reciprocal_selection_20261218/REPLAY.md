# Reproducing the reciprocal selection comparison

Read the [fixed protocol](PROTOCOL.md) and [diagnostic definitions](PAIR_DIAGNOSTICS.md).
Run from the root of a full checkout containing the linked archives. The prior
comparison is preserved at `14d5548`. The independent challenge stays closed.

## Replay the archive without a model

Use Python 3.11 or later with the standard library. The preparation, selection and
scoring commands test equality with the stored files, refusing to replace different
values. The final provenance check needs the original Git history.

```bash
set -euo pipefail
study=provenance/reciprocal_selection_20261218
pkg=experiments.relay_distillation
archive=provenance.reciprocal_selection_20261218
python3 -S -m "$pkg.reciprocal_selection_panel" prepare
for stage in screen fit evaluate
do
    if [ "$stage" != fit ]; then
        python3 -S -m "$pkg.reciprocal_selection_panel" "$stage" >/dev/null
    fi
    python3 -S -m "$pkg.reciprocal_selection_score" "$stage" | cut -c1-160
    python3 -S -m "$archive.audit" "$stage" | cmp - "$study/$stage/audit.json"
done
python3 -S -m "$archive.acquisition"
python3 -S -m "$archive.summaries"
python3 -S -m "$archive.followup"
python3 -S -m "$archive.double_priority"
python3 -S -m "$archive.overlap" screen
python3 -S -m "$archive.overlap" evaluate
python3 -S -m unittest discover -s tests -p 'test_reciprocal_selection*.py'
python3 -S "$study/seals.py"
```

[The independent verifier](audit.py) parses the report strings, hashes each
physical question and recovers the actions from A/B logits. It constructs the
eligible ordered pairs, draws training examples separately within each kind,
recovers the initial loss from intact answers and copy logits, and reconstructs
the main decisions using exact table fractions. It obtains the prior failures
from the older complete scores and checks both reference arms against the earlier
raw records. The training replay does not repeat gradient descent.

Filter `block != recurrence` in [the direction export](evaluate/directions.csv)
for the primary panel. A row is one fit on one direction for both donors, with
counts of the four restoration choices, four destination choices and eight
choices elsewhere. `from` is the old edit i. The separate j edit donates the
four cache positions, so its native field is `source_op`. The raw transfer
judgments retain the original i task's `gold` field. For the required edited
table use the editing donor's default at j and the initial action everywhere
else. Resolve ties as errors. A pair can pass only if both i → j and j → i
independently score 16/16.

[The overlap check](overlap.py) reads the physical actions to determine whether
a flagged direction at copy kept the original destination value. It also checks
that all models with identical sets of 12 training directions produced exactly
the same cached-state hashes, logits and choices during evaluation. In
[by_replacement.csv](by_replacement.csv), each difference is the first method
minus the second, averaged over the draws with the same number of substitutions.
Smaller is better for both loss counts. The table mean is a fraction.

## Native sequence

The new runner reuses the [previous learner](../../experiments/relay_distillation/edit_learning_native.py).
The local CUDA inputs are the [same as for the prior experiment](../donor_selection_20261217/REPLAY.md).
Use the archived Gemma 2 9B IT snapshot
`11c9b309abf73637e4b6f9a3fa1e92e615547819`, the paired writer training and
evaluation archives and the pinned model environment. Set `checkpoint`,
`training`, `evaluation` and an unused absolute `output` outside the checkout.
The loader checks the host identity, token positions and calibration outputs.

Read the five seal IDs in the **completed** archive before starting the sequence.
For each step use a clean checkout of that specific revision, with previous stages
already committed. Compare your newly measured outputs to the archived bytes
before continuing. Keep any mismatches or interrupted work separate.

```bash
set -euo pipefail
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
pkg=experiments.relay_distillation
study=provenance/reciprocal_selection_20261218
common=(--checkpoint "$checkpoint" --training "$training" --evaluation "$evaluation")
qualify_reciprocal_block() {
    local block="$1"
    python -u -m "$pkg.word_transfer_native" qualify "${common[@]}" \
      --candidates "$study/$block/candidates.json" --protocol "$study/PROTOCOL.md" \
      --out "$output/$block/qualification" --seal "$(git rev-parse HEAD)"
}
run_reciprocal_stage() {
    local stage="$1"
    python -u -m "$pkg.reciprocal_selection_native" "$stage" "${common[@]}" \
      --out "$output/$stage" --seal "$(git rev-parse HEAD)"
}
```

| Step | File containing `seal` under this directory | Command in Bash |
| --- | --- | --- |
| 1 | fir1/qualification/runtime.json | `for b in fir{1..5} yew{1..5} bay{1..5}; do qualify_reciprocal_block "$b"; done` |
| 2 | screen/runtime.json | `run_reciprocal_stage screen` |
| 3 | fit/runtime.json | `run_reciprocal_stage fit` |
| 4 | lake1/qualification/runtime.json | `for b in lake{1..6} hill{1..6}; do qualify_reciprocal_block "$b"; done` |
| 5 | evaluate/runtime.json | `run_reciprocal_stage evaluate` |

The per-case, per-pair and per-fit scratch journals are redundant copies of the
recorded aggregate. The progress logs have wall-clock dependent loading speeds.
A different compression runtime may also change gzip bytes. Use the same
host to check exact native parity. To extract the evaluated gains, read
`traces[arm][3]["gain"]` from [the fit archive](fit/traces.json) as FP32 with
shape (42, 2, 4) in layer, key/value, position order. Losses are measured
before their recorded update and gains after it.

## Figures

Use [plot.py](plot.py) with Matplotlib 3.10.6 and a noninteractive backend.
The exposure figure uses the 24 draws per method in [acquisition.csv](acquisition.csv).
The comparison figure reads the eight paired differences per acquisition pool
and their means in [the scored archive](evaluate/result.json). It reverses the
sign of the loss contrast so that rightward movement means improvement in all
three panels. Write to a new directory to keep the archived images intact.

```bash
figures="$(mktemp -d)"
python "$study/plot.py" exposure "$figures/exposure.png"
python "$study/plot.py" results "$figures/results.png"
```

[disagreements.csv](disagreements.csv) counts cases where exactly one method
completed a transfer, partitioned by [the losing method's error](PAIR_DIAGNOSTICS.md).
Each pool uses eight paired draws. Cells with no disagreements are omitted.
`gain` counts directions won by the first method and `loss` by the second.
Sum `net` within a contrast and pool and divide once by eight to recover the
reported mean change. These counts repeat directions across draws.

The acquisition replay also counts [prefix query costs](screen/prefix_costs.csv)
for each fixed seed in order. `queries` counts all 16 judgments of a visited
direction from a cold start. `uncached` charges a direction only once per
method and pool, in ascending seed order. The actual run measured every copy
direction. This calculation changes no selected examples or model outputs.

## Exploratory checks after the primary comparison

- [followup.py](followup.py) recovers the missed choices from the donor reports
  and raw answers on each [newly damaged row](lost_choices.csv). Each entry in
  [protected.csv](protected.csv) is a direction and one row outside the destination
  with perfect retention at copy. `min_gap` is the minimum absolute A/B logit gap
  of that row over both donors and both presentations. [by_row.csv](by_row.csv)
  counts both repeated and distinct losses and uses one vote per direction for
  the median gap.
- [double_priority.py](double_priority.py) reads only the acquisition selections
  and their signals to reconstruct the random base and [propose two constrained
  variations](screen/proposed_draws.csv). The example IDs denote the direction
  from the smaller to the larger row index. Each includes its reverse. Neither
  new policy was trained. These rows have no performance scores.
