# Reproducing the eight-update comparison

The inputs, decision and run code were committed at
`c18cc76ca8bad8b8c0db4bac3e7189bbf2469648` before the acquisition pool was
opened. [Protocol](PROTOCOL.md) · [Analysis notes](DIAGNOSTICS.md)

## Recompute from the archived answers

Use the repository root, Python 3.11 or later and Git. The first six
lines of each report contain the table and role information needed to
check the labels. The independent audit reads those lines and raw A/B
logits directly. The commands below use the original Git history for
the chronology check. If history has been squashed, omit `seals.py`.
The measurement checks still work without it. No model is loaded.

```bash
set -euo pipefail
export PYTHONPATH=src:scripts:. PYTHONDONTWRITEBYTECODE=1
pkg=experiments.relay_distillation
archive=provenance.eight_updates_20261222
study=provenance/eight_updates_20261222
python3 -S -m "$pkg.eight_panel" prepare
for stage in intake screen first inspect look1 spend finish test evaluate
do
    case "$stage" in
        intake|inspect|test) python3 -S -m "$pkg.eight_panel" "$stage" ;;
        evaluate) python3 -S -m "$pkg.eight_score" ;;
        *) python3 -S -m "$pkg.eight_evidence" "$stage" ;;
    esac
    python3 -S -m "$archive.audit" "$stage"
    case "$stage" in
        first|spend|finish) ;;
        *) python3 -S -m "$archive.tables" "$stage" ;;
    esac
done
for analysis in coverage signals inspection separation exposure_split depth address_exposure bounds forecast realizations noun_rates ledger choice_distance copy_drift
do
    python3 -S -m "$archive.$analysis"
done
python3 -S "$study/seals.py"
python3 -S -m unittest discover -s tests -p 'test_eight_updates*.py'
```

The standard-library tests skip the two optional tensor tests. With
PyTorch and the project dependencies installed, run
`python -m pytest -q tests/test_eight_updates*.py` to include those
tests. They check the scope of the exact copy operation and compare
the two segment schedules to an uninterrupted fit. For the archived
[optimizer replay](optimizer_replay.py), use the original CUDA build
and `python "$study/optimizer_replay.py" --device cuda`. It replays the
recorded gradients through uninterrupted Adam without a model call.
Other devices and optimizer kernels may give different rounding.
This verifies optimizer continuity, not the origin of the gradients.

The two figures require Matplotlib. The scripts check their arithmetic
against the exact results before plotting.

```bash
python "$study/plot.py" --out /path/to/summary.png
python "$study/plot_depth.py" --out /path/to/directions.png
```

## Reading the two edit targets

The raw transfer field `gold` grades the recipient edit at *i*.
For the moved edit, restore *i* from the donor's original table and
set *j* (`source_op`) to that donor's default. Reverse the display
mapping when the answer order changes. See the [worked example](../early_allocation_20261221/REPLAY.md#which-answer-is-correct-after-moving-an-edit).
In this evaluation 62,488 of 249,952 labels differ, counting copy and all fitted checkpoints.
To check the stored labels and every row of `directions.csv` from the A/B scores, run

```bash
PYTHONPATH=src:scripts:. python3 -S scripts/audit_transfer_labels.py provenance/eight_updates_20261222
```

## Evidence map

- The three split coverage tables retain failed endpoints and directions
  by clause. `clause_coverage.csv` pairs clause orders for each table
  and operation. A single physical table can contribute to both orders.
  `noun_coverage.csv` tracks modifier pairs shared with each Field noun
  in the original pools, sampled training slots and eligible inspection
  moves. These are ordered modifier pairs counted before scoring.
  [Field coverage](FIELD.md) explains why we also calculate the complete
  fraction per noun. In `noun_rates.csv`, `trained` and `inspected` mark
  whether either ordering of that modifier pair occurred in a training
  slot or eligible inspection move. `noun_means.csv` compares the weights
  given to individual directions, tables and nouns. No rule is reselected.
- `selection.json` binds the training batches to the raw screen.
  `exposure.csv` and `overlap.csv` identify shared examples across draws.
  `first`, `spend` and `finish` store consecutive segments. Each segment
  has all gradient, gain and moment arrays, the total budget, a digest of
  its initial state and a replay of the required intact answers.
- `look1/decision.json` commits the anonymous answer digest, flags, full
  rankings, fixed choices and the probability of every minimum in sixths.
  `signals.csv` and `inspection_rows.csv` decompose flags by reason and
  location. `separation.csv` and `inspection_support.csv` show which
  moves and omissions could distinguish the fits. `early_flags.json`
  adds a copy-relative count for diagnosis, outside selection.
- `result.json` contains exact rational scores, paired contrasts and the
  joint decision. `candidate_outcomes.csv` and `paired_scores.csv` give
  fit and policy scores by draw. The digits in policy names count steps
  on the deployed fit. For example, tie6 spends two other steps trying
  the two rejected fits. In `contrasts.csv` differences are left minus
  right, so a positive value under losses means **more** damage. The
  figure reverses this sign to show losses avoided. A win in one draw
  uses complete moves only. Every mean comparison uses all four criteria.
- `sensitivity.csv` omits one draw or eligible scoring noun. It reuses
  the same first-step minima throughout. `subgroups.csv` describes
  coverage by clause, layout and destination. `pair_exposure.csv`
  partitions moves by the occurrence of their row addresses in any
  training batch. The supplementary `address_exposure.csv` tracks the
  OFF/ON and ON/OFF reciprocal pair by exposure in the specific fit.
  Its step zero repeats the same copy across fits for bookkeeping.
  Counts add across partitions. Table averages need not.
- `directions.csv` counts correct answers by row for each direction
  and checkpoint. `changes.csv` compares each step with copy and the
  next checkpoint with its predecessor. In that file a loss uses the
  left checkpoint as baseline. The primary comparison and both loss
  columns in `fit_depth.csv` use untrained copy. `destination_depth.csv`
  summarizes these fits, including weighted totals under uniform ties.
  `reciprocal_depth.csv` joins the two directions of an edit pair within
  a single fit, table and clause. The labels set0, set1, set2 and set3
  correspond to OFF/OFF, OFF/ON, ON/OFF and ON/ON. In these files
  `minima` counts eight draws in expectation and `fixed` counts the
  eight fixed choices. A selected fit evaluated at step eight would cost
  ten updates including exploration. That diagnostic is outside the match.
- `bounds.json` evaluates all 6,561 deterministic assignments and reports
  individual ceilings by draw. `forecast.json` separates predictive
  comparisons from flags computed simultaneously with the outcome.
  `realizations.json` gives the spread of single draws under independent
  choice within the two strategies, conditional on these same triplets.
  `audit-results.json` records the independent replay. The nine rows
  of `stages.csv` record elapsed wall time and the revision at each
  native stage. `costs.csv` joins those times with the separate
  judgment counts. These are local records without external timestamping.

## Supplementary checks after scoring

The last two analyses in the loop reproduce [the retrospective checks](POSTHOC.md).
`choice_distance.py` groups the same 6,561 assignments by the number
of draws in which they depart from every minimum. The frequency control
is recomputed for each one. The closest case is a diagnostic selected
using the answers. Its score is ineligible for the primary comparison.

`copy_drift.py` reads the original evaluation records from the six
[earlier panels](../row_priority_20261220/CHOICE.md) and the three
allocation studies. It uses the original exclusions for known examples
and fixed comparison weights. It checks every loss identifier against
the corresponding archived result. The last row of `copy_drift.csv`
applies only to Brook step one in the current study. Do not include
that row in totals over the nine scoring panels.

## Reading the optimizer records

One gain applies to every head at a particular layer, key or value and
selected position. The splice is calculated in FP32 as
`incoming + (gain - 1) * (incoming - recipient)`. At unit gain this gives exactly the incoming slice. The
result is cast back to the original cache precision. The other positions
keep their recipient values.

Join the same fit key in `first/traces.json`, any matching entry in
`spend/traces.json` and the entry in `finish/traces.json`, in that order.
Each `loss_before` is measured on the training batch immediately **before**
its step. The stored gradient produced that step, and `gain`, `m` and
`v` are the resulting state. The last loss therefore describes step
seven, even though a step-eight checkpoint is available for scoring.
A decrease in the fitting loss does not guarantee a held-out improvement.

The [cost table](costs.csv) counts one binary judgment for each question
and answer order. A gradient-bearing judgment costs a different amount of
compute from an inference judgment. Calibration and endpoint replay verify
the runtime. Parity checks compare native and differentiable copy answers.
The elapsed seconds cover the nine native stages including process startup,
excluding source transfer, analysis and the separate optimizer check.

## Native collection

The offline commands do not call Gemma. A new measurement needs the local
snapshot and the original paired training and evaluation packages as in the
[earlier run](../row_priority_20261220/REPLAY.md). The [runner](../../experiments/relay_distillation/eight_native.py)
uses the same [signed-zero correction](../six_updates_20261222/unit_copy.py)
for measurement and differentiable training. A clean checkout must have
an empty destination for new records. Use a fresh output directory outside
the checkout. Keep a log per invocation, and seal the inputs and derived
records for each stage before launching the next stage. A replay on the
same nouns measures replication on known data. A new prospective comparison
requires an unused bank.

Run each qualification block in a fresh process. Acquisition uses
`cedar1`–`cedar5`, `birch1`–`birch5` and `pine1`–`pine5`.
Inspection uses `brook1`–`brook6` after the first steps. Scoring uses
`field1`–`field6` only after all fits and the optimizer replay.

```bash
python -m experiments.relay_distillation.word_transfer_native qualify \
  --checkpoint "$checkpoint" --training "$training" --evaluation "$evaluation" \
  --seal "$(git rev-parse HEAD)" --candidates "$study/$block/candidates.json" \
  --protocol "$study/PROTOCOL.md" --out "$output/$block/qualification"
```

The gain stages are `screen`, `first`, `look1`, `spend`, `finish` and
`evaluate`. Interleave them with qualification in the order shown above.

Use a fresh directory for each stage. The frozen runner can repeat
completed updates if you restart a partial training stage. Preserve any
interrupted run and reconcile its saved work before recovery. The directory
creation below stops a repeated invocation.

```bash
mkdir -p "${output:?}" && mkdir "$output/${stage:?}" || exit 1
python -m experiments.relay_distillation.eight_native "$stage" \
  --checkpoint "$checkpoint" --training "$training" --evaluation "$evaluation" \
  --seal "$(git rev-parse HEAD)" --out "$output/$stage"
```

Keep each clean invocation's run log, runtime and closed receipts, the
compressed records or optimizer traces, and the archive control or replay
manifest. Gain stages also require the `unit_copy.json` source manifest.
Recompute the corresponding offline step and verify its raw hashes before
committing the next inputs.

## Verification record

At `dca1c0f6d3d7e57c5a4414e59abb729d09d54c32` the commands in the first
block ran on macOS with Python 3.12.6 and on Linux with Python 3.14.4.
Both runs reproduced the saved choices, [decision](result.json), raw
logit audit, costs and supplementary counts. Each standard-library run
completed 19 tests and skipped the two optional tensor tests. The full
Linux checkout with the project dependencies and CUDA hidden from pytest
passed 668 tests and 58 subtests with no skips. This checks software and
reconstruction. We collected all live answers on a single RTX 5090. The independent [optimizer check](optimizer-replay.json)
replayed the stored gradients using CUDA at `db39c45`. No additional
training examples were processed.

The [stage ledger](costs.csv) has 33 native invocations across nine stages.
Its 481,864 judgments comprise 420,672 measurements, 36,864 training
judgments, 19,456 endpoint replays, 4,608 copy checks and 264 calibration
judgments. The nine measured intervals sum to 5,696 seconds.
