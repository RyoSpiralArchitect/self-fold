# Replaying the stable reverse study

Run at repository root in a complete checkout with its Git history. The
[previous study](../double_selection_20261218/NEXT.md) ends at `c599cfc`.
The [protocol](PROTOCOL.md), candidate bank, learner entry point and primary
scoring code were locked at `ffbde42`. Two old failures are measured separately at the end. Only fresh tables enter the comparisons.

## Reconstruct the results without a model

Use Python 3.11 or newer. These standard-library commands compare existing
data byte for byte and refuse to replace different records by default. No gradient steps
are repeated. The provenance check requires the original unsquashed commits.

```bash
set -euo pipefail
study=provenance/reverse_selection_20261219
pkg=experiments.relay_distillation
archive=provenance.reverse_selection_20261219
python3 -S -m "$pkg.reverse_selection_panel" prepare
for stage in screen fit evaluate
do
    if [ "$stage" != fit ]; then
        python3 -S -m "$pkg.reverse_selection_panel" "$stage" >/dev/null
        python3 -S -m "$archive.coverage" "$stage"
    fi
    python3 -S -m "$pkg.reverse_selection_score" "$stage" | cut -c1-160
    python3 -S -m "$archive.audit" "$stage" | cmp - "$study/$stage/audit.json"
done
python3 -S -m "$archive.acquisition"
python3 -S -m "$archive.substitutions"
python3 -S -m "$archive.availability"
python3 -S -m "$archive.summaries"
python3 -S -m "$archive.followup"
python3 -S -m "$archive.protection"
python3 -S -m "$archive.breakdown"
python3 -S -m "$archive.known"
python3 -S -m "$archive.relations"
python3 -S -m "$archive.onset"
python3 -S -m "$archive.exceptions"
python3 -S -m "$archive.priority_check"
python3 -S -m "$archive.precheck"
python3 -S -m unittest discover -s tests -p 'test_reverse_selection*.py'
python3 -S "$study/seals.py"
```

[The independent verifier](audit.py) parses the two policies from their literal
English reports. It reconstructs actions from both A/B logits at each row, checks
the prompt hashes, derives eligible ordered pairs and repeats the nested draws
using the literal action pairs and table IDs. It checks slot order, flags,
every fitted list, first-step loss, classifications of all tested directions,
both directions per pair, retention, actual substitutions, exact table weighting
and the two decisions in each pool. Identical sets of training examples must yield
identical histories and identical native outputs under different labels.

### Checking the same loss table across platforms

The default replay matches the archived [auxiliary loss table](screen/substitution_loss.csv)
byte for byte on macOS with Python 3.12.6. On Linux with Python 3.14.4, nine loss
or slope cells out of 320 differed by one adjacent floating-point value. These
are summaries of the initial logistic loss and slope, computed with `exp` and
`log1p`. They are calculated after sample selection.

For a cross-platform check, replace just the availability command above with
`python3 -S -m provenance.reverse_selection_20261219.availability --portable`.
This mode checks the archived file's SHA-256, preserves its bytes and prints
each difference. It requires the same rows, ordering, identifiers and counts.
Only finite loss and slope values at most one representable step apart pass.
The selection, model output, scores and retention checks are unchanged.

## Reading the records

- [screen_coverage.csv](screen_coverage.csv) and [evaluate_coverage.csv](evaluate_coverage.csv)
  include every offered endpoint. A table can qualify under both clause orders.
  The rows marked `all` count each table once.
- [selection.json](selection.json) contains the permissible signals, ordered slots
  and sorted 12-direction fit inputs. [The slot ledger](screen/slots.csv) records
  which source pair was substituted and whether its two directions were flagged.
  [substitutions.csv](substitutions.csv) lists only changes from Either to Reverse.
  Each entry gives the flagged direction and the observed reverse outcomes. The four digits in a layout
  are action indices in OFF/OFF, OFF/ON, ON/OFF, ON/ON order. Equal digits at
  the two endpoints mean the same donor must switch actions in both directions.
- [available.csv](screen/available.csv) shows how many candidates remain after
  successively matching clause and rows, flag direction, initial layout, current
  membership and the pattern of repeated tables and options. The first empty
  set determines the reason code. [substitution_loss.csv](screen/substitution_loss.csv)
  compares the 16 unweighted contributions for a direction at unit gains.
  For signed teacher margin s, loss is log(1 + exp(1 − s)) and slope is
  1/(1 + exp(s − 1)), its absolute derivative with respect to s. The slope
  does not measure a gradient with respect to the trainable gains. Neither
  quantity determines selection. These diagnostics were introduced during fitting.
- [acquisition.csv](acquisition.csv) reports actual per-draw exposure. A column
  `write_and_restore_k` counts writes to k, equal to restorations of k.
  [The query replay](acquisition.py) inspects compatible pairs in fixed order
  and short-circuits on sufficient evidence. `scan_choices` counts full 16-choice
  directions, charging a direction once per draw. Reverse inherits Either's queries.
  [query_counts.json](screen/query_counts.json) also reports the union over seeds
  if each method cached its own responses. These are logical costs. The native run screened all eligible directions once.
- In [directions.csv](evaluate/directions.csv) a row is one arm for one i → j
  direction with opposed donors. `from` is the old edit i. The separate j state
  supplies the changed positions. Native `source_op` thus denotes the desired
  destination and the raw question-level `gold` field still describes i. To score
  transfer use each editing donor's default at j and the initial action elsewhere.
  A tie fails. [draws.csv](draws.csv) contains whole-panel totals for each fit.
- [paired.csv](paired.csv) gives first method minus second. The fields
  `gain` and `loss` count directions completed by just the first or just the second.
  `changed` counts replaced unordered pairs. [sensitivity.csv](sensitivity.csv)
  gives both halves, the range after omitting one draw and the table mean range
  after omitting one action pair. Table means are fractions. In
  [by_replacement.csv](by_replacement.csv) the grouping is descriptive.
- [pairs.csv](pairs.csv) reports average pair counts with zero, one or both
  directions correct by the number of copy flags. [by_pair.csv](by_pair.csv)
  sums the results for each pair across fits, with `both` counting correct
  destination answers for both donors in a direction and `pair_full` counting
  two complete directions. [movements.csv](movements.csv) separates all row moves.
- [disagreements.csv](disagreements.csv) classifies sole winners by the loser's
  missed switch, stay, both donors, other rows only, or mixed error. For each
  comparison, sum net counts and divide by the number of draws once. Shared
  failures still count toward the separate retention risk.
- [followup.py](followup.py) checks errors on newly damaged rows from raw logits.
  [protected.csv](protected.csv) uses one entry per protected row and direction.
  Its minimum gap is across both donors and both presentations at copy.
  [by_row.csv](by_row.csv) separates repeated losses from distinct directions.
  Loss-only CSVs are omitted when there are no losses.
- [protection.csv](protection.csv) is an extra descriptive check specified during
  intake, before sample selection. Within each draw, `wins_both` requires Reverse to
  beat each control in complete directions and equal-table mean. `wins_no_new`
  also requires zero newly lost directions versus copy. `wins_all_kept` requires
  perfect protection of every non-target row. The columns for losses split the
  at-risk directions into losses unique to Reverse, unique to the control, and
  common to both methods. This check does not change the primary decisions.

## Descriptive follow-up

[breakdown.py](breakdown.py) separates transfers by their status before training. In
[by_side.csv](by_side.csv) all counts except `directions` and `fits` are totals
over fits. A flag is assigned by copy on the test direction. If there is exactly
one flag in a pair, the reverse is split by its original success or failure.
[lost_margins.csv](lost_margins.csv) records both presentations and donors for
each row that was ever lost, including rows that survived in some methods.
A positive gap favors the original action on that row.

[ceilings.csv](ceilings.csv) keeps the measured destination answers fixed.
It counts how many complete directions could result from repairing the new
retention losses alone and then from making every non-target row correct.
Neither is an evaluated model. [layout_coverage.csv](layout_coverage.csv)
counts candidates that match each evaluation pair on clause order, row pair
and the four initial action indices. The three method columns count training
slots with repeats, summed across draws.

[one_flag.csv](one_flag.csv) counts each one-flag pair once per model. The first
split uses whether the reverse was already complete at copy. `flag_switch`
requires both orders for the donor whose action must change. `both_full`
requires the whole 32 judgments.

[known.py](known.py) matches the old direction and both donor IDs against
[the previous archive](../double_selection_20261218/RESULTS.md). It checks
the four full copy cells and reports all outcomes for the two historical cases
in [known_summary.csv](known_summary.csv) and [known_draws.csv](known_draws.csv).
The four signed margins favor the initial answer on the protected row when
positive. Old and new labels refer to separate training draws.

## Retrospective error diagnostics

[The question and analysis order](RELATION_CHECK.md) are separate from the
[original plan](PROTOCOL.md). [relations.csv](relations.csv) compares checks
across donors and presentations. `unseen_loss` counts directions with a new
error in the other presentation among those protected at copy.
`unseen_caught` counts those also flagged in the inspected presentation.
[onset.csv](onset.csv) requires a clean copy check followed by a failed one.
[onset_by_direction.csv](onset_by_direction.csv) lists only directions with
an alert at either stage or an actual new loss. In these two files `fits`
counts evaluated direction and fit combinations.
[exception_search.csv](exception_search.csv) checks the rule across five
development archives. There, `fits` counts trained arms, while `fit_directions`
counts direction and fit combinations. [consistent_errors.csv](consistent_errors.csv)
records shared wrong answers in the absence of an alert. The separate
historical cases were excluded from the five-archive search.

## Training-only feasibility

[priority_check.py](priority_check.py) reads the acquisition outputs only.
It produces [a check on the original draws](screen/priority_check.csv)
and [prospective matched batches](screen/priority_matched.csv).
No model was run on these proposed weights. For each adjacent pair of
slots in the second file, the control swaps the two weighting vectors
separately for each direction. See [the proposal](NEXT.md).
After these proposed weights were fixed, [precheck.py](precheck.py) tested
their association with historical damage. [precheck.csv](precheck.csv)
retains fractional credits exactly. [precheck_rows.csv](precheck_rows.csv)
includes each distinct damaged direction and row. It lists a blank control
if there is no matched action menu.

## Optional figure

With Matplotlib 3.10.6, run `python "$study/plot.py" /path/to/figure.png`.
The dots are the observed eight paired draws per row. The last column changes
the sign of the difference in new retention losses, so positive always favors Reverse.
Means use all eight draws including overlaps. The thresholds use unrounded values.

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
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
pkg=experiments.relay_distillation
study=provenance/reverse_selection_20261219
common=(--checkpoint "$checkpoint" --training "$training" --evaluation "$evaluation")
qualify_reverse_block() {
    local block="$1"
    mkdir -p "$output/$block/qualification"
    python -u -m "$pkg.word_transfer_native" qualify "${common[@]}" \
      --candidates "$study/$block/candidates.json" --protocol "$study/PROTOCOL.md" \
      --out "$output/$block/qualification" --seal "$(git rev-parse HEAD)" \
      >"$output/$block/qualification/run.log" 2>&1
}
run_reverse_stage() {
    local stage="$1"
    mkdir -p "$output/$stage"
    python -u -m "$pkg.reverse_selection_native" "$stage" "${common[@]}" \
      --out "$output/$stage" --seal "$(git rev-parse HEAD)" >"$output/$stage/run.log" 2>&1
}
```

| Step | File containing `seal` under this directory | Command in Bash |
| --- | --- | --- |
| 1 | alder1/qualification/runtime.json | `for b in alder{1..5} spruce{1..5} willow{1..5}; do qualify_reverse_block "$b"; done` |
| 2 | screen/runtime.json | `run_reverse_stage screen` |
| 3 | fit/runtime.json | `run_reverse_stage fit` |
| 4 | coast1/qualification/runtime.json | `for b in coast{1..6} ridge{1..6}; do qualify_reverse_block "$b"; done` |
| 5 | evaluate/runtime.json | `run_reverse_stage evaluate` |

The per-case, per-pair and per-fit scratch journals are redundant copies of the
recorded aggregate. The progress logs have wall-clock dependent loading speeds.
A different compression runtime may also change gzip bytes. Use the same
host to check exact native parity. To extract the evaluated gains, read
`traces[arm][3]["gain"]` from [the fit archive](fit/traces.json) as FP32 with
shape (42, 2, 4) in layer, key/value, position order. Losses are measured
before their recorded update and gains after it.
