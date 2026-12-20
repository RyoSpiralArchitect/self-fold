# Replaying the row-weight comparison

Run from the root of a complete SELF-FOLD checkout. The previous study
ends at `4cf6f19`. The [protocol](PROTOCOL.md), menus, learner and primary
scoring rule for this experiment were committed together at `7d41a72`.
Replaying the Git ancestry check needs the original unsquashed commits.

## Model-free replay

Python 3.11 or newer can check the experiment from the recorded answers.
These commands regenerate in memory or compare with the stored files.
A different file fails validation. No training or inference runs.

```bash
set -euo pipefail
pkg=experiments.relay_distillation
study=provenance/row_priority_20261220
archive=provenance.row_priority_20261220
python3 -S -m "$pkg.row_priority_panel" prepare
for stage in screen fit evaluate
do
    if [ "$stage" != fit ]; then
        python3 -S -m "$pkg.row_priority_panel" "$stage" >/dev/null
        python3 -S -m "$archive.coverage" "$stage"
    fi
    python3 -S -m "$pkg.row_priority_score" "$stage"
    python3 -S -m "$archive.audit" "$stage" | cmp - "$study/$stage/audit.json"
done
python3 -S -m "$archive.acquisition"
python3 -S -m "$archive.summaries"
python3 -S -m "$archive.protection"
python3 -S -m "$archive.examples"
python3 -S -m "$archive.quarter"
python3 -S -m "$archive.effects" fit
python3 -S -m "$archive.effects" evaluate
python3 -S -m "$archive.disjoint"
python3 -S -m "$archive.support" screen
python3 -S -m "$archive.support" evaluate
python3 -S -m "$archive.sensitivity"
python3 -S -m "$archive.relations"
python3 -S -m "$archive.choose_fit"
python3 -S -m "$archive.pool_control"
python3 -S -m "$archive.selection_audit"
python3 -S -m unittest discover -s tests -p 'test_row_priority*.py'
python3 -S "$study/seals.py"
```

The strict comparison of [inspection weights](quarter_weights.csv) can fail
across math libraries. In a Linux replay using Python 3.14.4, nine of 332
rows differed from the archive by one adjacent floating-point step in
`width` only. All inspection weights and [inspection outcomes](quarter.csv)
were identical. For a cross-platform check, replace just the quarter command
above with `python3 -S -m provenance.row_priority_20261220.quarter --portable`.
This mode checks the archived SHA-256, prints each width difference and
requires exact matches for all other columns, including the actual allocation.
Missing widths must remain missing. The default comparison remains byte-exact.

The optional tensor tests skip under `-S`. To include them, run
`PYTHONPATH=src:scripts:. python -m pytest -q tests/test_row_priority*.py`
with the project and Hugging Face test dependencies installed. These use
tiny CPU tensors without opening the real model. They check the archived
learner against uniform weights through all four updates and exercise the
grouped example order, objective and copy parity checks.

### Evidence and units

- Each block has `candidates.json`, five native files in `qualification/`
  and a complete `qualified.json` ledger. Each endpoint row represents
  16 decisions. [Training coverage](screen_coverage.csv) and
  [test coverage](evaluate_coverage.csv) count both clause orders. A table
  that qualifies under both appears once in its pool's all-clause count.
- [Selection](selection.json) stores every matched draw, its direction IDs
  and the four row weights in OFF/OFF, OFF/ON, ON/OFF, ON/ON order. For each
  adjacent pair of slots, Swap exchanges same-direction priority vectors.
  [Exposure](screen/exposure.csv) sums weights over both donors and both
  answer orders within each clause, layout, source, destination and row.
  [Per-direction weights](screen/weights.csv) include the initial mean
  unweighted loss for each row. [Per-draw values](screen/acquisition.csv)
  include the initial weighted objectives. [Support](screen/support.csv)
  counts overlap. A matched pair of slots contains two reciprocal pairs,
  each of which supplies two directions and both donors.
- An arm label contains a training pool, seed and weighting method. In
  [traces](fit/traces.json), losses and gradient norms precede each update.
  The gain tensor follows it. The final tensor is `traces[arm][3]["gain"]`
  with axes layer, key/value, selected position. Each update uses all
  12 directions. Neither the criterion nor the test results select a step.
- In the native donor records, `recipient_op` is the old row i and
  `source_op` is the new row j. The raw prompt's `gold` field still refers
  to i. Reconstruct the intended result from the report and j. A/B names
  must be mapped back according to the answer order before scoring.
  [Directions](evaluate/directions.csv) and [draws](draws.csv) describe
  the same measurements. A reciprocal success requires two independent
  16/16 outcomes. It does not involve applying the second edit to the
  output of the first.
- [Paired changes](paired.csv) and [averages](contrasts.csv) use left minus
  right. A negative change in losses favors the left method. Table
  differences use exact fractions on [0, 1]. [Test halves](halves.csv)
  repeat those contrasts on disjoint test menus. [Menu contributions](menu_deltas.csv)
  sum counts across the fitted draws. The table column sums within-table
  differences before division by the number of tables and draws.
- [Detection](detection.csv) uses the fitted answers to flag newly
  contradictory rows. [Forecasts](forecasts.csv) and [the protected-row
  ledger](protected_rows.csv) use only pre-update scores to predict row
  identity. The ledger contains every initially protected row, including
  rows that never fail. A blank matched control denotes no eligible peer.
  [Events](events.csv) lists new damage, false alarms and shared errors.
  [Signed margins](damage_margins.csv) align every newly damaged row
  to physical option zero. Files containing only exceptions are omitted if empty.
- [Movement support](screen/matching_support.csv) describes which structural
  matches could change weights. [Movement scores](movement_scores.csv)
  split new test transfers by the two rows. A seen move occurred in at least
  one of the 24 batches, possibly in only one pool. [Sensitivity](sensitivity.csv)
  drops one draw or a whole action menu at a time, keeping that deletion
  common to both methods. `joint` evaluates the four inequalities for the
  indicated subset. Neither exploratory split enters the primary decision.
- [Additional checks](DIAGNOSTICS.md) use the same responses.
  [Loss pressure](fit/pressure.csv) separates absolute margin derivatives
  from the observed gradient norm. [Gain distances](fit/distance.csv) are
  root mean squares over the 336 gains. [Changed choices](choice_changes.csv)
  include changes to or from a tie. [Inspection](inspection.csv) gives
  minimum-count choices before joining any [other-half scores](cross_scores.csv).
  Ties represent fractional expectations of selecting one fit.
  [Summary](cross_summary.csv) · [Inspection costs](inspection_budget.json)
- [The quarter-budget supplement](QUARTER_PLAN.md) was fixed at
  `1393f3e` during evaluation, before reading any held-out transfer
  results. [Inclusion probabilities](quarter_weights.csv) use the
  pre-update copy and panel membership. Matched controls additionally
  use layout. [The inspection comparison](quarter.csv) counts expected
  true and false alerts for one follow-up subset per panel shared by
  all fits. A fractional value is an expectation over selection.
- After the primary comparison, the [retrospective plan](RELATION_PLAN.md)
  was saved at `fbc0f88`. [The four-row test](relations.py) checks six
  archives. Its [counts](relation_counts.csv) partition the destination
  failures. [Misses](relation_misses.csv) list a direction and fit once
  even if the stored row also contributed to a method-specific count.
  [The fit selector](choose_fit.py) compares inspection on each original
  half in turn. [Triplets](fit_choices.csv) preserve the inspected fit
  order, counts, exact probabilities and other-half scores.
  [Averages](fit_choices_summary.csv) use the same triplets in all arms.
  In both files `d_` is the difference from a blind uniform choice.
- [Controls for pool choice](POOL_CHECK.md) were specified at `bdcc130`
  after seeing those triplet results. [Frequencies](pool_frequency.csv)
  include partial selections on ties. In [the comparisons](pool_control.csv),
  `fixed_mix` uses each training pool at that frequency independently of
  seed. The `within` control samples uniformly from the same three draws
  within a single pool. Here `d_` is relative to the indicated control.
  [Seed omissions](selection_omissions.csv) recompute the expected
  training-pool frequencies after each deletion. [The additional audit](selection_audit.py)
  reconstructs the scored counts from the old exception ledger and separate
  direction exports and compares every batch choice. It uses labels for
  verification only. All retrospective scripts reuse archived answers.
- [The independent audit](audit.py) parses the literal reports and checks
  prompts, eligibility, physical action names, matched allocations, initial
  losses, paired scores and the decision. It does not rerun gradients.
  [Git checks](seals.py) compare the sealed inputs, staged order and native
  evidence bytes against the recorded revisions. [The budget](budget.json)
  separates qualification, repeated checks, training and transfer counts.

## Optional figure

[The figure](results.png) uses only the primary results and can be drawn
from the repository root with Matplotlib. The output path must be unused.

```bash
python3 provenance/row_priority_20261220/plot.py /tmp/row-priority-comparison.png
```

## Native sequence

The frozen model and paired endpoint archives use the
[previous native environment](../reverse_selection_20261219/REPLAY.md).
Use the local Gemma 2 9B IT snapshot
`11c9b309abf73637e4b6f9a3fa1e92e615547819`, the archived training and
evaluation directories, PyTorch 2.13.0+cu132, Transformers 4.57.1 and the
same RTX 5090 host. The loader checks model identity and an intact
calibration record. It verifies the archived offset tensor at load, then
zeros the offsets for every measurement. The base model is frozen.

Read the five seal IDs from the completed archive with `seals.py`.
Use a separate clean checkout at the indicated seal for each phase.
Set `checkpoint`, `training`, `evaluation` and an unused absolute `output`
outside the checkout. Compare each new phase with the archived evidence
before proceeding. Retain any mismatches and partial work separately.

```bash
set -euo pipefail
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
pkg=experiments.relay_distillation
study=provenance/row_priority_20261220
common=(--checkpoint "$checkpoint" --training "$training" --evaluation "$evaluation")
qualify_priority_block() {
    local block="$1"
    mkdir -p "$output/$block/qualification"
    python -u -m "$pkg.word_transfer_native" qualify "${common[@]}" \
      --candidates "$study/$block/candidates.json" --protocol "$study/PROTOCOL.md" \
      --out "$output/$block/qualification" --seal "$(git rev-parse HEAD)" \
      >"$output/$block/qualification/run.log" 2>&1
}
run_priority_stage() {
    local phase="$1"
    mkdir -p "$output/$phase"
    python -u -m "$pkg.row_priority_native" "$phase" "${common[@]}" \
      --out "$output/$phase" --seal "$(git rev-parse HEAD)" >"$output/$phase/run.log" 2>&1
}
```

| Phase | Revision in the corresponding runtime record | Command in Bash |
| --- | --- | --- |
| Candidate qualification | [Hazel](hazel1/qualification/runtime.json) | `for b in hazel{1..5} aspen{1..5} beech{1..5}; do qualify_priority_block "$b"; done` |
| Copy measurement | [Screen](screen/runtime.json) | `run_priority_stage screen` |
| Four updates | [Fit](fit/runtime.json) | `run_priority_stage fit` |
| Fresh qualification | [Glen](glen1/qualification/runtime.json) | `for b in glen{1..6} delta{1..6}; do qualify_priority_block "$b"; done` |
| All frozen readers | [Evaluation](evaluate/runtime.json) | `run_priority_stage evaluate` |

The per-case and per-pair journals duplicate the published aggregate.
The fit journals combine the saved selection vectors, histories and replays.
Progress messages include variable loading times. Gzip bytes may depend
on the compression runtime. Preserve original bytes for the Git check.
