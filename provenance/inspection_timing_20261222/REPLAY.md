# Reproducing the inspection timing comparison

The [protocol](PROTOCOL.md), locked choice and outcome code, synthetic tests
and 36 candidate banks were committed at `875e39c9039abc64b729d6bfdf2ebb183d31f8af`
before qualification. The eleven native stages each use a clean input
commit. The decision files supply both ticket weights and fixed winners.

## Recompute from the archived answers

Use the repository root, Python 3.11 or later and Git. The independent
[audit](audit.py) reconstructs the keys from the six report sentences
and replays the votes from the A/B logits. It imports no timing experiment
modules. It checks the training samples, initial objective, parent hashes,
both choices, per-fit metrics, weighted outcomes, growth and draw omissions.
The [chronology check](seals.py) needs the original Git commits locally.
In a history-free copy omit that command. No model is loaded.

```bash
set -euo pipefail
export PYTHONPATH=src:scripts:. PYTHONDONTWRITEBYTECODE=1
pkg=experiments.relay_distillation
archive=provenance.inspection_timing_20261222
study=provenance/inspection_timing_20261222
python3 -S -m "$pkg.timing_panel" prepare
for stage in intake screen first inspect look1 second look2 spend finish test evaluate
do
    case "$stage" in
        intake|inspect|test) python3 -S -m "$pkg.timing_panel" "$stage" ;;
        evaluate) python3 -S -m "$pkg.timing_score" ;;
        *) python3 -S -m "$pkg.timing_evidence" "$stage" ;;
    esac
    python3 -S -m "$archive.audit" "$stage"
    case "$stage" in
        first|second|spend|finish) ;;
        *) python3 -S -m "$archive.tables" "$stage" ;;
    esac
done
for stage in look1 look2
do
    python3 -S -m "$archive.flag_sources" "$stage"
done
for analysis in inspection_contrasts coverage row_exposure detection forecast agreement bounds ledger
do
    python3 -S -m "$archive.$analysis"
done
python3 -S "$study/seals.py"
python3 -S -m unittest discover -s tests -p 'test_inspection_timing*.py'
```

With the project dependencies installed, run
`python -m pytest -q tests/test_inspection_timing*.py` for the
additional tensor check. To verify all stored gradients and continuations
using one uninterrupted Adam per fit, run
`python "$study/optimizer_replay.py" --device cuda` on the original
device and software stack. This command uses no Gemma weights.

## Reading the evidence

- Each bank includes all reports, failed endpoints and qualification
  records. `intake_coverage.csv`, `inspect_coverage.csv` and
  `test_coverage.csv` count intact endpoints and paired directions.
  `clause_coverage.csv` checks the same table and edit under both role
  clause orders. `noun_coverage.csv` includes the Field nouns without
  any eligible move and indicates reuse of the ordered modifiers.
- `selection.json` contains the acquisition draws. `exposure.csv`
  lists their moves and `overlap.csv` counts repeated reciprocal pairs.
  `look1/decision.json` and `look2/decision.json` record the independent
  choices on the same Brook moves. Each ticket is half a vote.
- `result.json` contains the primary decision. Exact means and changes
  are stored as rational numbers. `contrasts.csv` gives the four changes
  for each comparison. Positive losses mean more damage.
  `paired_scores.csv`, `candidate_outcomes.csv` and `directions.csv`
  connect the rule, candidate and raw move levels. The prefix of a
  rule in `result.json` specifies the selection time. Its final digit is
  the step being scored. Only the six-step continued fits and eight-step
  concentrated fits enter the primary comparison.
- `subgroups.csv` repeats the measured rules on the two Field halves
  and by noun, address, layout and clause. `sensitivity.csv` drops one
  draw or eligible noun at a time. `bounds.json` uses hindsight. Each of
  the 4,096 deterministic assignments receives its own pool-frequency
  control. The joint count also requires beating the early rule.
- `detection.csv` and `signal_counts.csv` separate all violations, new
  disagreement and changes from a unanimous copy. `persistence.csv`
  follows early damage to step six. `changes.csv` counts repairs and
  regressions across checkpoints. `growth.csv` differences the step-six
  and step-two advantages. `future_by_fit.csv`, `future_by_draw.csv`,
  `future_differences.csv`, `future_means.csv` and `future_contrasts.csv`
  split that growth by the pair's common starting outcomes. In
  `prediction.csv`, an inspection tie has no unique pick. An outcome tie
  means the inspection favored a candidate but the two performed equally.
- `look1_flag_counts.csv` and `look2_flag_counts.csv` partition violations
  into the target row only, protected rows only or both. Paired differences
  are Cedar minus Birch. The optional drift event files list changes from
  a unanimous copy. This descriptive breakdown was added after inspecting
  the first counts. A consistent choice may still be wrong.
  `inspection_contrasts.csv` breaks down signed violation gaps after
  seeing the second choices, before opening Field. These breakdowns
  do not change either choice.
  `training_row_pairs.csv` counts reciprocal pairs per draw and pool.
  `pool_differences_by_move.csv` reports Cedar minus Birch performance
  at each step by origin and destination. The exposure comparison was
  added after qualification and before reading learned Field outcomes.
- `agreement.csv` relates Brook flag differences to later Field differences.
  The extra signals are a secondary description added during the first
  inspection, before reading any flag counts. `split` counts protected-row
  disagreement or ties. `onset` requires previous copy unanimity as well.
  `drift` also detects a shared switch away from that unanimous copy.
  Each row partitions the twelve draws. These checks do not select a fit.
- `stages.csv` records start and stop times and input commits.
  `costs.csv` reports judgments separately from optimizer updates.
  `audit-results.json` records the independent replay by stage.

## Native collection

The offline commands do not call Gemma. A new measurement needs the local
snapshot and the original paired training and evaluation packages as in the
[earlier run](../row_priority_20261220/REPLAY.md). The [runner](../../experiments/relay_distillation/timing_native.py)
uses the same [signed-zero correction](../six_updates_20261222/unit_copy.py)
for measurement and differentiable training. A clean checkout must have
an empty destination for new records. Use a fresh output directory outside
the checkout. Keep a log per invocation, and seal the inputs and derived
records for each stage before launching the next stage. A replay on the
same nouns measures replication on known data. A new prospective comparison
requires an unused bank.

Run each qualification block in a fresh process. Acquisition uses
`cedar1`–`cedar6` and `birch1`–`birch6`.
Inspection uses `brook1`–`brook12` after the first steps. Scoring uses
`field1`–`field12` only after all fits and the optimizer replay.

```bash
python -m experiments.relay_distillation.word_transfer_native qualify \
  --checkpoint "$checkpoint" --training "$training" --evaluation "$evaluation" \
  --seal "$(git rev-parse HEAD)" --candidates "$study/$block/candidates.json" \
  --protocol "$study/PROTOCOL.md" --out "$output/$block/qualification"
```

The gain stages are `screen`, `first`, `look1`, `second`, `look2`, `spend`, `finish` and
`evaluate`. Interleave them with qualification in the order shown above.

```bash
python -m experiments.relay_distillation.timing_native "$stage" \
  --checkpoint "$checkpoint" --training "$training" --evaluation "$evaluation" \
  --seal "$(git rev-parse HEAD)" --out "$output/$stage"
```

Keep each clean invocation's run log, runtime and closed receipts, the
compressed records or optimizer traces, and the archive control or replay
manifest. Gain stages also require the `unit_copy.json` source manifest.
Recompute the corresponding offline step and verify its raw hashes before
committing the next inputs.
