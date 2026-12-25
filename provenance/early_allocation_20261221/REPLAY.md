# Reproducing the allocation comparison

This study has ten successive native stages. The [protocol](PROTOCOL.md)
defines the decisions. [Diagnostics](DIAGNOSTICS.md) describes the checks
added before any fitting. The source bank and both selection rules were
committed before the first qualification call. The scoring panel is used
only after both choices are fixed.

## Replay the archived measurements

From the repository root, use a checkout with the full Git ancestry.
The first command set needs only Python 3.11 or later and Git. It rebuilds
the registered panels, verifies the receipts, reconstructs the draws and
checks the outcomes against their archived files. Existing outputs must
match. An absent optional tensor dependency skips the tensor unit
tests.

```bash
set -euo pipefail
export PYTHONPATH=src:scripts:. PYTHONDONTWRITEBYTECODE=1
pkg=experiments.relay_distillation
archive=provenance.early_allocation_20261221
study=provenance/early_allocation_20261221
python3 -S -m "$pkg.allocation_panel" prepare
for stage in intake screen first inspect look1 spend finish look4 test evaluate
do
    case "$stage" in
        intake|inspect|test) python3 -S -m "$pkg.allocation_panel" "$stage" ;;
        evaluate) python3 -S -m "$pkg.allocation_score" ;;
        *) python3 -S -m "$pkg.allocation_evidence" "$stage" ;;
    esac
    python3 -S -m "$archive.audit" "$stage"
    case "$stage" in
        first|spend|finish) ;;
        *) python3 -S -m "$archive.tables" "$stage" ;;
    esac
done
python3 -S -m "$archive.signals"
python3 -S "$study/feasibility.py"
python3 -S "$study/tie_sensitivity.py"
python3 -S "$study/seals.py"
python3 -S -m unittest discover -s tests -p 'test_early_allocation*.py'
```

With PyTorch and the project dependencies installed, run
`python -m pytest -q tests/test_early_allocation*.py` for the CPU
optimizer round trip. To check for differences when resuming the actual
optimizer, use the same CUDA PyTorch build as the original run and
`python "$study/optimizer_replay.py" --device cuda`. This reconstructs the
gains and both optimizer moments by applying the stored gradients to fresh
Adam instances without interruption. No model is involved. It checks the
recorded step sequence and arithmetic and cannot verify the gradients'
origin. Floating-point kernels may differ on other devices. The exact
comparison does not relax its tolerances. The archived [CUDA check](optimizer-replay.json)
matched every entry in all 96 steps. The optional figure can be
rebuilt using `python "$study/plot.py" --out /path/to/figure.png` with
Matplotlib installed.

The [execution record](stages.csv) lists the start and end times in UTC,
the duration in seconds and the input revision for each stage. The
sum of 5,398 seconds includes process startup and repeated model loading.
It excludes offline checks and gaps between stages. The procedure above
replays the data on disk. It cannot reconstruct wall times.

## Which answer is correct after moving an edit?

The raw `gold` and `op` fields in a transfer record describe the recipient
before the move. They grade the intact edit at row *i* (`recipient_op`).
To grade the transfer, start with that donor's original table and put the
donor's default at *j* (`source_op`). This restores *i* and keeps the other
two rows intact. Compare physical action names after undoing the A/B display
order. A tie fails. Both donors must pass both orders on all four rows.

For example, in the first Field record, donor 0 of
`word-transfer-accordions-03-c1` has original action indices
`[1, 1, 0, 0]` and default 0. The recipient edit at row 1 has
`[1, 0, 0, 0]`. Moving it to row 2 requires `[1, 1, 0, 0]` since row 2
already holds 0. Both answer orders on row 1 change their correct letter.

Across the evaluation including copy, 50,960 of 203,840 labels change.
This follows from the design. At *i*, exactly one of the two donors needs a
different action to restore the row. At *j*, exactly one needs a different
action to set the default. With two answer orders that gives four changes
per 16 judgments. They can concern the same donor. The [label audit](../../scripts/audit_transfer_labels.py)
checks each stored label against *i* and recomputes every row in
`directions.csv` using *j*. Run it after the exports with

```bash
PYTHONPATH=src:scripts:. python3 -S scripts/audit_transfer_labels.py provenance/early_allocation_20261221
```

## What to inspect

* The three coverage tables split offered and eligible endpoints by
  clause order. The all-clause count deduplicates tables. A direction is
  identified by a table, a clause order and the two edited row indices.
  Inspect every block's `qualified.json` for excluded endpoints.
* `selection.json` records the copy screen and the matched, uniform
  batches. `exposure.csv` lists all 288 training directions with
  multiplicity. `overlap.csv` counts reciprocal pairs and overlap within
  pools. A given direction and its reverse are always trained together.
* `first/traces.json`, `spend/traces.json` and `finish/traces.json` contain
  only the steps actually performed at each stage. Each segment links to
  the hash of its prior checkpoint. Each step stores gradients, FP32
  gains, both Adam moments, the step number and the objective before the
  step. The [native runner](../../experiments/relay_distillation/allocation_native.py)
  replays the intact teacher queries before each segment.
* The two `decision.json` files bind native answers to a digest of the
  anonymized projection, alert counts, the tied set and the selected fit
  for each seed. The [choice code](../../experiments/relay_distillation/allocation_choice.py)
  receives only the destination and two unordered answer patterns per
  fit and direction. The gold-dependent eligibility check precedes it.
* `result.json` keeps exact fractions for all paired contrasts. See
  `paired_scores.csv`, `contrasts.csv` and `candidate_outcomes.csv` for the
  per-draw policy scores, their contrasts and the underlying candidates.
  `shortfall` uses the scoring key and is descriptive only. `changes.csv`
  reports the fixes, regressions and losses for the selected fits.
  `directions.csv` includes the copy baseline and all 48 scored checkpoints.
  `sensitivity.csv` removes one seed or one eligible scoring noun at a time.
* In those exports `early2` and `early4` use the step-one winner after two
  or four steps. `late4` chooses at four. `blind2` and `blind4` take the mean
  over all three candidates per seed. `mix2` and `mix4` apply the observed
  early and late selection frequencies to every seed. `tie_early2` and
  `tie_late4` average uniformly over tied minima. A positive `losses` delta
  means more new failures. The figure reverses this sign to show losses
  avoided.
* [Inspection audit](signals.py) strips gold values, magnitudes and copy
  judgments and exchanges donor identities, then verifies exact agreement
  with both recorded anonymous inputs and decisions. A further replay
  exchanges A/B displays and reverses the two scores. This can move a tie
  or an unstable choice within the array. Counts and decisions must still
  be identical. Its [counts](signals.csv) distinguish
  ties, order instability, stable agreement at the destination and stable
  disagreement elsewhere. Causes may overlap within a direction. The
  `only_` columns plus `multiple` give a partition. This supplementary check
  was added after the initial update, before either selection. It has no
  effect on the decisions. The [row breakdown](inspection_rows.csv) was
  added after both choices were recorded to identify the location of each
  flag. Its counts can include errors already present in the copy baseline.
* [Assignment bounds](BOUNDS.md) use the candidate scores after the
  primary comparisons. They never enter either choice.
* The [tie analysis](tie_sensitivity.json) was added after scoring. It
  enumerates all orders for draws with ties, holding the order within each
  draw fixed across both decisions. The [layout and destination breakdown](subgroups.csv)
  was also added after scoring. It applies the original choices to each
  subset without fitting or selecting again. Layout numbers identify the
  four-bit masks in the supplied tables.
* [Independent audit](audit.py) parses the report text, recomputes
  eligibility from displayed actions, recovers the draws from the copy
  screen, checks teacher signs against the initial objectives, and
  recalculates both choices, the paired outcomes and sensitivity to
  individual seeds without importing the new trial code.
  See [all ten checks](audit-results.json). The tiny initial-objective
  reconstruction error may vary across math libraries. The audit enforces
  the stated numerical tolerance in code.
  [Revision checks](seals.py) compare the actual sealed files and verify
  the ordered introduction of evidence. This verifies the Git record.
  It is not an external timestamping service.

## Matching the compute ledger

The [result](result.json) splits the costs. Qualification used 82,944
judgments, transfer measurement 362,496, repeated intact endpoints 21,600,
native copy parity 4,608 and calibration 272. Fitting used 18,432
judgments in 96 full-batch updates. Counts include repeated questions.
The operational policies select from the same 24 trajectories and have
different costs. In particular, inspection for one draw uses 9,024
judgments. The extra copy measurement at each inspection is excluded
from that operational figure.

The registered scorer is preserved byte for byte. A local Ruff check
reports one unused import (`read` in `allocation_score.py`). Changing
that file would invalidate the source identity check for this run.

## Collecting new native evidence

Replaying the published files above does not access the 9B model. A new
experiment requires the local model snapshot and the original archived
training and evaluation host packages, as in the
[previous study](../row_priority_20261220/REPLAY.md). The runtime verifies
the paired host, exact archived calibration and input hashes. Use a separate
clean checkout, a new empty output location and include the actual code
revision in every invocation. Use the same stage order shown above.
For qualification, run one fresh process per block with arguments like

```bash
python -m experiments.relay_distillation.word_transfer_native qualify \
  --checkpoint "$checkpoint" --training "$training" --evaluation "$evaluation" \
  --seal "$(git rev-parse HEAD)" --candidates "$study/$block/candidates.json" \
  --protocol "$study/PROTOCOL.md" --out "$output/$block/qualification"
```

The acquisition blocks are `cedar1`–`cedar5`, `birch1`–`birch5` and
`pine1`–`pine5`. The two later panels use `brook1`–`brook6` and
`field1`–`field6` respectively.

Use a fresh directory for each stage. The frozen runner can repeat
completed updates if you restart a partial training stage. Preserve any
interrupted run and reconcile its saved work before recovery. The directory
creation below stops a repeated invocation.

```bash
mkdir -p "${output:?}" && mkdir "$output/${stage:?}" || exit 1
python -m experiments.relay_distillation.allocation_native "$stage" \
  --checkpoint "$checkpoint" --training "$training" --evaluation "$evaluation" \
  --seal "$(git rev-parse HEAD)" --out "$output/$stage"
```

Capture the log for each invocation. Copy only the closed receipts, runtimes,
logs, compressed records or traces, and archive controls or replay manifests
into the corresponding directories in the new study. Run its offline step
and commit those bytes including logs before the next stage. An evaluation
on the same recorded inputs is a replication on known data. A fresh test
requires unused menus and a new protocol.
