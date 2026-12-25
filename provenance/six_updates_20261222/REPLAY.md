# Replay the six-update comparison

The [protocol](PROTOCOL.md) and four six-update modules were committed at
`43482a69bd66f78e997122af8462d5be538d2f73`. This included the fixed
menus and order of all three data splits, the training schedule and the
decision rule. The [supplementary checks](DIAGNOSTICS.md) were specified at
`575fce8` during training-pool qualification. They cannot change the gate.

The [signed-zero amendment](COPY.md) is part of the execution record.
The first screen stopped before any draw. Revision `3daf1c5` added a
study-local correction for an exact unit splice. The later stages use
that correction with the original parity checks. The extra work in
[interruption.json](copy-failure/interruption.json) is separate from the
successful-stage ledger.

## Offline reconstruction

Use a checkout containing all the native stages and the full local Git
ancestry. From its root, the following commands need only Git and Python
3.11 or later. Each derived file must match its archived bytes or values.
The chronology check needs the original commits. A squashed history can still
reproduce the measurements when skipping the two Git-dependent checks
(`seals.py` and `verify_copy.py`).

```bash
set -euo pipefail
export PYTHONPATH=src:scripts:. PYTHONDONTWRITEBYTECODE=1
pkg=experiments.relay_distillation
archive=provenance.six_updates_20261222
study=provenance/six_updates_20261222
python3 -S -m "$pkg.six_panel" prepare
for stage in intake screen first inspect look1 spend finish test evaluate
do
    case "$stage" in
        intake|inspect|test) python3 -S -m "$pkg.six_panel" "$stage" ;;
        evaluate) python3 -S -m "$pkg.six_score" ;;
        *) python3 -S -m "$pkg.six_evidence" "$stage" ;;
    esac
    python3 -S -m "$archive.audit" "$stage"
    case "$stage" in
        first|spend|finish) ;;
        *) python3 -S -m "$archive.tables" "$stage" ;;
    esac
done
python3 -S -m "$archive.signals"
python3 -S -m "$archive.coverage"
python3 -S -m "$archive.inspection"
python3 -S -m "$archive.separation"
python3 -S -m "$archive.exposure_split"
python3 -S "$study/bounds.py"
python3 -S "$study/depth.py"
python3 -S "$study/followup.py"
python3 -S -m "$archive.destination_depth"
python3 -S "$study/seals.py"
python3 -S "$study/verify_copy.py"
python3 -S -m unittest discover -s tests -p 'test_six_updates*.py'
```

With PyTorch and the project dependencies installed, run
`python -m pytest -q tests/test_six_updates*.py` to include the tensor test.
That test compares one uninterrupted sequence with both segment schedules.
For the actual [optimizer replay](optimizer_replay.py), use the same CUDA
PyTorch build and `python "$study/optimizer_replay.py" --device cuda`. The
script consumes saved gradients, starts one uninterrupted Adam instance
per trajectory, and checks every FP32 gain and moment at every update.
It cannot verify the origin of the gradients. Different kernels on other
devices may produce different results.

To reproduce the static figure with Matplotlib installed, run
`python "$study/plot.py" --out /path/to/figure.png`. The figure code checks
the paired values against the decision before drawing.

## Reading the two edit targets

The raw transfer field `gold` grades the recipient edit at *i*.
For the moved edit, restore *i* from the donor's original table and
set *j* (`source_op`) to that donor's default. Reverse the display
mapping when the answer order changes. See the [worked example](../early_allocation_20261221/REPLAY.md#which-answer-is-correct-after-moving-an-edit).
In this evaluation 36,848 of 147,392 labels differ, counting copy and all fitted checkpoints.
To check the stored labels and every row of `directions.csv` from the A/B scores, run

```bash
PYTHONPATH=src:scripts:. python3 -S scripts/audit_transfer_labels.py provenance/six_updates_20261222
```

## What the records mean

* The three coverage tables report the number of eligible endpoints and
  directed moves by panel and clause. The all-clause count deduplicates
  tables. The additional `clause_coverage.csv` pairs the same endpoint
  across clause orders. This descriptive tally was added after the intake
  measurements, before the first update. Eligibility uses the answer keys.
  One move has two donors, two answer orders and four rows. Both endpoints
  must work on their own.
* `selection.json` records the copy screen and the matched, uniformly
  weighted batches. `exposure.csv` lists individual training directions.
  `overlap.csv` reports overlapping reciprocal pairs within each pool.
* `first/traces.json`, `spend/traces.json` and `finish/traces.json` store
  successive segments of training. Each segment links to the digest of
  its initial checkpoint. The first step also checks three copies of the
  logits. These come from screening, native reading and the differentiable
  implementation. [The runner](../../experiments/relay_distillation/six_native.py)
  replays the required intact endpoints before each segment. It uses the
  same training function as the previous allocation study.
* `look1/decision.json` binds the anonymous answer patterns, scores, ties
  and selected fits to the native measurements. [The selector](../../experiments/relay_distillation/allocation_choice.py)
  gets a destination index and two unordered patterns per candidate and
  direction. The `signals.csv` and `inspection_rows.csv` exports describe
  the flags. The two other panels supply no observations to the selector.
  The supplemental `inspection_support.csv` checks whether the selected fit
  would still have a minimum count with each Brook noun or table omitted.
  It never scores an alternative. This check was added during inspection,
  before the first-step choice was available. After the decision,
  `separation.csv` and `differing_flags.csv` record which directions
  separated candidates and the two donors’ destination choices for those
  directions. See [the worked example](INSPECTION.md).
* `result.json` contains exact fractions. `candidate_outcomes.csv` gives
  the scores of every checkpoint and its shortfall from the best complete
  count at that seed and depth. `paired_scores.csv` gives policy scores by
  draw. `contrasts.csv` uses the left policy minus the right, including
  the loss column, where a positive number means more new failures.
* `selected4` uses the step-one winner after four steps. `blind4` and
  `blind6` average uniformly at their respective depths. `mix4` applies
  the first-step winners’ pool frequencies independently at each seed.
  `tie4` averages over tied minima. `tie_mix4` uses the resulting expected
  frequencies. `selected6` continues the step-one winner to step six at
  the higher operational cost of eight updates.
* `directions.csv` reports every eligible direction for copy and each
  checkpoint. `changes.csv` tracks gains, regressions and losses. A
  retention loss from four to six uses step four as its baseline. For
  the decision, both checkpoints use copy as their baseline. See
  `depth.json` for the step-four to step-six changes among copy-protected
  directions and for pairwise comparisons by inspection rank.
* `sensitivity.csv` omits one draw or one eligible scoring noun at a time.
  `subgroups.csv` reuses the saved choices by layout, clause and destination.
  `pair_exposure.csv` groups Field by whether the origin and destination
  appeared together in at least one of the 24 training batches. This
  diagnostic was specified after seeing eligibility, during the native
  evaluation and before inspecting any Field transfer results. Tables can
  contribute to both groups. Only the direction counts are additive.
  `bounds.json` enumerates choices using the scored outcomes after the
  comparison. No assignment replaces the first-step choices.
* [The follow-up calculation](followup.py) independently takes each seed’s
  best destination count from the candidate CSV. It also recomputes all
  tied choices at the greater depth. These checks were added after scoring.
  [The continuation note](CONTINUATION.md) separates the eight-update
  diagnostic from the prespecified six-update comparison.
* [Destination changes](destination_depth.py) track each fit from step four
  to step six. The post-scoring breakdown in `destination_depth.csv` checks
  against the prespecified destination totals and against `depth.json`.
  The rows of `reciprocal_depth.csv` match both directions within each
  table, clause order and fit. Here `a_to_b` counts transitions from
  success only when moving to a at step four to success only when moving
  to b at step six. The labels set0 through set3 denote OFF/OFF, OFF/ON,
  ON/OFF and ON/ON, respectively.
* [The independent audit](audit.py) parses the report lines and reads the
  logits without importing any of the trial modules. [The chronology
  check](seals.py) verifies the sealed inputs, ancestry, runner identity
  and absence of future records at each stage.
  [A separate check](verify_copy.py) compares the earlier journals and the
  diagnosis to the completed screen, and binds the same correction files at
  each gain stage. This is a local audit trail without an external timestamp.

## Timing and cost

The [stage log](stages.csv) records the inputs and UTC clock of each
successful stage. Its nine intervals sum to 4,934 seconds, including
process startup and loading the model. The interrupted screen and
diagnostic added 160 and 27 seconds respectively. The intervals exclude
offline work, optimizer replay and gaps between stages.

[The main ledger](result.json) records 82,944 qualification judgments,
6,496 transfer judgments at the copy screen, 68,000 at inspection and
147,392 at evaluation. There were 18,480 intact replay judgments, 4,608
native copy parity judgments, 264 calibration judgments and 27,648 training
judgments in 144 updates. This accounting includes repeated questions.
The operational selector uses 8,160 inspection judgments per draw. The
additional copy measurement at inspection is excluded from that number.
[The interrupted stage](COPY.md) is accounted for separately.

The [uninterrupted optimizer check](optimizer-replay.json) verified 145,152
FP32 entries on CUDA without calling the model. [The independent
results](audit-results.json) cover each native stage. At `80d93e9` the
offline commands above reproduced the saved measurements on macOS with
Python 3.12.6 and Linux with Python 3.14.4. The standard-library test
run skips three optional tensor checks. The full Linux suite with the
project dependencies passed 647 tests and 58 subtests, with no skips.
A static lint pass identifies `BUDGET` as an unused import in the sealed
`six_panel.py`. It is re-exported to `six_evidence.py` and is used to
enforce the 12-direction training budget.

## Collecting new native evidence

Replaying the archived files above does not access the 9B model. A new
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
creation below stops a repeated invocation. The signed-zero wrapper also needs
this directory before it can write its first manifest.

```bash
mkdir -p "${output:?}" && mkdir "$output/${stage:?}" || exit 1
python -m provenance.six_updates_20261222.unit_copy "$stage" \
  --checkpoint "$checkpoint" --training "$training" --evaluation "$evaluation" \
  --seal "$(git rev-parse HEAD)" --out "$output/$stage"
```

Capture the log for each invocation. Copy only the closed receipts, runtimes,
logs, `unit_copy.json` for the six gain stages, compressed records or traces,
and archive controls or replay manifests into the corresponding directories
in the new study. When reproducing the original run, verify the interrupted screen with
`python3 -S "$study/verify_copy.py" --through screen` before drawing batches.
For each subsequent gain stage retain and verify its correction manifest.
Run the corresponding offline step and commit those bytes including logs
before the next stage. An evaluation on the same recorded inputs is a
replication on known data. A fresh test
requires unused menus and a new protocol.
