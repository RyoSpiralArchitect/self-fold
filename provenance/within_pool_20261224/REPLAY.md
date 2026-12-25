# Reproducing the within-pool comparison

The [design](PROTOCOL.md), selection, both fresh banks, tests and runners
are fixed at `36e874ddfe7de7e1ac7efda2aac8810de3cf6a97`.
The parent is `3887caee13d13962769be19d7771e48444981599`.
All times and native commit IDs can be checked against the Git ancestry
and the stage receipts. A revision ID alone does not authenticate a clock.

## Check the input and the historical comparison

From the repository root with Python 3.11 or later, the following commands
require neither GPU access nor model weights. Inputs are regenerated
byte for byte. Existing files are checked and never silently replaced.

```bash
set -euo pipefail
export PYTHONPATH=src:scripts:. PYTHONDONTWRITEBYTECODE=1
pkg=experiments.relay_distillation
study=provenance/within_pool_20261224
archive=provenance.within_pool_20261224
python3 -S -m "$pkg.within_panel" prepare
python3 -S -m "$archive.audit" screen
python3 -S -m "$archive.tables" screen
python3 -S -m "$archive.historical"
python3 -S -m "$archive.verify_historical"
python3 -S -m "$archive.units" --historical
python3 -S -m "$archive.histories" --previous
python3 -S -m unittest discover -s tests -p 'test_within_pool*.py'
```

[Audit](audit.py) reconstructs all 24 batches from the original reports
and A/B answers, including the priorities, the first disjoint packing
and the randomized sides. The older data are [documented separately](HISTORICAL.md).
The standard-library tests skip the optional tensor check. With project
dependencies installed use `python -m pytest -q tests/test_within_pool*.py`.

## Check a completed native stage

Collect only closed receipts and preserve the original bytes. For a partial
archive stop the loop at the last completed stage. None of these commands
starts inference or training.

```bash
for stage in first inspect look1 second look2 spend finish test evaluate
do
    case "$stage" in
        inspect|test) python3 -S -m "$pkg.within_panel" "$stage" ;;
        evaluate) python3 -S -m "$pkg.within_score" ;;
        *) python3 -S -m "$pkg.within_evidence" "$stage" ;;
    esac
    python3 -S -m "$archive.audit" "$stage"
    case "$stage" in
        inspect|look1|look2|test|evaluate) python3 -S -m "$archive.exposure_groups" "$stage" ;;
    esac
    case "$stage" in
        first|second|spend|finish) ;;
        *) python3 -S -m "$archive.tables" "$stage" ;;
    esac
    case "$stage" in
        look1|look2) python3 -S -m "$archive.flag_sources" "$stage" ;;
    esac
done
python3 -S -m "$archive.training_geometry" --through 8
for analysis in inspection_contrasts coverage detection units forecast agreement histories roundtrips ledger
do
    python3 -S -m "$archive.$analysis"
done
python3 -S "$study/seals.py"
```

The [chronology check](seals.py) needs the original Git commits and
supports `--through STAGE`. The [second scorer](audit.py) imports no trial
modules. It reads the task from the English report, decodes A/B choices
to physical action names, verifies first-step losses and optimizer
parentage, reconstructs the choices and checks per-candidate results,
shared-start transitions and decision thresholds. The [cost ledger](ledger.py)
reconciles durations, counts and independent grades. The [assignment
analysis](forecast.py) is descriptive and never affects a choice.
[Histories](histories.py) encode observed correctness at copy, then steps
one, two and six. A leading zero is a measured failure. Missing steps
cannot be filled in from these four observations.

The post-result [round-trip analysis](roundtrips.py) regrades every row
in this trial and the preceding timing study from physical answer names.
It keeps pairs on which both fits at step two passed the same single
direction. In the exported files `1-3` means OFF/ON and ON/ON, regardless
of direction. The choice columns are whole-fit weights. In
`roundtrip_errors.csv` count a lost direction once per
`(fit, passed_at_two)`. Multiple missed judgments on that direction are
separate rows. The comparison with earlier trials is descriptive.

## Reading the two edit targets

The raw transfer field `gold` grades the recipient edit at *i*.
For the moved edit, restore *i* from the donor's original table and
set *j* (`source_op`) to that donor's default. Reverse the display
mapping when the answer order changes. See the [worked example](../early_allocation_20261221/REPLAY.md#which-answer-is-correct-after-moving-an-edit).
In this evaluation 124,160 of 496,640 labels differ, counting copy and all fitted checkpoints.
To check the stored labels and every row of `directions.csv` from the A/B scores, run

```bash
PYTHONPATH=src:scripts:. python3 -S scripts/audit_transfer_labels.py provenance/within_pool_20261224
```

## Native execution

Use the original CUDA stack, local 9B checkpoint, frozen paired training
and evaluation packages specified by the [parent study](../inspection_timing_20261222/REPLAY.md).
Use the same unit-gain splice, preserving signed zeros. Each stage requires
a clean input revision and a separate unused destination outside the
checkout. Check available GPU memory before launching. Follow the
[chronology](PROTOCOL.md) strictly. A replay on these nouns cannot
establish independent replication on unknown inputs.

Set `checkpoint`, `training`, `evaluation` and `output` to the four local
paths. Keep the offline settings below throughout.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
seal=$(git rev-parse HEAD)
common=(--checkpoint "$checkpoint" --training "$training" --evaluation "$evaluation" --seal "$seal")
```

For each of the gain stages first, look1, second, look2, spend, finish and
evaluate, use the following command at that stage's input commit.

Use a fresh directory for each stage. The frozen runner can repeat
completed updates if you restart a partial training stage. Preserve any
interrupted run and reconcile its saved work before recovery. The directory
creation below stops a repeated invocation.

```bash
mkdir -p "${output:?}" && mkdir "$output/${stage:?}" || exit 1
python -u -m "$pkg.within_native" "$stage" "${common[@]}" --out "$output/$stage"
```

Between first and look1, qualify glen1 through glen12. After finish and
before test, run `python "$study/optimizer_replay.py" --device cuda` using
the saved gradients. Require exact agreement with a single uninterrupted
Adam per candidate. This replay does not load Gemma. After sealing its
result, qualify vale1 through vale12 before evaluate. Use a fresh process
for each qualification block.

```bash
python -u -m "$pkg.word_transfer_native" qualify "${common[@]}" \
  --candidates "$study/$block/candidates.json" --protocol "$study/PROTOCOL.md" \
  --out "$output/$block/qualification"
```

Archive the run log, runtime and closed receipts, reports or updates,
replay and unit-gain manifests as applicable. Run the corresponding
offline checks before each new input commit. Keep peripheral host details
and unneeded checkpoints private. A missing stage or failed check must
remain visible.

## Verification of the archived run

The two offline blocks above passed on macOS and Linux, including the
prior and current raw answer checks, 22 unit tests (one optional tensor
test skipped without dependencies), all nine stage seals and the cost
ledger. With project dependencies the full suite passed on both hosts
with 706 tests and 58 subtests. The macOS run reported ten warnings from
the dependency stack and earlier numerical tests.

An initial Linux full-suite run could not clone an older revision inside
one unrelated test. This checkout had inherited a chain of shared Git
object stores that was too deep for a further clone. Copying all reachable
objects into the test checkout and checking Git connectivity resolved it.
No input, training stage, measured answer or selection was rerun for that fix.
Use an independent clone with the seal commits for these checks.

The [stage times](stages.csv) total 9,682 seconds across 31 native
processes. They omit the gaps for verification and transfer. The
[ledger](costs.csv) includes 36,864 training, 879,168 measured,
27,600 replay, 248 calibration and 4,608 copy-parity judgments.
The [independent summary](audit-results.json) and [optimizer replay](optimizer-replay.json)
use saved records. No extra model forward passes were needed for either.
