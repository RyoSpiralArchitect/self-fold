# Replaying the reciprocal loss study

Compare two ways to continue after two identical updates on each of 24
batches. The [protocol](PROTOCOL.md), training inputs, new candidates,
historical subset, loss, primary scores and tests are fixed at
`67ce4e1cd9243e59329b875596c237040c54ee92`. The parent is
`db25a90bf0bad6852a8802b2b4a9ff35e603febd`. All native stages use
separate output directories. Use a checkout containing the original
commits for the optional Git check. The stage seals identify the inputs
and the order of execution. The UTC process logs are elapsed-time records from one machine.

## Offline path

Run from the repository root on Python 3.11 or newer. The standard library
is sufficient. The panel, score and analysis commands validate existing
outputs or write missing derived tables. They never replace a different
result. Inputs and measurements are needed even for offline replay.

```bash
set -euo pipefail
export PYTHONPATH=src:scripts:. PYTHONDONTWRITEBYTECODE=1
pkg=experiments.relay_distillation
study=provenance/reciprocal_loss_20261224
archive=provenance.reciprocal_loss_20261224
python3 -S -m "$pkg.reciprocal_loss_panel" prepare
python3 -S -m "$pkg.reciprocal_loss_evidence" uniform
python3 -S -m "$pkg.reciprocal_loss_evidence" paired
python3 -S -m "$archive.training"
python3 -S -m "$archive.fits"
python3 -S -m "$pkg.reciprocal_loss_panel" qualify
python3 -S -m "$archive.eligibility"
python3 -S -m "$archive.historical" verify
python3 -S -m "$archive.historical" score
python3 -S -m "$archive.audit"
python3 -S -m "$archive.transitions"
python3 -S -m "$archive.turns"
python3 -S -m "$archive.origins"
python3 -S -m "$archive.alternatives"
python3 -S -m "$archive.focus"
python3 -S -m "$archive.ledger"
python3 -S -m unittest discover -s tests -p 'test_reciprocal_loss*.py'
# Requires Git and the input commits
python3 -S -m "$archive.seals"
```

The uniform check compares every saved update with its parent trace,
including losses, gradients, gains, counter and both Adam moments. For
each update the evidence checks compare the teacher signs with the intact
edit, derive the loss from the logged logits, and reconstruct the hard
direction and weighted gradient. Each donor term in `parts.jsonl.gz`
contains 336 little-endian FP32 values, base64 encoded in layer, channel,
position order. The ordinary batch denominator is already applied. The
direction multiplier is applied during summation. The independent
optimizer replay processes the shared prefix twice and uses a fresh
uninterrupted Adam instance for each of the 48 trajectories. On the
original CUDA stack this check needs PyTorch and the saved gradients only.

```bash
python -m "$archive.optimizer_replay" --device cuda
```

## Reading the two edit targets

The raw transfer field `gold` grades the recipient edit at *i*.
For the moved edit, restore *i* from the donor's original table and
set *j* (`source_op`) to that donor's default. Reverse the display
mapping when the answer order changes. See the [worked example](../early_allocation_20261221/REPLAY.md#which-answer-is-correct-after-moving-an-edit).
On the two fresh panels 351,384 of 1,405,536 labels differ, counting copy and all fitted checkpoints.
To check the stored labels and every row of `cove_moves.csv` and `reef_moves.csv` from the A/B scores, run

```bash
PYTHONPATH=src:scripts:. python3 -S scripts/audit_transfer_labels.py --reciprocal provenance/reciprocal_loss_20261224
```

After review, `PYTHONPATH=src:scripts:. python3 -S -m provenance.reciprocal_loss_20261224.matched_controls`
checks whether the same training reports support all three proposed row pairs.
This supplementary check uses training eligibility only. It does not alter any choice or grade.

## Reading the outputs

- [Support](coverage.csv) counts intact edits before transfer. An endpoint
  requires all 16 answers. [Order and pair counts](pair_support.csv)
  preserve empty row combinations. A table can support several pairs.
- [Primary comparison](primary.json) uses the two new panels. The
  row and column keys of each transition matrix are successes in the
  two directions at step two and at the given endpoint. The first bit
  is the smaller to larger row index. The rows in order are OFF/OFF,
  OFF/ON, ON/OFF, ON/ON. `copy` is the unit-gain baseline. The matrix
  for copy therefore looks back from step two. `start` is step two.
- [Cove](cove_moves.csv), [Reef](reef_moves.csv) and the separate
  [historical cases](legacy_moves.csv) give the four row counts as text,
  one digit per row from 0 to 4. Read `0444` as a four-character string.
  The fit names retain their parent suffix `_uniform` in both columns.
  Each row is a single direction for one candidate and one report pair.
  Two successive rows are exact reverses. A record in the historical
  file had to belong to the [107 prelisted cases](legacy_cases.json).
- [Metrics](metrics.csv) reports full answers, directions, both directions,
  and all eligible directions on a table. The last unit groups by fit
  and table, including every eligible clause order. The table fractions
  average within each such group before giving each group equal weight.
  [Paths](paths.csv) cross step six with step eight. [Matched outcomes](paired_outcomes.csv)
  cross uniform with paired at the same step, oriented by the direction
  that worked at step two. [Omissions](omit_one.csv) show paired minus
  uniform after excluding each draw or eligible evaluation noun, with
  all gains and thresholds fixed.
- [Answer audit](answer_audit.csv) covers all native cells once per
  panel. The independent reader rebuilds the question, answer order and
  expected action from the printed policies, checking ties as errors.
  [Paired changes](answer_changes.csv) compare exactly the same question.
  At the destination, `keep` means the assigned action already equals
  the donor default, `change` means it must switch. `restored` refers
  to the original edit location, `untouched` to the two remaining rows.
  [Individual errors](lost_choices.csv) and [grouped errors](error_groups.csv)
  concern losses of the originally working direction on the one-success
  stratum. A direction with several wrong answers is counted once in
  the direction totals.
- [Training](training_by_step.csv) measures the state **before** the
  specified update. There is no new training pass at step eight.
  [Training paths](training_paths.csv) applies the same one-success
  split to these fitting judgments. The last measured fit has seven
  updates. No held-out answer enters a training diagnostic.
  [Harder side](harder_direction.csv) describes six successive training
  pairs of losses with `f` for low to high, `r` for high to low and
  `=` for ties. [Effective weights](training_by_rows.csv) are sums of the
  directional multipliers, in units of a uniform update on one direction.
  [Gradient cosines](per_pair_training.csv) use the two donor sums for
  each direction before reweighting. These are descriptive diagnostics.

- [Observed trajectories](observed_paths.csv) orient each pair by the
  direction that passed at step two. [Changes between steps six and eight](last_two_updates.csv)
  track repairs gained and lost on the same examples. [Three-row comparisons](protected_changes.csv)
  count only directions where all 12 non-destination questions were
  correct under direct copy. [Weighting by table](one_way_weighting.csv)
  first averages observations within each table with at least one
  single-success start, then gives those tables equal weight. This differs
  from averaging per fit and table across all starting strata.
- [Cases with different outcomes](focus_differences.csv) list every
  discordant final round trip on the one-way OFF/ON and ON/ON subset.
  [Comparisons by origin](origin_changes.csv), [batch composition](exposure_diagnostic.csv)
  and [feasible training substitutions](training_alternatives.csv) are
  exploratory. No further model calls were made to produce these files.

## Native replication

Use the cached Gemma 2 9B IT snapshot listed in the protocol, the paired
training and evaluation artifacts and native environment of the
[parent](../within_pool_20261224/REPLAY.md). Preserve exact signed zeros
when copying the four positions. Set `checkpoint`, `training`, `evaluation`
and an unused external `output` path on the host. Keep the offline
settings and launch a new process at each stage's clean input revision.

Use a fresh directory for each stage. The frozen runner can repeat
completed updates if you restart a partial training stage. Preserve any
interrupted run and reconcile its saved work before recovery. The directory
creation below stops a repeated invocation.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
seal=$(git rev-parse HEAD)
common=(--checkpoint "$checkpoint" --training "$training" --evaluation "$evaluation" --seal "$seal")
mkdir -p "${output:?}" && mkdir "$output/${stage:?}" || exit 1
python -u -m "$pkg.reciprocal_loss_native" "$stage" "${common[@]}" --out "$output/$stage"
```

Use this command first with `stage=uniform` and then `stage=paired`.
Close the uniform checks before paired training. Check the contributions
and uninterrupted Adam replay before qualifying Cove 1–12 and Reef 1–12
on the same input revision for all 24 blocks.

```bash
python -u -m "$pkg.word_transfer_native" qualify "${common[@]}" \
  --candidates "$study/$block/candidates.json" --protocol "$study/PROTOCOL.md" \
  --out "$output/$block/qualification"
```

Seal all qualification records and their independently verified support
before running the native command with `cove` and then `reef`. Close
and score both new panels with `python3 -S -m "$pkg.reciprocal_loss_score"`
before `legacy`. The frozen `--legacy` shortcut refers to an undefined parent attribute.
Use the following [scoped entry point](historical.py) for
the historical stage to resolve the archived index as described in the
[first preflight](FIRST_ATTEMPT.md). Recompute the seal and common arguments
at this stage's revision.

```bash
python3 -S -m "$archive.historical" verify
python -u -m "$archive.historical" native "${common[@]}" --out "$output/legacy"
```

For each step preserve native receipts, raw files, logs and the external
closure time. In a reproduction
using new commits, keep the new lineage separate from the archived seals.
A replay of the same tables checks reproducibility only.

## Verification totals

The [six completed stages](stages.csv) used 29 native processes and
15,639 seconds of run time. This excludes transfers, offline verification
and the interrupted historical preflight. The [judgment ledger](costs.csv)
records 336 actual gain updates, 64,512 training choices, 73,728 intact
qualification choices, 1,405,536 fresh measurements, 61,952 historical
measurements, 17,088 replay checks, 232 calibration checks and 4,608
copy checks. The sum is 1,627,656 forced A/B judgments. Repeated states
and checks contribute to this cost without adding independent observations.
The historical score uses only the 107 locked observations. The other
historical measurements allow the shared records to be verified.

### Reproduction checks

The offline sequence, including the independent answer audit, reproduced
the saved outputs on both macOS and Linux. The full suite passed on both
hosts with 721 tests and 58 subtests. macOS reported ten warnings in
the existing dependency and numerical tests. The model run and optimizer
replay used the Linux CUDA host. The macOS checks used no model weights.
