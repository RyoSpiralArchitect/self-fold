# Reproduce study 36

See the [frozen comparisons](PROTOCOL.md) and [diagnostic plan](DIAGNOSTICS.md).
Run from the root of self-fold. The inputs include the previous study's
[full 8-noun panel](../row_order_20261226/fresh/), report records
and answer triples. Do not select only the 252 prior examples.

## Replay the archive without a model

Use Python 3.11 or newer. These commands need only the standard
library. The analysis writers compare existing files byte for byte
and refuse to replace a different result. The final history check
requires the original Git commits. The page uses local JavaScript,
makes no network requests and can be rebuilt in a fresh directory.

```bash
set -euo pipefail
export PYTHONPATH=src:scripts:. PYTHONDONTWRITEBYTECODE=1
experiment=experiments.relay_distillation
study=provenance.stored_start_20261227
python3 -S -m "$experiment.stored_start_writing"
python3 -S -m "$experiment.stored_start_score"
python3 -S -m "$experiment.stored_start_summary"
python3 -S -m "$experiment.stored_start_effects"
python3 -S -m "$study.reuse"
python3 -S -m "$study.reach"
python3 -S -m "$study.copy_reports"
python3 -S -m "$study.followup"
python3 -S -m "$study.candidates"
python3 -S -m "$study.audit"
python3 -S -m "$study.seals"
python3 -S -m "$study.view.render" all /tmp/self-fold-36.html
```

[Audit](audit.py) directly decodes the reports and score triples and
uses no imports from the measurement or scoring implementation.
[Seals](seals.py) checks ancestry, the pre-existing plans and inputs,
protocol hashes, deployment clocks and per-record collection times.
Each stage also has a runtime record, the frozen eight-question
calibration, the raw per-block gzip records, a console log and a
closure binding the hashes.

## Reading the files

- [Writing](writing.csv) has one line for each of the 4,608 reports,
  including the 1,536 from study 35. The eight extra parity generations
  do not add observations. Exact means the literal report before
  switching its lines, including any final whitespace. Emitted and
  expected names are indexed by binary address order. The secondary
  field parser allows whitespace and case changes. An uninterpretable
  field contributes to missing. The first requested row is one row
  after the first stored row. [Quartets](quartets.csv) require exact
  reports for two people at two complementary assignments.
- [Pairs](pairs.csv) covers 1,152 pairs × 4 stored starts × 4 display
  starts × 2 report types. Each key identifies the smaller mask of a
  complementary pair, a clause order and a command. Bit 0 of a mask
  is the action index at OFF/OFF, bit 1 at OFF/ON, bit 2 at ON/OFF
  and bit 3 at ON/ON. The other mask is 15 minus the first one.
  Clause 0 says the default first. The first person's default is
  action 0. Start 0 is ON/OFF, start 1 OFF/OFF, start 2 OFF/ON and
  start 3 ON/ON. The two slot columns are zero-based positions of
  the specified address in the respective four-line orders.
- The 64 characters of `answers` vary, from slowest to fastest, by
  internal origin (smaller mask first), display (own then complementary),
  person, queried address in binary order and order of answer options.
  The digits are physical names, not A/B labels. A question mark is a
  tie. The four-character `kept_cells` and `target_cells` follow the
  same origin and display order. Each digit requires all 12 protected
  or all four destination choices for that cell. A row is protected
  relative to the intended visible table even if the writer erred.
- For `choices` take only the 16 destination decisions, in order
  of origin, person, answer order and finally display. For each of the
  eight comparisons, `motion` is C (stays correct), W (stays wrong),
  F (follows the intended visible assignment), O (opposes it), or
  ? (at least one tie). F and O compare names between two tables
  whose four actions all change. They do not prove a specific
  causal token. The strong relation requires each person to pick
  one name across the 16 answers and the two names to differ.
  Controls require no isolated 16-question success. Greedy repeats
  the full test, including its own isolation checks, with the top
  token among the whole vocabulary.
- [Cell counts](cells.csv) include all, per clause, noun, action
  pair, address, position, and prior groups. Here `focus` is the
  original 252, `own` the nested 42, and `success` the original 98.
  All three groups stay fixed for every start and report type.
  [Changes](changes.csv) compare every cell against (0,0) **within
  that report type**. In directional rows, each pair contributes
  twice, once per internal origin. Follow events instead contribute
  eight comparisons. [Decisions](decisions.json) compares matching
  to a fixed visible start at the **same** stored input and evaluates
  the predefined command-dependent public rule.
- [Positions](positions.csv) counts each observation once per
  address and again in the all-address row. [Effects](effects.csv)
  gives the paired contrasts. For storage and display the first
  position is always the new side of the contrast. The other three
  positions are the old side. For the address contrast the new side
  is ON/OFF, for matching it is the matching display. Each side
  has 13,824 paired edges per type, hence 110,592 comparisons of
  two destination answers. The three edges from one first-position
  observation are dependent. Retain the denominators when comparing
  fractions and use the gain and loss columns to see discordance.
- [Order reuse](reuse.csv) picks a display for the clause indicated
  in `key` using only the other clause's destination choices from
  `inspect`. The two sources have different role-clause order but
  overlap in names, assignments, person and command. The inspection
  count is the cost under early stopping, conditional on already
  having prepared both edits and four reports. [Results](reuse.json)
  use stored start and evaluated clause as keys. The uniform baseline
  is the expectation over four choices. This replay never updates
  weights or affects the primary score.

- [Limits of changing order](REACH.md) classifies each pair in
  [reach.csv](reach.csv). Read the 16 digits in order of s, then r.
  They range from 0 (no correct supplied destination) to 4 (full
  written success), in the order of the five outcomes in the note.
  [Counts](reach.json) also require a common cell across both clauses
  and show the looser limit if they can use different cells.
  [Consistency](consistency.csv) checks destination and protected
  relations separately. The reasons for failing after a joint check
  can overlap. A correctly inverted pattern can hide an error.
- [Exploratory report check](COPY.md) compares four existing reports.
  [The decisions](copy_reports.csv) index outliers from 0 to 3 in
  assignment then person order, with -1 for no copy. The [totals](copy_reports.json)
  count pairs within the same assignment, pairs across assignments
  with a fixed person, and quartets. The separate [replay](copy_replay.csv)
  uses previously measured supplied outcomes only for identical input text.
- [Additional checks](FOLLOWUP.md) are retrospective. Divide each
  numerator in [reassigned.json](reassigned.json) by the corresponding
  block size for the expected number of passes. In
  [layout.csv](layout.csv), `two_names` means large/small or big/little.
  [False admissions](consistency_failures.csv) uses the binary address
  followed by the number of incorrect choices, so `2x16` means all 16
  decisions for ON/OFF. In [balance_check.json](balance_check.json)
  protected_false and joint_false refer to the strengthened checks.
- [Which failures could be selected?](NEXT.md) uses agreement of
  four uncorrected reports and the 64 recorded choices. Select first,
  then grade. [Candidates](candidates.csv) contains the union of
  detected and eligible observations. [Counts](candidates.json)
  includes all observations in the denominator of each cell.

## Collect with the pinned endpoint

This part is unnecessary for offline reanalysis. It requires the
local Gemma 2 9B IT snapshot and the verified paired training and
evaluation artifacts described in [study 35](../row_order_20261226/REPLAY.md).
Use the device, software and checkpoint digests from the recorded
runtime. The base is frozen and all relay offsets are zero for this
intervention. Use an isolated, clean checkout for **each** recorded
stage revision. Refer to the write and read runtime JSON files in
the completed study for each input commit. Keep the output directory
outside the checkout. The read revision includes the frozen writer
records and checks every capture.

```bash
set -euo pipefail
export PYTHONPATH=src:scripts:. PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
case "$STAGE" in
  write) module=stored_start_native ;;
  read) module=stored_start_read ;;
  *) exit 1 ;;
esac
test "$(git rev-parse HEAD)" = "$SEAL"
test -z "$(git status --porcelain)"
python -u -m "experiments.relay_distillation.$module" \
    --checkpoint "$CHECKPOINT" --training "$TRAINING" --evaluation "$EVALUATION" \
    --seal "$SEAL" --out "$OUT/$STAGE"
```

A completed stage refuses a repeat into the same output directory.
For technical interruptions preserve logs and hashes, and resume
with the same inputs and output directory. Records have a runtime
digest and are revalidated before reuse. No qualified subset is
drawn during this intervention. Original stop reasons and raw
choices remain in the archive.
