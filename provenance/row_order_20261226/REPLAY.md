# Reproduce the first-line and report-exchange study

Read the original [interventions](PROTOCOL.md), the [additional display
checks](ROBUSTNESS.md) and the [new-noun plan](TRANSFER.md). The input
revision in each stage's runtime record predates that stage's model
outputs. Code and inputs for the next stage can appear in an earlier
checkout. This order matters when verifying the receipts.

## Recount without a model

From the repository root, with Python 3.11 or newer, run the following
commands. These scores use only the standard library. The writers check
any existing export for equality. They refuse to overwrite a different
result. A separate path in [audit.py](audit.py) recovers the answer and
action labels from the raw ordered scores. It does not import the
collection or scoring modules.

```bash
set -euo pipefail
export PYTHONPATH=src:scripts:. PYTHONDONTWRITEBYTECODE=1
pkg=experiments.relay_distillation
study=provenance.row_order_20261226
python3 -S -m "$study.history"
python3 -S -m "$pkg.row_order_writer_scores"
python3 -S -m "$study.first_line"
python3 -S -m "$study.selection" development
python3 -S -m "$study.request_cost" development
python3 -S -m "$study.selection_scores" development
python3 -S -m "$pkg.row_order_reader_scores"
python3 -S -m "$study.robustness"
python3 -S -m "$study.decompose" read
python3 -S -m "$study.serial" read
python3 -S -m "$study.first_name" read
python3 -S -m "$study.cross_order" read
python3 -S -m "$study.witness" read
python3 -S -m "$pkg.row_order_fresh"
python3 -S -m "$study.selection" fresh
python3 -S -m "$study.request_cost" fresh
python3 -S -m "$study.disagreement"
python3 -S -m "$pkg.row_order_test_scores"
python3 -S -m "$study.selection_scores" fresh --reading
python3 -S -m "$study.cue_transfer"
python3 -S -m "$study.decompose" evaluate
python3 -S -m "$study.serial" evaluate
python3 -S -m "$study.first_name" evaluate
python3 -S -m "$study.cross_order" evaluate
python3 -S -m "$study.witness" evaluate
python3 -S -m "$study.tradeoff"
python3 -S -m "$study.stability"
python3 -S -m "$study.audit"
python3 -S -m "$study.choice_audit"
# Optional, with the original Git commits present
python3 -S -m "$study.seals"
# Optional standalone inspection tool in Japanese
python3 -S -m "$study.view.render" all /tmp/self-fold-35.html
```

The inspection tool uses only the saved records. Its examples are
selected for inspection and consume no calls. It can be opened locally
with JavaScript enabled. The alternate stages `write` and `read` omit
later panels. Generated HTML is outside the measurement archive.

## What to check

- [history.csv](history.csv) has one complementary pair per row. The
  six masks are 03, 05, 06, 09, 10 and 12. Bit 0 gives the action index
  at OFF/OFF, bit 1 at OFF/ON, bit 2 at ON/OFF and bit 3 at ON/ON.
  Flipping all actions sends mask `m` to `15-m`. The smaller mask
  identifies the unordered pair. Owners 0 and 1 choose the corresponding
  action as their default. The default comes first for clause 0 and last
  for clause 1. The suffix of the table ID encodes the mask in decimal.
- [writer.csv](writer.csv) lists every output including the archived
  original. Its four-character fields are in address order, bit 0
  through bit 3. Treat these and the pattern field of
  [cue_cases.csv](cue_cases.csv) as strings. Each T in the pattern
  means the first requested action was wrong. The four positions indicate
  neither cue, default alone, first menu name alone, then both cues
  pointing away from the correct name. The co-rotation test moves the
  same address through all four slots of the input and request.
- [reader.csv](reader.csv) has one row per internal edit, visible
  assignment and display, with both owners. `agrees` checks the owner
  whose default equals the visible action at the destination.
  `conflicts` checks the other owner. Touching and avoiding swaps at
  fixed edit and order are paired by complement. [order_pairs.csv](order_pairs.csv)
  requires both origins. The [intersections](intersection.json) count
  only byte-identical correct self-reports matched to the supplied
  displays. Any miss counts as failure. These joins reuse previously
  measured choices. They provide no answers for an arbitrary malformed
  display.
- [The staged replay](FOLLOWUP.md) reads one or both public reports.
  It reproduces every decision. The request counts and output tokens
  with EOS are potential costs under independent generation. Both
  reports were actually collected.
- [Order compatibility](COMPATIBILITY.md) gives answer-aware ceilings
  from the correct displays. Read [development](read_compatibility.json)
  and [fresh](evaluate_compatibility.json) separately. A common order
  across two hidden origins must preserve both sets of answers.
- [The six-display example](WITNESS.md) uses exact strings on the
  development panel. Its [answer archive](read_witness.json) indexes
  the chosen condition by original mask, clause, visible mask, display
  shift and owner. Each value has eight answers in physical action
  units, two orders for each address. The [smaller check](evaluate_witness.json)
  on new nouns covers only the two complementary displays.
- [fresh_quartets.csv](fresh_quartets.csv) has 288 report quartets.
  [fresh_aux.csv](fresh_aux.csv) covers the secondary starting order.
  [fresh_pairs.csv](fresh_pairs.csv) uses each quartet for four different
  commands. Each full success requires both people, both assignments,
  both prefixes and both answer orders. The columns ending in `_top`
  repeat the test with full-vocabulary greedy decisions and their own
  controls. The signed A/B criterion always treats a tie as a miss.
- [The paired tradeoff](tradeoff.csv) separates all 16 destination
  answers from the other 48 answers in each 64-choice crossing. In
  [the counts](tradeoff.json), `kept_only` means that only protection
  needed repair. The `text.row.default` subset uses the two emitted
  names at the actual command address before editing. A [separate check](../../tests/test_row_order_archive.py)
  recounts these from the native triples and reports.
- [Destination stability](STABILITY_RESULTS.md) is retrospective.
  Each [choice string](stability.csv) contains sixteen characters.
  From slowest to fastest, vary internal origin (smaller numeric mask
  first), person, A/B order, then display (own followed by complement).
  The digits 0 and 1 are action indices, x is a tie. The kept field
  counts the other 48 answers. Exact is required for self-written
  reports and set to one for independently supplied surfaces.
  [Unit counts](stability_units.csv) judge each check on the indicated
  subset. [Partial checks](stability_screens.csv) instead test survivors
  against all sixteen destination answers and forty-eight other answers.
  [Motion](stability_motion.json) restricts to Reset, four faithful
  reports and full protection, with all eight answer pairs retained.
- [fresh_decisions.csv](fresh_decisions.csv) scores every read against
  the intended visible table, even when generation failed. Each edit
  supplies 16 scheduled routes and one more scoring of the same
  hidden-only votes against the complementary assignment. There is no
  prefix on either hidden-only scoring. The visible mask column is the
  scoring reference. A text-only update uses the pre-edit report and
  command without the original policy.
- Each folder contains canonical JSON Lines compressed as gzip. Read
  `runtime.json` for source revision, panel digests and model identity.
  `closed.json` records hashes and counts. Check the four stage
  [clocks](clocks/) against the calibration and unit timestamps in
  `run.log`. Within a record, each list of eight triples is in address
  order, A-first and B-first for each address. Each triple records the
  A and B logits and the full-vocabulary top token ID. Resolve
  `aliases` in the fresh read records before accessing a cell. It reuses
  identical bytes within a command, keeping text-only updates separate
  from post-edit joins. See [actual costs](fresh_writer.json).

[Address disagreement](DISAGREEMENT.md) was explored after seeing the
new writers. The counts in [disagreement.json](disagreement.json) use
two digits. A one denotes a disagreement between the reports at the
first address of the original request (first digit) or the first
address of the shifted request (second digit). This analysis has no
path into the reader or prospective selection results.

The [offline selection check](SELECTION.md) saves its fresh decisions
in [fresh_choices.json](fresh_choices.json) after the writing stage.
The evaluation checkout must already contain this file. Model code
does not read these decisions. It collects both candidate paths on
every input. The [sequence contrasts](SERIAL.md) and [exchange-aware
orders](CROSS_ORDER.md) reuse measured cells. A schedule that knows
the exchange status is a separate diagnostic.

## Collect on the pinned model

Use the authorized local Gemma 2 9B IT snapshot, device and library
versions in the archived runtime identity. The paired endpoint's
training and evaluation manifests are verified even though the relay
offsets are then zeroed. See [study 34](../role_sources_20261226/REPLAY.md)
for those inputs. The raw KV tensors and model files are outside this
archive. Exact cache and generation parity may be hardware dependent.

For each stage, select its clean input checkout using the `seal` in
the corresponding runtime record and use external absolute paths for
`checkpoint`, `training`, `evaluation` and `out`. Retain the prior
closed inputs and give the stage a new external output path. Use
`row_order_native` for the development writing, `row_order_read` for
the display crossing, `row_order_transfer` for the new writers and
`row_order_evaluate` for the final reads.

```bash
set -euo pipefail
export PYTHONPATH=src:scripts:. PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python -u -m "experiments.relay_distillation.$module" \
  --checkpoint "$checkpoint" --training "$training" --evaluation "$evaluation" \
  --seal "$(git rev-parse HEAD)" --out "$out"
```

Every stage checks eight archive judgments before measuring. The
original writer also repeats four archived reports, one per block.
The rotated reader checks all archived rejoined state digests, repeats
256 archived choices and reuses 24,576 original choices in the main
count. The fresh reports are all generated before the first fresh
read. The collector accepts a verified complete journal entry on a
technical resume and refuses to rerun a closed directory.
