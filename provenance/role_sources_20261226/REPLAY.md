# Replaying the three-source and report interventions

Start from the [protocol](PROTOCOL.md) and [scoring note](MEASURES.md).
The [four stages](clocks/) use their own clean input commits. The raw
measurements keep the reports, generated token IDs, termination conditions,
cache identities, physical lengths, unrounded A/B logits and greedy token
IDs. They omit the model weights and raw cache tensors. The optional Git
check needs the original input commits. Offline scoring needs neither the
Git history nor a model.

## Recount the saved choices

From the repository root with Python 3.11 or newer, run the following
commands. The steps through the starting-row comparison reconstruct or
check derived files without replacing different results. The separate audit evaluates
the expected label margins directly, including both menu orders for both
donors. It does not import the collection or scoring modules.

```bash
set -euo pipefail
export PYTHONPATH=src:scripts:. PYTHONDONTWRITEBYTECODE=1
pkg=experiments.relay_distillation
study=provenance.role_sources_20261226
python3 -S -m "$pkg.role_sources_panel" prepare
python3 -S -m "$pkg.role_sources_panel" qualify
python3 -S -m "$study.screen"
python3 -S -m "$pkg.role_sources_receipts"
python3 -S -m "$pkg.role_sources_reports"
python3 -S -m "$study.writing"
python3 -S -m "$pkg.role_sources_score_b"
python3 -S -m "$study.boundaries"
python3 -S -m "$study.crossed_reports"
python3 -S -m "$study.writer_errors"
python3 -S -m "$pkg.role_sources_cross"
python3 -S -m "$pkg.role_sources_score_a"
python3 -S -m "$study.attribution"
python3 -S -m "$study.reversal"
python3 -S -m "$study.start_rows"
python3 -S -m "$study.overlap"
python3 -S -m "$study.audit"
python3 -S -m "$study.seals"
```

With the repository's development and model dependencies installed,
`python -m pytest -q tests/test_role_sources*.py` also exercises the
interventions on small synthetic caches without downloading a model.

## Read the records

Each block fixes four pairs of action names and 24 tables. A table has
two clause orders and two owners. The 96 intact records per block contain
all four commands. Qualification requires all eight choices per owner at
each of the two ends of a directed move. This step pairs an edit with
the opposite report. It differs from the aligned, uncut control in part B.

Each generation record binds one source to both requests at both cuts.
`P` retains the full report. `Z` retains its last eight positions. The
request includes both action names. The report completion gets neither
the edit instruction nor the questions. Generation can reach EOS before
the cap, and an empty or capped text still goes to every scheduled read.

In `read`, each source record contains 4 edits × 42 routes. Each cell has
eight triples `[A logit, B logit, greedy token ID]`. Order runs first over
OFF/OFF, OFF/ON, ON/OFF, ON/ON, then over the two answer orders within
each row. A positive margin chooses the first displayed action and a
negative one the second. A zero margin fails. The raw greedy ID comes
from the full vocabulary and never breaks a tie. A `.visible` score on
a crossed report requires the partner's three rows. The score without
that ending compares the same choices with the initial owner's table.

In `move`, each record fixes one table and one ordered pair of distinct
rows. Prefix codes such as `c1d0` give **absolute** clause order and donor.
A patch pairs a recipient and a supplier in that order. The prefix code
inside `answers` identifies the final read. A tail hash is shared across
all these reads. The table header binds it to the original and incoming
states. Control edits from the common four rows are made once. Repeating
a read at scoring time for the two possible owners creates no extra model
observation. All moves score the initial rows except at the destination
*j*, which takes the original editor's default. The separate visible-table
score changes all protected targets on the complementary prefix.

The four digits in `exchange.json` are **relative** flips, from left to right
for the supplier's donor, supplier's order, visible donor and visible order.
For example, `0010` uses the owner's positions and the other donor's report,
both at the original order. `0000` aligns the three inputs. Neutral codes
give only the final two bits. A probe ending in `/0` keeps the supplier,
and `/1` reverses it. Both use the original order for the supplier.
A transition `gained` or `lost` goes from the named baseline to the new
condition. In `gain_changes` it goes from copy to the four-update gain.

The pattern tests hold the three absolute orders fixed while comparing all
four donor configurations. The stronger check requires a single rule over
all eight order triples. The switch tests change only one factor at a
time. For an editor switch, the second comparison reverses donor indexing
so that the same absolute supplier and report stay in place. A switch
marked `follows` moves with the named donor, or with the first name for
an order intervention. `inverse` moves the opposite way. Both require
a clean switch by both owners under both answer orders. The protected
counter checks every other row on both sides of that same intervention.

In `attribution.json`, `on_success` holds the directions passing the old
`0010` condition fixed. Each change starts there. A reversal requires
both owners to switch actions in both menu orders. For the editor-order
change we consult the other order even if it did not itself qualify.
The gained and lost subsets use the arm that passed. These comparisons
condition on the outcome. The full panel remains the reference.

The [supplier switch](REVERSAL.md) scores the destination by the donor of
the four positions. Its 32 judgments include both suppliers for each
original editor. The [starting-row comparison](START_ROWS.md) counts how
many of three possible starting rows permit a switch for a fixed destination.
Its arrays have four bins from zero to three, including zero successes.
The independent audit reconstructs these from the absolute actor IDs.
The post-hoc overlap check compares both initial assignments and all
three possible starts with the report results on the same pair. It also
checks all three clause orders independently on full prefixes. See the
[worked examples](EXAMPLES.md).

## Native collection

Use the logged Gemma 2 9B IT snapshot, paired writer and closed training
and evaluation directories with the pinned Torch and Transformers versions.
The wider host setup is described in the [previous study](../reciprocal_loss_20261224/REPLAY.md).
The training directory authenticates the historical endpoint. Every
stage zeros the relay offsets before measurement. Use offline mode, a
separate output directory per stage and the exact code revision recorded
in its `runtime.json`. The branch must be clean. The following commands
illustrate one stage at a time in its input checkout. Set `checkpoint`,
`training`, `evaluation` and `out` to external absolute paths.

```bash
set -euo pipefail
export PYTHONPATH=src:scripts:. PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
pkg=experiments.relay_distillation
data=provenance/role_sources_20261226
common=(--checkpoint "$checkpoint" --training "$training" --evaluation "$evaluation" --seal "$(git rev-parse HEAD)")
# Qualification only, in its own checkout.
for b in reed fern moss pine; do
    python -u -m "$pkg.word_transfer_native" qualify "${common[@]}" \
        --candidates "$data/$b/candidates.json" --protocol "$data/PROTOCOL.md" \
        --out "$out/$b/qualification"
done
# In the corresponding later checkout, set stage to write, read or move.
# Refresh common after changing checkout. Keep earlier receipts unchanged.
python -u -m "$pkg.role_sources_native" "$stage" "${common[@]}" --out "$out/$stage"
```

The writing stage requires the sealed intact screen. The report reads
require all four sealed writer blocks. The move stage repeats the first
archived pair under both gains before measuring the fresh panel. For
the two readout stages, restoring the opposed prefix must also recover
each of the 1,536 intact edited cache hashes from the fresh screen. These
are cache checks without further questions. Exact replay can depend on
the numerical backend. A parity failure stops the run. Keep an existing
closed measurement and any interrupted journal in place.
