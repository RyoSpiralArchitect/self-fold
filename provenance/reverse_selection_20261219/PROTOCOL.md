# Can a stable reverse example help a failed transfer?

Prospective development experiment. The [preceding study](../double_selection_20261218/RESULTS.md)
lost complete transfers when it replaced single failures with failures in both
directions. The [next proposal](../double_selection_20261218/NEXT.md) keeps the
failed direction and the initial layout, and looks for a contrast in the reverse
direction. We predict better decisions on the failed side without losing the
reverse or the three protected rows. A competing prediction is that a stable
reverse offers little gradient and that training on order-sensitive cases is
more useful. The signal cannot establish whether a decision is correct.

## Units and restrictions

Use the [fixed bank](../../experiments/relay_distillation/reverse_selection_panel.py)
of 108 new noun heads. Adjectives, report template, display (2, 0, 1, 3) and
the two orders of the role clauses stay the same. Enumerate six balanced
four-row assignments per action pair. The two donors have the same four rows
and opposite defaults. For each edit row independently, apply the donor's own
default, then replace the report prefix with the opposed donor's report before
asking questions. An endpoint qualifies with 16/16 correct answers (two donors,
four rows, both answer orders). This step uses gold answers. Keep every pair
of distinct qualifying endpoints within a table and clause order. Keep failed
endpoints, empty blocks and all ties. No replenishment.

To move an edit i → j, start from the i state and scale the differences in
keys and values from that same donor's separate j edit at positions 396, 398,
399 and 403. Unit gains must reproduce the direct copy exactly. Do not recompute
the suffix. Evaluate both directions independently. Neither uses the other
direction's output. No generated reports or sequential updates are tested.

## Measurement order

1. Measure the 15 acquisition blocks in Alder, Spruce and Willow (120 tables
   per pool). Seal the qualifying directions in Git before the copy screen.
2. Run exact copy on every eligible direction. Seal all three selections before fitting.
3. Fit all batches separately, including identical draws under different labels.
   Retain all intermediate histories. Seal the final gains before opening the test endpoints.
4. Qualify Coast and Ridge (six blocks per half, 288 tables total). Seal all
   eligible directions before measuring learned transfers there.
5. On one common test panel measure exact copy and every fit. At the end,
   separately measure two known failures from the previous archive, clause 1
   in both cases. In fish-06 move OFF/OFF → ON/ON, tracking the untouched OFF/ON
   row. In brushes-03 move OFF/ON → ON/ON, tracking the untouched ON/OFF row.
   Verify the copy outputs against the original archive. Exclude these two
   directions from all fresh estimates. The independent challenge stays closed.

## Selection and compute

A direction is flagged when both donors give the same action at j and every
donor answers each row decisively and consistently across the two answer orders.
Use action identities. No gold decisions, teacher values or margin magnitudes
rank examples. For each pool use the eight seeds 121711 through 121718.

- **Random** takes the first six distinct pairs ordered by ascending SHA-256
  of `seed/pair/uid`, with uid the lower-index to higher-index direction ID.
- **Either** uses the [same rule as before](../reciprocal_selection_20261218/double_priority.py).
  Starting from Random, visit slots once, replacing only zero-flag pairs with
  the first compatible unused pair that has at least one flag.
- **Reverse** starts from Either and applies the [archived proposal](../double_selection_20261218/reverse_check.py)
  unchanged. Zero-flag and two-flag slots stay fixed. In a one-flag pair, prefer
  a stable reverse where donors differ at the destination only. Require no ties
  or order flips in either direction and no donor split outside the destination
  in either direction. Keep the flagged direction and all four original action
  indices identical to the slot in Either. Visit slots once and replace only
  those that fail this preference, with the first compatible unused preferred pair.

All substitutions preserve the unordered row pair and clause order in each
slot and equality of table IDs and action-pair IDs between every two slots
within a draw. Actual words can change. If no replacement is possible, keep
the slot. Report overlaps between draws separately. Fit both directions of
each pair in sorted direction-ID order. For fewer than six pairs use all
available pairs and skip empty pools. A missing full budget, no fresh panel
or an unchanged comparison in all eight draws of any required pool makes the
main test unmeasured. Include individual ties, even for identical batches.

Report the actual cost of screening all directions. Separately replay a
cold-start inspection that checks only compatible candidates, charging 16
judgments per distinct direction visited per draw. Random requires no screening
after eligibility. Either may stop on the first flag. Reverse inherits those
observations and must check the other direction where needed. Report the union
if each strategy cached its responses. Equal training budgets need not imply
equal acquisition costs.

Use Gemma 2 9B IT snapshot `11c9b309abf73637e4b6f9a3fa1e92e615547819`, the archived
paired reader and BF16 caches. Zero relay offsets. Verify model identity,
calibration, endpoint caches and logits. Only the 42 × 2 × 4 FP32 gains are
trained, starting at ones. The teacher signs come from the frozen model's
intact j edit. Use the existing [learner](../../experiments/relay_distillation/edit_learning_native.py).
Minimize mean softplus(1 − sign × A/B margin) across all rows, donors and
presentations for four full-batch Adam updates at 0.1 with betas 0.9 and 0.999,
epsilon 1e-8, no weight decay, gains clamped to [0, 3]. No changes to the loss,
adaptive stopping, selection by score or retries for improvement.

One full fit uses 6 pairs × 2 directions × 16 judgments × 4 updates = 768
training judgments. The cap is 72 fits, 288 updates and 55,296 training
judgments. Separate endpoint checks, calibration, intact replays, copy checks,
fresh transfers and the two previously exposed cases.

## Decisions fixed before qualification

A complete direction restores i (4/4), uses the correct default for both
donors at j (4/4) and preserves both uninvolved rows (8/8). Ties fail.
A new retention loss is a direction where copy answered all 12 non-target
choices correctly and the fit misses any of them. Count it once. For the
table mean average complete-direction fractions within each table, then
give each eligible table one vote.

Compare Reverse with Random and Reverse with Either in each of the three
pools over the same eight seeds. Require a strictly positive paired mean
difference in complete-direction counts, a strictly positive difference
in the equal-table mean using exact fractions, and a nonpositive difference
in new retention losses. **All six comparisons must pass.** Report Either
versus Random separately. Also report absolute strict success versus copy
per fit (more gains than losses, gains on at least two tables, no new retention
losses). Report draws beating both controls on count and table mean with zero
new damage.

Secondary checks include paired wins, ties and losses, each test half, one-draw
and one-test-menu omissions, switched versus unchanged destination donors,
32/32 pairs by number of flags at copy, and damage by row including restoration.
For one-flag test pairs report recovery of the switch on the flagged direction,
retention of already correct reverses, and success on the remaining reverses.
Separate repeated losses from distinct ones. Shared tables and overlapping
batches preclude treating draws as independent trials. Restrict conclusions
to qualified constructed reports under this budget.
