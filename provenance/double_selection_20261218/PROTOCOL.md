# Do two failed directions teach more than one under matched exposure?

Prospective development experiment. The [previous comparison](../reciprocal_selection_20261218/RESULTS.md)
found an 8/8/8 split on complete transfers when prioritizing pairs with at least
one stable donor collapse. Pairs with collapse in both directions were difficult
after fitting, but the two methods selected almost the same number of them.
We test the [specific substitution rule](../reciprocal_selection_20261218/NEXT.md)
on fresh candidates and held-out reports. The previous observations and dry
draws are excluded from all fits and performance estimates.

Our prediction is that extra practice distinguishing opposed defaults in both
directions will improve complete transfers and table means without increasing
damage outside the destination. A competing prediction is that replacing a
successful or order-sensitive reverse direction removes useful supervision
for keeping the other rows intact. Difficulty at copy may be a poor measure
of an example's training value.

## What is fixed

Use the [new noun bank](../../experiments/relay_distillation/double_selection_panel.py).
All 108 heads differ between action pairs and from the previous transfer banks.
Modifiers can recur. Keep the four-row English report and display (2, 0, 1, 3),
both orders of the role clauses and all six balanced assignments per pair.
The two donors have the same four rows but opposite defaults. Only constructed
reports are used. The independent challenge stays closed.

For each donor and each row, independently edit the row to that donor's default
and replace the report prefix with the other donor's immediately before asking
the questions. An intact edit qualifies only with all 16 answers correct
(two donors, four rows, both A/B presentations). This step uses the known
answers. Keep all unordered pairs of different qualifying edits from the same
table and clause order. Keep failed endpoints and empty blocks. No replenishment.

To move an edit i → j, start from the i state and add scaled differences in
keys and values from the same donor's separate j state at positions 396, 398,
399 and 403. No suffix recomputation. Unit gains must reproduce a direct splice.
The two directions in a pair are independent evaluations. No output is passed
from the first direction to the second.

## Order of measurement and locks

1. Measure the 15 acquisition blocks of 24 tables in Cedar, Maple and Birch.
   Seal the eligible directions in Git before the copy screen.
2. Collect exact-copy outputs for every candidate direction. Seal all selections,
   including identical draws under different labels, before fitting.
3. Fit every selected batch separately. Seal the entire trajectories and fourth
   post-update gains before opening the test endpoints.
4. Qualify North and South (six blocks each, 288 tables total) and seal every
   qualifying direction before measuring any learned transfer there.
5. On the common test panel measure exact copy and every fit. Never use a fresh
   test output to choose a model, replenish a pool or change a threshold.
   No exposed tables enter this evaluation.

## Selection

Use the [previously written rule](../reciprocal_selection_20261218/double_priority.py)
unchanged. Convert the copy outputs to action identities. Flag a direction only
when each donor answers every row decisively with the same action across both
option orders and both donors choose the same action at j. Do not rank using
gold labels, teacher outputs or logit magnitudes. Use eight fixed seeds 121711
through 121718 per pool. Direction IDs and ranks retain the
[previous convention](../reciprocal_selection_20261218/PROTOCOL.md).

- **Random** takes the first six distinct pairs ordered by ascending SHA-256 of
  `seed/pair/uid`, where uid is the ID of the lower-index to higher-index direction.
- **Either** starts with Random. Visit its slots in order. At a slot with zero
  flags, replace the pair by the first available compatible pair in the same
  shuffle with one or two flags. Leave the slot alone if none is available.
- **Both** starts with Either. Visit slots once in the same order. Only replace
  a one-flag pair with the first compatible two-flag pair. Keep every other slot.
  Either and Both have identical sets of slots with at least one flag.

A replacement must be unused in the current draw and have the same clause order
and unordered row pair as the slot. For every pair of slots, equality of table
IDs and equality of action-pair IDs must each remain unchanged. Actual nouns
can change. This preserves reuse within a draw, not the number of unique pairs
across seeds. Include both directions of each selected pair in the fit, sorted
by direction ID. If fewer than six pairs exist, use all and skip empty pools.
A pool with no change of training set across all eight draws for a required
comparison, no full budget available, or no eligible fresh directions leaves
the main claim unmeasured. Keep all individual ties.

Report actual copy screening overhead separately. For a descriptive count of
cold-start query cost, Random needs no flags after qualification. Either may
inspect the lower-index direction first and skip the reverse on a hit. Both
can reuse those observations, but needs to resolve one versus two flags for
possible substitutions. Charge 16 judgments per distinct direction visited,
including failed candidates. Do not equate this calculation with runtime.

## Frozen learner and budget

Use Gemma 2 9B IT snapshot `11c9b309abf73637e4b6f9a3fa1e92e615547819`,
the archived paired reader, zero relay offsets and BF16 caches. Check model
identity, calibration, intact cache hashes and logits. Only the 42 × 2 × 4
FP32 gains are fitted. Start each fit at ones. The teacher signs come from
the frozen model's own intact j edit. Reuse the
[original learner](../../experiments/relay_distillation/edit_learning_native.py).
Check copy parity, minimize mean softplus(1 − sign × A/B margin) over both donors,
all rows and both orders with four full-batch Adam updates at 0.1, betas 0.9 and
0.999, epsilon 1e-8, no weight decay, gains clamped to [0, 3]. No extra penalty,
fallback, adaptive stopping or retries for improved performance.

Each full fit sees 6 pairs × 2 directions × 16 judgments × 4 updates = 768
training judgments. The cap is 72 fits, 288 updates and 55,296 training judgments.
Count endpoint checks, calibration, intact replays, copy checks and evaluation
separately. Training exposure is matched. Total inference cost can differ.

## Decisions fixed before qualification

A complete direction restores i (4/4), uses the correct default for both donors
at j (4/4) and preserves both uninvolved rows (8/8). Ties fail. A new retention
loss means one or more misses outside j on a direction with all 12 non-target
choices correct at copy. Count a direction once even if multiple rows fail.
For the table mean average complete-direction fractions within each table,
then give each eligible table one vote.

Compare Both with Random and Both with Either within each acquisition pool
over the same eight seeds. Require a strictly positive mean difference in
complete-direction counts, a strictly positive difference in the equal-table
mean (use exact fractions), and a nonpositive difference in new retention
losses. **All six comparisons must pass.** Report Either versus Random separately.
Also report per-fit strict success versus copy (more gains than losses, gains
in at least two tables, zero new retention losses). This checks absolute
protection separately from relative changes in risk.

Report paired wins, ties and losses, each test half, one-menu and one-draw
omissions, sample overlap, protected rows and the donor who must switch versus
the donor who must stay. Count both directions correct (32/32), overall and
by zero, one or two copy flags. Decompose differences in 16/16 scores by
the losing method's missed switch, stay, both donors, off-target only, or
mixed errors. Distinguish repeated from distinct losses. All are secondary.
Repeated evaluation on the same tables and overlapping training draws do not
supply independent tests. Restrict conclusions to the qualified directions,
the observed reports and this fixed four-update budget.
