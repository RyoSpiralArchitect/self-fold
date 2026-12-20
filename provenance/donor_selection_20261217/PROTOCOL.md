# Can stable failures to separate opposed defaults guide learning?

Prospective development experiment following the [answer-order study](../active_edit_20261217/RESULTS.md).
In that study 32 of 55 copy failures in the training pools were stable across answer orders.
Every one of these chose the same action for the two opposed defaults at the destination.
The previous selection criterion failed. Here we change **only the selection policy**.
We predict that prioritizing such failures will give more complete transfers than uniform
sampling, with no increase in newly damaged directions. An alternative is that selection
just overrepresents difficult destinations or buys more writing at the expense of retention.

## Fixed scope and sequence

Use the [fixed menu list and selection code](../../experiments/relay_distillation/donor_selection_panel.py).
The 108 action pairs have distinct head nouns, disjoint from the earlier transfer banks.
Modifiers, six balanced initial tables per pair, both role-clause orders, two opposed
donors, the English template, row display (2, 0, 1, 3) and operation wording recur.
Run in this order, with the outputs of each stage fixed in Git before the next stage.

1. Qualify 15 blocks of 24 tables. Ash, Elm and Oak are three disjoint acquisition
   pools of five blocks each. Fix the complete list of eligible directions.
2. Run the exact-copy screen on every eligible direction. Lock all five samples for
   each of eight seeds per pool, including repeated samples across seeds or methods.
3. Fit every selected batch from exact copy. Save all four updates and fix the weights.
4. Only then qualify the 12 new East and West blocks (144 tables each). Fix all
   eligible directions before testing transfers. The primary panel is their union.
5. Score every fit on that common panel with exact copy and the [original four-update
   gains](../edit_learning_20261212/fit/traces.json) as references. Separately test
   the six previously exposed directions on [boards 10](../active_edit_20261217/test4/qualified.json)
   with identical arms as a recurrence check. This table never enters selection, fitting,
   aggregation or gates on the new panel.

A block has 96 constructed reports and 3,072 intact judgments. For each table and
clause order, edit each row separately on each donor. Just before reading, replace
the report prefix with the opposite donor's. A row is eligible if the edit gives
16/16 correct forced A/B judgments (both donors, all four rows, both answer orders).
Keep all ordered pairs of distinct eligible rows. Keep all failed screens including
empty blocks. No replacement tables, repeated attempts for performance, selection
of best seed, early stopping or access to the independent challenge.

Use frozen Gemma 2 9B IT snapshot 11c9b309abf73637e4b6f9a3fa1e92e615547819,
the same paired endpoint and zero relay offsets. Check archived model, calibration,
prompt, cache and logit identities. For each transfer i → j, start from the i edit
and take only K/V positions 396, 398, 399 and 403 from the same donor's separate
j edit. Scale the difference from the recipient by one FP32 gain per layer, K or V,
and position (336 total). Gain 1 must match a literal splice. No suffix recomputation.
Questions and action labels are unavailable to this transformation.

## A paired selection experiment

One draw uses k = min(12, number eligible) distinct directions without replacement
in one pool. Both donors travel together. No fit on empty pools. Use seeds 121711
through 121718. Share the order from ascending SHA-256 of UTF-8 "seed/id" across
policies for each seed. The ID is the donor-zero report ID, menu order, i operation
and j operation joined by colons. Break all priority ties by this same order.

Convert each copy decision to a physical action using the A/B order. Ties are
indeterminate. A **stable collapse** requires all eight donor–row pairs to give
decisive and identical actions across the two orders within each pair, and both
donors to give the same action at j. Record any stable donor differences on the
other three rows separately. Stability alone cannot certify correctness. No gold
answer, intact teacher choice, trained model or margin size determines priority.
The earlier eligibility step does use the policy answer key.

| Method | Quotas for (clause, i, j) | Priority within quotas |
| --- | --- | --- |
| collapse | induced by putting stable collapses first globally | stable collapses first |
| random | induced by the uniform shuffle | uniform shuffle |
| matched | exactly the collapse quotas in that draw | uniform shuffle |
| within | exactly the random quotas in that draw | stable collapses first |
| flip | previous rule, global top k | most decisive name changes across answer orders |

If a priority class is too small, fill the remaining slots in shuffle order.
Count how many examples, unique tables, directions, actual copy failures and stable
collapses each method acquires. Record identical draws and overlap. Sorting by ID
before fitting ensures identical batches consume identical data in identical order.

## Training and readout

For each draw, take signs of the frozen model's own intact j choices on both donors,
all rows and orders. Fit exactly four full-batch Adam updates from ones, LR 0.1,
betas 0.9 and 0.999, epsilon 1e-8, no weight decay, clamp to [0, 3]. Use the existing
mean softplus(1 − teacher sign × A/B margin) objective and BF16 caches. Verify
differentiable/native copy parity at the first step. No retention regularizer or
inference fallback is introduced. At k=12 each fit uses 768 training judgments,
up to 120 fits and 92,160 training judgments in all. Report intact and transfer
screens, parity, calibration, replays and evaluation separately. Uniform sampling
alone could omit the copy screen.

Reconstruct the required map using the editing donor's default at j and the initial
actions elsewhere. A complete direction requires all 16 judgments, including
restoration at i (4), writing at j (4) and preserving the untouched rows (8).
Ties fail. A retention loss is a direction with 12/12 correct non-target judgments
under copy that loses any of those judgments. Also report lost full transfers,
individual non-target row losses, all-directions-correct tables and gains versus
copy. The original strict per-fit screen still demands more gains than losses,
gains on at least two tables and zero retention losses.

## Decisions fixed before inference

The primary contrast is **collapse minus random** on the combined fresh panel.
For each pool average the eight paired differences in full direction count,
equal-table mean success fraction and count of retention losses from copy.
Require positive differences on both success measures and a nonpositive difference
in retention losses in **each** pool. No pooling away a failed pool. If a pool
has at most 12 directions or the test panel is empty, the overall comparison is
unmeasured. Equal results do not demonstrate superiority. No threshold depends
on the observed number of passing directions.

Use the same comparisons for collapse versus matched and within versus random
to distinguish selection inside movement strata from changing their frequencies.
Require both quota-controlled comparisons to pass in all pools before attributing
a robust benefit to ranking within strata. Compare collapse versus flip, and matched
versus random, as diagnostics. Report paired wins, ties and losses, each half, the
sensitivity of the table difference to dropping one action pair at a time, and
whether copy failures in the stable-collapse stratum are repaired. Show retention
by row and on the earlier boards case. Never use these diagnostics to switch the
primary method. The paired draws share many training examples and every evaluation
table. They describe acquisition variability conditional on these panels. They
are not independent replications of the underlying tasks.

This is filtered self-distillation on a constructed report. It requires two intact
edits of one donor, measures retention only on this task, and cannot establish
a free-report round trip, editing from one state alone, or total cost savings.
