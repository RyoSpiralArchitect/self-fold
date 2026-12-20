# Can a model protect the right row by weighting its own answers?

Prospective development experiment following the [row weighting proposal](../reverse_selection_20261219/NEXT.md).
In five archives a new disagreement among answers on the protected rows
coincided with every new retention loss. That check needed the answers
*after* learning. Here we ask two separate questions. Before training, which
of the three protected rows looks vulnerable? If the learner gives that row
more weight on each training example, does it preserve more rows on new tables?

**Prediction.** On a fixed training set, using each table's own probability
range will reduce new retention losses compared with both uniform weighting
and the priorities from a matched table. We expect no drop in complete
transfers, equal-table performance or correct destination choices. The
alternative is that the edited addresses and initial layout already predict
the vulnerable row. Swapping priorities would then work as well. A further
possibility is that the shared gains trade destination accuracy for retention.
We will report all outcomes, including zero events and adverse effects.

## Scope and order

Use the [fixed menu bank](../../experiments/relay_distillation/row_priority_panel.py).
Its 108 distinct noun heads are disjoint from earlier edit-selection banks.
Modifiers, the four balanced rows, display order (2, 0, 1, 3) and two orders
of the role clauses follow the previous study. Each menu has six assignments
with each of its two actions in two rows. Two donors share all four rows and
have opposed defaults. Each endpoint applies that donor's own default to one
row, then substitutes the opposed report before the question. Require 16/16
intact choices per endpoint, crossing donors, rows and both A/B presentations.
This step uses gold answers. Keep all eligible ordered pairs of distinct
endpoints within a table and clause, all failures and all empty blocks.

1. Seal this protocol, code and all menus, then qualify the three acquisition
   pools Hazel, Aspen and Beech. Each offers five blocks of 24 tables.
2. Commit eligibility, then measure exact copy for every eligible training
   direction. A transfer i → j starts in the i edit state and takes four K/V
   positions (396, 398, 399, 403) from the same donor's separate j edit.
   No suffix is recomputed. The opposite transfer is an independent fork.
3. Commit every training batch, priority vector and matched swap before fit.
   Train all three methods for every feasible draw. Preserve every trajectory
   and seal all final gains before opening the fresh evaluation endpoints.
4. Qualify Glen and Delta, six blocks of 24 tables each. Seal the eligible
   directions before measuring their transfers. No test logits enter training.
5. On this single fresh panel measure copy and all final fits. Recheck
   the prior disagreement detector and probability-range prediction here.
   No historical cases, generated reports, sequential edits or independent
   six-check challenge enter this run.

## Protected rows and matched samples

For each direction, align the A/B scores on each row to action 0 by changing
the sign of the A minus B margin in reversed presentation. On each row other
than j, take the maximum minus minimum of the sigmoid of the four margins
(two donors × two orders). Use the [archived implementation](../reverse_selection_20261219/priority_check.py)
including its mirrored sigmoid for numerical stability. Allocate 0.5 to each
protected row, then split 1.5 equally among the largest ranges, including
exact ties. The destination always gets 1. Thus the usual vector on the
protected rows is (2, 0.5, 0.5) up to permutation. All four decisions on a
row get its weight. Priority uses no target sign, correct action or post-fit
response. Screening nonetheless requires qualified endpoints, the structural
layout and access to both donors and both orders.

Use the archived matched draw function unchanged, with seeds 121711 to
121718 per pool. Identify each reciprocal pair by its low-to-high direction
ID. Within a pool, form all ordered-by-ID pairs of these pairs with the
same clause order, same two edited rows, same four initial action indices,
different noun heads and different priorities in at least one direction.
Order these matches by ascending SHA-256 of `seed/risk/firstID/secondID`.
Take the first combination of three matches with six distinct noun heads.
If a pool cannot supply three such matches, record the shortfall, omit the
affected fits and mark the overall primary test unmeasured. No fallback
sampling, added nouns, refits based on results or selection within a trajectory.

For each matched draw use the same six reciprocal pairs and sorted twelve
directions in each condition. Keep example order, teacher signs, model,
initialization, prompts and update count identical.

- **Uniform** assigns one to every row.
- **Own** assigns each example the priorities from its own copy responses.
- **Swap** exchanges the two Own vectors inside each match separately for
  i → j and j → i. Each row, address, clause and layout therefore receives
  the same total weight under Own and Swap. The two tables can have different
  modifiers and tokenizations. The contrast estimates the use of this
  example's own priority given those structural matches.

All three arms use examples selected for priority contrast. Uniform is the
equal-weight baseline on this enriched set. Report matching support, overlap,
unchanged directions and screening costs. Do not equate 24 draws with 24
independent test panels.

## Fixed computation

Use frozen Gemma 2 9B IT snapshot `11c9b309abf73637e4b6f9a3fa1e92e615547819`,
the previous native paired host, BF16 caches and zero relay offsets. Verify
calibration, intact cache and logit replay, exact copy and prompt alignment.
Train 42 layers × 2 K/V × 4 positions = 336 FP32 gains starting at one.
Each intact j edit supplies the frozen teacher's A/B sign. Apply row weights
to the per-choice softplus(1 − sign × A/B margin) before averaging over
all 192 choices. Their weights sum to 192. Use four full-batch Adam updates
at 0.1 with betas 0.9 and 0.999, epsilon 1e-8, no weight decay, gains clamped
to [0, 3]. Freeze the weights before step one. Run all arms separately even
if some inputs recur. Recompute the initial objective from the copy screen.

Maximum 72 fits, 288 updates and 55,296 training choices. Count the
82,944 intact qualification judgments, copy screen, calibration, intact
replays, parity reads and fresh transfer decisions separately. Retain any
interrupted records. An infrastructure recovery must retain the sealed
input and cannot change selection or improve a score by retrying.

## Primary decision

A complete transfer answers all 16 choices correctly. This restores the old
row i (4/4), writes the correct donor default to j (4/4) and preserves both
other rows (8/8). A new retention loss starts with all 12 non-target choices
correct at copy and ends with at least one of them wrong. Count each affected
direction once per fit. Ties are wrong. Average within table, then give each
eligible table one vote for the equal-table metric. Require both directions
complete for reciprocal success (32/32), a separate secondary outcome.

Pair Own with Uniform and Own with Swap within each pool and seed. Over
eight draws per pool, require **strictly fewer new retention losses** and
**no decrease** in complete-direction count, exact equal-table mean or
number of directions with all four destination choices correct. All six
pool-by-control comparisons must pass. A tie in retention does not pass,
even with zero losses on both arms. If no eligible test directions or no
directions initially protected exist, the test is unmeasured. Report
descriptive results by test half and pooled across all matched draws.
Also count repairs of initially incorrect destinations with perfect
non-target retention both before and after. No secondary result can
override the primary decision.

## Separate prospective diagnostics

- Recheck the [archived disagreement rule](../reverse_selection_20261219/DETECTION.md)
  against the new loss definition for every fit and direction. An alert
  requires unanimity on each protected row at copy, then a tie or a split
  on any protected row across two donors and two presentations. Report
  the full confusion matrix, shared wrong answers, and distinct directions.
  This check uses the post-training questions and is not predictive.
- For Uniform first, count affected direction-row combinations and count
  occurrences across fits separately. Among initially protected directions,
  credit the pre-fit maximum range with one vote divided among tied rows.
  Compare with always selecting i and with the mean vote from *other*
  eligible, initially protected test tables matched on clause, i, j and
  layout, excluding the same action menu. Report the support for that
  conditional comparison. Credit a row only when it actually lost a choice.
  Also report denominators across all protected rows. A high hit rate
  conditional on damage does not demonstrate advance warning of which
  directions will fail. No test-side diagnostic changes the training data.
