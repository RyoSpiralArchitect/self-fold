# Can training on both directions preserve the rows an edit must leave alone?

Development comparison fixed before collecting new model outputs. In the
[previous study](../donor_selection_20261217/RETENTION.md), prioritizing stable
failures to distinguish two donors selected 140 writes to ON/OFF and just 50
restorations there. That row accounted for all 75 new retention losses in that
arm. Those repeated losses spanned ten directions in nine tables. The imbalance
suggests an experiment. It does not show why those rows failed.

**Primary prediction.** At equal update and training-choice budgets, prioritizing
reciprocal pairs where either direction fails to distinguish opposed defaults
will beat random reciprocal pairs on complete transfers and table means without
increasing retention losses in any acquisition pool. A competing prediction is
that the apparent benefit of choosing hard transfers came from changing the mix
of movements. Balancing directions could remove that gain or concentrate the
training set on too few tables.

**Separate prediction about balance.** Compared on the same fresh panel with the
previous directed priority rule, reciprocal priority should reduce new retention
losses on ON/OFF. Report the cost in complete transfers even if this holds.
Pairing changes which tables are seen and can dilute the failure signal. A difference
between these policies alone cannot identify a causal effect of row frequency.

## Task, eligible units and data flow

Keep the previous English report, order of rows (2, 0, 1, 3), role clauses in
both orders, four operations, two opposed donors and both A/B presentations.
Use the [fixed bank and selection rules](../../experiments/relay_distillation/reciprocal_selection_panel.py).
All 108 head nouns are new across these and earlier edit-transfer banks. Modifiers
recur. Each action pair has six balanced initial assignments to the four rows.
Qualification and evaluation use the constructed reports directly. There is no
free generation and the separate challenge remains closed.

With each donor, edit each row separately to that donor's default. Immediately
before asking the questions replace the report prefix with the opposite donor's.
An edit is eligible if both donors answer all four rows correctly in both orders
(16/16). This filter uses the known policy answers. Keep all pairs of distinct
eligible edits on the same table in the same clause order. Keep failed endpoints
and empty blocks. No replenishment.

For one direction i → j, start from the i edit and take K/V at positions 396,
398, 399 and 403 from the same donor's separate j edit. Multiply the difference
from the recipient by one FP32 gain per layer, key or value and position. Gain
one is a literal splice. The transformation has no question or action-label
inputs. Do not recompute the suffix. A reciprocal pair consists of i → j and
j → i evaluated separately from the two intact states. Neither output feeds
into the other. The two directions are not a sequence of edits.

1. Qualify 15 blocks of 24 tables in three disjoint acquisition pools (Fir,
   Yew, Bay). Lock the list of eligible endpoints and directions in Git.
2. Measure exact copy on every eligible direction. Lock all six selections for
   each pool and seed, including duplicates across policies or draws.
3. Fit every selected batch separately and lock the complete traces and gains.
4. Only then qualify the 12 fresh blocks (Lake and Hill, 144 tables each).
   Lock all eligible directions before evaluation. No fit or selection on these tables.
5. Evaluate all fits, exact copy and the [archived four-update gains](../edit_learning_20261212/fit/traces.json)
   on their union. In a separate block evaluate the ten previously exposed
   directions with new three-row loss under the earlier collapse selector from
   [the previous ledger](../donor_selection_20261217/row_losses.csv). This block
   cannot enter training, primary estimates, table means, selection or decisions.

## Selection

Use the same eight seeds 121711 through 121718 as in the previous comparison.
For each direction convert the copy A/B answers to action identities. Flag a
direction if every one of the eight donor-row pairs is decisive and stable
across option orders and both donors choose the same action at j. Do not rank
by correctness, margin, teacher sign or any fitted output. A pair receives
a single binary flag if either direction is flagged. Both directions flagged
has exactly the same priority as one. A kind of pair is specified by the clause
order and **unordered** pair of row indices.

A direction ID concatenates donor-zero report ID, menu order, old operation
and new operation with colons. A pair ID is the literal prefix `pair/` followed
by the direction ID with smaller row index first. Order candidates by ascending
SHA-256 of UTF-8 `seed/id`. Share this shuffle within each pool and seed across
all reciprocal methods. Priority moves the flagged items to the front, preserving
shuffle order among equals. Fill any shortfall from the remaining items in that
order. Take six distinct pairs, keeping both directions of each. In quota controls
use the indicated draw's exact count in each kind with no replacement. For the two
directed comparators use the same seed with the previous direction-ID shuffle
and select 12 distinct directions, allowing reciprocal coincidences.

| Method | Sampling unit | Counts by kind | Priority |
| --- | --- | --- | --- |
| active A | pair | from global pair priority | flagged pairs |
| random D | pair | from pair shuffle | uniform |
| matched B | pair | same as A | uniform within kind |
| within C | pair | same as D | flagged pairs within kind |
| single | direction | previous global priority | flagged directions |
| uniform | direction | previous shuffle | uniform |

A pair always contributes two different directions. In all four reciprocal
policies the counts of writing and restoring each row must match exactly per
draw. If fewer than six pairs exist use all directions, and skip empty pools.
At most six pairs in any pool, or no fresh direction, makes the overall selection
claim unmeasured. Use the same sorted order of direction IDs for all fits.

## Frozen training and measurement

Use the archived paired reader, zero relay offsets, frozen Gemma 2 9B IT snapshot
`11c9b309abf73637e4b6f9a3fa1e92e615547819`, BF16 cache, identical controls and
the existing [training code](../../experiments/relay_distillation/edit_learning_native.py).
Check all intact replays against the original native cache hashes, choices and logits.
Only the 336 gains are trained. Start each fit from ones. Use the frozen model's
own intact j choice signs on both donors, all rows and both orders. Minimize
mean softplus(1 − sign × A/B margin) for four full-batch Adam updates at 0.1
with betas 0.9 and 0.999, epsilon 1e-8, no weight decay, clamp to [0, 3].
Require first-step copy and native logit parity. Keep all steps and evaluate
the fourth post-update weights. No protection term, inference fallback,
outcome-dependent stopping, best seed selection or retries to improve scores.

Every full fit sees 12 directions × 16 judgments × 4 updates = 768 training
choices. The cap is 144 fits, 576 optimizer updates and 110,592 training choices.
Separate qualifications, controls, replays, parity checks and transfer evaluations
from this count. Uniform selection alone could skip the copy screen.

## Scores and decisions

Count a complete direction only when the old row i is restored (4/4), each
donor uses their default at j (4/4) and both other rows stay correct (8/8).
Ties fail. A new retention loss is a direction with all 12 non-target answers
correct at copy that loses any of the 12. Count row losses separately, including
the prespecified ON/OFF row. Keep the original strict per-fit screen of more
gains than losses versus copy, gains on at least two tables and no new retention
loss. Report both directions complete (32/32) per unordered pair as a secondary
measure, plus how many tables pass every eligible direction.

For each pool take eight paired differences on the common fresh panel. Require
strictly positive means for complete direction count and equal-table mean success
fraction and a nonpositive mean difference in new retention losses in **each**
pool. Weight each table equally after averaging its eligible directions. Use
exact fractions for ties. Never pool away a failed acquisition pool.

- Primary comparison is A minus D. Separately require A to pass against uniform
  directed draws before claiming an advantage over both random baselines.
- Attribute a robust improvement to ranking within kinds only if both A minus B
  and C minus D pass in all pools. Report B minus D and the two-path
  [arithmetic decomposition](../donor_selection_20261217/CONTRASTS.md).
- Report A minus single, D minus uniform and single minus uniform on the same
  panel. The separate prediction on ON/OFF requires fewer mean new losses of
  this row among directions with previously perfect retention under A than
  single in each pool. Ties do not show reduction. Report that comparison
  separately from the primary criterion. If the row has no protected opportunities
  the prediction is unmeasured. Show the prior ten directions separately even
  if they favor a different method.

Report wins, ties and losses, both evaluation halves, omission of one action pair
at a time, selection overlap, number of tables seen, donor-specific switch and
stay decisions, and distinct damaged directions as well as repeated losses.
These are conditional development results. Shared evaluation tables and overlapping
draws preclude treating the fits as independent new tasks. No conclusion about
other capabilities, freely generated reports, or updating from one state alone.
