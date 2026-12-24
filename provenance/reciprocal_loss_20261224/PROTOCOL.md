# Can training the harder direction preserve the direction that already works?

## Question and competing predictions

In the [preceding study](../within_pool_20261224/ROUNDTRIPS.md), a new
direction sometimes started working as its reverse stopped working.
The striking subset involved 107 repeated losses on 16 tables. Those
answers are known. They motivate this design and cannot qualify it.

We compare **two continuations of the very same two-step checkpoint**.
After two uniform updates, can six more updates that put more weight
on the currently harder direction teach the missing direction while
preserving the one that worked? A corrective effect predicts more
complete round trips and fewer reversals. A competing prediction is
that the harder direction consumes capacity, trading one success for
another. The training losses may also be insensitive to rare errors on
new nouns. We do not predict that a reduction in training loss by itself
will choose among these accounts.

## Inputs and order

Freeze the protocol, code for the two treatments and primary scores,
[24 batches](selection.json), both new panels and the [known cohort](legacy_cases.json)
in Git before training. Parent `db25a90bf0bad6852a8802b2b4a9ff35e603febd`.
Preserve empty blocks, zero counts, partial results and failures.
No refitting, changing the loss, redrawing, or picking a checkpoint after scoring.

1. Train each original candidate for eight uniform steps. Require the
   same gains, gradients, moments and losses as the archived trajectories.
   Save the full state at step two.
2. Restore the exact step-two state for each candidate. Use the paired
   loss on updates 3 through 8. Verify the weighted gradients from
   individual contributions and replay Adam without a restart on CUDA.
   Close all trajectories before obtaining new qualification answers.
3. Qualify all 24 new blocks and seal their exact support before scoring.
   Measure Cove and Reef, with identical methods. Both are fixed parts
   of one development comparison. Neither tunes a decision on the other.
4. Only after both panels close, measure the old 16 tables separately.
   Check the shared and uniform answers against the old records. Score
   the 107 prelisted candidate/table pairs. Report the paired 2→6
   and 2→8 paths alongside the original ones. Never pool these with
   new observations or count step six as the primary endpoint.

Record input commits, raw scores, stage closures, and each transfer.
Do not open the independent six-check challenge.

## A direction, a pair and a protected row

Keep the [same task](../within_pool_20261224/PROTOCOL.md), frozen Gemma
2 9B IT checkpoint `11c9b309abf73637e4b6f9a3fa1e92e615547819`, zero
offset, BF16 cache, four positions 396, 398, 399 and 403, and signed-zero
copy correction. Start from supplied reports on a four-row table and
two opposed defaults. Edit i or j to the donor's default in separate
runs, replace the prefix with the opposed report just before the query,
and move the four K/V positions from the same donor's j edit into its
i edit. Restore i, use the donor's default at j and preserve the other
two rows. Read A/B in both orders. A tie fails. A complete direction
requires all 16 choices (two donors × four rows × two answer orders).
The reverse exchanges i and j on exactly the same table and clause order.

Cove and Reef each contain 48 new noun heads in twelve fixed blocks.
Reject overlap with each other and all prior menu banks in this series.
Use the existing modifier schedule, six two-and-two masks for every
noun, both role-clause orders and display (2, 0, 1, 3). Retain every
unordered pair of different rows whose two intact edits pass separately
on all 16 choices. Eligibility uses answer keys. Report its coverage
by panel, clause order, mask, row and noun. No outcome-based selection.

## Only the allocation within a training pair changes

Use all 24 batches, both sides of the 12 former draws. The old winner
is irrelevant on new tables. Each candidate sees six reciprocal pairs
per full update. A direction loss is the mean over its 16 choices of
`softplus(1 − signed margin)`. The teacher sign is taken from the
intact destination. The two donors, answer orders and all rows have
equal weight within a direction. A pair with direction losses x and y
contributes the following to the batch mean over its six pairs.

- **Uniform** uses (x + y) / 2.
- **Paired** uses half the uniform objective plus half max(x, y).
  The larger loss receives 3/4, the smaller 1/4. Use 1/2 each for
  exactly equal detached FP32 direction losses. Recompute these weights
  before every update on the training batch alone.

Use one forward and one gradient contribution per donor and direction
per step. Multiply ordinary per-donor gradient contributions by 1.5,
0.5 or 1 as appropriate, then add in the same order in both arms.
Each pair and each update retain the same total coefficient. Never
choose a direction from qualification answers or add extra training queries.
This measures a change in the gradient, not equality of gradient norms.

Train only 336 FP32 gains (42 layers × two channels × four positions)
starting at one. Adam learning rate 0.1, betas (0.9, 0.999), epsilon
1e−8, no weight decay, foreach off, clamp gains to [0, 3]. Keep both
Adam moments and the step counter. Each arm costs eight updates or
1,536 training judgments per fit. Sharing two steps gives 24 × (8 + 6)
= 336 actual updates and 64,512 training judgments. Qualification is
73,728 judgments. For each eligible direction read copy, one common
step-two state per fit, and steps six and eight of both arms per fit
(121 states × 16 judgments). Count replay, calibration, copy checks
and historical measurements separately.

## Registered comparison

The unit is one candidate and one eligible reciprocal pair. At the
common step-two checkpoint, partition all pairs into neither, **one**
or both directions complete. Keep the same partition for both arms,
even when a later answer changes. On the one-direction stratum the
only four possible outcomes are both, original only, reverse only, or
neither. A **reversal** here means only the previously missing direction
passes. A **repair** includes both and reverse only. A **loss of the
original** includes reverse only and neither. These are not the same
as losing a non-destination row on a single direction.

At step eight compare paired minus uniform on pooled observations
from the two new panels. Use exact counts, with no rounding at a gate.
Report the two tests separately.

- **Learn and keep.** On the one-direction stratum require strictly
  more both, strictly fewer reversals, at least as many repairs and no
  more losses of the original. A fall in reversals obtained by learning
  fewer missing directions does not suffice.
- **Preservation checks.** Require strictly more complete round trips
  among all eligible pairs, no fewer complete individual directions,
  no more initially two-way pairs losing either direction, and no more
  new losses among copy-protected directions. A copy-protected direction
  had all 12 non-destination choices correct at unit gain, even if the
  destination failed. Count its loss once if any of those 12 fail.
  Require at least as many perfect destinations (all four choices).

Joint success requires both. Report whether the learn-and-keep comparison
also passes on OFF/ON ↔ ON/ON, and whether the other row pairs taken
together retain at least as many complete round trips and incur no
additional copy-protected losses. These two checks are required for
a claim specific to the motivating failure **without a cost elsewhere**.
Apply the same tests in reverse for a uniform advantage. Missing
panels, empty required cohorts or invalid receipts give no verdict
on the affected comparison. A subgroup or an earlier snapshot cannot
rescue a failed joint test.

## Descriptive analysis

Report the full transition tables at steps six and eight. Distinguish
temporary loss followed by recovery from preservation at both observations.
Check both panels, both training pools, each row pair, fits, initially
successful direction, table-weighted fractions, all eligible moves on a
table and per-answer counts. Show the effects of omitting each training
draw and each eligible noun separately. For lost directions distinguish a
destination that already named the default, a required name change and
the other three rows. Record ties and order-specific errors. Check the
same split in the historical subset. The chosen weak direction may change
from one training step to the next. Describe those changes without using
them to reassign training.

Reports, candidates and nouns repeat. None of these observations is
an independent replication per direction. This study does not measure
free generation, unrelated skills or long-term learning.
