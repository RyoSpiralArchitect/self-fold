# How much opportunity does the priority rule have to change a draw?

Secondary summaries specified during the acquisition endpoint run. No copy
responses on the new panels, gain fitting or test judgments have been collected
at this point. [The protocol](PROTOCOL.md) determines the decisions.

## Does pairing dilute the selection signal?

Pairing can restore the exposure balance and also make priority less selective.
A pair enters the priority class when just one direction is flagged. Count how
many pairs have zero, one or two flagged directions. For single-flag pairs, record
how often the other direction already passed, had a tie or flipped with option
order. A successful reverse direction can supply a reason to protect an answer,
but a smaller initial loss on these examples does not show generalization.

For each pool let N be the number of eligible pairs, F the number flagged and
k the number sampled. Under an ideal uniform shuffle, active and random choose
the same set whenever the random draw contains exactly min(F,k) flags. Write
m = min(F,k). The probability of that event is

    choose(F,m) × choose(N−F,k−m) / choose(N,k).

With the shared shuffle, the size of the set difference from the random draw
equals the number of missing flags, with expectation m − kF/N. Record the
actual differences for the eight fixed seeds too. For the two controls that
fix counts within each kind of row pair, check the analogous deficit inside
each kind. Exact overlap leaves no room for any gain in that comparison.
Preserve repeated draws and check that identical batches have identical traces.

## Which differences survive testing?

Report the two directions of each eligible fresh pair as two separate decisions
and their intersection. Count pairs with zero, one and two complete directions.
Compare performance conditional on the number of flagged directions at copy.
Each pair contributes one vote to the two-direction score. The earlier exposed
directions stay outside all these comparisons.

For each fit report both donors' success at the destination, restoration of the
old row, protection of the two uninvolved rows and complete transfer. Report
protected opportunities for each physical row and the number of distinct
directions affected across the eight draws. For the ten prior failures check
whether the vulnerable row is lost again and whether the destination is correct.
These are checks of failure recurrence on selected examples, separate from the
new-panel comparison. No secondary quantity changes a selection, training
objective, threshold or gate.

## Reference on the previous panel

A new [retrospective count](historical_pairs.csv) from the previous archived
directions gives 112 pairs. Copy passed both directions in 6 pairs and just
one direction in 57. Directed collapse priority passed both in a mean of
73.54 pairs, directed random in 70.08 and directed quota-matched random in
73.67. The earlier fits had no requirement to include both directions in a
training batch. The current comparison uses new nouns and fits both directed
references again. Only scores on a shared panel enter a comparison.

## Overlap check added after observing the training selections

The active and random reciprocal samples coincided in seven draws, differed
by one pair in fourteen and by two pairs in three. Before opening the fresh
panels, specify one descriptive breakdown by the number of substituted pairs.
For each count include all draws in that group. Never drop identical draws
from the primary contrast. Verify the training trajectories and native outputs
of repeated batches, even across different policy labels. This breakdown
describes the changes observed in these draws and does not randomize the number
of replacements.

## Where the paired methods disagree

During fitting, before opening the fresh panel, specify a breakdown of the
already defined complete-transfer contrast. Include every fresh direction on
which just one method scores 16/16. At the new destination one donor must
switch from the original action and the other must stay. Count the losing
method's failure in exactly one category.

- If it kept all three other rows, it missed the required switch, the required
  stay, or both donors. Each donor has to pass both A/B presentations.
- If the destination was correct for both, it missed only a non-target row.
- If it missed the destination and an additional row, call the failure mixed.

Record the type of copy outcome and whether copy preserved the other three rows.
Sum signed differences across these cells to recover the full contrast. Shared
successes and shared failures contribute zero. For this reason the off-target
subset of disagreements cannot measure the overall risk of damage. The primary
retention test includes directions on which neither method scores 16/16.
