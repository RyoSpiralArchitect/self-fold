# Reading the four quota controls

This companion note fixes descriptive summaries before acquisition. The
[decision rules](PROTOCOL.md) stand unchanged. No draw is dropped for overlap,
loss, training difficulty or a tie. Use the same hash order throughout one draw.

| How many directions of each kind? | Uniform within each kind | Stable collapse first within each kind |
| --- | --- | --- |
| Use the counts in a uniform sample | random (D) | within (C) |
| Use the counts from global collapse priority | matched (B) | collapse (A) |

A kind is the triple of role-clause order, previous edit row and destination.
The previous order-flip selector is a separate fifth arm. The primary comparison
is A − D. If it is positive, we still need to distinguish a change in **which
kinds** are represented from a change in **which examples** of a kind are used.
If it is negative the same comparison can reveal a trade-off.

For each matched draw, report the two possible paths between D and A. Average
their contributions, separately for complete directions, table mean and retention
losses. The two averages add up to A − D.

- Selecting within kinds contributes ((A − B) + (C − D)) / 2.
- Changing counts contributes ((A − C) + (B − D)) / 2.
- Report the interaction (A − B) − (C − D) too. It shows how much the ranking
  comparison changes with the quota rule.

These are arithmetic contrasts among four actually trained policies. The quotas
depend on the candidates, and arms can share training examples. They do not
identify a unique mechanism or measure independent tasks. Positive values are
favorable for the two success measures. For retention losses, lower is better.

As descriptive checks, report the distribution of paired gains across the eight
draws, the extent of training-set overlap, and which original failures were
repaired. For retention, keep direction-level losses separate from individual row
losses. Count both the number of different affected directions and their repeated
occurrences across fits. The boards sentinel is excluded from all new-panel
contrasts. No intervention on the test choices, additional gradient updates or
threshold changes follow from these summaries.


## Which donor was corrected?

Additional readout specified during fitting, after observing that all 131 stable
collapses on the acquisition bank kept the old action at j. No new learning.
For the donor whose default differs from the original destination action, count
whether both answer orders now require and receive a switch. For the other donor
count whether both orders keep the action. Record their intersection, retention
of i and the two untouched rows, and full success. Use all fresh directions and
the copy strata separately. No action identity is used for acquisition.

Attribute the difference in complete transfers to changes in the number of copy
errors repaired in each stratum, minus any increase in previously complete
directions lost. This identity is descriptive. Correctly choosing on the donor
that needs a switch cannot by itself establish complete transfer.
