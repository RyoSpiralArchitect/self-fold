# Could the choice simply avoid one training pool?

This check follows the [retrospective triplet results](fit_choices_summary.csv).
In the new study neither inspection half selected any Hazel fit from
the eight cross-pool triplets. All Hazel fits together averaged 254.375
complete directions. The other pools averaged 273.75 and 276.375.
The cross-pool gain could come from choosing a better pool on average.
Here are two descriptive controls, specified after observing those facts.

Use exactly the batch candidates, original inspection halves, grouping
of action names, relation, tie rule, four outcomes and signs of improvement
from the [previous analysis](RELATION_PLAN.md). Keep the four earlier
two-half archives as well as this study. No new model work.

1. For a fixed archive and inspection half, average the observed selection
   probabilities over all eight seeds for each training pool. Use those
   same three probabilities for every seed. This comparison spends the
   same expected number of selections on each pool but does not match the
   selected fit to the inspection results for its own seed. Report the
   change relative to this expectation alongside the original comparison.
2. Within each training pool, use each of the 56 possible triples of
   eight draws once. Compare selecting a fit with the fewest conflicts
   on the inspection half with choosing uniformly among the same three
   fits. Average within pool and then equally across pools for each
   inspection half. Report every pool. A triple costs three fits. The
   many overlapping triples measure sensitivity to the available choices,
   not independent replications.

Both checks reuse stored predictions. The expectation in the first
comparison equals averaging over every permutation of the inspection
decisions across seeds. Neither the selection probabilities nor their
permutations use performance labels. No cutoff or model is selected
from the side on which it is scored.
