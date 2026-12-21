# Which question does each comparison answer?

The [protocol](PROTOCOL.md) fixes the decision. This companion specifies
how to explain it. It was prepared during training-pool qualification,
before the first update, inspection or Field qualification. All diagnostics
use the same 24 trajectories and have no vote in selection.

## Did the first step identify a promising candidate?

Compare the fourth checkpoint of the chosen fit with the mean fourth
checkpoint across the three fits in its draw. This holds depth constant.
A second control uses the eight selected pool names as a bag of tickets.
Each draw receives the same ticket bag, so a generally stronger training
pool cannot by itself produce an advantage over this control. We recompute
this bag when omitting a seed. We also compare all three unordered pairs
per draw. If their inspection counts differ, does the one with fewer flags
have more complete directions at step four, and again at six? Record tied
flag counts separately. These comparisons share candidates.

[The inspection audit](signals.py) discards logit magnitudes, answer keys
and copy responses, then exchanges donors and reverses the order of the
judgments. It checks the original anonymous digest and every choice. In
a separate check it also swaps the A/B scores and presentation indices.
It counts ties, within-donor changes under A/B reversal, stable agreement
on the destination, and stable disagreement elsewhere. Causes can overlap.
The row breakdown partitions directions into those with no flag, flags
on the destination alone, on other rows alone, or in both places.

## Was there room to pay for exploration?

Subtract blind4 from selected4. Then subtract the two-step gain of blind6
over blind4. The result is the net difference from a single six-step fit.
The [assignment bound](bounds.py) lets an analyst who already knows the
Field scores choose any one of three fourth checkpoints per draw. We
enumerate all 6,561 vectors of choices and two subsets. One subset preserves
the observed counts of Cedar, Birch and Pine. The other only permits minima
of the inspection count. For each assignment the pool control is recomputed.
The average scores of the three sets must equal blind4, mix4 and tie4
respectively. The primary decision uses the original deterministic choice.
The number of possible assignments is neither sample size nor a p-value.

[Depth accounting](depth.py) tracks the same candidate and direction across
copy, step four and step six. Complete moves fixed and regressed reconcile
with the change in total. Among directions protected at copy we also count
new, continuing and recovered failures between four and six. Separately,
we count losses on directions already incomplete at copy. If the destination
was already wrong, losing another row can leave the direction incomplete
at both times. We count the loss even in that case. A direction can fail
on more than one protected row and a failure can recur in several fits.

## What would make the conclusion fragile?

[Exported tables](tables.py) show the eight paired comparisons and recompute
them after removing one seed or one eligible scoring noun. Dropping a noun
removes all its tables. No selection is rerun. Layout, destination and
clause breakdowns describe support. The [independent replay](audit.py)
recovers the required actions from the report lines and the chosen actions
from the logits. It reconstructs the comparisons, including a uniform
tie expectation with six tickets per draw split equally among its minima.
It uses no trial module to identify eligible directions, select fits or score
their outcomes. This check can detect incorrect arithmetic or a broken join.
It does not establish that the generated answers represent general
reasoning, or that the relation check catches shared errors.
