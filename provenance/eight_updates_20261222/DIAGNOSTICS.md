# How to interpret an eight-update result

This note specifies supporting calculations during qualification of the
training pool. It precedes the choice, all optimizer updates and both later
panels. The [protocol](PROTOCOL.md) and four eight-update modules were
committed at `c18cc76ca8bad8b8c0db4bac3e7189bbf2469648` before the first
qualification. None of the following comparisons can change the decision.

## Value of information versus value of training longer

The six-step checkpoints isolate the information in the first inspection.
Every candidate sees the same number of updates here. For each draw,
average outcomes of all minimum-count fits with equal probabilities. A
uniform choice among the three gives the comparison at equal depth. A
second comparison uses the same marginal probabilities of choosing each
pool as the inspection policy, repeated at every draw. Recompute those
probabilities when omitting one draw. This adjusts for a preference for
a pool, but does not match individual descriptions.

Each two-step gain for uniform choice uses the same fit twice. Subtract
the gain from six to eight from the inspection advantage at six. The result
must equal the difference between selecting and concentrating a budget of
eight, separately for complete moves, table mean, destinations and losses.
The four-step checkpoint lets us compare the two successive increments
within this panel. The outcome of a different study on different nouns
does not enter either increment.

[Enumeration](bounds.py) lets a hindsight analyst see the scoring answers
and choose one complete six-step fit per draw. Each assignment induces
its own frequency control. For the primary stochastic rule, the mean of
the tied assignments must equal its exact score, and the mean of their
frequency controls must equal its matched control. Passing a decision
on the mean is distinct from the fraction of assignments passing.
Report both. Also show the assignments preserving the fixed realization's
pool counts. Each single-metric ceiling is the mean of eight within-draw
maxima. Distinct assignments can attain different ceilings. A shortfall
on an individual required threshold also excludes a random mixture of
these choices. Failure of all deterministic joint comparisons alone does
not in general exclude every random mixture.

## Two times at which an answer relation is observable

1. Brook, step one. Check whether there is any variation across the 24
   candidates in protected-row flags. Count flags on the destination
   alone, protected rows alone and both. For measurement only, subtract
   the copy's existing protected flags by set difference to count onsets.
   A [stripped-input check](signals.py) must reproduce the decision after
   dropping magnitudes, gold labels and copy answers, and after swapping
   A/B indices and scores. [Support checks](inspection.py) count how
   often a fixed winner would cease to minimize flags under omission of
   one inspection table or noun. Never replace the committed minima.
2. Field, after training. The [forecast check](forecast.py) compares
   each of three unordered candidate pairs within each of eight draws.
   Does the fit with fewer first-step flags have fewer incomplete moves
   later? Does it have fewer new losses? Repeat the loss comparison with
   protected flags alone and with their onsets. An early tie is no
   prediction. Mark a later tie separately. These comparisons overlap.
   They cannot be treated as 24 independent replications.

On the same Field answers, check full failure against a violated relation
and new loss against a protected-row alarm absent at copy. Here the
relation and the outcome are measured at the same time. A valid answer
requires the relation, so a flag on a fully correct move would indicate a
scoring inconsistency. The meaningful risk is the converse, a wrong
answer consistent with all the relations. Measuring a new loss also
requires the correct baseline. A missed shared error at copy can produce
a false onset later. Count repeated events and distinct moves separately.

## Tracking direction without averaging away opposite changes

[The depth analysis](depth.py) keeps the table, clause, source row,
destination and fit fixed across checkpoints. In each interval count
gains and regressions, signed fit changes, destination repairs and new
losses on the three other rows. Mark failures on the old edited row even
when the destination was already wrong. The same loss can recur at
multiple checkpoints. `new_loss` always uses untrained copy as baseline
unless explicitly describing a transition from one depth to the next.

For the reciprocal calculation match i → j to j → i within the same
table, clause order and fit. Both must have 16/16 to succeed as a pair.
Count entries into and exits from simultaneous success. A switch means
success in just one direction followed by success in just the other.
Broader shifts in the two marginal direction counts do not imply that
single-direction successes switch on the same pair.

Report all candidates, equal-weight minima and the fixed realization
separately. Weighted counts are expectations for choosing a whole fit.
For step eight only the all-fit average has an eight-update operational
budget. A selected fit taken to step eight would cost ten updates
including the other two first steps. The [exposure split](exposure_split.py)
uses whether the ordered pair of row addresses ever appeared in a gain
batch. Even pairs absent from optimization may have appeared during
qualification, initial screening or inspection.

## Checks on independence

[The independent replay](audit.py) parses the report lines to determine
the action for each row and each default. It extracts votes from raw
logits, reconstructs the eligible moves, training batches, first-step
losses, choices, expected scores, omissions and classifications without
importing the four trial modules. [The history check](seals.py) links
the source, earlier outputs and input revisions chronologically.
[Optimizer replay](optimizer_replay.py) checks for a change due to
segmentation by using a single optimizer per trajectory and the saved
gradients. It does not reconstruct the gradients from the model. The
records provide local auditability, without an external timestamp.
