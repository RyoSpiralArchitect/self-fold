# How many copy choices are needed to select the same examples?

Secondary calculation planned after observing acquisition and while fitting.
It uses only stored logits. The original 4,640 screen decisions, 120 batches,
original update budget, and primary and quota-controlled gates are unchanged.
No method is added to the native evaluation. This calculation addresses a
specific cost of choosing by a binary inconsistency.

## Exact selection by stopping early

Consider running the collapse selector alone for one pool and seed, without
sharing a screen across methods or seeds. Rank by the same SHA-256 shuffle.
Visit candidates until 12 pass or the pool is exhausted. If fewer pass, take
the earliest remaining candidates in shuffle order, as in the actual study.
Because all positives have the same priority, this must give the exact same
training set. Verify all 24 sets from the raw records. Count two policies.

- Read all 16 judgments on each visited direction.
- First read both donors at j in order 0. If either ties or the two names
  differ, reject. Otherwise repeat in order 1, requiring the same name again.
  Then check both orders and both donors at each remaining row, the old row
  first and then the untouched rows by ascending row index. Reject at the
  first row with a tie or a reversal within either donor. This is equivalent
  to checking all 16 decisions because every early rejection is permanent.

Count queries by draw and the union of distinct queries when sharing results
across seeds. Report the cost for just one seed separately. These are counts
under a different read schedule. The recorded native host batches questions.
No inference speed, GPU work or equivalence of logits under changed batching is
assumed. Uniform random selection needs no extra copy choices. All policies
still use the prior gold-filtered qualification.

## A weaker four-choice check

Drop protected-row checks and retain only the two orders on the two donors at j.
Check which flags change, how many of the 24 samples are identical, and overlap
in the remaining samples. On the fresh panel report the flag disagreement on
copy as a validation of the signal, without drawing or training from those tables.
This shortcut may admit cases with off-target instability. A changed sample has
unknown learning outcomes. Even if all samples happen to agree here, the reduced
check is not equivalent by construction.
