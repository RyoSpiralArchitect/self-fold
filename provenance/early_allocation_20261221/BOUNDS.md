# Could any assignment satisfy both controls?

This is a supplementary description of the available fits. We specified it
after the first 24 updates, during Brook endpoint qualification. The
inspection and scoring comparisons were still pending. This analysis has no
role in choosing a model, allocating the next update or changing the
[registered decisions](PROTOCOL.md).

After scoring, [enumerate](feasibility.py) the 3⁸ = 6,561 ways to pick one
whole candidate for each of the eight draws. Each assignment uses the same
candidate for every direction within its draw.

* At a total budget of four, score the two-step candidates. The two
  references are the uniform two-step and uniform four-step policies.
* At a total budget of twelve, score the four-step candidates. Compare with
  uniform four-step choice and reconstruct the pool-frequency control
  separately for every assignment. Its distribution gives each seed the
  same probabilities, equal to the frequencies of Cedar, Birch and Pine
  among that assignment's eight choices.
* Also enumerate the subset with the observed numbers of selections of
  each pool. This holds the preference for pools fixed and varies only
  which draws receive them. Verify the multinomial count, and check that
  averaging over all assignments reproduces uniform choice while averaging
  over the subset reproduces the observed frequency control.

The [summary](feasibility.json) counts how many assignments meet each
requirement against both controls, and how many meet all four together.
The largest mean complete-transfer count is a ceiling for these exact
candidates on these tables. It uses the answers from Field. An empty set
rules out meeting the joint criterion by selection alone within these
fixed choices. A nonempty set leaves open whether a choice can be learned
on other data. Counts are descriptive, with no sampling or significance
interpretation. No Field-based winner is carried forward.
