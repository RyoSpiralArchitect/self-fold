# Follow-up audit of the order selector

After seeing the primary counts we asked whether the gain from the
[clause replay](DIAGNOSTICS.md) could simply reflect a weak fixed
baseline, how often scores traded monitoring for protection, and
whether the remaining false positive examples shared a cause.
These checks are descriptive, on the same saved panel. They make
no new inference calls or changes to the selector.

* Compare the same picks with always showing ON/OFF first. We knew
  its pooled 241 passes, above the 182 of matching. Count gains,
  losses and protection for every start, each evaluated clause,
  each noun and the whole panel. Also show the prior 252 and 42
  separately at the original start, including pre-existing failures.
* Preserve exactly how often the selector chose each display order.
  Fix stored start, address, evaluation clause and two of three
  properties (noun, adjective pair, assignment mask). For the third
  property reassign the chosen orders uniformly among the 8 nouns,
  6 adjective pairs or 3 assignment pairs in that block. Include the
  identity. Compute the exact expectation at all four candidate
  readings. Use the same stored policies and the same inspection cost.
  These are comparisons with reassigned picks, not new random runs
  or tests of independence.
* Trace all false admissions in the destination relation and combined
  64-answer relation to the specific erroneous addresses and words.
  Retain both the individual counterexamples and their repeated
  observations. An invariant pattern can be consistently wrong.
* Describe the overlap of the six observed gains at the original start
  with the 42 prior own-display passes, the two word pairs and the
  alternating layout. We had seen these six identities. Compare with
  the exposure of those combinations and with what was reachable
  over 16 orders. No claim about unseen policies, training examples
  or a new decision rule follows from those six.

## Check suggested by the remaining errors

**After inspecting the false admissions** we noticed that the two
written cases that passed both tests with a wrong answer had inverted
ON/OFF at every protected comparison. All six supplied instances had
the same pattern, including those two. The task always starts with
two of each action. Editing one address therefore leaves at least one
of each action on the other three rows. Add this necessary condition
to the protection check on the same recorded answers. Count what it
misses with and without the destination check. This rule is tailored
to the errors on these tables and needs a new test. It cannot certify
the right answers. A swap of two different actions on protected rows
can satisfy balance and all previous relations.
