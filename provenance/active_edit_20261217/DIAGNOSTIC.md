# Which failed transfers could the learner notice without the answer key?

Secondary analysis added after the replication and before any pool or test
transfer. This leaves [the prospectively fixed experiment](PROTOCOL.md),
selections, budgets and criteria unchanged. No extra inference or training.

In the replication, 22 of 33 copy failures were decisive and stable across
answer orders on all eight donor–row pairs. Inspect a second consistency
condition suggested by the original opposed-donor design. For each fixed
answer order the two donors should choose **different** actions at destination
j and the **same** action on each other row. This check needs the paired
outputs and intended destination, with no correct names or default labels.
It can miss a consistent swap of both donor identities or the same wrong
action on a retained row. Neither rule can certify a successful transfer.

Use four mutually exclusive strata from copy logits, in this order.

1. At least one decisive action changes across answer orders.
2. No such change, but at least one tie.
3. Decisive and stable, but the donor relation fails on at least one row.
4. Decisive, stable and donor-consistent. Report failures even here.

Predict that the third group will expose most stable copy failures on the
two fitting pools and the held-out comparison bank. Record direction counts
and repair rates by copy stratum on both evaluation banks. For stable failures
report target collapse and off-target splits separately, allowing overlap.
Compare the same diagnostic applied to the learned decisions. All counts
are conditional on gold-screened intact endpoints. Detecting a contradiction
is logically sufficient to expose an error. This measures **coverage** of
the errors and does not show that acquisition by that signal improves learning.
