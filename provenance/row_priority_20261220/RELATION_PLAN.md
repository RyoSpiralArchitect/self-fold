# A retrospective test of choosing an update from its paired answers

The [primary comparison](PROTOCOL.md) and [inspection check](DIAGNOSTICS.md)
are complete. We have seen their results. In the 24 Uniform fits, 1,505
of 1,532 incomplete transfers failed at the destination. On Glen the
three weighting methods tie on the number of new protected-row conflicts
in 19 of 24 draws. On Delta they tie in 23 of 24. This motivated the
following analysis of stored answers. The design is fixed here before
computing the new rankings. All six archives are development data.

## Can the reader check its own four rows?

Align A and B to action indices in each presentation. On each row a
donor must pick the same action in both orders, with no tie. At the
destination the donors must pick different actions. On each of the
other three rows all four answers must agree. A single violation flags
the direction. The check receives the answers grouped by donor, the
two orders and the index of the destination. It receives no indication
of which action each donor should choose.

The conditions are necessary for 16/16 by construction. A false alarm
therefore indicates a bug in the test or its assumptions. The real question
is how many errors the check misses. Both donors could reliably choose
each other's defaults. They could also agree on a wrong protected action.
Measure both exceptions, including their overlap. Separate ties, unstable
orders, stable same-action responses and stable opposite responses at the
destination. Separate the donor who had to switch from the donor who had
to keep the original action, using labels only for this breakdown.

Count copy and all final fits separately on the fresh panels used by
the [earlier audit](../reverse_selection_20261219/DETECTION.md) and the
new row-priority study. Exclude old checkpoints and repeated known cases
under that audit's rules. Report repeated outcomes and unique directions.
Check all archived gold totals. Multiple appearances of the same direction
and some identical sets of gains are expected.

## Does this check carry across action menus?

Compare fixed triplets of final fits. Reward fewer flagged directions
on one inspection half. Select a whole fit with equal probability among
ties. Apply the selection on the other half. Reverse the halves as a
second descriptive check. Within each triplet compare with equal
probability on all three fits. Also retain the earlier protected-row
onset selector as a comparison. Never edit answers or select a fit per
example. The alternative controls have access to the same stored answers.

- **Weight choice.** In this study keep each draw fixed and choose
  between Uniform, Own and Swap. Reproduce the earlier onset selection.
- **Batch choice.** At each seed choose between the three training pools
  with fixed Uniform weights. In each of the four previous archives with
  two named test halves and three training pools, use its `random`
  sampling method at the same seed across pools. Training inputs differ
  across these archives. The earliest archive has two training pools and
  no original test halves. Use it only to check the relation.

For each panel separately, compare gains in complete directions,
equal-table mean, and destinations with four correct answers, along with
new protected-row losses. Count improvement only if the first two
increase, destinations do not decrease, and new losses do not increase.
Report all outcomes and ties. There is no primary test here. The two
inspection directions reuse the same fits. The archive comparison does
not isolate any one change to training, and inspecting the answers has
a cost. Each triplet requires three four-update fits. For each candidate
the whole test costs 16 choices per inspected direction. The onset rule
costs 12 plus another 12 for a shared copy measurement. Any apparent
benefit would require a fresh, budgeted test.
