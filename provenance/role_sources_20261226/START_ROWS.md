# Does the starting row matter for the same destination?

Exploratory extension, specified after the report readouts and the first
half of the move measurements. We had seen first-half supplier switches
with both visible tables and matching clause orders. Neither the starts
collapsed by destination nor their overlap with unpatched edits had been
counted. No new model calls, selection or change to the original gates.

A person sets one row *j* to the default. In [part B](REPORTS.md) we read
the last 30 positions of that edit together with four visible rows. In
[part A](REVERSAL.md) we already computed the very same edit. We use four
of its positions to modify **another** edit at one of the three possible
starting rows *i*. In this comparison every visible prefix is a supplied,
correct four-line table without role statements. This holds the text
constant across the two parts and removes errors in generation. We check
the digests of the unpatched edits and prefixes across parts.

For each of 96 starting tables, two clause orders and four destinations,
take the following measurements.

1. Does B pass with the original visible table? Also ask if it passes
   with **both** that table and its complement. In either case the
   destination must follow the person who made the edit. The other
   three answers must follow the visible table.
2. How many of the three starts pass the [supplier switch](REVERSAL.md)
   in A under the same visible conditions? Repeat for copy and the saved
   gains. Require both possible original editors for each supplier. This
   stricter test asks whether the supplier of the four positions can
   control the destination even when the editor of the other 26 positions
   changes. Compare the distribution of zero to three passing starts on
   the same destinations where B succeeds and where B fails.
3. Require the same outcomes at both matched clause orders. Count distinct
   table and destination pairs, keeping all three starts. A complete
   result in A with both tables and both orders requires 3 × 2 × 2 × 32
   correct choices. B requires 2 × 2 × 16 for the corresponding comparison.

Every step uses both orders of the answer menu and scores ties as failures.
We also keep the top-token counts. Count each starting table once per
order and destination. The complementary assignment is another possible
starting table. Reading both prefixes from **one** starting table here
differs from requiring both starting tables to work in the 384-pair test
in B.

These denominators expose any dependence on a favorable choice of *i*.
A success in A alone can still exploit a completed destination edit.
It cannot turn a failed B reading into a successful one. A success in
both parts does not establish that they use the same computation.
