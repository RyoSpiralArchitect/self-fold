# Study 36 · Does the failure move with the first row?

Start from [study 35](../row_order_20261226/RESULTS.md), at commit
`5177b430ba56a4d3a07b494ae26f1e381d6a55fd`. This is a development
intervention on the same frozen Gemma 2 9B IT. The 8 nouns, 6 adjective
pairs, 6 assignments, 2 clause orders, 2 people, 4 commands and 8 questions
come unchanged from its [panel](../row_order_20261226/fresh/). We know the
previous results and the words. No independent panel, model update,
extra optimized prompt, or new acquisition draw.

## What was confounded?

At the original ordering, ON/OFF was first at storage and first again
when reading the restored report. Even when all 48 other answers and
all four reports were right, every one of the 252 ON/OFF pairs moved
with the visible table at least once. Changing the stored order alone,
changing the reading order alone and changing both can have different
effects. We ask whether (a) a cost follows the first **stored** row,
(b) it follows the first **visible** row, (c) ON/OFF remains difficult
across a balanced mix of positions, and (d) matching both orders helps.
These explanations can coexist.

## Interventions and budgets

Use indices 0 to 3 for the cyclic starts ON/OFF, OFF/OFF, OFF/ON,
ON/ON. These are rotations of address indices [2,0,1,3]. An address
is numbered in binary order OFF/OFF = 0 through ON/ON = 3. No row
changes its meaning in a rotation. Adjacent rows retain cyclic order.
This is a test of starts within this cycle, not of all permutations.

1. For each stored start s, encode the same four rows in that order
   followed by the same two role clauses. Ask for the report starting
   **one row later**, w = (s + 1) mod 4, with both names in the prior
   fixed order. No command, question, or answer label is available to
   the writer. Use identical deterministic generation to EOS or 128
   tokens. Reuse 1,152 archived Next reports at s=0 and the 384
   archived Advance reports at s=2. Generate the 3,072 missing reports.
   Replay the first previously measured report at each of those two
   starts in each of four blocks for byte parity (8 more generations,
   excluded from counts). Check every source against its archived
   capture wherever available. All 4,608 reports stay in the panel.
2. Encode each full source again and require identity with the writer
   input. Issue each command once per captured source. Retain the same
   last 30 positions as study 35, including the eight from before the
   instruction, its fourteen positions and the final eight. For each
   read start r independently of s, move (r − w) mod 4 complete lines
   from the front to the back before re-encoding the report. If the
   report does not have four LF-delimited lines, leave it unchanged.
   No search for names, trimming, address tests, or corrections. Try
   both the report for the starting assignment and that for its exact
   complement with the same person, clause order and storage order.
   Also run independently supplied, correct reports at each r. Use
   the same 30 positions for every display of a given edit. No other
   completed edit enters. Read all eight questions at position 414.
3. For each s, question the edited state alone. For every report type
   and r, separately edit and question that text alone, without the
   retained state. The scheduled routes are 1 hidden + 2 report types
   × 4 reading orders × (2 displays + 1 isolated text). This schedules
   1,152 × 4 × 4 × 25 × 8 = 3,686,400 choices. Reuse identical strings
   only in the same kind of computation within a source and command.
   Report actual executions and deduplication. Recheck all available
   baseline cells for s=0 (self-written Reset and Next, both supplied
   orders and their controls) against the original native records.
   Both stages also require eight calibration choices each. Preserve all
   ties, incomplete outputs, failed cells, exact identities and raw scores.

## Endpoints

One pair is a noun, adjective pair, complementary assignment pair,
role-clause order and command. Each (s,r) has 1,152 pairs. The 288
report quartets each feed four commands. In each pair, the two
internal origins each receive both displays with both owners and
both A/B orders. Demand all 16 destination choices for the right
person and all 48 other choices for the **intended** visible table.
A signed tie fails. Keep full-vocabulary greedy decisions separate.
For joint success also require the isolated routes to fail on each
corresponding 16-choice task, checking the hidden route against both
assignments. Require four exact pre-edit reports for the generated
condition, before any reordering. Never filter to favorable writers.
Track both clause orders jointly and gains and losses on paired IDs.

At a fixed edit, owner and answer order, a destination comparison
*follows the visible row* if the choice matches the original
assignment on its own display and the complementary assignment on
the opposite display. Both must be strict. Separate staying correct,
staying wrong, switching oppositely and ties. There are eight such
comparisons per pair. All four displayed actions change together.
This behavior cannot identify a causal word in isolation.

## Fixed comparisons

- **Primary mechanism.** Use supplied reports to remove writing errors.
  For each destination and fixed r compare the count following the
  display when that destination is stored first with the mean across
  the other three s. Repeat for visible first at fixed s. Give all
  four addresses equal weight. Predict a greater following rate at
  the first visible position and a smaller effect of first storage.
  For a position cost require positive excess overall, in both clause
  orders and after leaving each noun out. To call it shared across
  addresses also require positive excess for each address. Report the
  same contrasts on 16/16 destination success and 48/48 protection,
  including discordance. Check ON/OFF against the other three addresses
  averaged over all 16 cells, with the same clause and omission checks.
  This residual includes wording and the identity of cyclic neighbors.
  Matching starts are compared with the equally weighted other starts.
- **Trace the original failures.** Lock the 252 with correct reports
  and protection at ON/OFF, the nested 42 with all own-display
  destination answers correct and the 98 complete successes from
  all commands. Trace each ID through all cells without requalifying.
  The focal rotation s=2 begins at OFF/ON. Display r=0 holds the
  original start fixed, r=2 restores this rotated storage order.
  Report also (0,2) and (0,0). Track new protection failures even
  where the destination failed initially, results for the complete
  288 ON/OFF pairs, and recovery and loss on all 1,152.
- **Operational comparison.** For the same generated reports at each
  nonzero s compare r=s with r=0. Predict matching wins on complete
  exchanges without a net decrease in fully protected pairs. Require
  a positive difference for success pooled with equal weights, within
  both clauses and after each noun omission, plus nonnegative protection
  overall. Report each s, each noun and the two display directions
  regardless of outcome. This tests matching, not an unrestricted
  search for a winning order. No best condition substitutes for a miss.
- **A cheap alternative.** At fixed s=0, if the public edit names
  the first stored row, start the display one step *earlier* in the
  cycle (r=3) to place that row second. Otherwise keep r=0. This
  deterministic diagnostic is shared across origins and people. Test
  for more full successes on ON/OFF in both clauses without a net
  loss of protection there. Track the 252 and 42 separately. No
  other outcome-dependent rule can qualify as this test.
- **Relation check.** Reuse the [16-answer check](../row_order_20261226/STABILITY.md).
  Does each person choose one name across both origins, displays and
  answer orders, with opposite choices between the two people? Count
  stable but wrong cases at the single-comparison and whole-pair levels
  on every condition, including writing errors. A simultaneous label
  inversion would pass the stronger relation. Also count misses on the
  other three rows. This detects some failures using answers already
  collected. It cannot certify a default or predict a later update.

Stop after both stages. Report failures as observed. Repeat only for
technical interruption after checking the immutable input, preserving
receipts and resuming complete units. Individual answers and cells are
dependent. No significance, independent generalization, unique role
transfer, eight-position roundtrip or learning claim follows.
