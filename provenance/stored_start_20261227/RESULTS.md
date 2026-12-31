# Which row takes its answer from the visible table?

Study 36 · Frozen Gemma 2 9B IT · [日本語](RESULTS.ja.md) · [Design](PROTOCOL.md) · [Writing](WRITING.md) · [Answer checks](CHECKS.md) · [Replay](REPLAY.md)

Two people follow the same four rows but have opposite defaults.
We tell each to restore one row to their own default. Just before
asking questions, we can replace the table with its complement.
**Three rows should follow the table. The edited row should resist it.**

The **first row visible at question time** was hardest to override.
Even with correct supplied reports, the edited answer switched with
the table, matching each assignment in turn, in 70.1% of comparisons
when the row appeared first and 46.6% elsewhere. The effect had the
same sign at every address. Moving ON/OFF to second when editing it
raised complete exchanges from 98 to 104 of 1,152 pairs. Across the
three other stored orders, restoring the stored order reduced passes
from 143 to 84 of 3,456 cases compared with always showing ON/OFF first.

## What moved?

[Study 35](../row_order_20261226/RESULTS.md) had 252 ON/OFF pairs
with exact reports and every other answer intact. All 252 followed
the visible table at least once on the edited row. ON/OFF was both
stored and displayed first. Here we crossed four cyclic starts in
storage with four starts at reading. No adjacent pair changed its
cyclic order. The same eight nouns and six pairs of actions appear
throughout. These are development results on known inputs.

For each policy we asked for a four-line report starting one row
after the stored start, before giving any command. The command then
acted on the full original policy. At question time we joined the
last 30 positions of that edit to an independently encoded four-line
report. The 30 include eight pre-command positions, fourteen instruction
positions and the final eight. Changing the display rotates whole
lines without correcting the writer.

Each of the 1,152 pairs per cell fixes a noun, two names, complementary
assignments, a clause order and a command. Both internal origins, both
displays, both people and both A/B orders yield 16 judgments per row.
A complete exchange needs the right default on all 16 edited choices,
the intended visible actions on all 48 others, four exact reports
when self-written, and failure of each isolated route on its own
16-choice task. A tie fails. The paired comparisons use physical
names. Full-vocabulary greedy scores are [separate](cells.csv).

## The visible first row was harder to override

Hold the edit, person and option order fixed. Count a follow when
the answer agrees with each of the two opposite displayed assignments,
switching with the display. Each pair supplies eight comparisons.
We used correct supplied reports here to remove transcription errors.

| Condition compared with the other three | Others | Focal | Change in points | All 16 edited choices correct¹ | All 48 other choices correct¹ |
|---|---:|---:|---:|---:|---:|
| Edited address first at storage | 51.3% | 56.1% | +4.9 | −4.0 | −16.7 |
| Edited address first at reading | 46.6% | 70.1% | +23.5 | −4.7 | +4.2 |
| ON/OFF versus the other addresses | 52.7% | 51.9% | −0.8 | −2.4 | +19.9 |

¹ Last two columns give changes in percentage points at the pair
level. Differences use unrounded counts. For each position we hold the
other order fixed and compare first to each alternative. For the last
row we hold both orders fixed and vary the command. These contrasts
reuse the focal observations three times, giving 13,824 paired edges
and 110,592 comparisons per row. [Paired counts](effects.csv) ·
[Positions counted once](positions.csv)

Counting each comparison once gives 25,840 of 36,864 switches when
first and 51,531 of 110,592 elsewhere. Checking only agreement with
the replacement table would give 85.4% and 68.3%, respectively. That
one-sided check can count an answer that never changed.

The visible excess was 26.3, 18.7, 30.4 and 18.6 points at OFF/OFF,
OFF/ON, ON/OFF and ON/ON. It stayed positive for both clause orders
and after dropping any one noun (+21.0 to +25.3 points). The stored
effect passed those pooled checks but varied in sign across addresses
(+15.2, +8.4, −1.8, −2.3). The predicted excess of following for
ON/OFF itself failed. ON/OFF still had worse all-16 accuracy and
better three-row protection. Changing all four actions together
cannot identify which word influenced an answer. [Decisions](effects.json)

## Follow the original 252 failures

These self-written counts retain every original pair, including later
reporting errors. The last column follows the 42 that had previously
answered the edited row correctly on both corresponding displays.

| Stored first | Visible first | Exact reports | Edited row | Other three rows | Complete / 252 | Complete / 42 |
|---|---|---:|---:|---:|---:|---:|
| ON/OFF | ON/OFF | 252 | 0 | 252 | 0 | 0 |
| OFF/ON | ON/OFF | 223 | 0 | 211 | 0 | 0 |
| ON/OFF | OFF/ON | 252 | 4 | 166 | 3 | 0 |
| OFF/ON | OFF/ON | 223 | 12 | 217 | 12 | 6 |
| ON/OFF | ON/ON | 252 | 6 | 246 | 6 | 5 |

Moving both starts to OFF/ON recovered 12 and lost protection on 35.
With correct supplied words the same move recovered 12 and protected
246. Across all commands, just 3 of the original 98 successes survived
this move, with 22 new ones. The full score fell to 25/1,152.
[All cohorts](cells.csv) · [Gains and losses](changes.csv)

## A narrow rule passed. Restoring every order failed.

**Put the specified row second when it would come first.** At the
original storage, if editing ON/OFF, start the display at ON/ON.
For the other three commands retain the original display. This
predefined rule costs no answer inspections. Among 288 ON/OFF pairs,
full passes rose from 0 to 6 (five with the default first and one
with it last). Seven got the edited row right. The seventh missed
eight other choices. Three-row protection rose from 252 to 269,
with 23 gains and six losses. The net criterion passed.

**What happened to the pairs that previously passed on their own table?**
Follow the original 42 pairs whose
edited row was correct on all eight questions with the corresponding
table and missed at least one with the complementary table. After
the change, all 42 retained the other three rows. On the edited row,
full success with the corresponding table fell from 42 to 14 pairs,
while full success with the complementary table rose from zero to 18.
Only five passed both. Nine passed only with the corresponding table,
13 only with the complement and 15 with neither. The gain on the
complement therefore includes 13 pairs that lost perfect accuracy on
the corresponding table.
[Paired changes](changes.csv) · [Individual answers](pairs.csv)

Across 1,152 pairs the rule went from 98 to 104 complete exchanges.
Greedy completions rose from 93 to 99. Requiring both clause orders
together gave 28 to 29 of 576. All six gains were among 32 alternating
tables with *large/small* or *big/little*. This grouping was recognized
after inspecting the identities. Other combinations did pass under
other orders. [Layout audit](layout.csv)

**Restore every saved order.** Across the three new stored starts,
the same generated words read in saved order passed 84/3,456 against
143 when always read from ON/OFF. There were 56 gains and 115 losses.
Both clause orders lost passes, as did every leave-one-noun-out
comparison. Protection rose from 1,721 to 1,790. Matching beat the
average mismatched display in the separate supplied comparison, but
lost to the fixed baseline in the actual operational test. This is
why the comparator matters. [Predefined tests](decisions.json)

## What is left for learning?

Even with access to the labels to pick the best of 16 cells for
each pair, only 269/1,152 could pass with self-written reports.
Of the rest, 774 never got all 16 edited answers right even with
correct supplied words, 45 could do so only while losing protection,
and 64 had no exact written quartet at a cell where the supplied
route passed. For the original 252 the same four counts were 49,
186, 9 and 8. Requiring one common cell for both clause orders gave
84/576 full passes. These are upper bounds for this grid.
[Individual traces](reach.csv) · [Limits](reach.json)

An auxiliary [replay](CHECKS.md) used the model's answers in one
clause order to choose a reading order for the other. It yielded
273/4,608 complete exchanges, against 182 when matching and 241
with a fixed ON/OFF display. It required 272,432 destination choices
under early stopping. The same inputs and reports recur, and some
previously protected rows were lost. A separate [writing check](WRITING.md)
found an error that copying made unanimous.

A retrospective [candidate check](NEXT.md) found the same 42 IDs
without the correct names. Over all 18,432 written pair-cells it
selected 1,307, including 1,277 intended cases. Coverage follows by
construction. In 27 of the 30 extra selections both people were
consistently wrong on the starting display and correct after the
switch. Training on the starting answers would reverse the lesson.
[Selection records](candidates.csv) · [Counts](candidates.json)

The next test is whether discrepancies predict which examples are
worth a small update. Freeze the check before new examples, match
inspection and update budgets, and charge for new losses on previously
correct directions. This experiment updated no weights. It leaves
open the transfer of a distinct default bit, the eight-position
language roundtrip and performance on independent material.

[Execution records](read/closed.json) · [Writing records](write/closed.json) · [Diagnostic plan](DIAGNOSTICS.md) · [Independent recount](audit.py)
