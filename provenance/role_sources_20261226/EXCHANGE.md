# Which person's action followed the four positions?

## What counts as a move

We began with two separate completed edits on one four-row table. One
editor had set row *i* to their default. A supplier had set a different
row *j* to theirs. Take the last 30 cache positions from the first edit.
At four positions, corresponding to the two ON/OFF tokens, *row* and
*default*, use the second edit. We compared direct copy with the same
336 coefficients saved after four training updates in an earlier study.
Each coefficient scales the difference between the incoming and original
value for one layer, key or value channel, and position. We fit nothing
on this panel.

A final prefix, chosen **after** the intervention, determines what report
is visible at question time. The prompt asks about one row at a time.
It does not tell the reader which edit to follow. There are 96 tables ×
2 original clause orders × 12 ordered pairs of distinct rows. Each
direction requires two people × four questions × both answer orders.

## First score the original editor's default

At *j*, require the original editor's default throughout this first
table. At *i* restore the initial action and keep the remaining two rows.
Changing the supplier to someone with the opposite default can therefore
make a successful switch count as a miss. We test switches separately
below. Unless a row says otherwise, the original editor supplied the four
positions and the three clause orders matched wherever present.

| Input at question time | Copy / 2,304 | Saved / 2,304 | Copy / 114 | Saved / 114 |
| --- | ---: | ---: | ---: | ---: |
| Other person's full report, the earlier design | 89 | 272 | 27 | 82 |
| Original editor's full report | 893 | 1,684 | 63 | 88 |
| Original report, opposite supplier | 199 | 167 | 6 | 0 |
| Other person's report and opposite supplier | 0 | 0 | 0 | 0 |
| Supplied four rows without roles | 392 | 1,240 | 41 | 85 |
| Four rows, opposite supplier | 2 | 0 | 0 | 0 |
| No prefix | 0 | 0 | 0 | 0 |
| Original report, both edits computed only from rows | 24 | 233 | 0 | 0 |
| Four rows, both edits computed only from rows | 0 | 0 | 0 | 0 |

The 114 directions are a fixed subset on which the separate edits
both passed with the opposite report. All put the default last. In the
earlier design, the saved coefficients gained 56 complete moves over
copy and lost one on this subset. The full panel gained 202 and lost 19.
Of the 272 full-panel successes, 12 had the default first and 260 last.
The other rows stayed intact in 2,088 directions with copy and 2,009
with the saved coefficients. The screened counts rose from 107 to 112.
The selected subset alone hides the loss on the full panel.

With the saved coefficients, full agreement succeeded in 635 directions
where both one-sided controls in the table failed. But removing visible
roles preserved the three other rows in 2,129 directions, and removing
roles from both edits preserved them in 2,114. Full agreement preserved
them in only 1,840. The [prespecified test](PROTOCOL.md) for a consistent
improvement over both controls failed with either intervention.

## Then change one source at a time

**Full panel.** With full reports, each factor has 18,432 paired
comparisons. For a change of person this is 2,304 directions × two
settings of the remaining relative donor factor × four settings of the
other two orders. The two original editors are already inside the unit.
Count an exact switch only when both people reverse their answer at *j*
in both answer orders, following the default of the changed source. The
last columns also require all other rows on both sides. A one-sided
change, a tie and a response that changes with menu order are separate
outcomes.

| Person changed | Copy, switch | Saved, switch | Copy, also preserved | Saved, also preserved |
| --- | ---: | ---: | ---: | ---: |
| Original editor | 101 | 42 | 84 | 32 |
| Four-position supplier | 206 | 1,947 | 179 | 1,527 |
| Visible report | 772 | 683 | 713 | 595 |

For every factor, both people moving exactly against the changed person's
default occurred zero times. That stringent reversal is what always
taking the visible alternative would require for a visible-person change.
This result allows partial and context-dependent effects of the
alternative. For instance, under the saved coefficients a visible-person
change switched only one person's choice in 9,249 comparisons and produced
a menu-order disagreement on at least one side in 4,986 more.

**Where the earlier design worked.** The next table conditions on the
272 successes with the saved coefficients and an opposed visible report.
We measured the other inputs on these same directions, without screening
them again. Both columns of counts require agreement across answer orders.

| Single change | Both keep their original destination answers | Both reverse | Both reverse and preserve the other rows |
| --- | ---: | ---: | ---: |
| Original editor | 159 | 4 | 3 |
| Four-position supplier | 0 | 259 | 231 |
| Visible report's owner | 271 | 0 | 0 |
| Original editor's sentence order | 203 | 0 | 0 |
| Supplier's sentence order | 153 | 0 | 0 |
| Visible report's sentence order | 122 | 5 | 5 |

The first two counts need not sum to 272. For the last row, 43 directions
switched just one person, 91 had an answer-order disagreement and 11 had
a tie. The visible text still mattered. Within the 202 new successes over
copy, 172 reversed with the supplier and preserved the other rows, compared
with three for the original editor and zero for the visible report's owner.
In 141 of those 202, the supplier switch also passed with the four visible
rows alone. These are descriptive readings of selected successes.
[Conditional counts and all losses](attribution.json)

## Remove visible roles and require the switch

Show exactly the same four rows to both people. Hold the original editor
and the visible text fixed and switch who supplies the four positions.
Score *j* by the supplier on both sides. All other answers must match
the visible table. This changes the question from 16 correct judgments
to 32. The two edits use the same clause order here.

| Required on both sides of the switch | Copy | Saved | Newly passed | Newly failed |
| --- | ---: | ---: | ---: | ---: |
| Correct destination / 2,304 | 70 | 1,056 | 1,002 | 16 |
| Other three rows / 2,304 | 2,153 | 2,114 | 32 | 71 |
| All decisions / 2,304 | 69 | 954 | 901 | 16 |
| All, default first / 1,152 | 23 | 409 | 395 | 9 |
| All, default last / 1,152 | 46 | 545 | 506 | 7 |
| All, first eight nouns / 1,152 | 27 | 500 | 481 | 8 |
| All, last eight nouns / 1,152 | 42 | 454 | 420 | 8 |
| All, intact-qualified / 114 | 10 | 60 | 51 | 1 |

All 16 nouns showed a net increase in complete switches. Omitting one
noun at a time left a gain of 814–843 complete directions and a loss
of 30–40 protected directions. At both matched clause orders, the
number of successful table and row pairs rose from 18 to 375 of 1,152.
With the saved coefficients, 963 directions passed by the top token
and 943 passed both scoring rules. A deterministic top token may break
an A/B tie. An A/B winner can also rank behind another token.

The switch succeeded less often when either full report accompanied
the modified state. With the saved gains it passed in 223 directions
with the editor's report fixed and 231 with the other report fixed.
Changing the report to four lines also changes physical length. The
contrast cannot isolate the effect of deleting the two sentences alone.

## Change the visible rows independently

Keep the same modified state and show the complementary four lines.
The other three rows must now switch to match this new table. The
destination must still follow the supplier. We counted a joint
success on both tables and with both suppliers in 7/2,304 directions
with copy and 115/2,304 with the saved gains. Requiring both matched
clause orders as well left 1/1,152 and 33/1,152. The first and second
halves contributed 23 and 10 of those 33. These additional intersections
were specified [after the first half](REVERSAL.md).

Holding the starting table, clause order and destination fixed gives
three possible starting rows. With the saved gains the joint switch
passed from none, one, two or all three starts in 701, 33, 20 and 14
of 768 cases. All 14 also worked when we simply used the full edit at
*j* with either supplied four-row prefix in B. Across both matched
orders the count with all three starts was 2/384. Those two starting
tables were the two sides of one complementary pair.
[Starting-row analysis](START_ROWS.md) · [Overlap and cases](EXAMPLES.md)

## Can one rule explain all the full-report settings?

With all three clause orders matched, vary both suppliers and both
visible owners for each original editor. Among 2,304 directions under
the saved gains the full destination pattern followed the supplier's
default in 173, the visible default in 90, and the unchanged initial
action in 53. There were 98 with a tie and 1,890 mixed patterns. None
followed the original editor's default or the visible alternative
throughout this crossing. After requiring all protected answers as well,
124 supplier patterns, 79 visible-default patterns and 41 unchanged
patterns remained.

Let each of the three sentence orders vary independently. This gives
1,152 table and direction combinations, each read under eight order
triples. Requiring a single rule across every triple left only one
supplier pattern with the other rows intact. It was the radios example
in the [case analysis](EXAMPLES.md). Two unchanged patterns also kept
the other rows. A single visible-default pattern lost protection. There
were 367 with a tie and 781 mixed. No rule that always took the first
or last name from any one of the three inputs matched throughout a case.

The four positions let us causally change the answer in some contexts.
The edit supplying them already knew the destination, both action names
and the default. These interventions cannot distinguish an abstract
default from a context-specific lexical or positional signal in that
completed edit. They also leave open how the retained positions and the
visible report interact.

[All settings and protected counts](exchange.json) · [Switch counts](reversal.json) ·
[Same destinations](start_rows.json) · [Reproduction](REPLAY.md)
