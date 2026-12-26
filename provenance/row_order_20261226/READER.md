# A good order for writing can be a poor order for reading

[Writer](WRITER.md) · [Display study](PROTOCOL.md) · [Recount](REPLAY.md) · [Paired records](order_pairs.csv)

The model wrote each report before seeing the edit. The reader edited
the full policy once per command. Just before the questions, we joined
the edit's final 30 positions to an independently encoded four-line
report. We varied the report while keeping that edit and the question
coordinates fixed. We gave no role statement in the report. The two
owners had the same initial actions and opposite defaults.

## Use the same 384 tests throughout

Start with two complementary assignments, A and B. For each, the
two owners separately receive the same edit, for example to use their
default at OFF/ON. Cross both edited assignments with both visible
reports. At the edited address, the answer must be the current owner's
default. At the other three, it must be the name in the visible report.
On each crossing the two owners, four addresses and two orders of the
answer options give 16 judgments. The full test requires all 64,
including the two crossings where the visible report has changed.
A tie fails. An identical report alone cannot distinguish the two
owners. The isolated edit did not complete either reading for any of
the 384 tests.

A self-written pass also requires exact reports from the four writers
(two owners on each table). For development we matched strings
byte for byte to the independently measured displays. A mismatch fails.
This method cannot measure how a reader would use a malformed report.
The [new noun study](TRANSFER.md) includes those reads.

| Order requested | Order read | Exact quartets /96 | Passed /384 | Passed at both clause orders /192 |
| --- | --- | ---: | ---: | ---: |
| Original | Original | 43 | 2 | 0 |
| Original | One line later | 43 | 2 | 1 |
| One line later | Original | 90 | **26** | **7** |
| One line later | One line later | 90 | 9 | 2 |
| Correct display supplied | Original | — | 27 | 7 |
| Correct display supplied | One line later | — | 10 | 3 |

The same quartet serves all four commands. Moving the first requested
line to the end and restoring it before reading gained 25 pairs and
lost one. Leaving that report in its new order gained three and lost
20 relative to restoring the order. The nine verbatim passes included
neither original success. All seven original-order supplied successes
that worked under both clause orders now also had exact reports after
the one-line request. Of the 26 signed passes, 22 also passed using
the full-vocabulary top token for every answer. See the [decomposition](read_orders.json)
and [complete intersection](intersection.json).

The [two-report check](SELECTION.md) recovered the missing quartet,
taking this descriptive intersection to 27/384. The check was devised
with the development reports visible. Its evidence comes from testing
new words separately.

## Change the display with the same edit

For each of 768 edits (table, clause order and command), try all six
balanced assignments and four rotations. This gives 18,432 readings
with two owners included in each, or 294,912 choices. We reused 24,576
archived choices and measured 270,336 more. The 256 replay checks
reproduced the preserved outputs.

| Change to the visible table | Readings | Destination | Other three rows | All four |
| --- | ---: | ---: | ---: | ---: |
| None | 3,072 | 858 | 2,749 | 787 |
| Two other rows | 6,144 | 1,463 | 5,532 | 1,254 |
| Destination and one other row | 6,144 | 2,432 | 5,482 | 2,183 |
| All four | 3,072 | 1,224 | 2,732 | 1,011 |

Within an order, each two-row change touching the destination has a
complementary change avoiding it. Moving from the latter to the
former gained 1,917 destination successes and lost 948. Intact
non-edited rows gained 276 and lost 326. The destination is still
supposed to follow the same owner in both conditions. This contrast
changes every visible name between the two displays. It cannot
identify which changed word matters. [Readings](reader.csv) ·
[Paired comparisons](reader.json)

## Follow the action sequence

For a pattern such as x y x y, rotate the lines one step and the
sequence becomes y x y x. Also flip every action, and it becomes
x y x y again, although all named addresses now have different
actions. This gives a prediction with opposite signs at the two
orders. We made it after inspecting the first four nouns.

On the remaining twelve nouns, the destination worked on 88/192
unchanged and 25/192 complementary displays in the original order.
After a one-line rotation it worked on **21/192 and 150/192**,
respectively. The other three rows remained correct in 188 and 184
before rotation, but only 105 and 78 afterwards. Across all layouts
and rotations where preserving the sequence differed from preserving
the named assignments, preserving the sequence raised complete reads
from 212 to 711 of 1,536. This contrast changes the visible task.
[Prediction](SERIAL.md) · [Counts](read_serial.json)

### Keep the number of matching positions constant

After eight nouns we specified a closer comparison for the remaining
eight. For a fixed order and origin, pair complementary displays with
exactly two of four action names in the same line positions as in the
original capture. Either the first line matches or its complement does.

| Later eight nouns | Comparisons | Destination | Other three | All four |
| --- | ---: | ---: | ---: | ---: |
| Two matching positions | 3,072 | 283 → 1,561 | 2,792 → 2,686 | 265 → 1,348 |
| Also two matching addresses | 2,560 | 240 → 1,324 | 2,285 → 2,192 | 222 → 1,120 |
| Both restrictions, first address moved | 1,792 | 159 → 845 | 1,542 → 1,472 | 144 → 672 |

Each arrow goes from the display with a different first action to the
one with the same first action. In the first row the destination
advantage persisted with position two, three or four as the other
match (+421, +460, +397). In the last row, classifying the same
comparisons by which display matched each position gave destination
nets of +686, −84, −422 and −180. They sum to zero by construction.
The first position ranked highest. This is a property of the
tested name sequences. It does not isolate a particular token or
attention operation. [Prediction](FIRST_NAME.md) · [Counts](read_first_name.json)

## Can both origins use the same presentation?

When the two original assignments are complements, the same display
cannot match both first actions. On the later twelve nouns, rotating
only when exchanging tables raised full passes from 18 to 40 of 288.
It lost 110 intact three-row responses on the exchanged displays and
recovered 16. The schedule reveals whether the report was exchanged.
Choosing the order by the visible first name alone gave 15 passes,
or eight with the reverse rule. All figures use correct supplied
reports. [Schedule controls](CROSS_ORDER.md) · [Counts](read_exchange_orders.json)

An after-the-fact [upper bound](COMPATIBILITY.md) helps locate
the incompatibility. Of 384 tests, 141 could complete every reading
in at least one of the four orders, allowing the order to depend on
both visible and hidden assignments. Only **50** could do so with a
single order per visible table across opposite hidden origins. In
all 91 losses, the destination alone already ruled out a common order
for at least one table. Requiring a single rendering per visible table
across commands and clause orders left at most 38 tests. These are
[answer-aware ceilings](read_compatibility.json) for four rotations.

## One success and its boundary

Keeping the original order, six of 384 pairs passed with both origins
and **all six** visible tables. One of 192 passed under both role
orders. No pair passed all four rotations even on the two complementary
tables. The four old examples where a separate transplant worked from
every starting row all failed the four-rotation test. One of these
four passed all six assignments at the original order.
[Robustness](robustness.json) · [Cases](robustness.csv)

The single example concerned *large tablets* and *small tablets*.
The two origins assigned action 1 to OFF/OFF and OFF/ON, or to their
complement. The command set OFF/ON to each owner's default. The
original request produced 18/24 exact reports. Requesting the next
order produced all 24. After restoring line order they equalled the
supplied strings. Across 192 candidates, 132 had all 24 exact after
this change. Only the tablet example also passed all the reads.

| First row shown | Destination /96 | Other rows /288 | Complete /24 | Full-vocabulary hits /384 |
| --- | ---: | ---: | ---: | ---: |
| ON/OFF | 96 | 288 | 24 | 384 |
| OFF/OFF | 96 | 284 | 20 | 380 |
| OFF/ON | 88 | 285 | 16 | 373 |
| ON/ON | 79 | 259 | 11 | 339 |

This case was selected after seeing the results. It has 384 signed
judgments per order (two origins, six displays, two clause orders
and 16 choices). At the final order 338 passed the signed test and
339 had the correct top token. Ties can make these differ.
[Individual answers](read_witness.json) · [Selection and limits](WITNESS.md)

At the original order we also compared pairs of visible assignments
that require a non-edited answer to change. In 20,287 of 20,736
comparisons the chosen non-edited address followed both displays,
yet only 3,128 also preserved the destination for both owners. The
ability to follow new rows can coexist with losing the distinction
between owners. All these counts reuse edits and visible reports.
