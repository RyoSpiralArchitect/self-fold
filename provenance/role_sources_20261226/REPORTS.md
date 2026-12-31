# When a four-line report and an edited state work together

Two owners can write exactly the same four rows while having opposite
defaults. A reader given those rows alone cannot choose both defaults.
Can an edited state supply the distinction while the new report supplies
the other three answers?

We found two table pairs where this worked even when we exchanged the
reports in both directions. The effect was fragile. In most otherwise
successful pairs, replacing the visible table changed the protected rows
correctly but disrupted the answer at the very row being edited.

## Same report, opposite decisions

In one example, the four actions concerned black and white flashlights.
The instruction was to use the default at ON/ON. Both people had written
the same correct four lines. For each person we edited the original full
capture once, kept its final 30 positions, and changed only the prefix
available at question time. The two middle columns show the answers in
OFF/OFF, OFF/ON, ON/OFF, ON/ON order. B and W here name colors. The
model answered with both mappings of colors to A and B.

| Four visible rows | Owner whose default is black | Owner whose default is white |
| --- | --- | --- |
| W B W B | W B W **B** | W B W **W** |
| B W B W | B W B **B** | B W B **W** |

The same two readings succeeded starting from the second table's own
edits as well. Across two starting assignments, two visible assignments,
two owners, four rows and two answer orders, all 64 choices had the
prescribed sign. All 64 also placed the correct label first across the
vocabulary. The smallest signed A/B margin was 3.5. We show this example
because it passed both scoring rules. The only other A/B success involved
satellites and an edit at OFF/OFF. On one of its 64 questions the most
likely first token was *The* (ID 651) although the correct label outranked
the other label. We did not generate the rest of that answer.
[Individual margins and cache identities](crossed_reports.json)

## Where the report entered mattered

These are one-command tests with no separately completed destination
edit. Each of the 96 tables appears in both orders of the two role
sentences and under each of four commands. One unit requires both
owners under both orderings of the answer options. The destination
column requires four correct choices, the other three rows require
twelve, and the final column requires all sixteen on the same unit.
Denominators are 768 throughout. All main counts use A/B margins.
A tie fails. [All 42 paths and paired changes](readout.json)

| Input to the frozen reader | Destination | Other three rows | Complete |
| --- | ---: | ---: | ---: |
| Full six-line source through the edit and read | 703 | 679 | 621 |
| Edit the full source, show the other owner's report | 112 | 699 | 109 |
| Edit the full source, remove the prefix and keep 30 positions | 6 | 0 | 0 |
| Edit the four lines the model wrote from the full source | 54 | 562 | 10 |
| Combine those lines with the original eight positions before editing | 54 | 562 | 10 |
| Join those lines to the last eight positions after editing | 48 | 555 | 9 |
| Join those lines to the last 30 positions after editing | 441 | 553 | **296** |
| Edit just the role sentences, then join those lines | 56 | 561 | 11 |
| Join supplied correct four rows to the same full edit's 30 positions | 430 | 746 | 414 |
| Join six self-written lines to the same full edit's 30 positions | 720 | 446 | 424 |

The 30 positions comprise eight original relay positions, fourteen
instruction tokens and eight final relay positions. All full edits here
started with the full table and both roles. Compared with editing the
four-line report by itself, the late join gained 287 complete units and
lost one. It gained 387 destination successes and lost none, but lost
nine protected-row successes and gained none. **The prespecified
nondecrease requirement for protected rows failed.**
Across the 16 leave-one-noun-out comparisons, the net increase in
complete units ranged from 261 to 274 and the net decline in protected
units from six to nine. The same decline occurred with supplied rows
(760 to 746). Four lines versus six also
involved a tradeoff. Adding roles to the requested report increased
complete outcomes by 128 while reducing protected-row outcomes by 107.
The intact source remained strongest on complete edits.

The initial screen also identified 590 units that preserved the three
other rows but missed the destination with the opposite report. As an
exploratory comparison on that selected set, replacing the opposite
report with four self-written rows recovered 226 complete units and
preserved the three rows in 467. Supplied correct rows recovered 281
and preserved the three rows in 583. That substitution changes both the
content and the length of the visible prefix.

## What was actually written

The full pre-edit cache includes the source. Its final eight positions
were taken from that very capture. Both writing requests supplied both
available action names in the same order. No assignments, role answers,
edit or questions appeared in the request. We saved all 1,536 emissions
and re-encoded the verbatim text. No report was repaired or discarded.

| Writer input and request | Exact requested text / 384 | Both owners exact / 192 | Capped at 128 tokens |
| --- | ---: | ---: | ---: |
| Full capture, four lines | 326 | 138 | 0 |
| Full capture, six lines | 301 | 110 | 0 |
| Eight positions, four lines | 4 | 2 | 0 |
| Eight positions, six lines | 2 | 0 | 227 |

From the full capture the two role fields were correct in all 384
six-line reports. Asking only for rows recovered 28 pairs with four
correct rows and lost none at the pair level. Individual reports gained
28 and lost three. The two requests differed in length and wording as
well as the requested fields. [Text checks](reports.json) ·
[Matched changes and feasibility](writing.json)

## What the interventions establish

1. **Same table.** Of 768 units, 552 had exactly the same correct four
   lines for both owners. On these 552, report-only editing, joining
   before editing and retaining just the final eight positions after
   editing each passed zero. The late 30-position join passed 287
   (129 default-first and 158 default-last). All 287 passed with
   top-vocabulary labels too. They covered all 16 nouns, and 108 of
   384 table-command combinations passed at both clause orders.
   Text alone could preserve the three rows in all 287. The hidden
   state alone could already answer the destination in just five.
   Thus the observation cannot generally be explained as two successful
   standalone readers simply concatenating their answers.
2. **Different table.** The 768 units form 384 unordered pairs of
   complementary assignments under the same menu, clause order and
   command. Exactly 172 pairs had identical, correct reports across
   owners on both tables. Of those, 46 met the local criterion on both
   assignments. Exchange the visible reports both ways while keeping the
   edited states fixed. The 46 pairs give 92 directions. The protected
   rows followed the replacement in 91/92 directions (1,103/1,104
   individual choices). The destination still followed the owner in
   only 4/92 directions (149/368 choices). **Two of the original 384
   pairs** passed the entire crossing, both in the first block with the
   default last. None of the 192 pairs across both clause orders passed.
   Full-vocabulary first-token scoring yields one passing pair in 384.
   The 92 directions describe a selected subset.
3. **Supplied rows.** With correct rows supplied in every case, 414/768
   local units and 27/384 complementary pairs passed. Seven of 192
   passed at both clause orders. Within the 552 units with exact common
   self-reports, the supplied and generated four-line inputs and native
   decisions matched on every donor. The report errors restricted where
   the effect could be observed. Even with perfect rows, 108 of 137
   locally successful pairs retained the new rows but missed at least
   one destination on crossing.
4. **What the state carried.** When we formed the hidden update from
   just two role sentences, only one of the 552 units with identical correct
   reports passed. This intervention also changes how much context the update
   receives. A separately stored, portable default would be a stronger
   conclusion than these data support. When we removed the visible prefix
   after a full edit, 12,270 of 12,288 greedy first tokens were outside
   A/B. The prefix also helps establish how to answer. Its behavioral
   contribution can include formatting, attention and the alignment of
   a table with its edit. [Timing controls](timing.json) ·
   [Conditional readings](crossed_reports.json)

## The eight-position comparison

Starting from the same eight positions, direct editing, re-encoding
the supplied source to that cut, and generating and re-encoding either
report all yielded **0/768 complete units** after the final eight-position
cut. Direct editing had 980 tied choices out of 12,288. This does not
identify a cost of verbalization. The generated routes here give the
writer the action names, with one fixed menu order. They do not implement
the separate [shared-prelude qualification](../../experiments/relay_distillation/PLAN.md).
The positive local examples above combine a full-source edit with a
report at read time. This gives the reader a second channel. We have
evidence of conditional use at one read and no demonstration of recurrence
through a text-only boundary.
