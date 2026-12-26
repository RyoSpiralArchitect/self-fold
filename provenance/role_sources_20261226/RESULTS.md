# Which state supplies the default, and when can a report help?

[日本語](RESULTS.ja.md) · [Study 34 protocol](PROTOCOL.md) · [December studies](../../docs/EXPERIMENTS_DECEMBER.md)

**Changing the supplier of four cache positions could reverse both
people's answers at one row while the other three rows stayed correct.**
The report visible to both people contained no role sentences. This
worked in 69 of 2,304 directions with direct copying and 954 with
coefficients learned over four updates in an earlier study. Reading the
alternative named in a visible role sentence cannot explain these
reversals. The supplying state had already been edited at the destination,
so the intervention does not isolate a portable representation of the
default.

The other experiment asked what could work without a transplant. The model wrote four
rows before the command. At question time we combined that report with
the state left by a single edit. In two of 384 table pairs the destination
followed the internal donor and the other rows followed the report even
when we exchanged reports both ways. Neither success held at both orders
of the role sentences.

## Why the old success had three explanations

Two walkers take the same routes in four situations. For one the default
is the river path. For the other it is the ridge. After the same
instruction to restore one row to its default, only that row should
differ between walkers.

In the [earlier experiment](../../docs/EDIT_EVIDENCE.md) we edited row
*i* for the first walker. We moved four cache positions from that same
walker's separately completed edit at *j* and then showed the second
walker's report. A correct choice of river at *j* could follow any of
three cues. River was the default of the original editor, the default of
the supplier of the four positions, and the alternative in the final
report. The screen also made the first name in the two role sentences a
nearly perfect predictor.

We independently changed the person behind each of the three inputs
and the order of the role sentences in each. We also removed the
role sentences entirely from the final report. The resulting four lines
were identical for both walkers, each action named twice.

We used the frozen Gemma 2 9B IT system with 16 nouns new to this
development series, six balanced assignments per noun, both clause
orders and all four commands. A complete edit requires all 16 A/B
decisions for two people, four rows and both orderings of the answers.
We count the four choices at *j* and the twelve on the other rows
separately. Ties fail. We also checked which token ranked first over the
whole vocabulary. Observations reuse words, tables and edits.

The [intact screen](screen.json) tested each command with the other
person's report visible. It passed 109 of 768 units, 11 with the
default stated first and 98 with it last. Requiring both *i* and *j*
to pass separately selected 114 of 2,304 directions on 28 tables, all
with the default last. We kept both the full panel and this fixed subset.

## Varying the supplier changed which action the model chose

The first experiment starts from the edit at *i*. In four positions of
its last 30, we either copied the values from the edit at *j* or scaled
the difference using 336 fixed coefficients, one per layer, key or value
channel and position. The model and the coefficients received no new
training. With the earlier design, the count of correct moves rose from
89 to 272 across all directions and from 27 to 82 on the 114 screened
directions. Here a correct move used the original editor's default at *j*.

We returned to the **272 successful directions** with the saved coefficients
and changed one person at a time. This breakdown is conditional on success.
It tests how often both destination answers reverse under both answer orders.

| Single change | Both reversed | Also preserved the three other rows |
| --- | ---: | ---: |
| Original editor | 4 | 3 |
| Supplier of the four positions | **259** | **231** |
| Owner of the visible report | 0 | 0 |

The report still mattered. Reordering its role sentences alone left
both people's original destination answers intact in just 122 of 272
directions. On 91 directions at least one person's answer depended on
the order of the options.

Next we showed only the four rows and required the destination to follow
the **supplier**. Hold the first edit and visible text fixed. Supply the
four positions first from the same person, then from the other person.
Require both people to switch their destination answers correctly and
the other three rows to remain correct under both substitutions. This
requires 32 correct answers.

| Scope | Copy | Saved coefficients |
| --- | ---: | ---: |
| All 2,304 directions | 69 | **954** |
| First eight nouns, 1,152 directions | 27 | 500 |
| Last eight nouns, 1,152 directions | 42 | 454 |
| Fixed subset of 114 | 10 | 60 |
| Both matched clause orders, 1,152 table and direction combinations | 18 | 375 |

There were 901 new successes and 16 losses. Each noun showed a net
increase. Protection alone fell from 2,153 to 2,114 with 32 recoveries
and 71 losses. We then held the modified state fixed and reversed all
four visible actions. Requiring the switch on **both** displayed tables
left 7 versus 115 of 2,304 directions. Requiring both matched clause
orders as well left one versus 33 of 1,152. We specified these additional
intersections after inspecting the first half. The four-line prefixes
in this experiment were supplied.

[Full panel and the three sources](EXCHANGE.md) · [Supplier test](REVERSAL.md) ·
[All three possible starting rows](START_ROWS.md)

## Write before the command, read after the edit

The second experiment used no separately completed edit and no learned
transfer gains. From one full capture we asked the model to write the four
rows before it saw any command or question. The writing request supplied the
two action names. We independently applied each command to the original
capture and joined the new report to the last 30 positions just before
asking questions. This suffix includes eight positions from the input,
fourteen instruction tokens and eight positions after the instruction.

| What reached the reader | Destination | Other rows | All 16 |
| --- | ---: | ---: | ---: |
| Edit the four lines alone | 54 | 562 | 10 |
| Edit the full capture and read just its last 30 positions | 6 | 0 | 0 |
| Combine the four lines with the original eight positions before editing | 54 | 562 | 10 |
| Join the four lines to the final eight positions after editing | 48 | 555 | 9 |
| Join the four lines to the last 30 positions after editing | 441 | 553 | **296** |
| Join a generated six-line report including roles to the same 30 positions | 720 | 446 | 424 |
| Keep the original full report through the edit and readout | 703 | 679 | 621 |

Each column has 768 units. The late four-line join gained 287 complete
units over editing the report alone and lost one. **The protected-row
criterion failed.** Nine units lost protection and none gained it.
Including roles improved destination accuracy at further cost to the
other rows. These interventions change the information and context
length as well as when the report enters.

**Local cooperation.** Both people wrote identical, correct four-line
reports in 552 units. On 287 of those, the late join succeeded while
both inputs used separately failed, with examples on all 16 nouns.
On these 287, editing the report alone preserved the other rows every
time. Reading only the hidden suffix got the destination right in just
five. Identical texts force the text-only failure on at least one donor.
With the prefix absent, the top token fell outside A/B on 12,270 of
12,288 decisions. The text may also supply the answer format. When we
built the hidden update from just the role sentences, it passed in
only one of the 552 units.

**Intervening on the report.** Pair each assignment with the table
that reverses all four actions under the same menu. Both tables passed
the local test in 46 of 384 pairs. We held the edited state fixed and
exchanged reports in both directions. The three other rows followed
the new report in 91 of 92 directions. The destination followed the
original default in only four. **Two of 384 pairs passed in both
directions**, one under full-vocabulary first-token scoring. None of
192 pairs passed at both clause orders. Supplying correct four-line
reports raised these A/B counts to 27 of 384 and seven of 192.
[Example and all report controls](REPORTS.md) · [Crossed choices](crossed_reports.json)

## Did the same examples pass both interventions?

We checked the overlap after scoring the experiments. For black and
white flashlights at ON/ON, the model's four lines matched the supplied
ones exactly. Starting with either table, the two owners kept opposite
defaults at ON/ON and followed the displayed rows elsewhere. The 64
unpatched choices passed. So did all 384 choices after transferring
the four positions with the saved gains, including each of three possible
starting rows. The correct label also ranked first over the vocabulary on
every question. This was the only generated example in 384 pairs to do
so. The two sets of choices reuse the same inputs.

With supplied four-line reports one pair worked at both clause orders.
It involved large and small radios. In one direction the supplier even
controlled the answer across all 512 choices with full reports and all
three clause orders varied independently. Yet on the partner table one
person misreported ON/OFF. The generated pair failed the common-text
requirement. [Worked examples, denominators and score margins](EXAMPLES.md)

## Return to the language question

The [original protocol](../../docs/PROTOCOL.md) distinguishes text
updates (T), internal updates (L) and a language roundtrip (B). The
four-line join tests a hybrid of text and retained internal state.
Part B of this study also includes a separate compact route for the
roundtrip itself.

The [original contrast](../../docs/FUNCTIONAL_CONTINUITY.md#a-single-language-insertion-at-a-shared-state)
asks what changes if a shared state takes a roundtrip through language
before the next update. Our local successes kept an extra channel
alongside the text. When both routes started from the same eight positions
and retained only eight after editing, direct use, re-encoding a supplied
faithful report, and writing and re-encoding four or six lines each scored
0/768. The failed direct control leaves the cost of verbalization unknown.
The current results concern one instructed edit of an externally assigned
role. Recurrent use and discovery of new distinctions remain open.

The next diagnostic is to keep each edit fixed, preserve both action
counts and vary whether two changed visible rows include the destination.
Rotate display order independently. In all 58 incorrect four-line reports
the writer changed ON/OFF, also the first row displayed. Does the failure
follow that address, the first position or a conflict with the destination?
[Exploratory evidence and proposed contrast](WRITER_ERRORS.md)

[Protocol](PROTOCOL.md) · [Scoring](MEASURES.md) · [Reproduction](REPLAY.md)
