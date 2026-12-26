# Starting one row later on eight new nouns

[Plan](TRANSFER.md) · [Writer counts](fresh_writer.json) · [288 quartets](fresh_quartets.csv) · [192 auxiliary pairs](fresh_aux.csv)

The strongest change was a single request. Keep the original policy,
the two candidate names and the format. Ask to start at the second
stored row and finish at the first. On eight new nouns crossed with
six pairs of actions, both clause orders, six balanced assignments and
two owners, the number of exact four-line reports rose from **943 to
1,138 of 1,152**. There were 204 gains, nine losses and five instances
where neither request produced an exact report.

No edit or question was available to the writer. We collected both
reports from the same initial capture and another three from a second
capture in the auxiliary comparison. All 3,456 ended at EOS. No report
was truncated. Any difference in wording or formatting fails the
new-noun exact test.

## Do both owners write the same correct rows for each table?

Each quartet contains two complementary assignments, each reported
by two owners with opposite defaults. An exact quartet gives exactly
one common correct report per assignment. Every quartet serves four
different commands in the later study.

| Action names | Original /48 | One row later /48 |
| --- | ---: | ---: |
| red, blue | 15 | 46 |
| black, white | 11 | 45 |
| large, small | 11 | 48 |
| green, yellow | 46 | 48 |
| big, little | 2 | 48 |
| wide, narrow | 5 | 40 |
| **Total** | **90/288** | **275/288** |

The later request gained 187 quartets and lost two. It passed the
specified writing check. The change was 37 to 141 of 144 with the
default stated first, and 53 to 134 of 144 with the default last.
The gain remained positive after removing any noun. It was also
positive for each noun considered separately, from +20 to +28 of
36. Both owners were exact on the same table in 369 versus 562 of
576 cases.

## Does the effect depend on OFF/OFF?

The original stored table starts at ON/OFF. In the main comparison,
advancing one line starts at OFF/OFF. In the auxiliary comparison we
stored the same information starting at OFF/ON. An advance from there
starts at ON/ON. Compare three requests from this same second capture,
each with the same two public names. Count an exact pair of reports
for both owners on a single table. Only two action pairs entered the
auxiliary comparison. These reports do not enter the reader.

| Names | Begin at stored start | Begin at OFF/OFF | Advance one |
| --- | ---: | ---: | ---: |
| large, small | 62/96 | 58/96 | 93/96 |
| green, yellow | 93/96 | 73/96 | 95/96 |
| **Total** | **155/192** | **131/192** | **188/192** |

Against the matched start, advancing gained 36 and lost three. Against
the fixed OFF/OFF start, it gained 61 and lost four. Both comparisons
improved in both name pairs, passing the auxiliary check. This supports
a relative position effect at the two tested starts. It gives no
guarantee over all permutations.

## Where the old error recurred

In the original order, 208 of the 209 failures had a wrong first
action. Of those 208, the model chose the owner's default 206 times.
The [four cue combinations](cue_transfer.json) below use 288 people
per cell. We held the name list fixed in this panel, so whether
the first name points away from the correct choice also identifies
which action was required. The [development intervention](WRITER.md)
separately reversed the list on identical policies.

| What points away from the correct first action? | Wrong first, original | Wrong first, one later |
| --- | ---: | ---: |
| Neither | 0 | 0 |
| Default alone | 8 | 8 |
| First listed name alone | 2 | 0 |
| Both | 198 | 6 |

The later report missed **14/384** when the first two stored actions
were the same, **0/768** when they differed. Each of the 14 chose the
owner's default at the first requested address. Eight involved
*wide/narrow* on mask 10. The other six used the complementary
mask 05. Only the six mask-05 misses had both cues against them.
All 14 incorrect later reports still used both names twice.

## Can the two reports identify the better one?

Before collecting these new reports, we fixed a [check](SELECTION.md)
that examines only the two texts and public name list. After collection
and before any new reads, we saved its [choices](fresh_choices.json).
The check favors the later report on a tie. A report is suspect when
its first line gives the first listed name and the other report gives
a different name at that address. If only one report is suspect, take
the other. Keep an entire report and always present it in original order.
Every primary report on the new nouns was well formed.

| Choice | Exact people /1,152 | Exact quartets /288 |
| --- | ---: | ---: |
| Original | 943 | 90 |
| Later, or format check only | 1,138 | 275 |
| Independent fair choice per person, expectation | 1,040.5 | 181.5 |
| Flag first listed name | 1,140 | 277 |
| Flag second listed name | 1,145 | 281 |
| Best possible with the answers available | 1,147 | 283 |

**The specified choice criterion failed.** The check repaired two
quartets and lost none compared with format alone. It tied that
control with the default first and fell four quartets below the
mirror control overall. Performance in development had been 384/384
after examining those errors. That observation did not establish the
preferred name on new material. [Selected reports](fresh_selected_writing.json)

The frozen check could have skipped 578 of 2,304 primary generations.
A well-formed later report starting with the second listed name wins
regardless of the alternative. An offline [staged replay](FOLLOWUP.md)
made all the same choices with 1,726 requests and 63,872 emitted tokens
including EOS, compared with 85,248 tokens for both reports. It still
missed eight of the 578 cases decided from one report. This estimate
excludes input processing, batching and wall time. We actually collected
both reports in every case. [Request counts](fresh_request_cost.json)

## A retrospective clue in the two starting addresses

After seeing the failures, we asked where the two reports disagreed.
Compare by address. A disagreement at ON/OFF concerns the original
first line. A disagreement at OFF/OFF concerns the later first line.
Other addresses may differ as well.

| Disagreement at these starts | Both correct | Only original | Only later | Neither |
| --- | ---: | ---: | ---: | ---: |
| Neither start | 934 | 0 | 0 | 1 |
| Original start only | 0 | 0 | 156 | 0 |
| Later start only | 0 | 9 | 0 | 0 |
| Both starts | 0 | 0 | 48 | 4 |

Keeping the original only when the two reports disagreed at the later
start and agreed at the original start would pick the correct report
in all 213 cases where exactly one was right. This reaches the two-report
ceiling of 1,147/1,152. Five people have no correct candidate. For
183 of the 218 disagreements on any line, both reports used the two
names exactly twice. Counting names would not resolve them.

The same retrospective rule reaches 383/384 in the auxiliary
comparison. However, in development it missed 60 available correct
reports when the shift was two lines and 13 with a three-line shift.
The auxiliary inputs share nouns and policies with the main panel
and their aggregate scores were known. This observation awaits a new
test. It played no part in the registered choice or reader evaluation.
[Analysis](DISAGREEMENT.md) · [All offsets](disagreement.json)
