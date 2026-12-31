# Which errors travel with the first line?

Study 36, writing stage. The [locked design](PROTOCOL.md) changes the
first stored row and asks the writer to start one row later. Both move
together. Only the subsequent reading order varies independently.
All 4,608 reports reached EOS. The 3,072 new reports fill gaps in
1,536 [archived reports](../row_order_20261226/transfer/). Eight more
generations reproduced prior reports and are excluded.

## The words survived. Some addresses changed.

Of 4,608 reports, 4,240 matched literally. In every one of the 368
others, two rows exchanged their actions. Every report had exactly
two copies of each name, four recognizable addresses and no missing
values. Balance alone would accept all of them.

| Stored first | Wrote first | Misses / 1,152 | First two stored actions equal / 384¹ | Different / 768¹ | First requested row wrong | Of these, chosen default |
|---|---|---:|---:|---:|---:|---:|
| ON/OFF | OFF/OFF | 14 | 14 | 0 | 14 | 14 |
| OFF/OFF | OFF/ON | 71 | 12 | 59 | 40 | 39 |
| OFF/ON | ON/ON | 53 | 29 | 24 | 29 | 25 |
| ON/ON | ON/OFF | 230 | 55 | 175 | 205 | 196 |

¹ Counts of **incorrect reports** in each stratum.
[Individual reports](writing.csv) · [By start](writing.json)

The pattern seen on the original 14 errors did not hold across starts.
The first two stored actions were equal in 110 of 368 errors. A more
persistent association appeared when the first requested row was
wrong. On 274 of 288 such occasions the writer put its own default
there. On 274 of 288 it wrote the first name in the request. The
overlap matters.

### When two cues favor the same wrong answer

There are only two actions. The table counts errors at the first
requested address according to whether the person's default or the
first name in the request would be **wrong** there. Each column has
288 reports per start. This is a descriptive grouping of the same
4,608 reports.

| Stored first | Both wrong | Default alone wrong | First name alone wrong | Neither wrong |
|---|---:|---:|---:|---:|
| ON/OFF | 6 | 8 | 0 | 0 |
| OFF/OFF | 39 | 0 | 1 | 0 |
| OFF/ON | 25 | 0 | 4 | 0 |
| ON/ON | 190 | 6 | 9 | 0 |
| **Errors / 1,152** | **260** | **14** | **14** | **0** |

[Study 35](../row_order_20261226/WRITER.md) independently reversed the
name list in a smaller experiment. It found 99 errors when both cues
favored the wrong action, 2 and 12 when just one did, and none when
neither did, each out of 192. The concentration recurred here, with
190 of 260 joint-cue errors at one stored start. At the original start,
the default alone accounted for eight of fourteen errors. Here we kept
name order fixed. Name identity and list position remain confounded.
The repeated tables do not identify two independent mechanisms.

All four reports must be exact for the paired exchange. Each quartet
combines two people and two complementary assignments in one clause
order. It serves four commands. Compared with 275 of 288 at the original
start, the next three starts recovered 10, 5 and 6 old failures and
lost 56, 30 and 186 prior passes. Only 80 of 288 quartets held at all
four starts. One failed at every start. [Paired records](quartets.csv)

## Exploratory check without the correct assignment

We developed this [additional check](COPY.md) after seeing the writing
errors. All comparisons use the existing reports and the known relation
between the assignments. They have different units, and one report
appears in multiple comparisons.

| What must agree after accounting for opposite tables? | Units | Include an error | Detected | Flagged in error |
|---|---:|---:|---:|---:|
| Name counts in one report | 4,608 | 368 | 0 | 0 |
| Two people on one table | 2,304 | 328 | 300 | 0 |
| One person on opposite tables | 2,304 | 353 | 352 | 0 |
| Both people on both tables | 1,152 | 303 | 303 | 0 |

For this table, 1,152 means **288 quartets × four stored starts**.
This differs from 1,152 edits per cell in the reading study.
The four-report test rejected all 303 flawed quartets here.
This requires access to the opposite table as well as a second
writer. It gives no guarantee when all writers make the same error.

If three whole patterns agree after inverting the opposite table,
the outlier can borrow the other person's original words for its own
table. The rule copied a report 247 times. It restored 246 quartets,
damaged no correct report, and moved exact quartets from 849 to
1,095 of 1,152. It left 57 failures, including one in which it made
the error unanimous. [Decisions](copy_reports.csv) · [Totals](copy_reports.json)

| Stored first | Original exact / 288 | Copied | Exact after copy / 288 |
|---|---:|---:|---:|
| ON/OFF | 275 | 12 | 287 |
| OFF/OFF | 229 | 51 | 279 |
| OFF/ON | 250 | 23 | 273 |
| ON/ON | 95 | 161 | 256 |

### Why agreement can still be wrong

For *wide cameras* and *narrow cameras*, assignment 06, default first,
the stored table began with OFF/OFF. In binary address order,
0 denotes wide, 1 narrow. The first table required `0110`.
Its two writers gave `1010` and `1100`. The two writers of the opposite
table both gave `0011` instead of `1001`. Reversing the second table
to align the reports yielded three votes for `1100`.
Copying changed the lone dissenter to `1100`. Every report now
passed the relation while every report was wrong.

This is why the main reader analysis keeps the original uncorrected
reports throughout. A [supplemental replay](copy_replay.csv) asks how
often a newly exact quartet would have been sufficient at the very
same edit, using only byte-identical supplied inputs.
