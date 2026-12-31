# Which agreements are useful before learning?

[Study 36](RESULTS.md) · [Specified diagnostics](DIAGNOSTICS.md) · [Retrospective checks](FOLLOWUP.md)

## A successful destination can coexist with a damaged table

The model should use a different source of information for the edited
row and the other three. We can ask two questions without knowing a
correct action. Does each person give one name at the edited row across
both internal origins, both displays and both option orders, with
opposite names between people? On the other three rows, are choices
constant for a given visible assignment across people, origins and
option orders, and opposite when that assignment switches?

Each row below pools the 1,152 pairs over the same sixteen cells,
giving 18,432 pair-cell observations. These observations repeat
inputs and some computations.

| Test | Self-written admitted | Of these wrong | Supplied admitted | Of these wrong |
|---|---:|---:|---:|---:|
| Stay constant in all eight destination comparisons | 1,070 | 125 | 981 | 43 |
| Require one name per person and opposite names | 949 | 4 | 938 | 0 |
| Protected rows alone | 10,314 | 205 | 13,624 | 322 |
| Both relations | 507 | 2 | 754 | 6 |

The first two rows score destination errors, the third protection
errors, and the last failure of the full exchange. A single destination
comparison could stay wrong twice in 4,060 of 147,456 written
comparisons. All four erroneous admissions under the stronger
destination test gave **zero of 16** correct destinations. All four
had flawed reports. Across all 949 destination admissions, 444 lost
protection and 318 had flawed reports, with overlap. A passing
destination test is not a certificate for the rest of the table.
[Cell counts](cells.csv) · [Combined check](consistency.csv)

Every false admission under the combined test had an alternating
table. All edited OFF/ON and displayed ON/ON first. All 16 ON/OFF
answers were wrong, while all 48 remaining answers were correct.
The two written events were also present in the supplied results and
shared the noun *paintbrushes*. They represent the same inputs in
those two conditions. [Exact errors](consistency_failures.csv)

**Retrospective check.** These failures suggested a further constraint.
The four starting rows always contain each action twice, so both names
must occur among the three protected answers for each person and
option order at each origin and display. Adding this check left 505
written and 748 supplied admissions, all complete in this archive.
We devised it on these errors. The protection check with this added
constraint still admitted 54 wrong written observations and 57 wrong
supplied observations on its own. Swapping two different protected
actions consistently can evade all three tests. See [counts](balance_check.json)
and the [constructed counterexample](../../tests/test_stored_start_followup.py).

## Can a check on one wording guide another?

Before seeing the new answers we fixed the following [replay](reuse.py).
Keep the same command, stored start, actions and assignments.
Use only the 16 destination choices for the other role-clause order.
Try reading starts at the stored start, one earlier, one later and
two later. Take the first that gives a constant name per person with
opposite names between people. Otherwise keep the stored start.
Evaluate on the untouched clause order and repeat in the other direction.

| Stored first | Matched | Fixed ON/OFF | Selected | Gained / lost vs matched | Protected vs matched |
|---|---:|---:|---:|---:|---:|
| ON/OFF | 98 | 98 | 112 | 19 / 5 | 966 → 968 |
| OFF/OFF | 27 | 47 | 71 | 45 / 1 | 707 → 706 |
| OFF/ON | 25 | 42 | 51 | 28 / 2 | 761 → 763 |
| ON/ON | 32 | 54 | 39 | 9 / 2 | 322 → 321 |
| **Total / 4,608** | **182** | **241** | **273** | **101 / 10** | **2,756 → 2,758** |

A uniform draw over the four orders gives an expectation of 126.25.
The selector found a passing relation 709 times and changed the order
401 times. In 377 of the 709 cases the destination relation held on
the evaluation clause too. With the default first in evaluation,
completions rose from 85 to 133 and protection from 1,419 to 1,425.
With the default last, completions rose from 97 to 140 and protection
fell from 1,337 to 1,333. In total there were 38 protection gains and
36 new losses against matching. The 272,432 inspected choices average
59.1 per case, excluding preparation of the alternative input and
final evaluation. The original collection computed every order.
[Choices](reuse.csv) · [Paired changes and costs](reuse.json)

**Retrospective comparators.** Against fixed ON/OFF the gain shrank
to 32, with 98 gains and 66 losses. Five of eight nouns improved.
For the original stored start, 93 of the 98 original passes survived.
The original 252 gained six passes and lost two protected pairs.
Reassigning the selected orders while preserving their frequency
within matched groups gave the following exact expectations.

| Orders reassigned within groups across | Complete | Protected |
|---|---:|---:|
| 8 nouns | 221.50 | 2,756.25 |
| 6 pairs of action names | 214.50 | 2,754.67 |
| 3 complementary assignment pairs | 227.33 | 2,768.00 |
| Original selections | 273 | 2,758 |

All comparisons hold the stored start, address, evaluation clause
and the other two grouping variables fixed. Each order in a block is
equally likely at each member, including its original member. Sum
the order frequencies times each member's outcome and divide by
the block size. The observed selection did better on full passes
than these expectations. Protection did not uniformly improve.
[Exact numerators](reassigned.json)

## If the transcription could be repaired

The exploratory [copy rule](COPY.md) restored 246 sets of four reports.
Each serves four commands and four reading orders. Across 3,936 newly
eligible pair-cell observations, only 223 also passed the full exchange.
The projection rose from 505 to 728 of 18,432 compared with 748
under supplied reports. At the original storage and display this
gives 98 to 102 of 1,152. At OFF/ON for both, all 92 newly eligible
observations preserved the three other rows, yet none recovered the
full destination. The replay uses measured supplied scores only for
identical text and the same internal edit. It runs no new correction
through the model. [Separate projection](copy_replay.csv)

These checks answer different questions. Detecting a past defect can
help select a display without telling us what a weight update would fix.
Any future selection study needs unseen assignments, a matched draw,
an explicit cost for the extra inspections, and separate counts of
recovery and damage.
