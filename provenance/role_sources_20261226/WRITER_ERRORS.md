# Which changed row interferes with an edit?

Exploratory analysis after the report readouts. We inspected both the
outcomes of the complementary swaps and the writer's mistakes before
posing this question. The [locked tests](PROTOCOL.md) and their
denominators are unchanged.

The counterfactual swap above changes every row of the visible table.
When the other three rows follow that change but the destination fails,
two explanations remain. Any mismatch between the table and the edit
may be disruptive. Or a mismatch at the very row being edited may be
especially disruptive.

The existing writer created a limited comparison. All 58 incorrect
four-line reports from the full cache contain a mistake at ON/OFF,
the first row displayed. In 48 reports the writer also changed one
other action, keeping the counts of both names equal. The error pattern
is asymmetric. Owner 0 made 53 of the 58 mistakes, even though neither
owner is named in the writing request. Owner 0's default comes first
in the fixed menu, so the donor effect and the menu order remain
confounded.

## Use only previously measured choices

The protocol already showed owner 0's report to both owners at the
late boundary. Use all 192 table and clause-order combinations. Keep
the original full edit and the eight questions per owner fixed. For
each command, compare three prefixes.

1. Supply the correct rows without role sentences.
2. Show the same self-written four-line report from owner 0 to both.
3. Supply the four complementary rows without roles.

Score the named row against each owner's default and the others
against the actual visible rows. The middle condition changes two
actions while preserving both word counts on 43 table and clause-order
combinations. It changes only one action in ten more. The remaining 139
use identical text to the first condition and serve as an equality
check.

For the balanced two-row changes, count the loss or recovery of
destination and complete success for each of the two commands hitting
a changed row and the two hitting an unchanged row. Report ON/OFF
separately because it always changes. Also compare the other three
commands individually. Keep the ten single-row changes separate.
These subsets are determined by the emitted text. They combine
different menus, assignments and commands. No new model call or
weight selection enters the analysis.

## Results

The first action displayed was also the first one requested in the
written report. All 53 mistakes by owner 0 changed that action from
the second name to the first. In the 96 presentations where the first
name was already correct at ON/OFF, owner 0 wrote the correct action
there every time. Owner 1 changed the second name to the first four
times and the first to the second once. The writer received the same
menu order in every request. These asymmetries make it important to
keep the common-text requirement.

For the 43 presentations with two changes, each command contributes one
unit of both owners and both answer orders. The columns count complete
destination choices at the same edit, using three different visible
prefixes. The full panel of each presentation enters before checking
whether the destination was initially correct.

| Is the command's row among the two changes? | Original rows | Two changes | All four changed |
| --- | ---: | ---: | ---: |
| Yes | 67/86 | 25/86 | 20/86 |
| No | 50/86 | 26/86 | 29/86 |
| Yes, at ON/OFF | 30/43 | 0/43 | 0/43 |
| Yes, elsewhere | 37/43 | 25/43 | 20/43 |

The last two rows partition the first. On the changed destinations
two edits recovered and 44 failed after previously succeeding. On the
unchanged destinations 12 recovered and 36 failed. Excluding ON/OFF,
the net decreases were 12/43 on changed destinations and 24/86
on unchanged destinations. The rate was identical. All 172 reads of the
two-change report preserved the three visible rows in both owners and
answer orders. At ON/OFF the failure was at the destination.

With just one changed row, again always ON/OFF, the destination count
fell from 6/10 to 0/10 when editing that row and from 15/30 to 2/30 when
editing another row. This small set also changed the number of occurrences
of each action name. The 139 unaltered reports reproduced the supplied
prefix's cache, logits and greedy tokens on all 556 paired units.

A second check uses all 192 presentations with *supplied* complementary
rows. The destination counts changed from 87 to 34 for OFF/OFF, 147 to 51
for OFF/ON, 93 to 3 for ON/OFF and 103 to 21 for ON/ON. This repeats the
unusual drop at ON/OFF without selecting cases by writer error. It changes
all four actions together. ON/OFF, display position one and the first
requested output line are still confounded. [Recount](writer_errors.py)
· [Counts and paired changes](writer_errors.json)

## A prospective separation

Fix the same menu, balanced assignment, command and internal state.
There are four ways to exchange two different actions while preserving
their frequencies. Two touch the command's row and two avoid it. Compare
them all with no swap and the full complement. Rotate the four visible
lines so that each named row occupies every position, without changing
the command or the edited state. Keep the two owners and answer orders
together, and score the other rows against the actual visible table.
If failure moves with the first line, it implicates display position.
If it stays at ON/OFF across positions, it implicates that address.
If it follows local disagreement across addresses, compare the two
touching and two avoiding swaps within the very same edit. Test the
writer separately by changing input order, requested output order and
menu order one at a time. This prospective intervention has not been run.
