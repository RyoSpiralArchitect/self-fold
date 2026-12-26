# Which name starts the report?

[Protocol](PROTOCOL.md) · [Full inventory](writer.csv) · [Scores](writer.json) · [First-line interactions](first_line.json) · [Matched cues](cue_cases.csv)

We started with 58 wrong reports among 384. Each gave the wrong
action at ON/OFF. In the stored policy and the report request that
same address came first. We varied the two orders and the order in
which the request named the two available actions. The writer received
no edit, question or row-to-action assignments in its request.
All 4,224 reports reached EOS. This includes the 384 archived originals.
Four extra native replays reproduced the archived reports exactly.
None of the 4,224 omitted or duplicated an address.

## Move both first lines

| First address in both places | Wrong reports /384 | Wrong at first address | Wrong at ON/OFF |
| --- | ---: | ---: | ---: |
| ON/OFF | 58 | 58 | 58 |
| OFF/OFF | 50 | 50 | 20 |
| OFF/ON | 39 | 39 | 9 |
| ON/ON | 56 | 56 | 9 |

**All 203 incorrect reports included the current first address.**
Across the four rotations the first line was wrong in 203/1,536
reports (13.2%). The other three lines had 138/4,608 errors (3.0%).
Some reports had two wrong names. Every named address occupied every
position once for each original input.

Follow the **same 58** initial failures. There is exactly one other
address with the same intended action. Moving that address to the front
produced a new first-line error in 40/58. Moving either address with
the other action to the front produced 0/116 errors. In all 174
rotated reports the action at ON/OFF itself was correct. Thus the
first position by itself does not predict which reports will fail.

## Cross the two people with the two name lists

The four rows and clause order are identical within each of 192 groups.
The two people have opposite defaults. Neither role is requested in
the output. Reverse the names in the request while keeping all rows
in their original order. Each group contributes to every cell.

| Does the first listed name point to the wrong action? | Does the default point to the wrong action? | First-line errors /192 |
| --- | --- | ---: |
| No | No | 0 |
| No | Yes | 2 |
| Yes | No | 12 |
| Yes | Yes | **99** |

Only the last condition failed in 86 groups. In another 92, all four
were correct. Switching the list produced 56 recoveries and 53 losses.
The first owner went from 53 wrong reports to 9, the second from 5 to
46. The total rose by just three correct reports. That small net
difference hides a large change in who made the errors.

The shared first position, the requested name and the person's role
all matter in this layout. A joint influence of both cues is consistent
with the results. This intervention does not identify a particular
attention head or a unique computational mechanism.

## Move one boundary at a time

A step shifts the first line to the end of the sequence. Original
order is ON/OFF, OFF/OFF, OFF/ON, ON/ON. All counts retain every
original input. A common pair requires exact lines for both people
and identical output strings. Both clause orders means that the
common pair succeeds under both role orders on the same table.

| Boundary changed | Steps | Exact /384 | Recovered /58 | Lost /326 | Common /192 | Both clause orders /96 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 0 | 326 | 0 | 0 | 138 | 65 |
| Stored | 1 | 340 | 41 | 27 | 153 | 71 |
| Stored | 2 | 340 | 47 | 33 | 152 | 66 |
| Stored | 3 | 323 | 28 | 31 | 136 | 63 |
| Requested | 1 | **377** | **58** | **7** | **186** | **91** |
| Requested | 2 | 301 | 40 | 65 | 134 | 60 |
| Requested | 3 | 336 | 43 | 33 | 154 | 67 |

Separating the two first positions did not always help. With a
two-line change to the request, 77 of 83 failures still had an
incorrect ON/OFF and only ten had a wrong first requested action.
When only the stored order moved by one or two steps, five and two
outputs respectively had the right actions but the wrong order.

With a one-line change to the request the writer had **378** reports
with the four right actions. One had a trailing space and newline.
It failed the exact-line test. All seven losses used assignment 05.
Its first two stored lines need action 1, the second menu name. The six
action errors affected the person whose default was action 0. In each,
the requested OFF/OFF got action 0. The remaining error affected the
other person. One of the six removed a previous strict end-to-end
success for *black/white flashlights*.

The single-report counts by action pair changed from 84 to 92 for
red/blue, 79 to 93 for black/white, 68 to 96 for large/small and
95 to 96 for green/yellow, each out of 96. The action pair is still
confounded with the noun here. Having inspected the first block, we
fixed this request for a [fully crossed set of new nouns](TRANSFER.md).
That test also changes the stored start to separate a general one-step
advantage from an advantage of the particular OFF/OFF-first request.
