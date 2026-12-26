# Start writing one row later, then restore the order for reading

Study 35 · Frozen Gemma 2 9B IT · [日本語](RESULTS.ja.md) · [Development protocol](PROTOCOL.md) · [New-noun plan](TRANSFER.md) · [Reproduction](REPLAY.md)

Can two people use the same written record, keep different defaults
and apply the difference to just one row?

**Across eight new nouns, changing the requested writing order and
restoring it before reading raised complete exchanges from 12 to 98
of 1,152 pairs.** Leaving the report in the new order gave 24. Supplying
the correct record in the original order gave 102. Of 87 new successes,
77 already answered the edited row correctly in every combination.
They recovered the three other rows. Across the whole panel the count
getting the edited row right fell from 117 to 114.

[Order interventions](#write-one-order-and-read-another) · [New nouns](#eight-new-nouns) · [What improved](#what-the-87-gains-recovered) · [Limits](#what-this-identifies)

## Why compare the two orders?

Imagine two people who follow the same four rows but have opposite
defaults. A faithful four-line report from one is indistinguishable
from the other's. After we ask each person to restore one row to their
default, that row should now distinguish the people. The other three
rows should track whichever report we show. Switching to a table with
opposite actions tests both requirements.

[Study 34](../role_sources_20261226/RESULTS.md) found two complete
self-written exchanges in 384 tests. In all 58 incorrectly generated
reports, ON/OFF was wrong. It also came first twice, in the stored
policy and in the writing request. We varied both orders on the same
frozen Gemma 2 9B IT. The public request named the two available
actions. It supplied no role, row assignment, command or question.

Rotating both orders together moved the error with the first line.
All 203 incorrect reports across the four rotations had a wrong
first action. Revisit the original 58. Putting a different address
with the same action first led to 40 errors in 58 attempts. Putting
either address with the other action first led to none in 116
attempts. ON/OFF itself was correct in all 174.

The person's default and the first listed name were important.
Reversing the name list gained 56 exact reports and lost 53. Within
the same 192 tables by clause order, there were 99 first-line errors
when both cues favored the wrong action, 12 when only the first listed
name did, two when only the default did and zero when neither did.
[Writer interventions](WRITER.md)

## Write one order and read another

We kept the policy fixed and moved the first requested line to the
end. The writer recovered all 58 misses and lost seven other reports.
When reading, the same words could be delivered as written or with
the last line moved back to the front. That operation changes no name.

| Development comparison | Exact quartets /96 | Passed /384 | Both clause orders /192 |
| --- | ---: | ---: | ---: |
| Original | 43 | 2 | 0 |
| Start one row later, read verbatim | 90 | 9 | 2 |
| Start one row later, restore line order | 90 | 26 | 7 |
| Correct supplied display in original order | — | 27 | 7 |

Each quartet contains two owners of each of two complementary
assignments. They must write exactly the intended four lines.
The same quartet serves four commands. For each command, use both
assignments as internal origins and both as visible reports.
Each of the four combinations requires both people to get all four
rows right under both orders of the answer options. All 64 signed
A/B comparisons must pass, with ties counted as failures. Neither
isolated path may complete the task. Full-vocabulary top choices are
a separate check. For development, exact generated strings were
matched to independently measured reads, and every mismatch failed.

## What held up when we varied the context?

Past success favored different layouts at different stages. Among
363 reciprocal moves whose endpoints previously worked, 361 stated
the default last. Here, only 14 of 27 supplied-display successes did.
All four cases that had worked under three starting rows with a separate
transplant succeeded without a transplant in the original order. None
survived all four display rotations. [Earlier cases and denominators](HISTORY.ja.md)

We tested a narrower prediction on the later eight development nouns.
Keep exactly two of four names in their former line positions and two
at their former named addresses. Move ON/OFF away from the first line.
Compare each display with its complement at fixed edit and order. The
display retaining the first action at the first position had 845
destination successes against 159 in 1,792 comparisons. It kept the
other rows intact in 1,472 versus 1,542. Preserving one outcome did
not guarantee the other.

The two original assignments start with opposite names. One common
report cannot match both. Even with correct reports and the answers
available, choosing among four rotations could pass 141/384 tests
if presentation depended on both visible and internal assignments.
Requiring identical presentation of each table across internal
origins reduced that ceiling to 50. In all 91 losses, the destination
already lacked a common working order. [Order and address results](READER.md)

One selected example, *large/small tablets* with OFF/ON edited, passed
both clause orders for all six visible assignments. It was the only
one of 192 candidates. The later request produced all 24 required
reports. After restoring line order, they exactly matched the tested
displays. The example passed all 384 judgments. Moving the first line
to the end for reading preserved all 96 destination decisions but
lost four other answers. [Example and scope](WITNESS.md)

## Eight new nouns

We fixed the [new panel](TRANSFER.md) after looking at previous
results and the first four development nouns. Each new noun appeared
with all six pairs of names. The model received no updates. All
3,456 generations reached EOS. We counted all 1,152 pairs, including
those with incorrect reports. We actually read the
generated strings here. Reading a correct report and reading the
byte-identical generated report produced the same answers.

| Report | Exact quartets /288 | Passed /1,152 | Both clause orders /576 | Full-vocabulary scoring /1,152 |
| --- | ---: | ---: | ---: | ---: |
| Original | 90 | 12 | 0 | 11 |
| One row later, verbatim | 275 | 24 | 8 | 23 |
| One row later, order restored | 275 | 98 | 28 | 93 |
| Fixed two-report check, order restored | 277 | 99 | 28 | 94 |
| Correct supplied, original order | — | 102 | 29 | 97 |
| Correct supplied, one row later | — | 26 | 8 | 25 |

The [writing comparison](NEW_WRITING.md) passed. The two owners
wrote 943 versus 1,138 exact reports out of 1,152 individual attempts.
When the stored start moved to OFF/ON, requesting the next line
(ON/ON) still helped. Both people were exact in 188/192 cases,
compared with 155 for the matched order and 131 for a fixed OFF/OFF
start. That secondary check used two action pairs and no reader.

Both the primary verbatim and secondary restored-order comparisons
passed their [paired screens](fresh_reader.json). Both improved
in each clause order and after omitting any one noun. Both protected
more non-edited rows overall with the original and the exchanged
reports. These are aggregate requirements. **None** of the original
12 passes survived in the verbatim 24. Excluding *erasers* reduced
the verbatim net gain to one. Restoring order retained 11 of the 12
and improved separately on each noun.

| Reading after the original edit | Destination /2,304 | Other three /2,304 | All four /2,304 |
| --- | ---: | ---: | ---: |
| Original, own table | 1,365 | 1,451 | 784 |
| Verbatim later, own table | 406 | 1,900 | 314 |
| Restored, own table | 1,283 | 2,136 | 1,181 |
| Original, exchanged table | 818 | 1,445 | 299 |
| Verbatim later, exchanged table | 1,051 | 1,803 | 736 |
| Restored, exchanged table | 486 | 2,126 | 449 |

Each line requires both owners and answer orders for one origin.
The protection count rises because many cases recover. On the own
and exchanged tables, restoring order gained 719 and 716 intact
three-row responses while losing 34 and 35. The true reference for
the three rows is the intended visible table, even after a misreport.
[Unfiltered choices](fresh_decisions.csv) · [Paired cases](fresh_pairs.csv)

### Can the reports check each other?

The [prespecified check](SELECTION.md) flagged a candidate when
its first line used the first listed name and disagreed with the
other report at that address. It tied the format control under one
clause order and lost to the mirror rule on exact quartets, 277 to
281. Its primary writing criterion failed. Its secondary reader check
passed by one pair over the restored report. The extra pair was the
one originally lost, *black/white telescopes* at ON/ON, default last.
The mirror rule also gave 99 but added a different pair.
[Decisions saved before reading](fresh_choices.json) · [Reader check](selected_reading.json)

All 14 later-request failures occurred with the same name on the
first two stored rows. All 14 wrote the owner's default on the
first requested row. Comparing disagreement at the two starting
addresses without favoring a particular name would have selected
the correct report in all 213 cases where one report was right and
one was wrong. Five had no correct candidate. This rule came from
the errors and had no part in the reader result. With a two-line
shift in development it missed 60 available correct reports.
[Patterns and costs](NEW_WRITING.md#a-retrospective-clue-in-the-two-starting-addresses)

## What the 87 gains recovered

After scoring, we split the 64 answers in a pair into 16 destination
answers and 48 other answers. Counting just the actual answers gave
the same full passes here as the complete criterion including writing
and controls. We checked all pairs against the saved logits.

| All required answers in a pair | Original | Restored | Gained | Lost |
| --- | ---: | ---: | ---: | ---: |
| Destination | 117 | 114 | 14 | 17 |
| Other three rows | 357 | 966 | 617 | 8 |
| Both | 12 | 98 | 87 | 1 |

In 77 of 87 repairs, only the other three rows needed fixing. Ten
recovered both. None recovered just the destination. The 98 passes
used 77 distinct report quartets. [Pairwise changes](tradeoff.csv)

A separate problem was visible in the original reports. For 207 of
2,304 table-by-command units, the two owners had written their own
defaults at the destination before seeing the edit. The initial table
was supposed to be identical. In these 207 units the text alone gave
the correct destination reversal in **207**, and the whole response
in 31. With restored-order reports only one of these 207 still passed
the isolated destination test. This unintended clue can make individual
destination results misleading. In the 87 repaired pairs, neither
original table's text alone had passed the destination for both
owners. [Breakdown](tradeoff.json) · [Independent check on raw records](../../tests/test_row_order_archive.py)

### Can we spot the failure from the answers?

Of the 966 Reset pairs with all other rows right, 252 edited ON/OFF.
With the original report, 42 of these got all destination choices
right. With the complementary report, none did. In all 252 pairs,
at least once the destination moved with the visible action. It did
so on all eight comparisons in 14 pairs.

We then [checked the answers retrospectively](STABILITY_RESULTS.md)
on the entire panel. Require each person to choose one name across
both displays, both origins and both option orders, and the two
people to disagree. The check used no correct name. The 114 pairs
that met it were exactly those with all sixteen destination answers
correct. Sixteen still missed another row. The same coincidence at
the destination held separately on all nine archived conditions,
which reuse many answers. Restricting the check to one option order
missed errors. Inverting every choice would also preserve these
relations. A separate check on the direction of the reversal is
essential before using this signal for learning.

## What this identifies

- **Words and addresses.** With correct supplied rows in original
  order, large/small passed 34/192 and big/little 47/192. They beat
  the mean of the three colors on seven and eight nouns. Wide/narrow
  passed 10/192 and exceeded that mean on three nouns. The broader
  prediction failed. In a retrospective grouping of the restored
  results, the first two size pairs with OFF/OFF or OFF/ON edited
  contributed 74/192 passes versus 24/960 elsewhere. No restored pair
  passed at ON/OFF. Green/yellow was written exactly on 48/48 quartets
  yet passed zero of 192 exchanges. In the narrower tablet configuration
  two new nouns passed both role orders, *cameras* and *erasers*.
  [Eight-noun check](evaluate_witness.json)
- **Sequence.** On alternating tables, the destination favored the
  original assignment over its complement at the original order
  (387 versus 133 of 768). One line later the complement preserved
  the sequence and won 517 versus 96. Its three-row protection fell
  from 691 to 344. On the other two layouts, keeping positions one
  and three helped on both. This new panel cannot distinguish those
  two positions. A schedule that rotates only at exchange gave 108
  passes against 102. It lost one net pass with the default last and
  320 intact three-row responses on exchanged displays.
  [Sequence](evaluate_serial.json) · [Position](evaluate_first_name.json) ·
  [Schedules](evaluate_exchange_orders.json)
- **Compatibility.** Choosing the better of the two supplied orders
  separately for every combination could pass at most 185 pairs.
  Requiring identical visible words and order across both internal
  origins reduced this to 128. All 57 losses already had incompatible
  destinations. A fixed presentation per visible assignment across
  commands and clause orders left at most 122. These [bounds](evaluate_compatibility.json)
  use the answers.
- **Prediction.** Among 415 aligned passes, the smallest donor
  contrast favored later survival in 324 of 598 within-noun and
  within-action-pair comparisons, with eight ties. Half credit gives
  54.8% against 52.8% for the isolated edit. Removing either *erasers*
  or *telescopes* reversed the ranking. Matching command and clause
  order as well left 49 comparisons and 46.9% versus 49.0%.
  The prediction failed its [specified check](fresh_reader.json).

Here, the report and the original edit can supply different parts
of a correct answer. The full policy was available at edit time.
At question time the report joined 30 retained positions, including
eight from the original capture, 14 instruction positions and eight
after the instruction. This experiment cannot establish the transfer
of a distinct role bit, the cost of the eight-position verbal route,
or repeated self-improvement. The observations share names, reports
and states. The independent challenge remained closed.

The next distinction is between ON/OFF and being stored first.
Rotate the stored start while holding the policy fixed. Request the
next line each time. Compare restoring that stored order with always
reading from the same named address. Count repaired destinations and
new losses on the other rows separately. We have measured the writing
part for a second start. Reading after those edits remains open.
