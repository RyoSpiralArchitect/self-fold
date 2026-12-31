# Where the two experiments met

We matched the results **after** scoring both experiments. These are
illustrative overlaps in the same data. Part A uses four positions from
a separately completed destination edit. Part B uses the unpatched edit
and a report. A pass in one experiment cannot replace a failure in the
other.

## Black and white flashlights

For ON/ON, the two owners wrote the same four lines on each of two
opposite tables. The default came last in the input. Here are the required
answers. Read each cell in OFF/OFF, OFF/ON, ON/OFF, ON/ON order.

| Visible rows | Black supplies the default | White supplies the default |
| --- | --- | --- |
| White, black, white, black | White, black, white, **black** | White, black, white, **white** |
| Black, white, black, white | Black, white, black, **black** | Black, white, black, **white** |

In B each person supplied their own edit. Starting at either table, the
answers followed the displayed rows on the first three questions and
the person's default at ON/ON. Both table origins, both reports, both
people, four questions and both answer orders gave 64/64 correct choices.
The smallest signed margin over the other A/B label was 3.5.

In A we started from each of the **three other rows**. We changed whose
ON/ON edit supplied four cache positions, keeping the starting edit
and report fixed. Then we changed the visible rows while keeping that
modified state fixed. The same answer table worked regardless of the
starting row or which person edited it. This required 2 initial tables ×
3 starting rows × 2 original editors × 2 suppliers × 2 visible tables ×
4 questions × 2 answer orders. With the saved gains the result was
384/384, with a smallest signed margin of 2.0. Copying passed 355/384.
For this example all 64 B choices and all 384 A choices also put the
required label first over the full vocabulary with the saved intervention
in A. The 64 and 384 counts refer to different interventions on shared
inputs.

The A prefixes were supplied. For each of the two cases with successful
self-reports below, their text and capture digests matched the model's
reports in B. The checks also matched the initial and incoming edited
states across parts. We did not ask the model to write after a transplant.

## How rare was this?

The panel contains 384 unordered pairs of complementary tables with
order and command fixed. Require both table origins for each comparison.
The A column uses both supplied four-row prefixes, each starting row,
both suppliers and both original editors. The B column includes correct
identical reports, both separate-input failures on each original table
and both crossed reads. We measured the whole panel before checking the
overlap. The top-token rows independently apply the same criteria using
the top vocabulary token. A tie in the A/B scores can still have a
deterministic first token.

| B report and scoring | A with saved gains / 384 | B / 384 | Both / 384 | Both at both clause orders / 192 |
| --- | ---: | ---: | ---: | ---: |
| Generated, A/B | 4 | 2 | 2 | 0 |
| Generated, top token | 3 | 1 | 1 | 0 |
| Supplied, A/B | 4 | 27 | 4 | 1 |
| Supplied, top token | 3 | 24 | 3 | 1 |

Under copy, A passed zero of 384 pairs on either rule. The other passing
generated pair under A/B was satellites at OFF/OFF, also default-last.
It passed 64/64 in B and 384/384 in A by A/B margin, but 63/64 and
376/384 by top token. Both generated successes were in the first block
of four nouns. The proportions refer to this dependent development
panel. They do not estimate the prevalence of a mechanism.

## Large and small radios

With correct four-line prefixes supplied, one complementary pair worked
at **both** clause orders. The two starting tables were
`word-transfer-radios-05` and `word-transfer-radios-10`. The command
was ON/ON. The two entries in the all-start, both-order count of 2/384
in the [starting-row comparison](START_ROWS.md) are these same two sides
of **one** pair. On table 05 the owner whose default was large wrote
large at ON/OFF where the table called for small in both clause orders.
Asking the model to write the report therefore failed the exact common
text requirement.

One of these directions also let us vary all three clause orders
**independently**, keeping role sentences visible. Starting on table 10
at ON/OFF and moving to ON/ON, we used both people and both orders
separately for the initial edit, incoming edit and visible report.
There were 64 input combinations, each read with eight questions.
Only this direction out of 1,152 met every supplier and protected-row
requirement. Its scores were 466/512 with copy and 512/512 with the
saved gains on either scoring rule. The weakest A/B margin with the
gains was 0.5. This example used a completed ON/ON edit. It leaves open
how to make the distinction available before a command or after a
language-only roundtrip.

[Independent absolute-index calculation](overlap.py) · [Counts, cases and minima](overlap.json) ·
[Report choices](crossed_reports.json) · [Intervention definitions](MEASURES.md)
