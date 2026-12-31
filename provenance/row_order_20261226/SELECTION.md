# Can two reports check each other without access to the answer?

Additional offline test. The complete development writer was already
known when we wrote this rule. The new-noun writer has not run. This
test leaves [the fresh study](TRANSFER.md) unchanged. It neither
selects a live input nor replaces a measured report. It reuses two
scheduled emissions per input. The auxiliary reports are never
available to the selector. No change to model weights or calls.

## A public rule

The [decision function](../../experiments/relay_distillation/row_order_selector.py)
takes exactly two public option names, the text written in order 2013
and the text written in order 0132. It sees neither the original table,
the correct default, the other person's report, the clause order, an
ID, a command, any logits nor the evaluation labels. Check each
person's two emissions independently before looking at another person
or assignment. Use the same choice for every later command.

1. Accept as well formed only four LF-separated lines in the requested
   order, with exactly one of the public names and the prescribed text
   on each line. If only one candidate is valid, take it. If neither
   is valid, keep the second.
2. Compare the two proposed actions at the **same named address**.
   Flag a report if its own first line uses the first name in the menu
   and the other report disagrees at that address.
3. When exactly one report is flagged, take the other. When both or
   neither are flagged, keep the second. Combine no fields and replace
   no word. Present an original in its own order. If the second report
   was chosen, apply the same fixed inverse permutation as Reset.

On development, this was conceived after seeing which errors persisted.
The second report passed in 377/384 cases. This rule switched six
flagged reports and one with a formatting error. All seven original
reports were exact. The resulting 384/384 is a descriptive observation.

## What would count as extension?

Run [the offline decision pass](selection.py) on all 1,152 fresh inputs.
Preserve the decisions, input revision and hashes before starting the
new-noun reader. The reader evaluates all preplanned routes irrespective
of these decisions. Keep both generated reports in all comparisons.

The main control takes the well-formed candidate if unique and otherwise
the second. The mirror control flags the second listed name instead of
the first. Also give the two single-order baselines and the exact
expectation for a fair independent choice between the two reports for
each input. Both reports are available to each comparison at the same
two-candidate budget. A fixed order by itself would cost one generation.
Report gains and losses and use the exact expected control over all
16 possible choices for the four written reports per quartet.

Primary outcome is exact reporting for both people on both assignments,
out of 288 quartets. The cue rule must improve on **format alone** in
the pooled count, in each clause order and after omitting any one noun.
It must exceed both fixed choices, the mirror rule and the random
expectation overall. Give all counts also by action pair and noun.

Secondary outcome is the strict 64-choice crossing on 1,152 pairs after
presenting the selected reports in 2013 order. Include the same
isolated controls and exactness requirements as the main study.
Require more strict successes than format alone and fixed Reset in
total, with no net decrease in intact non-edited rows under either
original or complementary display against either control. Count
preservation on all 2,304 edits per display, including misreports.
Choose the visible assignment's own decision when exchanging reports
and never choose again based on the question.

These are reused, matched records. No extra inference was performed
for this analysis. A successful check depends on the public schema and
spends two generations. It cannot certify arbitrary reports, self-training
or autonomous online adaptation.
