# How many new failures can we detect with a quarter of the follow-up checks?

This is a supplementary offline question. The native evaluation was running
when this file was written. We knew the qualification counts, the available
directions and all training results. We had not inspected any transfer
scores on Glen or Delta. This is separate from the [original decision](PROTOCOL.md)
and [other planned diagnostics](DIAGNOSTICS.md). No training, inference,
acquisition choice or update will change. Only saved choices will be used.

A correct guess about *which row* will fail in an affected direction can
coexist with poor predictions about *which directions* will fail. The
learner gives every direction the same total weight even when the maximum
range differs sharply. Before considering a different allocation, test
whether the magnitude has any value for deciding where to look.

## Fixed diagnostic

1. Use the same detector as the main study. Inspect all twelve protected
   choices at copy once per direction. Keep only directions with three
   unanimous rows and no ties. Include unanimous errors. Do not use correct
   actions or any trained response to rank the directions.
2. Within each evaluation half separately, let n be that eligible count.
   Allocate exactly floor(n/4) directions to follow-up. If n < 4, record
   that no budget was available. Use the same subset for all fitted readers.
3. Rank by the largest of the three pre-fit probability ranges used to
   allocate row weights. As a simple comparison, rank by lowest absolute
   A/B logit gap among the same twelve choices. Also sample uniformly at
   the same budget. For ties at the boundary, average over uniform choice
   among the tied directions. Use exact inclusion probabilities.
4. For each ranking also compute an expected count after randomly
   permuting its inclusion probabilities within each half, clause order,
   directed move and initial layout. This preserves the expected number
   inspected per stratum. A singleton has exactly the same weight either
   way. The structural control uses the initial layout. The ranker only
   receives the signed copy margins for three rows and knows which row
   was edited.
5. On selected directions inspect the twelve protected decisions after
   fitting for new disagreement. Count all uninspected losses as missed.
   Report true and false alerts, directions with damage ever detected,
   and judgment costs. Distinct outcomes assume one fixed subset shared
   across fitted readers. Expected counts can be fractional. Check the
   all-directions result against the complete detector. A ranked candidate
   is not an alert. The follow-up answers are still necessary.

Read Uniform first. Call the range useful for this inspection budget
only if it captures more new losses than both plain random selection and
its structurally matched expectation, in both halves, counting distinct
directions and occurrences separately. No advantage can be established
in a half with no failures. Report the confidence comparison and the
other two trained methods regardless of outcome. Do not choose a cutoff
on the evaluation panel. This test cannot show that learning from these
directions would prevent the losses or that the allocation is optimal.
