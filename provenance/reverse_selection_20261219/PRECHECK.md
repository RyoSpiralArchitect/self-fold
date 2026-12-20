# Is the proposed row priority informative before learning?

The [proposal](NEXT.md) and its training-only feasibility check are fixed.
Before recommending a live run, compare the proposed priority to the observed
row of damage in the same five development archives as the
[exception search](exception_search.csv). This is a retrospective diagnostic
on known outcomes. Do not select among rules on these results.

Use only directions where all three non-target rows were initially correct
for scoring exposure to damage. On each direction compute the priority from
the two donors' copy logits and both answer orders. The ranking never sees gold.
For each non-target row assign one vote to the greatest probability range,
shared equally in case of a tie. Score one hit when this is the damaged row.
Report the fraction of all such hits for each archive, both per distinct
direction and row ever damaged, and counting repeated fits. A direction with
two such rows contributes two entries. Use every fit in the original fresh
panels, omitting historical checkpoints and sentinel panels.

Compare with one vote divided equally between the three rows, and with putting
all priority on the original edit row. The main control uses an exact match.
For each damaged row, take all other eligible test directions from a different
action menu with the same i, j, clause order and four initial action indices.
Use the fraction of their votes given to that row as the expected credit under
an exchange of priorities. Average the actual and expected credit on exactly
the same supported events. Report missing support explicitly. If no direction
in a stratum has a match, omit that stratum from the matched comparison only.

This estimates a ranking association. It cannot determine the causal effect
of changing the loss or preclude damage on a previously safe row.
