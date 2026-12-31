# How many second requests could the frozen check omit?

This cost analysis was specified after seeing the development reports
and before collecting the new words. It does not modify the [selection
rule](SELECTION.md) or any scheduled call. We will collect both reports
throughout. Replay a staged policy, with exactly the same chosen report
for every input. Count the necessary calls and decoded tokens, including
a stop token if present. This is a counterfactual cost, not a timing
measurement.

Request the 0132 version first. If it has the public format and begins
with name 1 (the second name in the menu), it cannot be flagged by the
rule. It wins even against a malformed original. Return it immediately.
Otherwise request 2013, run the original comparison and return the
selected whole report. As in the original rule put the selected lines
in 2013 order before reading. The model never sees the other report.

The shortcut exhausts what can be inferred from this first request
alone without assumptions on the missing report. A malformed 0132
could meet either a valid or invalid 2013. A valid 0132 starting
with name 0 could meet an identical assignment, in which case it
wins. It could also meet a valid 2013 with name 1 at both ON/OFF and
OFF/OFF. In this case only 0132 is flagged and 2013 wins. Outputs
need not be balanced even though the source tables are.

Enumerate every assignment of the four lines plus a malformed class
for each order. Check equality on all 289 pairs and on every recorded
case. Measure failures of the chosen report with and without a second
request. The shortcut guarantees identical decisions, not correctness.
Separately compare **two** reports by named address. Count agreement
on the same error, disagreement when neither candidate is right, and
disagreement between two balanced reports. Count the best possible
results for an oracle choosing between the two whole reports using
the correct answers. This oracle supplies only a bound.

All quantities are matched descriptions. No additional readouts,
training inputs, selection policies or outcome thresholds are added.
The shortcut uses the public order and schema. Savings would require
the two reports to be independently obtainable from the same state.
