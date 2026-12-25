# Can an answer check pick the better continuation within one training pool?

## Why this test

The [one-bit study](../role_memory_20261104/RESULTS.md) found that correct
final answers could hide earlier errors. Two errors could cancel. In the
[two-bit study](../preprint_v1_20261104/RESULTS.md), the code with more
correct individual answers preserved fewer complete histories. For an
editing system it matters which answers survive together, when an error
appears, and whether it is still visible at the end.

In the [six-update study](../six_updates_20261222/RESULTS.md), ties
mattered. The [eight-update study](../eight_updates_20261222/RESULTS.md)
also measured the opportunity cost of exploration. In the
[inspection timing study](../inspection_timing_20261222/RESULTS.md),
the step-two check picked the subsequently faster improver on 9 of 12
draws. It picked Cedar on all twelve. Cedar had 24 examples ending at
ON/OFF and Birch had 10. Training exposure, pool identity and candidate
quality were still confounded. We now compare two batches **within**
each pool, with equal counts in every joint cell of row assignment,
clause order and directed move. The nouns on the two sides are disjoint.

We predict the previous advantage will shrink. The check may still favor
the better *current* candidate, with few differences in new protected-row
failures. A stronger account predicts that it also selects candidates
that subsequently repair more of the very same failures without spoiling
common successes. The alternative is that concentration or a fixed side
does as well. Fewer errors at inspection need not imply more room to learn.

## What stays fixed

Start from `3887caee13d13962769be19d7771e48444981599`.
Reuse only the acquisition records of the previous trial for training.
Use the same Gemma 2 9B IT snapshot
`11c9b309abf73637e4b6f9a3fa1e92e615547819`, archived reader, zero offset,
BF16 cache and supplied six-line reports. At each native stage check the
archived calibration state, full-vocabulary winners and A/B logits. Keep
the [signed zero correction](../six_updates_20261222/COPY.md). Require
the native endpoint and copy replays to match, including the first
differentiable pass. Freeze all backbone parameters.

Each pair of donors has the same four rows and opposite defaults.
Independently edit row i or row j to the donor's default. Immediately
before asking questions replace the report prefix with the opposite
donor's. For each of the six two-and-two masks and both clause orders,
retain every ordered pair of distinct rows whose intact edits both pass
16/16 across donors, rows and both A/B presentations. This qualification
uses keys. Use the fixed row display (2, 0, 1, 3). Transfer the four K/V
positions 396, 398, 399 and 403 from the same donor's separate j edit
into the i edit. Leave the suffix intact. The original i must return,
j must take each donor's default and both other rows must stay correct.
Score all 16 judgments together. Use prescribed A/B comparisons.

Train 336 FP32 gains (42 layers × four positions × K/V), initialized to
one. Each full batch has six reciprocal pairs and therefore 12 directions
and 192 judgments. Use the same 12 sorted IDs throughout. Minimize the
uniform mean softplus of one minus the signed A/B margin, with signs
from the intact destination teacher. Use Adam at 0.1 with betas 0.9 and
0.999, epsilon 1e-8, no weight decay or foreach. Clamp gains to [0, 3].
Keep exact gradients, moments and step counts across every interruption.

## Matched acquisition and new reports

The [preparation code](../../experiments/relay_distillation/within_panel.py)
reconstructs the [parent selection](../inspection_timing_20261222/selection.json)
from the old qualification and copy records. It uses no learned answers
to form batches. For each seed take both batches from a single pool,
Cedar for 122401–122406 and Birch for 122407–122412.

Each letter supplies a pair of different nouns *on each side*. Within
that pair the protected-row priorities from the original screen differ
in at least one direction. Each noun supplies the two directions of its
row pair. A means mask 3, OFF/ON ↔ ON/ON. B means mask 12 with the same
two rows. C means mask 12, ON/OFF ↔ ON/ON. All have default last, the
only supported order in the acquisition bank.

| Pool | Six draws, in seed order |
| --- | --- |
| Cedar | AAB, ABB, AAC, ABC, BBC, ABC |
| Birch | AAB, ABB, BBB, AAB, ABB, BBB |

These use all five and three feasible layout multisets in the
[pre-training feasibility check](../inspection_timing_20261222/feasibility.json).
For each letter visit the two sides in turn, take the first complete
packing of twelve distinct nouns in per-slot SHA-256 order, then swap
the sides using a separate seed hash. No search uses fit performance.
Reject repeated batches. Reuse across draws is allowed. Report per-pool,
common AAB/ABB, C-containing and all-draw results separately. The C
subset covers Cedar only. Modifier identities, token lengths and
difficulty may still differ within a draw. Left and right have no
intrinsic meaning.

Glen (inspection) and Vale (outcome) each have 48 new noun heads on 288
tables. Each repeats the six familiar modifier blocks twice. Check all
96 nouns against previous banks and each other. Do not replace empty or
failed cases. Record eligible table, noun, row, mask and clause coverage.
The independent six-check challenge stays closed.

## Sequence

Commit this protocol, source, tests, [draws](selection.json) and all
24 fresh input blocks before the first new answer. Commit the outputs
and checks of each stage before launching the next stage. No Vale
answer may influence a choice, update or checkpoint.

1. Fit all 24 batches for one step. Qualify Glen, then apply copy and
   the 24 step-one gains on every eligible Glen direction. Lock the
   early policy before any second update.
2. Resume all 24 for one step. Apply copy and the step-two gains on
   exactly the same Glen moves. Require identical copies. Lock the late
   policy from this second snapshot alone before any further training.
3. Spend four additional updates on each fixed late choice and seal it.
   Then continue every trajectory to eight including the unchosen
   alternatives. Verify a single uninterrupted Adam replay of all stored
   gradients on the same device before qualifying Vale.
4. Qualify Vale. Lock all eligible directions before applying copy and
   all 96 gain states from steps one, two, six and eight. Independently
   check the grade from physical answer names and raw logits.

A stage with missing inputs, no feasible draw, no inspection or outcome
moves, or no protected baseline directions gives no joint verdict.
Record first failures and preserve completed work without redraws.

## Decision and controls

For each direction pass only the destination index and two anonymous
patterns of physical answers to the check. A tie, an order disagreement,
donor agreement at j or donor disagreement elsewhere each suffice for a
single violation on that direction. Use no key, logit size, pool, old
row, default identity or copy correctness in the count. Prefer fewer
violations. Use the uniform expectation on exact ties. Freeze a whole-fit
realization by SHA-256 order of `allocation-v1/{seed}/{side}` for execution
and report its sensitivity separately. No switching within a batch.

All operational branches use eight training updates. Each exploratory
branch spends two per fit, then four more on one. Early uses just the
first inspection and late just the second. Compare late at six with each
of early at six, always left at six, always right at six, uniform
continuation at six and uniform concentration at eight. Concentration
starts with one batch. Also report the side-frequency control, fixed
ties and the two-step lead. The former pool-mix confound is blocked by
construction within each draw.

**Budget decision.** Against each of the five controls require a strict
increase in complete directions and in the mean per-table complete
fraction, no decrease in perfect destinations (4/4) and no increase in
new retention losses. Count a loss once for a direction at which the
12 non-destination choices all passed at copy and any subsequently
fails, even if j failed at copy. All five comparisons must pass.
Use exact means over the twelve draws and show wins, ties and losses.
Test the reverse criterion for concentration. Check each leave-one-draw
mean. A fixed tie outcome or a subgroup cannot rescue the decision.

**Forecast decision.** Compare late at six with uniform continuation
at six on the same starting support. Across the paired draws require
all four conditions together.

1. Larger net increase in complete directions between steps two and six.
2. More step-six repairs among directions that both fits missed at two.
3. No more failures among directions that both fits passed at two.
4. No more new three-row failures among directions protected at copy
   and by both fits at two.

Use the same uniform tie convention. Zero common support for any
required denominator leaves this forecast unmeasured. Count directions
with opposing starts separately and reconcile all three strata to the
terminal difference. A forecast pass alone does not establish a benefit
over spending the budget on one fit. Report final-rank and growth-rank
agreement separately, with ambiguous checks and outcome ties explicit.

**Diagnostics motivated by the bit studies.** Score both reciprocal
directions together, every eligible move of a table together and
individual judgments separately. Count a protected-row loss at either
observed early step followed by recovery at six. Also count passes at
all three recorded snapshots. Steps three through five are unobserved.
Audit drift from a unanimous copy separately from the selector and
expose cases where both donors agree on a wrong answer. Split by pool,
destination and halves of Vale, then omit each noun. Report the attainable
bound over all 4,096 deterministic assignments after scoring. Treat
reused draws and tables as dependent. These are descriptive checks.

## Accounting and scope

The eight operational updates cost 1,536 training judgments per draw.
One inspection costs 32 times the number of eligible Glen moves per
draw, separate from training. Measurement uses 24 × 8 = 192 actual
updates (36,864 training judgments), 73,728 new qualification judgments,
25 × 16 judgments per Glen move at *each* inspection and 97 × 16 per
Vale move. Report verification, copy parity and calibration separately.
The original acquisition data cost no new inference. We test a bounded
policy-edit task on supplied reports. We do not test free reporting,
unrelated skills or long-term continual learning.
