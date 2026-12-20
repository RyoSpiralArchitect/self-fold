# Do four updates generalize, and which edit transfers should we learn from?

This is a prospective development study. The [previous study](../edit_learning_20261212/RESULTS.md)
missed its 16-update retention criterion. Four updates looked promising in that trajectory.
Here the primary checkpoint is fixed at four **before** collecting any new responses.
All names, assignments, scoring rules and budgets are fixed together. No sealed
independent qualification set is opened.

## Order of work

1. Replicate on rep1–rep4 (96 tables). Reuse the archived 336 gains at update 4
   without refitting. Compare with exact copying. Also record the shared gain at
   update 4 and the 336 gains at update 16 as diagnostics. Take the weights from
   [the archived traces](../edit_learning_20261212/fit/traces.json), SHA-256
   `39ad66c556ead158bd9b9102fe015c667a3866f423aa2c90fd0e8b48b550292f`.
   Predict more complete transfers than copying. Keep the earlier development
   criterion unchanged. Gains must exceed losses, gains must occur on at least
   two different tables and **every** direction with 12/12 non-target choices
   under copying must retain all 12. Count any loss of a previously perfect
   individual non-target row separately. Also report losses of full transfers.
2. Regardless of this outcome, acquire fitting examples from two disjoint pools
   of 72 tables each (north = pool1–3, south = pool4–6). Measure copy-only
   choices on every eligible direction. Fix all selections before training.
   Fit each from the same exact-copy initialization. Freeze all four-update
   weights and traces before the next stage.
3. Compare all arms on the same fresh test1–6 (144 tables). Include copying and
   the archived four-update gains as fixed references. No selection, training or
   tuning uses either evaluation bank. Record both pools and every draw, including
   duplicate selections. No retries for performance, replacements or early stopping.

Each of the 16 [fixed blocks](../../experiments/relay_distillation/active_edit_panel.py)
has four pairs of two-word actions, six balanced four-row assignments per pair,
two role clause orders and two opposed donors. Action phrases and head nouns
are disjoint between blocks and from the prior transfer banks. Modifiers,
binary assignment patterns, row display (2, 0, 1, 3) and report syntax recur.
These are constructed reports. The only new generalization demanded here is
to new action pairs on this task.

## Eligibility and interventions

Use the same frozen Gemma 2 9B IT, attached adapter, zero relay offsets and
intact edit procedure as in the [original experiment](../edit_learning_20261212/PROTOCOL.md).
After editing, substitute the opposite donor's report prefix just before
asking questions. An endpoint is one table, clause order and edited row.
Both donors must choose correctly for all four row questions in both answer
orders (16/16 forced A/B, ties fail). Screen all 192 endpoints and all
576 candidate directed transfers per block. Use all ordered pairs of distinct
passing endpoints within each presentation. Save the full ledger including
failures and seal it before any transfer. No block, destination, lexical pair
or clause order is replaced if it yields no directions. Empty tests are unmeasured.

For i → j take the full state edited at i and only the four K/V positions at
396, 398, 399 and 403 from the independent edit at j on the same donor.
Use recipient + gain × (source − recipient) with no recomputation of the suffix.
Gain 1 must match the ordinary cache splice byte for byte. Replay every required
intact state, question, logit and greedy choice against its qualification record.
The transformation never sees a question, action ID, donor ID or correct answer.
Score against the edit at j. Full transfer requires restoration of i (4/4),
the two opposed defaults at j (4/4) and preservation of both untouched rows
(8/8). Record destinations, menus, clause orders, table-level results and losses.
The teacher eligibility screen uses policy truth. The acquisition signal below
uses only copy choices within that restricted pool.

## Paired selection and training

A unit is one direction with both donors. For each of its eight donor-by-row
pairs, convert both A/B comparisons to physical actions. Count a reversal only
when both comparisons are decisive and the actions differ. Log ties separately.
Rank by the number of reversals in [0, 8]. Do not rank using correctness, labels,
intact margins, lexical identity or a trained model. Summarize copy failures
among reversals and among stable decisions to show which errors this signal misses.

Within each pool, use seeds 121701 through 121706. For each seed sort unit IDs
by the SHA-256 of the UTF-8 string `seed/id`. Take k = min(12, number eligible)
distinct units without replacement in each arm. The active arm takes the highest
reversal counts with this random order breaking ties. The random arm takes the
first k in random order. The matched random arm draws in that order with exact
quotas from the active sample for (clause, i, j), to distinguish directional
composition from within-stratum selection. No ordering by true error. If fewer
than k units have reversals, report the zero-score remainder. A pool with at most
12 units cannot identify a selection advantage. Skip fitting an empty pool.

Sort each selected set by ID before forming the full batch. Use the same frozen
model's intact j decisions as sign targets for both donors, all rows and orders.
Fit 42 × 2 × 4 independent FP32 gains from ones by four full-batch Adam updates
(lr 0.1, betas 0.9 and 0.999, epsilon 1e−8, no weight decay, clip gains to [0, 3]).
Average softplus(1 − teacher_sign × student_AB_margin) over all 16k choices per
step with BF16 caches. This is 768 training judgments including repetition for
k = 12. Verify differentiable/native A/B parity at initialization for each fit.
Record shared intake and screening work separately from equal training budgets.
The random policy could skip transfer screening if deployed by itself.

## Interpretation

Predict higher complete transfer under active selection than uniform random,
with no additional retention cost. Compare paired draws by the mean number
of complete directions and by the mean of within-table success fractions
(equal weight to each table with eligible directions). Count losses of 12/12
retention relative to copying for each draw. Call this active-learning
development criterion met only if both pools are informative and **each**
has positive mean differences on both success measures with no increase in mean
retention losses. Report paired wins, ties and losses, direction-matched
comparisons, the original strict copy criterion per fit, and sensitivity to
removing one action pair at a time. Report how many distinct draws there are.
Draws probe selection variability conditional on these pools. Directions within
tables and draws on the same test data are dependent. Treat these comparisons
as descriptive. Do not select the best seed.

Retention refers to the other three rows in the task. This test needs a second
edited state and an oracle filter for successful teacher edits. It does not
test autonomous editing from one state, a generated-report round trip,
general capability retention or a cost advantage after screening.
