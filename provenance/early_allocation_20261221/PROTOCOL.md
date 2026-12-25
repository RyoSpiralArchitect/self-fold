# Can the first update tell us where to spend the fourth?

A prospective development experiment following the [proposal](../row_priority_20261220/NEXT.md).
In an [archived comparison](../row_priority_20261220/CHOICE.md), checking the
relations among answers helped choose a trained candidate. The analysts had
seen both panels. Each candidate had already used four updates. Here the
inspection panel has a single role, and the scoring panel stays closed until
both decisions are committed.

**Prediction.** With three different batches, the candidate with the fewest
violations after one update will do better after its second update than an
equally likely candidate after two. We expect a stronger signal after four
updates. The risk is that spending three updates on exploration leaves too
little training for the winner to beat a single four-update fit. A second
risk is that higher destination accuracy can conceal new retention failures.
No contrast below can rescue another.

## Fixed inputs

Start from SELF-FOLD main `97363d2eb18257d50b0fb3d5b57cef9e08fd367d`.
Use the frozen Gemma 2 9B IT snapshot
`11c9b309abf73637e4b6f9a3fa1e92e615547819`, the archived paired reader,
zero offset, BF16 cache, paired A/B presentations and four K/V positions
396, 398, 399 and 403. Require the previous [native calibration](../../experiments/relay_distillation/word_transfer_native.py)
including state hash, all eight logits pairs and greedy token IDs. Replay
every required intact endpoint against its recorded cell. A different
backend that cannot reproduce these checks cannot enter this comparison.

The [bank](../../experiments/relay_distillation/allocation_panel.py) fixes
108 new noun heads. Cedar, Birch and Pine supply 20 each. Brook supplies
24 for inspection. Field supplies 24 for scoring. Check exact noun disjointness
against earlier edit panels. Each noun has the two familiar modifiers, six
balanced tables, both clause orders, the same display (2, 0, 1, 3) and two
donors sharing all four rows with opposite defaults. Reports are supplied.
Before asking a question, replace the report prefix with the opposed donor's.
An intact endpoint passes with 16/16 correct answers (two donors, four rows,
two answer orders). This screen uses the answer key. Within each table and
clause retain all ordered pairs of distinct passing endpoints. Record failed
endpoints, empty blocks and coverage as well. A direction i → j starts in
the i edit and receives four K/V slices from the same donor's separate j edit.
There is no suffix recomputation or generated report.

## Order of operations

Each native stage runs on a clean Git revision. Commit its records and the
next inputs before continuing. All menus are fixed before any new inference.
Opening a panel means running or receiving its native outputs. The two
panels never exchange roles.

1. Qualify only the three training pools. Seal eligibility. Screen exact
   copy on every eligible training direction. Reuse the [previous draw](../reverse_selection_20261219/priority_check.py)
   with seeds 121711 through 121718. For each pool and seed take three
   matches of two reciprocal pairs with the same layout, edited addresses
   and clause order, distinct noun heads across all six pairs and a difference
   in initial protected-row priorities in at least one direction per match.
   Use the first feasible combination in the same seed-hashed order. Keep
   sorted directions, the same 12 examples and uniform weights throughout
   each trajectory. Do not select or weight by held-out answers. This baseline
   samples from the same enriched set as the last study. Report overlap.
2. Commit all 24 draws before fitting. Train each candidate for **one** step
   and save gains, gradient and both Adam moments. Commit all first steps.
3. Qualify Brook, then measure copy and the 24 first-step candidates on every
   eligible Brook direction. Commit the early choices **before any second
   step**. Resume just the eight winners for one more step. Save this result
   before extending any of the other candidates.
4. For the controls resume the remaining 16 trajectories through step two.
   Continue all 24 to step four with their own Adam state. Each update
   occurs once. Check closure of every saved trajectory. Inspect the same
   Brook directions after four updates and commit the late choices.
5. Only now qualify Field. Commit eligibility before measuring copy and the
   48 candidates at steps two and four on **all** eligible Field directions.
   Do not use any Field record to choose a candidate. Do not switch panels,
   replace menus, tune a threshold, select a different step, or repeat a
   completed fit. The independent six-check challenge stays closed.

## Learner and choice rule

Each candidate starts from 336 FP32 gains of one (42 layers × key/value ×
four positions). A full-batch update minimizes the mean of
`softplus(1 − teacher_sign × (A − B))` on 192 choices. The frozen intact
j endpoint supplies each sign. Adam uses learning rate 0.1, betas 0.9 and
0.999, epsilon 1e-8, no weight decay, no foreach, and a clamp to [0, 3]
after each update. Check differentiable copy logits against native and
screened logits before fitting. Resume from full precision stored gains and
optimizer tensors, with no reset. Frozen model parameters never get updates.

For each eligible inspection direction, convert the 16 A/B choices to
physical actions, marking ties. Pass only the destination index and the two
anonymized donor answer arrays to the relation check. Flag the direction
once if any choice ties, either donor changes its action with answer order,
the donors agree at j, or the donors disagree on another row. Use the
unweighted count of flagged directions for each fit. No gold labels,
original row values, default identities, loss values, margin sizes, scoring
examples or copy-correctness flags enter the choice. This is a necessary
condition for correctness. Two donors can agree on the same wrong answer.

Within each seed take the **whole candidate** with the fewest flags.
Break ties by the smallest SHA-256 digest of the ASCII string
`allocation-v1/{seed}/{pool}` among the tied names, identically at both
steps. One winner makes the primary decision. Also report the expectation
over a uniform draw among tied winners. No selection per table or answer.
Store per-seed counts, ranks, ties and decisions. Keep labels and downstream
metrics out of the selection function.

## Decisions fixed in advance

Count a complete direction only with 16/16 strictly correct judgments,
restoring i, setting j to each donor's default, and preserving the other
two rows. Count the destination only with 4/4. The table metric averages
the fraction of complete directions within each eligible table, then
weights tables equally. Count one new retention loss per direction that
went from 12/12 non-destination choices correct at copy to fewer than 12.
Ties fail. All contrasts average the eight paired seeds on one common
scoring panel. Blind choice is the exact expectation over three candidates,
not a single extra random sample.

| Decision | Treatment | Both required controls |
| --- | --- | --- |
| Four updates in total | Select at one, use at two | Uniform choice at two after the same exploration, and uniform choice of one batch trained for four uninterrupted updates |
| Twelve updates in total | Select at four, use at four | Uniform choice at four, and the same pool frequencies as the eight late winners independently of seed |

For each control require **strictly more complete directions and a strictly
higher table mean**, with **no reduction in perfect destinations and no
increase in new retention losses**. Use exact rational means. Both controls
are required for their own decision. Report a zero event rate as a tie on
that panel. No significance claim from eight draws. If any pool cannot
supply all eight draws, or Brook or Field has no eligible directions, or
Field has no copy-protected directions, record the missing support and
mark the joint tests unmeasured. Keep the prior stages and stop when a
shortfall makes the remaining comparison impossible.

Report separately the six-update diagnostic (select at one, use at four),
the early-choice frequency control, uniform tie expectations, overlap of
early and late winners, transitions in ranking and per-seed differences.
Decompose the gap to blind four into selection at fixed step and the
cost of stopping after two. Decompose the gap to late selection into
early versus late choice at four and continuation of the early winner.
Report which rows are lost, coverage by clause, layout and destination,
leave-one-seed sensitivity, and any shared wrong answers. None changes
the two decisions.

## Budget and stopping

At most 24 independent trajectories × 4 updates = **96** actual updates
and 18,432 training choices. Counting per seed, the early policy uses
3 + 1 = 4 updates, the diagnostic 3 + 3 = 6, and the late policy 3 × 4 = 12.
Each selector pays 48 × eligible Brook directions in inspection judgments
per seed and encounters three training batches. A single four-step fit
does not pay that inspection cost. Report this distinction even on a win.

The full study has at most 82,944 qualification judgments across 648
candidate tables, 16 per eligible training direction for copy, 25 × 16 per
eligible Brook direction at each inspection (including copy), and 49 × 16
per eligible Field direction (including copy). Qualification, replay,
calibration, parity and training costs are reported separately. Preserve
failures. Any infrastructure recovery must retain the inputs and prior
outputs, compare prior bytes and avoid a second completed update or a new
draw. Never weaken a failed criterion. This is one controlled editing task,
with no test of unrelated skills or long-term continual learning.
