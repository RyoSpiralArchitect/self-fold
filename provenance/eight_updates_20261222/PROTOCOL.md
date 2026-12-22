# Can inspecting the first update repay two exploratory updates out of eight?

We compare two ways to spend eight updates on a small edit of a frozen
Gemma 2 9B IT. One tries three batches for one step each, checks the
relations between the model's answers, then spends five steps continuing
one fit. The other chooses one batch uniformly before fitting and spends
all eight steps on it.

The [six-update experiment](../six_updates_20261222/CONTINUATION.md)
observed more complete transfers after two extra steps on each selected
fit. That cost eight updates, and there was no eight-update concentration
control. At six total updates even an analyst with the scoring labels could
not choose a four-step fit in each draw to match the concentrated fits on
perfect destinations. Ties affected the apparent selection gain. The new
comparison uses unused nouns and averages over all tied minima as its
primary rule.

**Predictions before qualification.** We expect the extra two concentrated
steps to yield a smaller average increase in complete moves at steps six to
eight than at four to six, on the same panel. We expect positive selection
gain at equal depth, but judge it unlikely to beat concentration on all
four criteria. A prior descriptive pattern predicts improvement toward
ON/OFF and deterioration toward OFF/ON from four to six, and the same
direction of change from six to eight. We report the number of fits
supporting each sign, including zero changes, even if the shifts reverse.

## Inputs and unit

Start from `6ca42b7355d346125e1235762a4b74a5038fba45`.
The [panel code](../../experiments/relay_distillation/eight_panel.py) fixes
108 noun heads absent from earlier edit banks. Cedar, Birch and Pine supply
20 each for training. Brook supplies 24 for inspection. Field supplies 24
for scoring. Each noun has the two familiar modifiers, six balanced
four-row tables, both clause orders, the same display (2, 0, 1, 3) and two
donors sharing all four rows with opposite defaults. The role and action
sentences are provided. No report is generated.

Use the frozen Gemma snapshot `11c9b309abf73637e4b6f9a3fa1e92e615547819`,
archived paired reader, zero offset, BF16 cache, paired A/B presentations
and positions 396, 398, 399 and 403. Reproduce the archived native state
hash, all eight pairs of logits and greedy token IDs before each native
run. Verify intact endpoints against their recorded cells. Preserve the
sign of a negative source zero at exact unit gain with the previous
[verified splice](../six_updates_20261222/COPY.md), including in the
differentiable path. Require exact copy hashes and equality of screened,
native and differentiable logits on every first update.

For each donor separately edit row i or row j to the donor's default.
Just before asking a question, replace the report prefix with the opposed
donor's. Screen intact edits with the key. A passing endpoint answers
16/16 correctly across two donors, four rows and two answer orders.
Within a table and clause keep every ordered pair of distinct passing
endpoints. A move i → j takes the i edit and receives four K/V slices
from the same donor's separate j edit. Do not recompute the suffix.
Use the same eligibility rule in every split. Keep failed endpoints and
empty blocks. The independent six-check challenge remains closed.

## Sequence and safeguards

Seal the protocol, modules, all candidate reports and order before any new
model output. Each native stage uses a clean Git revision. Commit its
records and derived inputs before proceeding. No Field answers enter
training or selection.

1. Qualify the 360 acquisition tables. Commit eligibility, then screen
   copy on every eligible move. Use the same [matched draw](../reverse_selection_20261219/priority_check.py)
   and seeds 121711 through 121718. In each pool draw three matches of two
   reciprocal pairs with the same layout, edited addresses and clause,
   six distinct noun heads and differing protected-row priorities in at
   least one direction per match. Take the first feasible combination in
   the same seed-hashed order. Keep the 12 sorted moves and uniform
   weights for each full trajectory. All controls use this enriched set.
2. Seal the 24 batches, do one update per fit and save all first steps.
3. Qualify the 144 Brook tables. Compare copy and all first steps on
   eligible Brook moves. Seal the set of minima, exact probabilities and
   fixed realization for each draw **before any second step**.
4. Continue only the eight fixed realizations to step six. Commit the
   40 new updates. Finish all fits through step eight by resuming those
   eight from six and the other 16 from one. The final segment contains
   128 updates. Every fit runs on its own full batch with no shared state,
   no new inspection and no reselection. This yields measured outcomes for
   every possible minimum and every control. Check all 192 steps and
   replay the stored gradients using one uninterrupted Adam per fit on
   the same device before qualifying Field.
5. Qualify the 144 fresh Field tables. Seal all eligible moves before
   measuring copy and the 72 checkpoints at steps four, six and eight.
   Four is included solely to check the previous directional observation
   on this same panel. Only step six after selection and step eight
   without exploration enter the primary budget comparison.

A missing complete draw, no eligible inspection or scoring moves, or no
copy-protected scoring moves leaves the joint test unmeasured. Stop when
a shortfall precludes comparison. Keep failed checks and their inputs.
An infrastructure recovery must preserve prior bytes and avoid repeating
any completed update or replacing a table, seed or batch.

## Training and choice

Only 336 FP32 gain coefficients start at one and train (42 layers × key
or value × four positions). For each full batch minimize the mean of
`softplus(1 − teacher_sign × (A − B))` on 192 judgments. Use the frozen
intact j endpoint to supply each sign. Adam uses learning rate 0.1, betas
0.9 and 0.999, epsilon 1e-8, no weight decay, no foreach and a clamp to
[0, 3] after each update. Save and resume gains, Adam step and both
moments without rounding. Save each gradient for replay. The model
parameters and offset stay frozen.

Use the [previous choice rule](../../experiments/relay_distillation/allocation_choice.py).
For each inspection move convert choices to physical actions, marking
ties. Supply only j and the two anonymous answer patterns. Count one flag
per move if any logit pair ties, either donor changes its action with
option order, the two donors agree at j, or they disagree anywhere else.
Two donors can still agree on a wrong answer. No key, original row,
default identity, magnitude, loss, copy success or Field data enters
the count. Eligibility uses labels and fitting uses intact teacher signs.

Choose a whole fit uniformly among the fewest-flag fits within each draw.
Record six probability tickets per draw (6, 3 or 2 per minimum). Average
the measured scores with those probabilities. A second analysis uses the
minimum with smallest SHA-256 digest of ASCII `allocation-v1/{seed}/{pool}`
as one fixed realization. These are selections of a single candidate
without mixing weights or switching candidates across moves.

## Decision fixed in advance

Per fit count complete moves (16/16), table mean (average the complete
fraction within each eligible table, then average tables equally),
perfect destinations (4/4) and new retention losses. Count a loss once
when a move with all 12 non-destination choices correct at copy now has
fewer than 12, even if its destination was already wrong. Ties fail.
A complete move restores i, sets j to each donor's default and preserves
the other two rows. All comparisons use exact rational averages over
eight draws on the same Field panel.

| Policy | Total updates | Steps on the deployed candidate | Selection |
| --- | ---: | ---: | --- |
| tie6 | 8 | 6 | Uniform among first-step minima |
| blind6 | 8 | 6 | Uniform among the three after one step each |
| tie_mix6 | 8 | 6 | Use the mean of the eight minimum distributions at every draw |
| blind8 | 8 | 8 | Uniform among the three before fitting |

Against **each** control, tie6 must increase both complete moves and
table mean, keep perfect destinations at least as high and incur no
more new losses. Joint success requires all three comparisons to pass.
Also evaluate the reverse rule for blind8 against tie6. Equality of all
four measures is a tie. A mixed outcome is a tradeoff. Report every
contrast even on failure. Per-draw wins on complete moves alone do not
decide the match. The fixed realization (selected6) has its own frequency
control (mix6) and cannot substitute for the primary policy.

## Diagnostics outside the decision

- Reconcile tie6 minus blind8 as the equal-depth selection gain over
  blind6 minus the two-step gain from blind6 to blind8. Report per-draw
  changes, omissions of one draw or one eligible Field noun, composition,
  training overlap and layout, clause and destination coverage. Recompute
  frequency controls when omitting a draw. Repeated examples and the
  shared scoring panel preclude treating draws as independent trials.
- Enumerate the tied choices and all 6,561 whole-fit assignments at step
  six. Recompute the frequency control for every assignment. Report
  ceilings on complete moves and on destinations, plus how many choices
  satisfy each joint criterion. These are hindsight bounds on this
  finite bank. An assignment cannot change the measured decision.
- For steps 4 → 6 and 6 → 8 track per-destination full gains, regressions
  and signed changes within each fit. For each unordered row pair match
  both directions in the same table, clause, fit and step. Count both
  passing, transitions into and out of both passing and switches of
  single-direction success. Separate row pairs present in any training
  batch from those absent in all 24. OFF/ON is displayed third and
  ON/OFF first. The fixed layout cannot isolate position from row name.
- At inspection identify whether candidates differ on protected rows.
  At scoring count failures missed by the relations, detection of new
  losses relative to copy, distinct affected moves, failures of the old
  edited row and cases with a correct destination. This is concurrent
  detection. Prediction is assessed only by the earlier choice.
- Neither additional steps on a selected fit nor a new rule tuned on
  these Field scores can repair the decision.

## Cost

Eight operational updates mean 1,536 training judgments per draw. The
inspecting policy additionally uses 48 times the number of eligible Brook
moves in judgments per draw. It sees three training batches. Concentration
sees one. Equal updates do not imply equal data or compute. The mix
control is diagnostic. The full evaluation spends at most 24 × 8 = 192
actual updates or 36,864 training judgments, 82,944 qualification
judgments, 16 per eligible training move at copy, 25 × 16 per eligible
Brook move and 73 × 16 per eligible Field move (including copy).
Report replays, calibration, copy parity and stage time separately.
No unrelated capability or long-term continual learning test is included.
