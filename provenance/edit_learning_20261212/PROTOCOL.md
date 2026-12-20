# Can a small learned change carry the editing donor's choice to another row?

Development study specified before fitting or collecting the new bank. Run after the [six reverse exchanges](../reverse_transfer_20261212/PROTOCOL.md). The [earlier self-training study](../b_self_learning_20261203/RESULTS.md) found that stable answers could still collapse across opposed donors. Here we require agreement with the complete intact edit for **both** donors under both answer orders. We ask whether the same frozen model's own successful decisions can teach a small shared operation on its cache.

## Inputs and sequence

1. Fit on the four existing tables of [accurate model-written reports](../address_token_20261208/panel.json). Collapse duplicates with identical paired text, table and direction, verifying endpoint equality. This yields 12 directed exchanges covering pegs, ribbons, tiles and trays. Each endpoint had passed all 16 choices. All updates use only this bank. Freeze the weights before collecting any new intact answers.
2. Use all 14 directions on the five previously examined development tables (keys, flags and pens), including both orientations of every eligible pair. Report the eight original directions and six toward OFF/ON separately.
3. Prospectively screen [24 further tables](candidates.json) with new action names (coins, boxes, plates, cups), six balanced assignments per menu and two role orders, using the same constructed six-line report and row layout as the [previous bank](../word_transfer_20261208/PROTOCOL.md). Screen all 48 presentations × 4 intact edits × 16 choices = 3,072 choices. Lock **every** direction with two distinct independently correct endpoints, with all four destinations allowed, before measuring any exchange on this bank. Include no replacements if some destinations or the entire bank have zero coverage. Keep all failures.

The three banks have disjoint action names. Binary assignment patterns recur. Eligibility is checked against policy truth, including for the self-labels, so this is filtered self-distillation with an oracle eligibility screen. No sealed final panel enters the study.

## What the student can use

Independently edit two rows i and j on the same donor's report. Immediately before questioning, use the opposite donor's report prefix with the editing donor's intake and edit cache. Keep the full recipient i state. From the j cache take only four positions: the two switches, “row” and “default” (396, 398, 399, 403). No later position is recomputed. No question, label, action ID or donor ID enters the transformation. The teacher's full j state supplies answers for training only. During evaluation both intact states are replayed against the stored endpoint judgments and hashes before extracting these positions.

For each selected key or value use `recipient + gain × (source − recipient)`. At gain 1 this is exact four-position copying, checked byte-for-byte against the original exchange operation. At gain 0 it retains the recipient. The input includes part of a second edit computed on the same report. This tests transferring a change between edit caches. A standalone update from a compressed state and a generated report round trip remain separate tests.

## Budget and comparisons

- Freeze the 9B model, attached adapter and original token embeddings. Set all relay offsets to zero. No new report generation. Compare a single shared gain with 336 gains (42 layers × key/value × four positions). Both start at one. Both use the same example order, all 12 directions in each update, and the same loss and optimizer.
- Use the signs of the intact j A/B logits as the targets for all 16 judgments per direction. For each choice with teacher sign s and student logit difference m minimize softplus(1 − s × m). Mean over all 192 choices. Each arm runs 16 full-batch Adam updates, learning rate 0.1, betas 0.9 and 0.999, epsilon 1e−8, no weight decay. Clamp gains to [0, 3] after each update. Keep FP32 gains, BF16 model caches and FP32 loss. Each arm consumes 3,072 training choices with repetition.
- Score the common copy baseline and both learned arms at 1, 4 and 16 updates on all banks. No early stopping or selection among checkpoints. Record native A/B logits, greedy token IDs, cache hashes, gains and training traces. The new panel is not used for training, threshold selection or stopping decisions.

## Endpoints and interpretation

Primary contrast: the 336-gain step-16 endpoint vs exact four-position copying on the new bank. Report the identical comparison for one gain, both endpoints head to head, and all earlier checkpoints. A full transfer requires restoration of i (4/4), the correct opposed defaults on j (4/4), and both untouched rows preserved (8/8). Ties fail. Compare gains and losses in matched directions, list tables, menus and destination rows, and check the weaker answer-order margin of the donor whose new action must change. Also score old-row recovery and untouched rows separately.

Predict an increase in full transfers after learning. Call the primary development criterion met if full transfers strictly increase across the new bank with gains on at least two distinct tables, and every direction with the three non-target rows correct at baseline keeps those rows correct. Count losses on any of these rows separately, even on a direction with another error. Report the same descriptive indicators on the existing banks. A higher margin alone does not qualify. A fit-only improvement localizes transfer failure. A zero-sized bank leaves the primary test unmeasured. Repeated directions and clause variants share evidence. Retention here concerns the other rows of these policies.
