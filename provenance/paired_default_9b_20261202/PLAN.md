# Paired row supervision and opposed defaults in the 9B report writer

## Contrast

Use the [9B input-order study](../input_order_only_20261202/RESULTS.md) as the control. Take its archived input-only mean-loss writer, its 12 training display orders, and its canonical plain-text report schema. Fit one new Gemma-2-9B-IT rank-eight adapter from the same saved initialization and with the same 256 batches of eight, 2,048 exposures, optimizer, learning rate, and ordered targets. Frozen BF16 backbone, trainable parameters, per-example lengths, training schedule, evaluation prompts and native end tokens are matched. The control's reports are reused from its closed GPU run.

The four row targets and input display match within each opposed pair. The role cue and its target default differ. Use the existing `combined` objective from the [paired-row study](../paired_row_objectives_20261124/PLAN.md). Both fits supervise the report tokens, five action-name branches and each donor's own default margin. The new fit adds unit-weighted correct-action branch CE on the four rows and unit-weighted Jensen–Shannon divergence between corresponding row action distributions from the two donors. Only the four rows get these additions. Score this joint change once at the existing schedule. The two loss additions are varied together.

## Evaluation

Use the same four unseen orders as the primary panel and the same four cyclic orders for retention. Both panels contain 24 familiar balanced assignments on four menus, each displayed in four orders with two donors. Both fits withheld the four primary orders. Use greedy generation, the native stop IDs 1 and 107 and a 160-token cap. Reuse the same parser, frozen next edit, and stored Gemma 2 2B native choice scores. Direct state and exact text are the anchors. The writer sees the role cue and the displayed rows. The next edit and question arrive after the report.

One joint success requires both donors' four rows to match the ground truth, both reports to name the correct opposed defaults, and every one of 112 follow-up choices per donor to match. Report exact rows per report, correct rows and defaults per pair, full downstream choices, shared wrong rows, gains and losses, menu breakdown, joint success in all four orders, and retention. Keep the previous improvement gate: both anchors pass everywhere, candidate exact reports at least 164/192, net joint gain at least five on the primary and improvement on at least three of four menus, and candidate counts for opposed defaults and complete follow-through at least as high as the control. The two panels reuse development fixtures.

## Execution

```sh
export PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/fit_paired_default_9b.py --check
python scripts/fit_paired_default_9b.py --run "$NEW_OUTPUT" --checkpoint "$GEMMA_9B_SNAPSHOT" --seal "$(git rev-parse HEAD)"
python scripts/fit_paired_default_9b.py --reduce "$NEW_OUTPUT"
```
