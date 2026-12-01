# Does input-order augmentation help a 9B writer preserve a policy?

This experiment follows the [coupled display/output study](../writer_order_tags_20261202/RESULTS.md). Only the order of the four lines in training prompts changes. In both arms the requested and target reports use canonical off/off, off/on, on/off, on/on and default, with the original plain labels.

## Training and controls

Both arms use the same frozen BF16 Gemma-2-9B-IT checkpoint and the same seeded, zero-residual rank-eight adapter (425,984 trainable parameters across query and value projections in the last four layers). Each begins from the same saved initialization. Both receive the original mean donor objective for 256 updates (four epochs, batch size eight, AdamW, learning rate 0.00015, batch-order seed 257). This is a new matched pair of 9B fits. The 2B study and the earlier 128-update 9B writer provide context.

The control uses the four cyclic displays. The candidate uses exactly the input-order draws in the previous coupled study and discards the sampled output order. The support is the 12 rotations of 0123, 0132 and 0213 with coordinate indices starting at zero. Both members of each opposed pair receive identical permutations. The runner requires that the targets, supervised token positions, per-exposure lengths and minibatch schedule match. The underlying 512 displays use 1–3 or 3–1 assignments on the eight familiar menus.

## Evaluation and gate

The primary panel is the same four orders withheld in the previous experiment, namely the rotations of 0321. None is used by either fit. The secondary panel has the original cyclic displays. Both panels request canonical output, with the same prompts in both arms. Each contains 24 balanced held-out assignments on four familiar menus, each in four orders with two opposed default actions. These physical tables already appeared in development studies.

Fit endpoints close before evaluation. Both writers generate independently with batch size eight, greedy decoding, stopping at native EOS or at 160 tokens. The generic and chat-turn stop IDs are 1 and 107. The same parser, frozen edit controller and stored 2B native-choice scores apply to both writers. Direct state and exact text anchor both panels. For a joint success require both donors' exact four coordinate-action assignments, both correct opposed defaults and all 112 downstream judgments per donor. Track exact report format and literal line order separately, and report how many distinct tables pass in all four orders.

Use the unchanged previous gate on the primary panel. Both anchors must pass in both panels, the candidate must reach 164/192 exact four-row reports, gain at least 5/96 joint pairs and improve on at least three of the four menus, and match or exceed the control on correct opposed defaults and complete follow-through. Report recovered and lost pairs, secondary retention and the one-schedule scope. No independent qualification material is used.

## Run and replay

Use the clean source commit, Torch 2.13.0+cu132 and Transformers 4.57.1, and the official Gemma-2-9B-IT snapshot `11c9b309abf73637e4b6f9a3fa1e92e615547819`. The run receipts identify the checkpoint and exact initialization.

```sh
export PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/fit_input_order_only.py --check
python scripts/fit_input_order_only.py --run "$NEW_OUTPUT" --checkpoint "$GEMMA_9B_SNAPSHOT" --seal "$(git rev-parse HEAD)"
python scripts/fit_input_order_only.py --reduce "$NEW_OUTPUT"
```
