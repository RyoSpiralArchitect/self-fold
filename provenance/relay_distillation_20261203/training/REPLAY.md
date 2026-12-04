# Reproduce the 9B relay training receipt

Two donors prescribe the same four actions and have opposite defaults. For each donor, the full-prefix teacher saw the complete policy. The student retained eight key and value positions per layer before receiving each of five possible editing instructions, and again before reading a question. The same 28,672 trainable embedding offsets participated at capture and at the edit. All 9B transformer and paired-writer weights stayed frozen. The optimizer used the two native A/B logits from the teacher for each fitting target. [Training specification](../PROTOCOL.md)

The development teacher recovered one complete table out of four under each input form. Different tables passed under the two forms. The [recorded decision](decision.json) consequently admitted the 64-update fitting diagnostic. All training observations come from the 16 fitting assignments. [Development calibration](../teacher/RESULTS.md)

## Replay

The [training archive](relay-distillation-training-20261203.tgz) includes the sealed input texts and token IDs, per-donor losses for every operation and every optimizer step, the final FP32 offsets, the recoverable optimizer state, the fixed-backbone identity, the qualification checks and the execution log. The original Gemma terms and notice accompany the tensors in `licenses/`. The trainer ran at commit `3575c1063c85717034ed8c37b0c21afa06043d6d`.

From the repository root:

```sh
scratch=$(mktemp -d)
receipts=provenance/relay_distillation_20261203/training
tar -xzf "$receipts/relay-distillation-training-20261203.tgz" -C "$scratch"
python3 experiments/relay_distillation/verify_fit.py "$scratch/training" > "$scratch/replayed.json"
cmp "$scratch/replayed.json" "$receipts/result.json"
```

The [verification result](result.json) reports the weighted training KL averaged over each ordered pass, measured immediately before each update. A pass contains 16 distinct assignments, and the text families and clause orders vary across passes. A separate frozen-endpoint evaluation measures agreement with the teacher and correctness against the formal table on the same four fitting tables.

The archive SHA-256 is `a8ece2f8186dcb38f9c6f5889fe7c09fadc2c4ccb4165c0b58e4ce6580b0fb95`. A local replay verified all 20 manifest entries and all 64 update receipts.
