# Replaying the two feature readouts

The [protocol](PROTOCOL.md) fixes the paired 9B endpoint, the cache features, and the 16 complementary-table folds. Each fit uses the original display of one table. Its predictions cover both displays of the other table with the same action names. Separate fits use the capture, no-op, and pooled addressed-edit stages. The two target labels come from the final name in the input policy and whether the final role clause designates the default. The data for a supplied report come from that report's own wording. Subsequent public edit instructions contain neither action name.

The [score archive](predictions.jsonl.gz) has 1,536 records with one test state per line. Scores for `direct` and `last_name` are positive for the menu's second action. A positive `last_default` score means the reader predicts that the last clause assigns the default. The sign of the product of the latter two scores gives the predicted default, with exact zero counted as an error. Metadata identifies the held table and scored state. The primary prediction uses only the single state's feature vector after fitting. The external scorer uses the metadata to determine correctness and construct the strict donor groups.

Secondary columns record both factor scores and the direct score when the capture-trained heads are applied unchanged. For the opposite-clause-order check, the last-name and direct heads are fit on one clause order and scored on the other; the final-role head retains its two-order training. Within a single training clause order, the last-name and direct labels either agree everywhere or are everywhere opposite. Their one-order fits therefore do not supply two independent tests of generalization.

From the repository root, set `FEATURE_DIR` to the directory holding the verified matrices and manifests from [the 9B capture](../role_stages_20261204/capture/REPLAY.md). The fit performs 6,144 exact comparisons against corresponding historical score records. They cover the direct reader, the final-clause reader, the transferred capture-trained direct reader, and the opposite-clause-order direct reader. These exact checks ran under Python 3.12 and NumPy 2.2.3.

```sh
PYTHONPATH=src:scripts:. python3 -m experiments.relay_distillation.factor_default_probe \
  --features "$FEATURE_DIR" --out "$REPLAY_DIR"
cmp "$REPLAY_DIR/predictions.jsonl.gz" provenance/factor_default_20261204/predictions.jsonl.gz
cmp "$REPLAY_DIR/fit-receipt.json" provenance/factor_default_20261204/fit-receipt.json
```

The [fit receipt](fit-receipt.json) records the software identity, exact comparisons, positive training margins and the hash of the predictions. A fresh process reproduced both files byte for byte. The original model and stored 9B features remained fixed throughout.
