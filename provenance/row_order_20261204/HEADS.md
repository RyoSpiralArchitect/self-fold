# Reading the same frozen states at new row orders

The three stage-specific readouts predict the default name directly, the last action name in the source, and whether its last role clause states the default. Each uses the same complementary table, training display, features, targets, centering, block normalization, ridge strength and decision boundary as the [prior fit](../factor_default_20261204/FIT.md). There are 16 held-table folds and three stage groups (capture, no-op, addressed edit). The four addressed edits share one reader per held table. No new row permutation enters fitting. Composing name and role requires only the two signs for a single cache.

The exporter writes the same ridge maps in affine form. For centered training examples in each layer–key/value block, the input-space projection is the weighted sum of the centered examples against the original dual coefficients, divided by the block variance. The intercept restores the training label mean and removes the training input mean. This permits streaming a new state through a fixed projection once, without constructing a Gram matrix with evaluation data. Finite-precision operation ordering can change the last decimals. Before scoring new orders we required an absolute score difference of at most 1e-8 and exact sign agreement on every archived decision. All 4,608 margins met these conditions. The maximum discrepancy was below 1e-11. The smallest magnitude among the original scores was 0.00024588. [Export receipt](head-export.json)

From the repository root, set `previous_features` to the [prior four-layer capture](../role_stages_20261204/capture/REPLAY.md). Set `capture` to the complete new capture containing one closed feature shard per menu. Use an empty `replay` directory. Re-export the affine form and run the projection with Python and NumPy.

```sh
export PYTHONPATH=src:scripts:.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3 -m experiments.relay_distillation.order_fixed_heads \
  --features "$previous_features" --out "$replay/role_order_heads.npz" \
  --receipt "$replay/head-export.json"
python3 -m experiments.relay_distillation.order_apply_readers \
  --capture "$capture" --heads "$replay/role_order_heads.npz" \
  --export-receipt "$replay/head-export.json" --out "$replay/scores"
```

The archived exporter ran in the original macOS NumPy environment. Its affine archive (36,196,065 bytes) is retained at `~/.local/share/self-fold/row-order-readers-20261204/role_order_heads.npz` locally and `~/scratch/self-fold-row-order-20261204-readers/role_order_heads.npz` on Furnace. Both have SHA-256 `c40abea13356ff9be53975abeb1f25c5caa76fbe73b2fe7ca6c8f899a8c0fb44`. Re-running the export with another BLAS or NumPy version can lead to tiny numeric differences and a different archive checksum. For a bytewise reproduction of the released predictions, apply the original checked affine archive and the [export receipt](head-export.json) on the same Furnace runtime.

The inference reader checks every capture shard and feature checksum. It checks all 24 row permutations for each table/form/donor/clause/operation and compares the cached state hash and three scores to the two historical row orders. [Closed projection receipt](score-closure.json) · [All per-state predictions](predictions.jsonl.gz)

The complete native panel ran twice through the fixed projections on Furnace with one BLAS thread. All 18,432 rows reproduced byte for byte (SHA-256 `cd6c2e7298ba8e55aecb680c4ce8bd9323ca2a9da249f42a5e0b4442589632da`). In total, 16,896 states use a display order outside the two previous presentations of the same table, input form, donor and operation. All 1,536 historical states matched their previous native fingerprints, and the 4,608 newly projected anchor scores preserved all earlier signs. The largest score drift was 9.18e-12. The complete raw feature shards remain on Furnace; the per-state scores, source/state identities, feature hashes and score validation receipts are archived in the research checkout.
