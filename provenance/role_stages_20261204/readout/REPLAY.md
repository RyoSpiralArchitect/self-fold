# Reading the stored default from one cache

Each fold has one fitting table and its complementary test table. The physical action names are the same on the two tables in a fold. There are two folds for each of eight menus. Only the fitting display contributes training states. The two test displays are scored separately. Every held-out score is an absolute prediction from a single cache. Positive values predict the menu's second action and negative values predict its first action. Exact zero counts as an error. The clause-order control uses the same signs for the second and first clause orders. [Registered protocol](../PROTOCOL.md)

The three primary heads fit the initial state, the no-op update, and the pooled set of four addressed updates separately. A fitting table contributes 8, 8 and 32 states respectively. Each training-centered layer and key/value block is scaled by its training-state RMS across examples and coordinates. Both four-slot bins, all heads and all coordinates enter the linear ridge fit. To avoid writing 32,768 coefficients per head, the implementation uses the inner products of these vectors. Every centering mean, scale, intercept and ridge penalty uses fitting states only. The fit and test units for an addressed update include both donors in both clause orders at the same address.

The `stage` method records the three stage-specific heads' fitting and test scores. The `capture_reader` method applies the initial head to every operation. The `cross_clause` method fits on one clause order and tests on its opposite, then exchanges the two roles. The `clause_order` method predicts which role clause came last. The `last_mention` heuristic assigns the default to the final action name in the fixed input rendering. In the `erased_pair` control both donors have the same input, their feature mean. Because the trained score is affine, the score of the mean equals the arithmetic mean of both donors' individual scores. The two latter controls have a strict score ceiling of zero under the required contrasting donors and clause orders.

Run from the checkout with Python 3.12 and NumPy. Set `FEATURE_DIR` to the closed extraction directory containing `closed.json`, `states.json`, `protocol.json` and the four `layer-*.npz` matrices. The scorer verifies the checksums in the extraction receipt before computing the scores.

```sh
PYTHONPATH=src:scripts:. python3 -m experiments.relay_distillation.paired_boundary_probe \
  --features "$FEATURE_DIR" --out "$REPLAY_DIR"
```

The local replay produced [held-out and fitting scores](predictions.jsonl.gz) and [all strata and prespecified screens](result.json). The score file records one line per method, split, held-out table, presented table, input form, display, donor, clause order and operation. The two comparison choices both come from the same signed score. Their order does not create additional observations. CPU numerical libraries can differ in the final decimal places of the scores.

This run verified capture closure `b2dcb7e21fff4c7f2b9f5b0a033dc0f7adce67f3bff02f0041954ef6d5ba6b09`. A fresh process repeated all 16 folds from the verified features with NumPy 2.2.3. The 9,984 score records reproduced byte-for-byte with compressed SHA-256 `87346295ae367f57726fe807b8b8500111da502a906e228f5ba2653fd91f36b3`. The summary SHA-256 is `f4010c95814df3e273d92b965ad0bef6c631d558307894c590d2ba7a8dfad9a0`. [Feature capture and verification](../capture/REPLAY.md)
