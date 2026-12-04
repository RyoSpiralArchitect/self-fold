# Fitting the last name in the role text

The external linear readouts use the [previous frozen 9B capture](../row_order_20261204/capture/REPLAY.md). The fitting program verifies the prior model-state, feature and head identities against the archived projection closure. It checks that each native state and every field of its recorded coordinates agree with the archived margin row before using the corresponding feature vector. The direct-default and last-clause-role heads and their original margins stay fixed. Each saved new margin is for the complementary table. The four arms have the same 8 draws, 16 held-table folds and three stage groups. [Registered comparison](PROTOCOL.md) · [Assignments](assignments.json) · [Fit closure](fit-closure.json)

The fitter builds a separate Gram matrix for each layer and key/value block in each stage and menu. Every subsequent block mean and variance comes from the fitting endpoints of that draw, table and arm. For a pair incidence matrix D with one +1 and one −1 per row, let A = I + 2γ DᵀD. The factor 2 is the ratio of fitting states to pairs. In the centered dual system, (K + λ A⁻¹)α = A⁻¹(y − ȳ). Each pair shares a label, so the right-hand side equals y − ȳ. Fitting uses the old trace-based regularizer. Scoring one held vector uses only its centered block products with the fitting states and the fitting mean label. The program stores each head's coefficients, fitting indices, block variances, ridge, intercept in centered coordinates and in-sample errors. [Fitted heads](fitted-heads.json.gz) · [Held margins](predictions.jsonl.gz)

Every fitting label was recovered in every arm. Within each arm, with either consistency weight, the 128 fits for a stage yielded 4,096/4,096 correct fitting decisions before editing, 4,096/4,096 after the no-op, and 16,384/16,384 after an addressed edit. These counts include repeated uses of the same native state across draws. After an addressed edit the mean squared margin difference on training pairs fell from 0.025005 to 0.002408 in the targeted arm when γ increased from zero to one. The corresponding random-arm difference fell from 0.017203 to 0.001805.

## Replay with the archived features

Set `capture` to the complete [capture directory](../row_order_20261204/capture/REPLAY.md) and `heads` to the archived [affine heads](../row_order_20261204/HEADS.md). Set `replay` to an empty output directory. From the repository root, use the original NumPy 2.5.2 CPU environment on Furnace for bytewise replay.

```sh
export PYTHONPATH=src:scripts:.
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
p=provenance/front_pair_20261204
old=provenance/row_order_20261204
python3 -m experiments.relay_distillation.front_pair_fit \
  --capture "$capture" --heads "$heads" --old-scores "$old" --plan "$p" --out "$replay"
python3 "$p/verify_projection.py" --capture "$capture" --heads "$heads" \
  --old "$old/predictions.jsonl.gz" --new "$replay" --out "$replay/affine-replay.json"
```

The replay reconstructs the 1,536 new readouts as ordinary weights on the native feature vectors. It recomputes block normalization from each head's saved fitting indices and applies each resulting affine map to held vectors. It also applies the archived three original affine heads to all the same states. The [projection check](affine-replay.json) records the maximum margin errors and decision-sign agreement.
