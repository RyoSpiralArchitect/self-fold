# Reproduce the sequential 9B writer scores

The [fit protocol](../../experiments/b_self_learning/PLAN.md) and training code were sealed at commit `4f3b87a3e7f7f3457507ed56e90a0c8900cf63a8`. Both arms started from adapter `e40d37936a338f16814e643fdb8a5d55e31da4d6b9bef11482c8f631aeaac534` and used the same frozen BF16 Gemma 2 9B IT weights. The model revision is `11c9b309abf73637e4b6f9a3fa1e92e615547819`. Inference and optimization used eight CPU threads. The independent eight-prompt preflight reproduced all archived token IDs, strings and stop modes in 69.5 seconds including initialization, and the fit's own opening replay matched all eight again.

The [evidence archive](9b-self-training-receipts.tgz) includes the qualification prompts, run logs, host identity, training examples, exposure ledger, eight adapter snapshots, five endpoints' reports and skill responses, and a checksum manifest for the closed fit. The archived `fit.py` at the archive root is the qualification script; the full training script is in the sealed Git revision. Each endpoint includes 128 reports from 32 tables and two binary-choice orderings on each of 32 skill items. The [score receipt](9b-scores.json) includes the table- and item-level paired outcomes. The originating software instructions and paper use the repository's Apache-2.0 license. The derived adapters use Gemma under its terms. Notice, terms and use policy from the prior pinned Gemma archive are included under `licenses/`.

All eight optimizer updates finished before the original process lost its terminal output pipe. At interruption it had written 384 of 640 reports and 128 of 320 skill responses. The [evaluation continuation](../../experiments/b_self_learning/resume_evaluation.py) authenticated all eight snapshots and the completed prefixes, reloaded the same host and generated the missing responses. It performed zero additional optimizer updates. The archive preserves the original partial outputs and failure in `interrupted/`, and the completed outputs and recovery receipt in `fit/`. The frozen-backbone hash comparison spans the reopened evaluation process. The interrupted training process recorded the starting hash and ended before its final hash check.

The redistributable archive SHA-256 is `879118e1645f4f931c84a283ee0a7aaae989fdb5a6247cff60ea7df6bc9da5bf`. The enclosed `fit/closed.json` SHA-256 is `6a8de49ecc41924d2729ecb2dabe3c342145b3051395b56213b93e98adff25cf`. Both the recovered prefix and the remaining endpoints passed the same scoring code.

## CPU scoring

From the repository root with the project dependencies installed, use a fresh scratch directory. The scorer verifies that both selections reproduce their archived self-targets, every fitting checkpoint continues the prior one in that arm, and the recorded backbone and final prompts match the sealed run. It loads the 2B score bank from the v1.2.1 evidence.

```sh
work=$(mktemp -d)
archive=provenance/b_self_learning_20261203
prior=provenance/active9_20261202/active9-evidence.tgz
tar -xzf "$archive/9b-self-training-receipts.tgz" -C "$work"
export PYTHONPATH=src:scripts:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m experiments.b_self_learning.score --run "$work/fit" \
  --archive "$prior" --seal 4f3b87a3e7f7f3457507ed56e90a0c8900cf63a8 \
  --out "$work/9b-scores.json"
cmp "$work/9b-scores.json" "$archive/9b-scores.json"
```

The [backend comparison](backend_replay.json) compares the new measured CPU baseline with the earlier CUDA reports on exactly the same prompts. To reproduce it in the same scratch directory after the first command block:

```sh
tar -xzf "$prior" -C "$work" self-fold-active9-bank-20261202
python -m experiments.b_self_learning.backend_replay --run "$work/fit" \
  --archive "$prior" --bank "$work/self-fold-active9-bank-20261202" \
  --out "$work/backend-replay.json"
cmp "$work/backend-replay.json" "$archive/backend_replay.json"
```
