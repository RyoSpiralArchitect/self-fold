# Reproducing the native state capture

The frozen endpoint is the paired arm after the additional 64 updates. The extraction uses the original 16 fitting tables in both row displays and both input forms, with two donors and two role-clause orders per table. Each of the 256 captures gives one pre-edit state and five updated states. Every instruction uses the same initial state. Each state's native cache fingerprint across all 42 layers, physical length, and next rotary position must match the [earlier evaluation](../../paired_relay_20261204/evaluation/REPLAY.md) before its features enter the matrix.

The [extractor](../../../experiments/relay_distillation/role_stage_capture.py) exports keys and values from layer indices 10, 20, 31 and 41 (zero-based). Each feature is the float32 mean of four adjacent retained BF16 positions within one head and coordinate. The bins cover positions 0–3 and 4–7. One losslessly compressed NumPy file per layer contains the array `features` with shape (1536, 2, 2, 8, 256) in state, key/value, bin, KV head and coordinate order. The [state index](states.json) records the assignments in matrix order. [Capture manifest](closed.json) · [Runtime identity](protocol.json)

With the original training and evaluation archives extracted as in their replay instructions, check the 12,288 archived native judgments and the four transferred feature matrices. The verifier requires Python and NumPy.

```sh
python provenance/role_stages_20261204/capture/replay.py \
  --features "$features" --evaluation "$stage/evaluation"
```

For a new GPU extraction, use a clean worktree at revision `1d074abc52f74df586a0a14b203fa67ca18a9aef`, a separate output directory, the pinned local Gemma 2 9B IT revision `11c9b309abf73637e4b6f9a3fa1e92e615547819`, and the original paired runtime (PyTorch 2.13.0+cu132, Transformers 4.57.1). The first launch with the system Transformers 5.15.0 failed the archived host identity check before extraction. The unchanged extractor then ran in the original runtime. Both logs are recorded here. [First launch](first-launch.log) · [Completed extraction](capture.log)

```sh
export PYTHONPATH=src:scripts:.
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1
python -u -m experiments.relay_distillation.role_stage_capture \
  --checkpoint "$checkpoint" --training "$stage/training" --evaluation "$stage/evaluation" \
  --out "$features" --seal 1d074abc52f74df586a0a14b203fa67ca18a9aef
```

The local feature directory for this run is `~/.local/share/self-fold/role-stages-paired-20261204/`. The compressed arrays are kept outside Git. The committed capture receipt and [local verification](verified.json) pin the arrays used for scoring.
