# Replaying the 24-order capture

The 16 earlier fitting tables each contribute two input forms, two opposed donors and two role-clause orders. The extractor physically permutes the four original row lines in each of the 24 possible ways. It checks that each rendered source is exactly the original introduction, those same lines in the requested order, and the original two role clauses. Every source is processed afresh by the frozen Gemma 2 9B IT paired relay. From each capture, the five public instructions independently produce the no-op state and the four addressed-edit states. [Registered comparison](../PROTOCOL.md) · [Capture implementation](../../../experiments/relay_distillation/row_permutation_capture.py)

The model, 64-update offsets, GPU, BF16 backend and eight retained positions match the [earlier state capture](../../role_stages_20261204/capture/REPLAY.md). Each state retains keys and values at zero-based layers 10, 20, 31 and 41. For each of the two four-position bins, means are computed in FP32. Each menu's four NumPy files have shape (2,304 states, 2 key/value channels, 2 bins, 8 KV heads, 256 coordinates) and contain finite FP32 values.

The [capture index archive](capture-receipts.tgz) contains all native state fingerprints, source hashes, positions, original capture fingerprints, menu manifests and feature-file hashes. On Furnace the complete arrays reside in `~/scratch/self-fold-row-order-20261204-capture/menu-{0..7}/`. The uncompressed matrices occupy 2,415,923,200 bytes across 32 files, including their headers. Training, prior native evaluation and baseline state hashes are recorded in the source manifests. The 9B and the diagnostic readers receive no updates on this panel.

From the repository root, replay the source construction, the 24-order coverage of every context and the old native state and position anchors using the standard library:

```sh
p=provenance/row_order_20261204/capture
python3 -S "$p/replay.py" "$p/capture-receipts.tgz"
```

To also verify each new matrix hash and compare the old displays' pooled coordinates, run the same script with NumPy and both feature directories:

```sh
python3 "$p/replay.py" "$p/capture-receipts.tgz" \
  --features "$new_features" --old-features "$old_features"
```

For a fresh GPU replay, check out the extractor revision in [the runtime receipt](protocol.json), use an empty external output directory and the archived PyTorch 2.13.0+cu132 / Transformers 4.57.1 environment. Use the [training](../../paired_relay_20261204/training/REPLAY.md) and [evaluation](../../paired_relay_20261204/evaluation/REPLAY.md) archives and the previous capture's verified manifest, index and feature matrices. Set `checkpoint` to the locally available Gemma 2 9B IT revision `11c9b309abf73637e4b6f9a3fa1e92e615547819`.

```sh
export PYTHONPATH=src:scripts:.
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python -u -m experiments.relay_distillation.row_permutation_capture \
  --checkpoint "$checkpoint" --training "$training" --evaluation "$evaluation" \
  --reference "$old_features" --out "$new_features" --seal "$(git rev-parse HEAD)"
```

Each completed menu becomes visible through an atomic directory rename. The top-level closure binds the eight menu manifests. [Native execution log](capture.log) · [Independent verification](verified.json)
