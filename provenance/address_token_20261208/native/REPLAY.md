# Replay the instruction address interventions

Check out the revision in [runtime.json](runtime.json) on the same offline CUDA host and use the pinned Gemma 2 9B IT snapshot, training directory and evaluation directory from the [eight-position experiment](../../edit_tail_20261208/native/REPLAY.md). Use an output directory outside the checkout. From the repository root, run the four cache conditions using the original token embeddings and the existing accurate reports.

```sh
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python -u -m experiments.relay_distillation.address_token_native \
  --checkpoint "$checkpoint" --training "$training" --evaluation "$evaluation" \
  --panel provenance/address_token_20261208/panel.json \
  --protocol provenance/address_token_20261208/PROTOCOL.md \
  --out "$output" --seal "$(git rev-parse HEAD)"
```

In each comparison, keep the opposed report at query time and the edit donor fixed. To score each trial, use the original rows and the edit donor's default at the source address. The same addressed edit with no exchange and the previous eight-position exchange both have archived per-query logits and cache hashes for calibration. [Fixed protocol](../PROTOCOL.md) · [Execution log](run.log) · [Native records](records.jsonl.gz) · [Closure](closed.json)
