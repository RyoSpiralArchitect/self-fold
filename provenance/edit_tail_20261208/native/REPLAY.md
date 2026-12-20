# Reproduce the post-edit eight-position exchange

Use the same pinned offline checkpoint, training artifact, evaluation artifact and Python environment as in the [query-time report exchange](../../cross_donor_20261208/native/REPLAY.md). The original token embeddings are used at intake and edit. Set `checkpoint`, `training`, `evaluation` and `output` to the corresponding paths. Keep the output outside the source checkout. Check out the revision recorded in [runtime.json](runtime.json) and run from the repository root.

```sh
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python -u -m experiments.relay_distillation.edit_tail_native \
  --checkpoint "$checkpoint" --training "$training" --evaluation "$evaluation" \
  --panel provenance/edit_tail_20261208/panel.json \
  --protocol provenance/edit_tail_20261208/PROTOCOL.md \
  --out "$output" --seal "$(git rev-parse HEAD)"
```

Both the row with the original edit instruction and the row from which the last eight positions were taken are recorded. The unmodified same-address diagonals can be checked against both logits, the greedy token, and the cache hash of the predecessor's crossed-report condition. [Fixed protocol](../PROTOCOL.md) · [Native judgments](records.jsonl.gz) · [Closure](closed.json) · [Run log](run.log).
