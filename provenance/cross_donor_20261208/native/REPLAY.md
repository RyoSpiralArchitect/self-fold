# Reproduce the query-time report exchange

Use the pinned offline Gemma 2 9B IT checkpoint, paired step-64 training directory, and matching evaluation directory documented in the [earlier native replay](../../cut_timing_20261205/native/REPLAY.md). The experiment uses the original token embeddings at both stages. Its protocol and donor pairs are in [PROTOCOL.md](../PROTOCOL.md) and [panel.json](../panel.json).

Check out the Git revision in [runtime.json](runtime.json). Set `checkpoint`, `training` and `evaluation` to the existing local inputs and `output` to a separate receipt directory. Run from the repository root.

```sh
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=src:scripts:.
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python -u -m experiments.relay_distillation.cross_donor_native \
  --checkpoint "$checkpoint" --training "$training" --evaluation "$evaluation" \
  --panel provenance/cross_donor_20261208/panel.json \
  --protocol provenance/cross_donor_20261208/PROTOCOL.md \
  --out "$output" --seal "$(git rev-parse HEAD)"
```

The paired scores use the edit donor as the reference label in each raw record. On the target row the query donor has the opposite label. On the other three rows both donors have the same label. [Raw native judgments](records.jsonl.gz) · [Run closure](closed.json) · [Execution log](run.log).
