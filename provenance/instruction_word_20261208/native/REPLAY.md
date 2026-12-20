# Replaying the row and default word exchanges

Use the offline checkpoint, paired training directory, evaluation directory and CUDA environment in the [address-token experiment](../../address_token_20261208/native/REPLAY.md). Run from the revision in [runtime.json](runtime.json). Each specified word receives the same editing donor's cached keys and values from an independent edit to the other row. All subsequent positions keep their original cached values. The opposed report remains available through the query.

```sh
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python -u -m experiments.relay_distillation.instruction_word_native \
  --checkpoint "$checkpoint" --training "$training" --evaluation "$evaluation" \
  --panel provenance/address_token_20261208/panel.json \
  --protocol provenance/instruction_word_20261208/PROTOCOL.md \
  --out "$output" --seal "$(git rev-parse HEAD)"
```

Use an output directory outside the checkout. Verify the address-only branch against the previous study's 32 cells, including state hashes, both A/B logits and the selected token on all eight questions per cell. [Prior panel](../../address_token_20261208/panel.json) · [Protocol](../PROTOCOL.md) · [Native judgments](records.jsonl.gz) · [Closure](closed.json) · [Log](run.log)
