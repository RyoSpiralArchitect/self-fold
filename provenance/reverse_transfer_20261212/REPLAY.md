# Reproduce the six reverse comparisons

Use a clean checkout at the `seal` in [the runtime record](native/runtime.json) and the same machine, BF16 Gemma 2 9B IT checkpoint (revision `11c9b309abf73637e4b6f9a3fa1e92e615547819`), paired training directory and paired evaluation directory as [the forward study](../word_transfer_20261208/REPLAY.md). Use the original remote Python environment. Set `output` to a new directory outside the repository. Run from the repository root.

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
prior=provenance/word_transfer_20261208
rev=provenance/reverse_transfer_20261212
python3 -S -m experiments.relay_distillation.reverse_transfer lock | cmp - "$rev/qualified.json"
python -u -m experiments.relay_distillation.word_transfer_native intervene \
  --checkpoint "$checkpoint" --training "$training" --evaluation "$evaluation" \
  --candidates "$prior/candidates.json" --protocol "$prior/PROTOCOL.md" \
  --reverse-protocol "$rev/PROTOCOL.md" --panel "$rev/qualified.json" \
  --qualification "$prior/qualification" --out "$output" --seal "$(git rev-parse HEAD)"
python3 -S -m experiments.relay_distillation.reverse_transfer score --native-dir "$output"
```

The first command rechecks all archived native qualification answers. The acquisition additionally checks the selected endpoint states, logits and greedy choices. The final command rescores both directions, using the archived forward judgments. At the results revision, omit `--native-dir` to verify the included records without loading model weights.
