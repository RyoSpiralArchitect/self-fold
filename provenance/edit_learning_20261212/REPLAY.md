# Reproduce the two sparse self-distillation arms

The offline host, pinned checkpoint and original paired training and evaluation directories are the ones used for [the reverse experiment](../reverse_transfer_20261212/REPLAY.md). Set the three input variables accordingly. Use a separate output directory and run each acquisition from a clean checkout at the seal specified in its runtime record. All commands run from the repository root.

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
common=(--checkpoint "$checkpoint" --training "$training" --evaluation "$evaluation")
study=provenance/edit_learning_20261212
python3 -S -m experiments.relay_distillation.edit_learning_panel audit
python3 -S -m experiments.relay_distillation.edit_learning_panel candidates | cmp - "$study/candidates.json"
python -u -m experiments.relay_distillation.edit_learning_native fit "${common[@]}" \
  --out "$output/fit" --seal "$(git rev-parse HEAD)"
python -u -m experiments.relay_distillation.word_transfer_native qualify "${common[@]}" \
  --candidates "$study/candidates.json" --protocol "$study/PROTOCOL.md" \
  --out "$output/qualification" --seal "$(git rev-parse HEAD)"
```

At the evaluation seal check the fit and intake evidence before using the new directions. The two optimizer trajectories have ended before the new panel is opened. Every gain at every step is stored as a JSON array. To reconstruct, read the corresponding `gain` with FP32 dtype. For the layerwise arm the axes are layer, key/value, then the four absolute positions in the [protocol](PROTOCOL.md).

```bash
cmp "$study/fit/traces.json" "$output/fit/traces.json"
cmp "$study/qualification/records.jsonl.gz" "$output/qualification/records.jsonl.gz"
python3 -S -m experiments.relay_distillation.edit_learning_panel qualify | cmp - "$study/qualified.json"
python -u -m experiments.relay_distillation.edit_learning_native evaluate "${common[@]}" \
  --fit-dir "$output/fit" --out "$output/evaluate" --seal "$(git rev-parse HEAD)"
```

The scorer reads the archived artifacts in the study directory. The per-query `gold` field follows the recipient prompt for continuity with earlier runs. The scorer reconstructs the desired post-transfer map from the source address and editing donor. Rebuild the final result without loading the model at the results revision.

```bash
python3 -S -m experiments.relay_distillation.edit_learning_score | cmp - "$study/result.json"
```
