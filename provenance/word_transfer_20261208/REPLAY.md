# Replay the two acquisition stages

The [protocol](PROTOCOL.md) fixes the candidate reports, destinations, eligibility rule and three interventions. Use the offline Gemma 2 9B IT snapshot and the paired training/evaluation directories documented in the [predecessor run](../instruction_word_20261208/native/REPLAY.md). The training directory authenticates the host configuration. The experiment performs zero updates and uses zero relay offsets.

Run the commands from the repository root on the original CUDA environment. Set `checkpoint`, `training`, `evaluation` to the archived input paths and `output` to a new directory outside the checkout. Check out the `seal` in each stage's runtime record before its acquisition. Each stage replays an archived intact state, both answer logits and the greedy token on eight questions. Stage 2 also checks each included intact endpoint against Stage 1.

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
study=provenance/word_transfer_20261208
common=(--checkpoint "$checkpoint" --training "$training" --evaluation "$evaluation"
        --candidates "$study/candidates.json" --protocol "$study/PROTOCOL.md")
python3 -S -m experiments.relay_distillation.word_transfer_panel | cmp - "$study/candidates.json"
python -u -m experiments.relay_distillation.word_transfer_native qualify "${common[@]}" \
  --out "$output/qualification" --seal "$(git rev-parse HEAD)"
python3 -S -m experiments.relay_distillation.word_transfer_score qualify \
  --qualification-dir "$output/qualification" > "$output/qualified.json"
```

At the second revision, compare the recomputed eligibility list against the committed list before running the exchange. If no directed units qualify, the protocol closes after the first stage. The native records contain case-level cache hashes and question-level A/B logits. For intervention records the `gold` field describes the recipient edit. The scorer reconstructs the requested post-exchange map from the original four rows, the source address and the editing donor's default.

```bash
cmp "$output/qualified.json" "$study/qualified.json"
python -u -m experiments.relay_distillation.word_transfer_native intervene "${common[@]}" \
  --panel "$study/qualified.json" --qualification "$output/qualification" \
  --out "$output/intervention" --seal "$(git rev-parse HEAD)"
python3 -S -m experiments.relay_distillation.word_transfer_score score \
  --qualified "$study/qualified.json" --qualification-dir "$output/qualification" \
  --native-dir "$output/intervention" > "$output/result.json"
```

To rescore the shipped evidence without a GPU, run the scoring commands from the final revision using `$study/qualification` and `$study/intervention` as the native directories.
