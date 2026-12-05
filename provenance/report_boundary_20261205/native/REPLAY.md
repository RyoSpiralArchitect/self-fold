# Frozen 9B writer and downstream decisions

[The runner](../../../experiments/relay_distillation/report_reentry_native.py) uses the same paired Gemma 2 9B IT host and the same 64-update relay offsets as the preceding [row-order capture](../../row_order_20261204/capture/REPLAY.md). The [sealed panel](../panel.json) fixes each prompt, physical presentation, donor, faithful report and expected state hashes. Each writer call starts independently from the original eight-position cache. Only the exact decoded report is passed to the subsequent capture, including empty or length-capped output. The code sends the same four independently forked public edits to every route, then asks all eight forced-choice questions after each edit. The full-prefix faithful control keeps the report visible across the update using the original intact host.

[The runtime receipt](runtime.json) pins model, writer and relay identities, software, device, native A/B and stop IDs. [Raw per-source records](records.jsonl.gz) preserve the generated tokens and unmodified text, termination reason, native scores and greedy IDs, source and updated cache hashes, question hashes, and the exact report writer requests. The three shared controls have no writer request. The [closure](closed.json) binds the records and all 128 atomic source cases. Each case's SHA-256 can be recovered by hashing its full decompressed line including the terminal newline.

Use the frozen host environment documented in [the previous capture](../../row_order_20261204/capture/REPLAY.md) with the paired training and evaluation archives restored. Check out the commit recorded as `seal` in [the runtime receipt](runtime.json), using a clean worktree containing the full repository, and install its existing Python dependencies. Set `checkpoint` to the local pinned 9B model directory (revision `11c9b309abf73637e4b6f9a3fa1e92e615547819`) and use an external output directory. A prior complete individual case is reused only when its runtime receipt and source identity match. Generation is scalar and greedy on the original BF16 CUDA host, ending at EOS/end of turn or a 128-token budget. Each updated state's questions are batched by token count with both options present in both possible orders.

```sh
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=src:scripts:.
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1
python -u -m experiments.relay_distillation.report_reentry_native \
  --checkpoint "$checkpoint" --training "$training" --evaluation "$evaluation" \
  --out "$output" --seal "$(git rev-parse HEAD)"
```

The two preliminary launches stopped before loading the model or generating any reports because their sparse checkouts omitted the existing analysis module and then the 9B profile. Both tracked prerequisites were restored at the same revision. Those failures are retained in `preflight-import.log` and `preflight-profile.log`. [Completed native execution](run.log)

To check every per-case receipt from the compressed JSONL, the source and supplied-report cache hashes after every edit, the earlier identical raw judgments where the two panels overlap, and the exact determinism of repeated generated receiver inputs, run from this checkout:

```sh
p=provenance/report_boundary_20261205/native
python3 -S "$p/verify_native.py" | cmp - "$p/verified.json"
```
