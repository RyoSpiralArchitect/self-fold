# Replaying the two answer-difference training runs

Both arms started from the [archived step-64 offsets](../../relay_distillation_20261203/training/REPLAY.md) and used the same 16 development tables. The paired loss fits the teacher's difference between the opposed donors. The individual loss additionally fits their midpoint. Both retain the individual correct-answer anchors. The target mask covers 136 of 256 edit addresses, and both arms also distill the teacher's initial, no-op and untouched row decisions. [Registered protocol](../PROTOCOL.md)

The [training archive](paired-training-receipts.tgz) contains all 128 update records. Each stores the native A/B logits **before** its optimizer update for the 40 sampled cells, including cells masked out of the loss. It also contains the final FP32 offsets, Adam state, separate arm closures, complete input ledger, hardware identity, direct training log, sealed runner and Gemma notices. The retained optimizer snapshots cover the two endpoints. The archive also preserves every recorded step loss, gradient norm and resulting offset norm. The compact archive keeps the start fingerprint and terminal weights for each arm.

The zero-offset native parity check covered the capture and edited replay. The archived teacher and the archived warm-start relay each matched 96 live CUDA decisions on the first training entry, including native A/B logits, full-vocabulary greedy choices and state hashes. At each update the gradient-enabled rerun for each donor reproduced its detached native logits exactly. The runner checks after every optimizer step that the frozen model has no parameter gradients. [Sealed training code](../../../experiments/relay_distillation/paired_train.py)

From the repository root, run the following with Python and CPU PyTorch. The scoring replay uses the [expanded native teacher archive](../../relay_expansion_20261204/REPLAY.md). It verifies file digests, compares endpoint tensors to the terminal Adam snapshots, reconstructs the eligibility mask from the teacher's raw logits and recomputes every individual or paired loss in double precision. The replay allows an absolute error of 0.000002 or a relative error of 0.00001 against the recorded GPU FP32 losses.

```sh
stage=$(mktemp -d)
tar -xzf provenance/paired_relay_20261204/training/paired-training-receipts.tgz -C "$stage"
tar -xzf provenance/relay_expansion_20261204/expanded-receipts.tgz -C "$stage"
python3 provenance/paired_relay_20261204/training/replay.py \
  --training "$stage/training" --reference "$stage/expansion" --out "$stage/result.json"
cmp "$stage/result.json" provenance/paired_relay_20261204/training/result.json
```

The GPU archive and local copy are both 993,389 bytes with SHA-256 `4550aa558fc1b2d9c69dcb2c404ac63e4513fdccaa6d889fabd080278b68c17e`. The [replayed training summary](result.json) has SHA-256 `aab1cb1a2c7e9b297077210ddf0af9e0186940623e97c6c090d91afdd4907596`. Both runs closed at 02:54:50 UTC on 4 December 2026, after starting at 02:48:21 UTC. Each arm received 2,560 sampled binary decisions, with 2,080 carrying nonzero weight.

The training losses use different objectives. Their magnitudes alone cannot establish which endpoint reverses both donors or retains the three untouched rows. Those claims use the [endpoint grid](../evaluation/REPLAY.md).
