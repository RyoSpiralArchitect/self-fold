# What did 64 updates change on the fitting tables?

We replayed all 4,608 native judgments on four fitting tables in two menu groups. Every route saw both donors and clause orders in each of two text types, then both A/B answer orders on all four rows. The six states for each text were the initial state, a no-op and four separate single-row edits. The full-prefix teacher retained the source. The zero and trained relays each kept eight positions at both cuts. Their host, questions, absolute rotary coordinates and scoring were identical. The trained tensor matched the archived step-64 optimizer endpoint. [Fitting protocol](../PROTOCOL.md) · [Optimizer receipts](../training/REPLAY.md)

## Formal decisions

Each cell counts native decisions with a strictly positive margin for the correct A/B option. Equal logits count as failures. Complete success on a physical table requires all 192 decisions per form.

| Input | Route | Initial /128 | No-op /128 | Target /128 | Untouched /384 | All /768 | Strict tables /4 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Description | Full teacher | 118 | 120 | 99 | 355 | 692 | 0 |
| Description | Zero offsets | 63 | 64 | 59 | 185 | 371 | 0 |
| Description | Trained offsets | 39 | 50 | 39 | 117 | 245 | 0 |
| Faithful report | Full teacher | 121 | 124 | 108 | 377 | 730 | 0 |
| Faithful report | Zero offsets | 63 | 64 | 62 | 187 | 376 | 0 |
| Faithful report | Trained offsets | 47 | 49 | 42 | 117 | 255 | 0 |

For each of the four edit targets, both compact routes had zero tables with the correct donor reversal across both clause and answer orders, in either form. Full-teacher counts by target were 2, 1, 0 and 3 of four tables on descriptions and 2, 1, 2 and 2 on reports. The [development teacher](../teacher/RESULTS.md) used different assignments and forms.

Training decreased agreement with the teacher from 369 to 241 of 767 non-tied description decisions, and from 369 to 252 of 768 report decisions. Student ties increased from 37 to 542 of 1,536 choices. Asked which token had the single highest logit over the whole vocabulary, the student chose the correct label more often, rising from 403 to 658 of 1,536. It emitted either A or B for 809 cases at step zero and 1,320 at step 64. The full-vocabulary greedy rule can choose A or B even when their logits tie. [Complete scores including ties, greedy tokens and target reversals](result.json)

On the 640 exact question cells sampled in training, formal correctness fell from 306 to 204. On 896 other question cells for the same fitted states, it fell from 441 to 296. These strata describe question coverage on four familiar tables. [Exposure audit](query-exposure.json)

## Why could the student reduce its loss?

As a descriptive check, we evaluated the teacher-to-student binary KL on the same fitting questions at both endpoints. We gave equal weight to initial reads, no-op reads, target rows and untouched rows, then averaged the questions within each category. Divergence fell from 0.9565 to 0.6538 nats. A fixed 50:50 distribution yields 0.6506 nats on this grid. The student's median absolute A/B margin shrank from 1.125 to 0.125. Among questions where both teacher and student margins were nonzero, their signs agreed on 738/1,498 before training and 493/993 afterwards. A move toward even A/B probabilities can account for the lower loss without successful role-sensitive answers. [Margin diagnostics](margins.json)

The fitting screen required at least 95% sign agreement separately for each text type and formal correctness on at least the same three of four tables. An audit of all four possible triples found that descriptions alone require correcting at least 47 non-tied teacher errors on any such triple. Only 38 sign disagreements are permitted. Even independently chosen answers can therefore reach at most 720/767 description agreement while meeting the three-table condition. This exact upper bound limits the interpretation of the combined screen. The measured loss of positive-margin answers and the absence of donor reversals are separate observations about this student. The 16 final tables remained sealed after the development teacher missed its gate. [Compatibility and teacher-to-student transitions](compatibility.json)

## Replay

The [fitting archive](fitting-receipts.tgz) contains all native A/B logits and greedy token IDs, the text, prompt and cache digests, physical cache lengths, rotary positions, checkpoint identities, route manifests, execution log and Gemma notices. Its SHA-256 is `83f6bad7aa71d70914c2373ad0535af0ba12e659e7c1eedfd08341b05fd5bdb6`.

From the repository root with the project dependencies installed:

```sh
work=$(mktemp -d)
ev=provenance/relay_distillation_20261203
tar -xzf "$ev/fitting/fitting-receipts.tgz" -C "$work"
tar -xzf "$ev/training/relay-distillation-training-20261203.tgz" -C "$work"
export PYTHONPATH=src:scripts:.
python -m experiments.relay_distillation.verify_fitting "$work/evaluation" "$work/training" \
  --compatibility "$ev/fitting/compatibility.json" --query-exposure "$ev/fitting/query-exposure.json"
python "$ev/fitting/margin_diagnostics.py" "$work/evaluation" > "$work/margins.json"
cmp "$ev/fitting/margins.json" "$work/margins.json"
```
