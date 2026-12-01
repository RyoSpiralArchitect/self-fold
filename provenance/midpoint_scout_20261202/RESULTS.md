# A search for a readable raw case midpoint

Both learned Gemma 2 2B chains contain the actual intermediate tensor produced by the first update. Replaying the second update on the saved BF16 tensors reproduced its output exactly for each of 64 descriptions in each chain. Exchanging the midpoint for the opposed policy reproduced the archived opposed output exactly. Neither chain produced a correctly reversed native choice on any of its 512 opposed comparisons. The development search found physical midpoints suitable for an identical-state fork, and the direct path fell short of the required functional performance.

## One labeled pair on a known topic

Can a small amount of local supervision recover the policy from these tensors? For each of eight known topics we retained two labeled prototypes, one per policy, under the first clause order. We predicted by distance to the prototypes on the other flag-name pair, in each of two orders. A second fold exchanged the support and query name pairs. Every held-out state gets one prediction. The [plan](PLAN.md) fixed both folds and the distance before evaluating this diagnostic.

| Raw state | Support clause order /32 | Other clause order /32 | All singles /64 | Both opposed states correct /32 | Correct ordering when both query states are available /32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2B independent case teacher | 31 | 16 | 47 | 19 | 20 |
| 2B first update, feature matching | 19 | 12 | 31 | 3 | 17 |
| 2B first update, native-guided continuation | 16 | 16 | 32 | 0 | 15 |
| 9B independent case teacher | 25 | 13 | 38 | 9 | 18 |

The 2B case teacher supported 31/32 single-state classifications when only the flag names changed. Switching clause order as well reduced the count to 16/32. The feature-matched and native-guided updates yielded fewer complete opposed pairs on this readout. The 9B case teacher also lost accuracy when the clause order changed. Its grammar, checkpoint and native-reader fit came from the separate [scale study](../gemma_scale_20261202/RESULTS.md). The two independent case panels do not isolate a model-size effect. The externally supplied topic and labeled support pair limit the prototype result to this development setting.

## Frozen native path

| Raw input to native reader | Correct choice /512 | Correct reversed choice under opposed state /512 | Strict topic/name units /16 |
| --- | ---: | ---: | ---: |
| 2B case teacher | 256 | 4 | 0 |
| 2B second update from feature-matched midpoint | 255 | 0 | 0 |
| 2B second update from native-guided midpoint | 252 | 0 | 0 |
| 9B case teacher | 252 | 0 | 0 |

These native counts use archived scores on four worlds and both A/B orders. For the 2B standalone case teacher, we matched the opposed teacher's native score on an identical question hash with complementary gold. For the two 2B chains, the stored opposed intervention passes the other first-update tensor through the unchanged second updater. For 9B the scale study directly scores the matched and opposed independently encoded case tensors. The new 9B execution performed 64 question-free case captures and matched every state hash to that study.

The existing native admission rule requires at least 90% matched, at least 90% correct opposed reversal, at least 12/16 strict topic/name units and a 25 percentage-point gain over zero for each independent teacher stage. These case readers failed the accuracy, reversal and strict-unit criteria. The two learned raw chains also failed the direct native reversal test. The raw language-detour comparison remains open. It needs a qualified native reader, a usable direct second update, and a decoder and re-encoder that can consume and return the raw workspace representation. The 9B structured report writer consumes a printed table and role cue. This scout evaluated raw tensors and the direct paths only.

## Reproduce

The search used the existing development panels. The [result](result.json) includes the signed distances for each paired query. Negative or zero margins are failures for pole zero. Positive or zero margins are failures for pole one. The [captured 9B case bank](cases9b.npz) stores the original BF16 bits and their keys. The Gemma-derived states and records carry the [artifact terms](ARTIFACT_LICENSE.md).

From the repository root, set `PYTHONPATH=src:scripts` and `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`. Run `python scripts/midpoint_scout.py --states provenance/midpoint_scout_20261202/cases9b.npz` to reproduce the JSON on CPU. To recapture on CUDA, pass `--checkpoint` pointing to the scale study's pinned 9B snapshot and provide a new output path for `--states`.
