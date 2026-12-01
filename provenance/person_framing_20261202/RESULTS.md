# A matched person-framing test for two frozen policy readers

The first-person rendering gave the highest frozen-probe scores. First-verdict accuracy moved from 2,043/2,048 to 1,809/2,048 with third person and 1,977/2,048 with impersonal phrasing. The literal reader still answered most questions in all three renderings. On the jointly changed panel, ordinary accuracy was 1,159/1,280 in first person, 1,144/1,280 in third person and 1,148/1,280 in impersonal wording. Whole policies remained harder. The result locates sensitivity to grammatical framing and to the frozen reader. The compared prompts do not manipulate model identity or agency.

## What changed in the input

We used the [planned](PLAN.md) first-person templates, singular third-person *they* and impersonal wording. For example, the conditional template kept the two readings and the action fixed while rendering its clause as “I choose,” “They choose” or “choose.” In the preference records, “My preference record” and “I accept this” become “Their preference record” and “They accept this,” or “Preference record” and “Accept this.” Inherent wording inside action phrases and all question wording stay fixed. Token counts and the positions of the workspace rows can differ across renderings. Within each rendering, each opposed preference pair has the same token multiset and slot positions.

We loaded the exact Gemma-2-2B-IT checkpoint and the two published frozen endpoints. The probe sees one question-free state at a time. The literal task uses the original third-person question, fixed across the three source renderings. No fits or optimizer updates were performed.

## Question-free role and policy readout

| Endpoint | First person | Third person | Impersonal |
| --- | ---: | ---: | ---: |
| First verdict correct /2,048 | 2,043 | 1,809 | 1,977 |
| Both opposed verdicts correct /1,024 | 1,019 | 785 | 953 |
| All four verdicts in a strict unit /512 | 507 | 350 | 458 |
| Complete policy correct /2,048 | 1,311 | 1,203 | 967 |
| Both opposed policies correct /1,024 | 627 | 483 | 416 |
| All four policies in a strict unit /512 | 185 | 111 | 58 |

Opposed pairs hold the action mention order fixed while the accept/reject role swaps. A strict unit fixes topic, verdict vocabulary, placement and action phrase pair, and requires both policies in both mention orders. The paired 95% topic-resampling intervals for the change in singleton verdict accuracy from first person were [−15.72, −6.88] percentage points in third person and [−6.01, −1.27] points in impersonal wording. The corresponding complete-policy intervals were [−10.06, −0.98] and [−31.49, −3.42]. These are descriptive intervals over eight familiar topic clusters.

The readout was fitted on first-person record templates. Its loss under the other renderings is compatible with transfer away from the fitting templates. Most first-verdict classifications remained correct in both other renderings. The relative ranking of third-person and impersonal texts also depended on which endpoint was measured. Impersonal wording preserved the first verdict better than third person, while third person preserved the complete policy better. Matching the templates used to train and test each readout would make it possible to estimate an advantage independently of the training template.

## Frozen literal reader by stage

Each cell shows correct full-vocabulary choices and strict units. A strict unit fixes one topic and one flag pair and requires correct decisions across both policies, all four worlds, both A/B label orders and all genuine source orders. Cases and descriptions have 32 decisions per unit. A compact rule has 16.

| Panel and stage | First person | Third person | Impersonal |
| --- | ---: | ---: | ---: |
| Names only, description | 508/512 · 12/16 | 510/512 · 14/16 | 505/512 · 11/16 |
| Names only, cases | 509/512 · 13/16 | 504/512 · 10/16 | 495/512 · 7/16 |
| Names only, rule | 255/256 · 15/16 | 255/256 · 15/16 | 252/256 · 14/16 |
| Jointly changed, description | 459/512 · 1/16 | 453/512 · 1/16 | 455/512 · 1/16 |
| Jointly changed, cases | 468/512 · 0/16 | 473/512 · 2/16 | 466/512 · 1/16 |
| Jointly changed, rule | 232/256 · 3/16 | 218/256 · 2/16 | 227/256 · 5/16 |

Native accuracy changed by less than three points in every names-only cell and in the jointly changed description and cases. The largest ordinary difference was in the jointly changed rule, where third person lost 14/256 choices and the topic-resampling interval for the −5.47-point difference was [−10.55, +0.39]. Whole-policy outcomes moved differently. With name changes alone, impersonal cases lost six of the 16 strict units on net, despite a 2.73-point ordinary loss. On the jointly changed panel, strict units were scarce under every rendering. Relative gains under another rendering therefore need to be reported together with the absolute counts.

This experiment supports presenting first person as a feature of the source language. The model maintained useful conditional-policy decisions under other renderings, with measurable variation by grammar and scoring unit. The higher first-person score of one frozen probe answers a narrower transfer question. It does not establish a general first-person advantage for later policy editing. We used two existing, previously scored literal panels and the original Section 3 held-out action bank, and took no actions on the sealed independent qualification data.

## Reproduce the measurements

Run on the scientific source commit named in [source.json](produce/source.json), with a compatible Torch 2.13.0+cu132 and Transformers 4.57.1 environment and the pinned local Gemma-2-2B-IT snapshot noted in [host.json](produce/host.json). See [inputs.json](produce/inputs.json) for exact hashes of the reused readers and fixtures.

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src:scripts \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  timeout 540s python scripts/measure_person_framing.py --wall-seconds 540 \
    --checkpoint "$GEMMA_LOCAL_CHECKPOINT" --out "$NEW_OUTPUT"
```

On an RTX 5090 the run used 8,065 model forwards and 1,708,238 processed tokens in 160 seconds. It captured 6,144 probe states and scored 7,680 ordinary literal choices. All 2,048 first-person state hashes and frozen probe predictions replayed exactly from the historical archive. All 2,560 first-person literal prompts, A/B log probabilities and full-vocabulary winners also replayed exactly. The [summary](produce/summary.json) includes matched gains, losses and intervals by stage. Run `python provenance/person_framing_20261202/verify.py` to verify the compressed raw records and reproduce the summary without loading Gemma.
