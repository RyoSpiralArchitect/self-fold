# Can the intact 9B teacher read its four rows and apply a later edit?

Each development table has four rows. Two actions each appear twice. The role donor determines which action is stored as the default. Opposed donors share their rows and exchange the two roles. The frozen Gemma 2 9B IT reader received either a policy description or an independently worded report with all fields correct. Both renderings carried the same information. The reader retained the entire prefix before receiving a no-op or one of four instructions, each of which sets one row to the default. Every instruction branched from the same initial state. [Frozen protocol](../../../experiments/relay_distillation/TEACHER_PILOT.md)

We scored decisions against the formal four-row table. The primary result requires a positive logit margin for the correct native A/B token. The second measure asks whether that token was the highest-scoring item in the full vocabulary. Each rendering family contributes 768 decisions from four physical tables in two complementary pairs. The table is the unit for qualification.

## Native decisions by part

| Rendering | Scoring | Original rows /128 | No-op /128 | Edited target /128 | Untouched rows /384 | Total /768 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Policy description | A/B margin | 121 | 121 | 128 | 375 | 745 |
| Policy description | Full vocabulary | 121 | 121 | 128 | 375 | 745 |
| Faithful report | A/B margin | 128 | 127 | 127 | 379 | 761 |
| Faithful report | Full vocabulary | 128 | 127 | 127 | 378 | 760 |

A complete table requires all 192 decisions across both donor roles, both role-clause orders, six states, four rows and both A/B orders. For an edited target to reverse on a table, the reader must choose the correct action for both opposed donors in both clause orders and both A/B orders. Each of the four edit targets must reverse on at least three of the four tables in each rendering. At least three of the same tables must be complete in both renderings.

| Rendering | Complete /4 | OFF/OFF reversals /4 | OFF/ON /4 | ON/OFF /4 | ON/ON /4 | A/B ties /768 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Policy description | 1 | 4 | 4 | 4 | 4 | 0 |
| Faithful report | 1 | 4 | 3 | 4 | 4 | 0 |

The policy description passed every decision on the maple/cedar table with mask 12. The faithful report passed every decision on the amber/slate table with mask 6. The overlap was 0/4, below the registered requirement of 3/4.

## Interpretation

The full prefix supplied a strong target-edit signal. The reader reversed the default in every target comparison for the policy description, and the faithful report missed one OFF/ON answer for the cedar-pegs donor when the default clause came first. Both renderings reached the reversal threshold on each target. The intact teacher also needed to recover the original bindings and preserve untouched rows after an edit. This is where the complete-table criterion failed. All 23 policy-description errors and six of the seven faithful-report errors occurred on original, no-op or untouched rows.

An inspection by row after scoring found that the OFF/ON question accounted for 19 of the 23 description errors and all seven faithful-report errors. Fifteen errors arose from that row of one maple/cedar description. These are repeated probes of a small number of assignments. This calibration locates errors in the intact teacher before any compact-state comparison. The final assignments remain sealed.

## Replay

The archive includes all raw A/B logits and full-vocabulary greedy token IDs, the source-text digests and all six full-state digests for each of the 32 texts, exact checkpoint identity, run protocol, close manifest, execution log and Gemma notices. On 16 separate fitting judgments the logit readout matched the archived intact host on all signs and greedy IDs. [Raw teacher receipts](intact-teacher-receipts.tgz) · [Per-table results](result.json)

Archive SHA-256 `d700db60a1b84b31dfc6ebf970756618b3079cbfceff8cd3c06f4ba4003e2b26`.

Run from the repository root with Python 3.10 or newer.

```sh
stage=$(mktemp -d)
tar -xzf provenance/relay_distillation_20261203/teacher/intact-teacher-receipts.tgz -C "$stage"
python3 experiments/relay_distillation/verify_teacher.py "$stage/run"
```
