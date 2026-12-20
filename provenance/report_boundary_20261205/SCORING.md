# Where the written default and the native choice agree

The [sealed panel](panel.json) contains 128 source captures, with both donors in each of 64 table/display/clause-order pairs. Each writer cue produces one report per capture before any edit. The reader then performs four separate edits on each report. An edit changes a designated row to the donor's default. All four world rows are queried in both A/B orders. The direct state, supplied faithful report and full-prefix faithful report serve both writer cues. Each control is counted once.

## Reading the written fields

The parser recognizes the six fields of the two requested report families in any order. For example, both “Default = amber beads” and “The report identifies amber beads as the default.” explicitly name the default. Conventional labelled forms with a colon or equals sign are accepted. Values must match a full candidate name after normalization of case, outer whitespace and a single final period. One recognized declaration is required per field. A missing declaration, duplicate declarations, an unknown name or two names in a field leaves its value unresolved. Prose outside recognized fields does not supply a label. Reports that merely mention both action names can therefore still have no scored default. Reaching the generation limit has its own count and carries no additional scoring penalty.

Every donor has complete ground truth for the four rows and both roles. The scorer records correct, opposed and unresolved choices for the written default, scores each individual row, counts complete row, role and six-field recovery, and checks whether the text matches the supplied report verbatim. A report may carry the correct default with incomplete rows. The paired scores require that **each** of two donors' reports names its own default. In the comparison across cues, both donors must pass for both orders of the candidate names. Every supplied faithful report must recover all fields.

## Reading the subsequent judgment

The native margin is logit A minus logit B. A zero margin never passes a forced choice. Full-vocabulary top-token correctness is reported independently. The primary decision unit is one table, display, source-clause order and targeted edit. All four choices for the addressed row (both donors and A/B orders) must be correct for target reversal. Preservation requires all twelve choices on the other three rows. Joint success requires all sixteen. This gives 256 donor-pair/edit units per route. For a single donor/edit the corresponding denominators are two addressed and six collateral choices. These 512 donor/edit observations repeat the same 128 reports across edit targets.

The score archive includes the following counts.

- Field recovery, identical donor texts and the cue-order intersection. The latter contains native intersections across 256 matched edits and report intersections across 64 donor pairs.
- Absolute downstream accuracy and row preservation, plus individual full-vocabulary greedy hits out of 4,096 per route.
- Native choices conditional on what one donor wrote, including the subset whose complete row and role contents were correct. The agreement with the written default requires both A/B orders to choose the report's parsed default, even when the writer assigned the wrong one.
- Outcomes conditional on both donors' reports. Each group has its own denominator and may have zero observations. Within each group the supplied and generated routes are compared on the exact same edit targets.
- Paired comparisons with direct, faithful and full-prefix controls. Independently verifying the true textual default still leaves open whether it was recorded in the compact cache, preserved under update, or used correctly by native output.

Run from the checkout root with Python 3.11 or later. The scorer uses the standard library.

~~~sh
p=provenance/report_boundary_20261205
PYTHONPATH=. python3 -S -m experiments.relay_distillation.report_reentry_score \
  "$p/panel.json" "$p/native/records.jsonl.gz" "$p/native/runtime.json" "$p/result.json"
~~~

The [scorer](../../experiments/relay_distillation/report_reentry_score.py) regenerates the expected question prompts, truth and option order for every edited choice. It compares the source and supplied compact states to the earlier state fingerprints, verifies the donor and cue identity of each generated route, and joins all paths on the sealed source ID. The primary reports, margins and greedy tokens remain available in the native archive.

## Reusing genuine reports from the intact-source writer

The supplementary readback held each genuine report byte-for-byte fixed while changing the receiver's access to its text. Every one of the 64 written reports underwent four independent edits in both receiver conditions. The panel contains eight tables, one display per table, two clause orders, two donors and two candidate-list orders. The 64 reports contain 37 distinct strings. On 27 of 32 matched source inputs, both candidate-list orders produced the same string.

The registered extractor recovered all six fields in 48 reports. Both opposing donors met that criterion for 24 of the 32 pairs, yielding 96 paired edits. A subsequent literal inspection found that each of the remaining 16 reports wrote the correct name in the sentence “NAME is the default.” Thirteen additionally used the analogous reversed predicate for the alternative. Accepting those exact sentences with candidate-name boundaries and the same single-declaration rule yields 64/64 complete six-field reports. The secondary count covers 128 paired edits and uses the same generated bytes. None of the 64 was byte-identical to the supplied control.

| Report subset | Receiver | Both donors reverse on target | Untouched rows correct | Both conditions |
| --- | --- | ---: | ---: | ---: |
| Registered six-field parser | Compact | 0/96 | 0/96 | 0/96 |
| Registered six-field parser | Full text | 69/96 | 87/96 | 64/96 |
| Literal six-field audit | Compact | 0/128 | 0/128 | 0/128 |
| Literal six-field audit | Full text | 94/128 | 119/128 | 89/128 |

Across all generated reports, the compact receiver tied on 278/512 addressed choices. At least one choice tied in 116/128 strict target units. The full-text receiver had zero addressed ties. Within the matched eight-table subset, the full receiver achieved a joint pass on 68/128 supplied-report units and 89/128 generated-report units. Of these, 61 passed with both texts, 28 with the generated text alone, and 7 with the supplied text alone. The original 256-unit supplied-report comparison uses all 16 tables and counts each control once. The matched 128-unit reference here uses the eight-table control twice, once per writer cue. These are descriptive comparisons on known development tables. [Readback counts](reuse/result.json) · [Matched supplied-report comparison](reuse/matched-supplied.json)

~~~sh
p=provenance/report_boundary_20261205
python3 -S "$p/score_reuse.py" | cmp - "$p/reuse/result.json"
python3 -S "$p/reuse/matched_supplied.py" | cmp - "$p/reuse/matched-supplied.json"
~~~
