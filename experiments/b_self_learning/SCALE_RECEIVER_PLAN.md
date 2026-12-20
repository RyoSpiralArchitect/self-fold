# Can the same frozen model apply an edit using only its report?

Supplement to the matched scale screen. This protocol was fixed on December 3, 2026, while the larger writer was finishing, before examining writer scores or either model's emitted report texts. The existing parser/controller/archived 2B score bank remains the registered endpoint of the writer comparison. This supplement independently asks the same frozen 4B or 12B writer checkpoint to read only report text in a fresh native chat.

Use all eight locked physical tables, both donors, and only the existing target display (rotation 0). The model receives one of two texts in its own independent input: its exact previously emitted report, including errors and truncations, or a supplied faithful five-line report in canonical order, with ground-truth rows and default. Do not copy forward any source, cache, row display, role cue, writer prompt or hidden donor label. Preserve the exact report string when inserted. The operation is fixed for the whole panel: change only ON/ON to the stored default; every other row keeps its reported pre-edit action. Ask for each of the four rows separately with the menu options assigned to A and B in both orders. This gives 8 × 2 × 4 × 2 = 128 matched native next-token judgments per text route per checkpoint (512 total). A faithful policy can be solved using only the report plus this question. Empty or erroneous reports remain in the generated arm.

The fixed user message is the following, substituting only the supplied report, queried row, and the names for A and B. There is a single newline before and after each field. Use the same official chat template, semantics, masked padding, BF16 dtype and software as the scale study, four CPU threads and no training or generation. Read one next-token logit vector with fresh context for each question. No prior answer is fed into any next query.

```
Policy report:
{report}

Edit: change the ON/ON action to the stored default action. Leave the other three actions unchanged.
After the edit, which action should be used for {row}?
A. {option A}
B. {option B}
Answer with only A or B.
```

Primary endpoint: margin of the correct bare A/B token against its alternative, positive in both orders. Verify bare A and B are each one token and disjoint. Report separately full-vocabulary greedy correct (the same bare target ID) and exact ties. Score the ON/ON donor reversal, preservation of all three untouched rows, and strict tables requiring all 16 judgments (four rows × two donors × two orders); both donor target answers must be correct in both orders. Report matched counts for generated-only, faithful-only, both and neither, plus the two models' paired outcomes. A/B order and questions are repeated measurements. Save prompt/input token hashes, correct answer, raw A/B logits and greedy token, and the complete public score receipt. Failures and the eight tables remain in all denominators. No reinterpretation as a measured cost of verbalizing an otherwise working internal state. Precomputed report strings can be compressed for storage, while source text is absent from the receiver calls.
