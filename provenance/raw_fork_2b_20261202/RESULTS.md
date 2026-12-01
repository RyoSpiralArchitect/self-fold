# Two routes from the same learned Gemma 2 2B midpoint

The direct route answered 252 of 512 questions correctly. Verbalizing and re-encoding the identical midpoint yielded 255 of 512. Swapping an opposed midpoint correctly reversed zero choices in either route. Passing an all-zero midpoint into the same second update gave 256 correct choices. The archived native-guided first transition therefore provides a physically reproducible fork and failed its functional criterion.

| Route through the original G2 | Correct full-vocabulary choices | Signed opposed reversals | Perfect topic/name units | Correct in both equivalent clause orders |
|---|---:|---:|---:|---:|
| L, original eight-slot midpoint | 252/512 | 0/512 | 0/16 | 240/512 |
| B, native report re-encoded to eight slots | 255/512 | 0/512 | 0/16 | 252/512 |
| All-zero midpoint | 256/512 | 0/512 | 0/16 | 256/512 |

Every question, answer order, model weight and second update was shared. All 512 direct choices exactly reproduced the old full-vocabulary token and both A/B log probabilities. B changed 41 incorrect choices to correct ones and 38 correct choices to incorrect ones. The routes agreed on 214 correct choices and 219 jointly incorrect choices. The two indicator-name blocks gave 126 and 126 correct direct choices, and 128 and 127 correct language-route choices, each out of 256.

All 64 reports reached EOS under the 128-token allowance. They consisted of three requests to supply the missing description or workspace slots, emitted 38, 21 and 5 times. Opposed states produced identical reports in 26/32 pairs. The remaining six pairs also yielded no correctly signed reversal. The frozen workspace read prompt and this 2B G1/reader combination failed to preserve usable policy identity on this previously examined synthetic development panel. The direct path itself lacked donor control, so this comparison does not identify the cost of language relative to a working direct route.

The source seal was 826911748ab75bf3b28d80853eb575ea8600aa5c. The plan and runner were committed before the first model output. The independent CPU verifier checked all 64 fork fingerprints, both matrix-update branches, the zero route, 1,536 state-bound decision rows, donor pairing, and the counts above. The 9B writer was outside this archived 2B chain.
