# When does the receiver need the written report?

Prospective development experiment. Use all 64 unchanged texts the frozen Gemma 2 9B IT previously wrote while its source was visible. The preceding content audit recovered the four initial rows and two roles from all 64. The original template scorer accepted 48 texts. The eight known physical tables each contribute two opposed donors, two role-clause orders and two writing-cue orders in one display. The original source policy is absent in every receiver route. No new reports, fitting, or case selection. [Previous read-back](../report_boundary_20261205/RESULTS.md)

## A matched intervention

Encode the same report once per offset setting. Denote the report tokens (including prefix/wrapper) by P, its eight ending positions by S, the subsequent instruction for one addressed edit by I, and the final eight positions by T. The four instructions are separate forks. Each sets one designated row to the stored default. Use the same frozen writer adapter and base model. The primary condition applies the original step-64 learned offsets to S and T. A second complete grid applies zero offsets to both ends, because the two published endpoints used different offset settings. Fix identical absolute rotary coordinates at the same logical positions in all arms. The physical mask reflects the positions actually retained.

| Route | Visible to the edit | Visible to the question |
| --- | --- | --- |
| Early cut, eight positions | S | T from that edit |
| Late cut, eight positions | P S | T from that edit |
| Early cut, keep instruction | S | S I T from that edit |
| Late cut, keep instruction | P S | S I T from that edit |
| Full throughout | P S | P S I T from that edit |

The late and full conditions share the identical full edit forward. The early conditions share the compact edit forward. Crops are contiguous suffixes. Verify source and edited tail hashes, suffix lengths, unchanged parent tensors and query positions. Compare all raw A/B logits, greedy choices and state fingerprints on the learned early-eight and zero-offset full routes with the prior read-back. Record the runtime, GPU model, endpoint identity, exact reports and query identity.

## Endpoints and interpretation

Ask the four row questions in both answer orders on each updated state. Force choice by the sign of the A-minus-B logit difference; a tie fails. Target reversal requires both donors under both answer orders (4/4). Preservation of the three other rows requires 12/12. Joint requires 16/16. Per route the 64 reports yield 2,048 individual decisions and 128 paired edit units. Each of eight physical tables contributes sixteen repeated units. Report the two menu cues together as a sensitivity check, and the 96 paired edit units in which both donors pass the original template parser. Controls never increase the count of independent tables.

In the primary learned-offset grid, compare late-eight to early-eight to see whether allowing the edit to read P makes the last eight positions sufficient for a subsequent question. Compare late-suffix to early-suffix with identical S I T position sets at the question to test this at a wider readout. Compare full to late-suffix from the same edit to isolate direct access to P at question time. Late-suffix versus late-eight measures the extra access to S and I together. A simple full versus late-eight difference alone mixes these two effects. Also report full versus early-eight. For each main contrast show the paired counts of gained, lost, shared and missed units, for target and joint. Quantify how often late routes recover on the particular units where full succeeds, individual logits/ties and the direction of donor-specific margins. Present the zero-offset table separately.

This is a localization study with no population-level hypothesis test. A recovered target in a late condition shows use of the retained context in that unit. An unchanged decision after an edit can include subthreshold margin effects. Zero success in the full condition leaves no positive full-supported units to attribute in that setting. For an upper bound on the interpretation of direct report access, note that P also contains the chat wrapper and retaining it changes the physical attention span. No qualification on held-out action menus or final tables is attempted.
