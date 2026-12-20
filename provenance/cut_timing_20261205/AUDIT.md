# Independent replay of the retained positions and paired choices

The [replay](replay_audit.py) joins the native records to the text emitted by the writer, to the prior native choices, and to the row and default assignments in the panel. Its input checks include the 64 exact report bodies, 32 independently selected source coordinates, learned-early and zero-offset full control choices, initial and question-time position counters, and the per-edit physical length on each route. For each of the 128 donor-paired edit units, the script recomputes four target choices and twelve unchanged-row choices from the two native logits. A tie fails. [Audit counts](audit.json)

Cache digests include tensor shape and absolute rotary counter. Comparisons of state-hash differences therefore use only equal-width, equal-position pairs. Held coordinates in a compact state keep their original rotary indices; the causal mask uses the physical length after the cut. For any one offset setting, the three late views share one edit pass with the report accessible. The early eight and early suffix share one edit pass with the report absent. The restored view carries the original prefix (including the user wrapper) and the exact initial-eight/instruction/final-eight segment from that second edit, in contiguous logical order. The runner checks each restored prefix/suffix tensor for bitwise equality to its donor. These tensor checks execute on-device; the archive stores state digests, widths, counters and logits. It does not contain complete native tensor copies for an independent per-coordinate replay.

The retained instruction and initial eight slots remain together in the suffix control. The wider route tests their combined contribution. The restored path allows the answer computation to read the report and the edit instruction together. Success on that path can include recomputing the policy at question time. The tested contrasts do not assign a mechanism to an individual attention layer or token.

From the repository root, recompute using the standard library:

```sh
p=provenance/cut_timing_20261205
python3 -S "$p/replay_audit.py" | cmp - "$p/audit.json"
```
