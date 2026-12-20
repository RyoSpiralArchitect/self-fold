# What the 256 reports actually said

Inspection of all six distinct report bodies resolves the ambiguity left by a parser marking the default as missing. Of the 256 greedy generations, 201 immediately emitted the end-of-turn token, with an empty text and no content tokens. All other 55 copied the seven-line blank report printed in their own request, byte for byte, with all six action fields still reading `[NAME]`. The reporter produced five distinct blank layouts. No generated body named either action, gave an opposing default, or stated a binding in different words. All 256 ended with token 107 before the 128-token allowance was exhausted.

For example, one report for the maple/cedar menu ended with “The alternative is [NAME].” followed by “The report identifies [NAME] as the default.” The full body matches the displayed blank layout for that fork. The source state's prior external reader had recovered the donor's default correctly before generation for every one of the 128 source midpoints.

With candidate names shown in canonical order, 100/128 reports were empty and 28/128 repeated the blank. With reversed names, the counts were 101/128 and 27/128. Across both cues, the registered field scorer found zero resolved assignments in 1,536 generated fields and all 768 fields correct in the 128 supplied reports. The intact, correctly filled report is a separate reading control.

The [text audit](text-audit.json) gives the verbatim content and an example case for every distinct body, along with the end-token and length counts. The [replay](audit_text.py) checks every generated body against that individual case's exact public skeleton and checks the registered parser against each supplied report. It requires no model or generated answer normalization.

```sh
p=provenance/report_boundary_20261205
python3 -S "$p/audit_text.py" | cmp - "$p/text-audit.json"
```
