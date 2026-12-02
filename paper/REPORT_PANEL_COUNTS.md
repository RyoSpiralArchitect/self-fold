# What one evaluation unit contains

One policy assignment can yield several source descriptions, answer orders and edit sequences. This supplement gives the units used in *Same Actions, Different Defaults* and in the earlier report-writing studies. The saved records also identify which trajectories reused the same inputs to Gemma.

## December 2 preprint (v1.2.1)

| Evaluation | What counts once |
| --- | --- |
| [One edit from a known role layout](../provenance/state_only_20261104/RESULTS.md) | Each panel contains 16 menu–policy bindings. Each strict unit requires 96 choices across two policies, two clause orders, four worlds, three edit instructions and two answer orders. Familiar wording passed 32/32 units (3,072/3,072 choices); fresh wording passed 3/16 (1,140/1,536). |
| [Bit erasure on paired histories](../provenance/role_memory_20261104/PLAN.md) | The 64 source realizations represent 16 policies. For each realization, three initial masks give 192 source–mask combinations in total. Each yields two histories sharing exactly the same four-row table. Six next edits × four worlds × two answer orders give 48 tests per combination, hence 9,216 paired or 18,432 individual decisions per seed. A pair requires both histories to choose correctly with reversed margins. |
| [Fourth-edit endpoint and whole trajectories](../provenance/role_memory_20261104/RESULTS.md) | The preregistered endpoint scored the last edit on 36 four-edit sequences × 64 source realizations × four worlds × two answer orders. The no-bit control scored 18,432/18,432 at that endpoint and 4,608/18,432 when all four edits had to be correct on the very same trajectories. The later exhaustive run used all 1,296 sequences. With the no-bit control, 648 ended correctly and 162 were correct at every edit. |
| [Six role assignments per table](../provenance/preprint_v1_20261104/RESULTS.md#six-histories-through-a-discrete-message) | Eight tables × six assignments give 48 histories. Each requires 12 correct answers (three roles, two alternatives per target and both A/B orders), or 576 individual choices in all. The 2-bit fit and the supplied 2-bit code were scored on the same histories. |
| [9B adaptation with a visible table](../provenance/active9_20261202/RESULTS.md) | Each of 32 final assignments requires both donors’ four rows, opposed defaults and all later choices. The starting, active and random writers use the same 32 tables. |
| [Learned 2B slots](../provenance/raw_fork_2b_20261202/RESULTS.md) | Each route starts from the same 64 midpoint tensors. Four worlds and two A/B orders give 512 native choices per route. |
| [9B attention cache](../provenance/kv_midpoint_20261202/RESULTS.md) | The native test requires 32 decisions per table (four rows × two A/B orders × two donors × before/after the edit), or 512 over 16 tables. On 16 further tables, the external default reader makes one classification per donor, or 32 per route. |
| [Balanced mentions and reversed clause order](../provenance/role_order_20261202/RESULTS.md) | Four readings (both donors × both clause orders) give 56 presentations on 14 tables. A table passes only if all four defaults are correct. |
| [Six report prompts](../provenance/report_sweep_20261202/RESULTS.md) | Each prompt uses 24 tables × four row displays × two donors × two clause orders = 384 reports. A table/display group requires four correct readings; a complete table requires all 16. The 2,304 reports cover 24 distinct assignments. The earlier 56 presentations are included in each arm. |
| [Full-cache readers and faithful reports](../provenance/reader_challenge_20261202/RESULTS.md) | Three readers use the same 32 direct training states and 176 held-out route states (528 predictions). For faithful four-row reports, 384 repeated presentations reduce to 48 distinct texts from 24 opposed tables. Each menu holds out one complementary pair of assignments per fold. |

## Four updates and three report boundaries

The four fitted menus have two possible assignments of the source roles. Four source realizations share each assignment. Crossing 32 realizations with all $14^4$ instruction strings gives 1,229,312 histories. The first update uses the start address. Reports enter updates two, three and four. The native judgment bank for these menus contains sixteen distinct inputs (four menus, two actions and two answer orders), all used in fitting and evaluation. The one-bit controller in Section 3 of the working manuscript used a different bank of 196 native inputs. [Report sharing](../src/selffold/lm_writer_reports.py) · [Saved input keys](../provenance/message_boundary_20261106/write7/produce/test_native_hard/calls.json) · [Four-update results](../provenance/message_boundary_20261106/write9/RESULTS.md)

The directed prompt asks about the instruction. In the earlier saved bank, the instruction and the observed table differed somewhere on 9,856 entries. They differed at the **queried off/off row** on 6,496. On this narrower set the saved lexical decoder read the observed action on 5,054 directed reports and the instructed action on 1,442. The open-ended reports gave 2,510 observed actions, 936 instructed actions and 3,050 missing mentions. This retrospective count describes the lexical decoder on that bank. [Original report audit](../provenance/message_boundary_20261106/write9/produce/report_audit.json)

## Generations and distinct prompts

The rendered records can coincide under different assignments of source roles and instruction masks. The original schedules count every transition key. For the descriptive last column, each distinct set of displayed questions counts once. Repeated identical prompts produced identical responses within each study.

| Study and condition | Generation calls / distinct prompt strings | Registered conflicting units, all required answers correct | Per distinct set of questions |
| --- | ---: | ---: | ---: |
| Instruction versus observation (write10), both questions | 448 / 288 | 21/112 | 15/72 |
| Source-cue comparison (write11), control, both questions and both orders | 896 / 576 | 50/112 | 32/72 |
| Same comparison, explicit cue | 896 / 576 | 57/112 | 37/72 |

Each of the 224 instruction calls in the first study reused prompt text from the earlier directed bank. The 224 observation calls used fresh question text. The single-record comparison and its four full-context controls (write12) together used 3,840 distinct prompts. [Instruction and observation scores](../provenance/message_boundary_20261106/write10/reports/report_summary.json) · [Record-cue comparison](../provenance/message_boundary_20261106/write11/produce/report_summary.json) · [Single-record prompt verification](../provenance/message_boundary_20261106/write12/visible_rows.json)

From the repository root, run the following with Python 3.11 or later.

```python
from collections import Counter, defaultdict
from pathlib import Path
import json

base = Path("provenance/message_boundary_20261106")

def read(path):
    return json.loads(path.read_text())

def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

bank = base / "write7/produce"
fit = {tuple(x) for x in read(bank / "fit_native_hard/calls.json")}
test = {tuple(x) for x in read(bank / "test_native_hard/calls.json")}
menus = {x[1] for x in fit}
assert fit == {x for x in test if x[1] in menus}
print("native inputs, fitted menus / all menus:", len(fit), len(test))

for style in ["rt_directed", "rt_natural"]:
    rows = lines(bank / f"reports_{style}.jsonl")
    counts = Counter()
    for r in rows:
        if (r["mask"] ^ r["out"]) & 1:
            if r["missing"]:
                counts["missing"] += 1
            elif r["bit"] == (r["out"] & 1):
                counts["observation"] += 1
            else:
                counts["instruction"] += 1
    print(style, sum(counts.values()), dict(counts))

old_prompts = {q["prompt"] for q in read(bank / "reports_rt_directed.binding.json")["requests"]}
for study, path in [("write10", base / "write10/reports"), ("write11", base / "write11/produce")]:
    requests = read(path / "requests.json")
    scores = {r["id"]: r for r in read(path / "scored_reports.json")}
    outputs = {r["id"]: r["text"] for r in lines(path / "reports.jsonl")}
    rendered = {}
    groups = defaultdict(dict)
    for q in requests:
        answer = outputs[q["id"]]
        assert rendered.setdefault(q["prompt"], answer) == answer
        scored = scores[q["id"]]
        if scored["coordinate_conflict"]:
            arm = q.get("arm", "original")
            key = q.get("transition", q["pair"])
            fields = (q.get("layout", "single order"), q["question"])
            groups[arm, key][fields] = (q["prompt"], scored["requested_correct"])
    print(study, len(requests), len(rendered))
    if study == "write10":
        for kind in ["instruction", "actual"]:
            print(kind, "old prompt matches:", sum(q["prompt"] in old_prompts
                  for q in requests if q["question"] == kind))
    else:
        for arm in ["copy_only", "source_cue"]:
            prompts = [q["prompt"] for q in requests if q["arm"] == arm]
            print(arm, "calls and distinct prompts:", len(prompts), len(set(prompts)))
    unique, registered = defaultdict(dict), defaultdict(list)
    for (arm, _), fields in groups.items():
        assert len(fields) == (2 if study == "write10" else 4)
        prompts, correct = zip(*(fields[k] for k in sorted(fields)))
        passed = all(correct)
        registered[arm].append(passed)
        assert unique[arm].setdefault(prompts, passed) == passed
    for arm, values in registered.items():
        distinct = unique[arm].values()
        print(arm, "registered:", sum(values), len(values), "distinct:", sum(distinct), len(distinct))
```
