"""Audit what survives a genuinely different visible assignment.

This breakdown is descriptive. Keep both the all-pairs denominator and
the consequences of conditioning on earlier success. A full-vocabulary
first token is a separate check, including decisions with tied A/B scores.
"""

from collections import Counter

from experiments.relay_distillation import role_sources_receipts as r, role_sources_score_b as scoring
from experiments.relay_distillation import role_sources_panel as p, role_sources_routes as routes
from experiments.relay_distillation import role_sources_units as u
from experiments.relay_distillation.active_edit_panel import require


def matched(mode, scores, twins, exact):
    full = scores[mode + ".late"]
    cross = scores[mode + ".cross.visible"]
    text = scores[mode + ".text"]
    hidden = scores["P.none"]
    exact_units = {k for k in twins if exact[mode][k[:2]]}

    def witnesses(fn):
        local = {k for k in exact_units if fn(full[k]) and not fn(text[k]) and not fn(hidden[k])}
        oriented = [k for k in local if k < twins[k] and twins[k] in local]
        paired = {k for k in oriented if fn(cross[k]) and fn(cross[twins[k]])}
        return local, oriented, paired

    local, aligned, passed = witnesses(lambda x: x.complete)
    greedy, _, top = witnesses(lambda x: x.greedy_hits == 16)
    directions = [side for k in aligned for side in (k, twins[k])]
    equivalent = ("text", "pre", "last8", "late", "split", "yoke")
    by_mode = {name: sum(scores[mode+"."+name][k].complete for k in exact_units) for name in equivalent}
    joint_pattern = Counter((cross[k].target and cross[twins[k]].target,
                             cross[k].protected and cross[twins[k]].protected) for k in aligned)
    pairs = {key: joint_pattern[flags] for key, flags in (
        ("target_and_rows", (True, True)), ("rows_only", (False, True)),
        ("target_only", (True, False)), ("neither", (False, False)))}
    require(pairs["target_and_rows"] == len(passed), "Incorrect joint crossing count")
    return dict(exact_units=len(exact_units), complete_on_exact=by_mode, local=len(local),
                aligned_pairs=len(aligned), crossed_both_directions=pairs,
                scored_against_visible=u.total(cross[k] for k in directions),
                scored_against_original=u.total(scores[mode+".cross"][k] for k in directions),
                local_and_top=len(local & greedy), crossed_and_top=len(passed & top),
                top_local=len(greedy), top_crossed=len(top),
                top_both_orders=sum(c == 0 and (t, 1, j) in top for t, c, j in top),
                top_crossed_ids=[list(k) for k in sorted(top)],
                signed_strict_ids=[list(k) for k in sorted(passed)])


def examples(crossed, twins, raw):
    result = []
    for key in crossed:
        for t, c, j in (tuple(key), twins[tuple(key)]):
            for d in p.ORDERS:
                rid = f"{t}-c{c}-d{d}"
                record = raw[rid]
                edit = record["edits"][p.OPS[j]]
                for condition in ("P4.late", "P4.cross"):
                    mask = int(t[-2:]) if condition == "P4.late" else 15-int(t[-2:])
                    votes = edit["cells"][condition]["votes"]
                    margins, other = [], []
                    for n, (a, b, top) in enumerate(votes):
                        row, order = divmod(n, 2)
                        goal = d if row == j else (mask >> row) & 1
                        margins.append((a-b) if goal == order else (b-a))
                        if top != u.LABELS[goal ^ order]:
                            other.append(dict(row=row, order=order, top_id=top))
                    require(len(margins) == 8 and min(margins) > 0, "Incorrect example")
                    result.append(dict(id=rid, j=j, condition=condition, visible_mask=mask,
                                       tail=edit["tails"]["P"]["sha256"], margins=margins, other=other))
    return result


def compare_supplied(raw, twins, exact, scores):
    """Check that the two inputs and native judgments agree when writing was exact."""
    counts = {}
    for mode in ("P4", "Z4"):
        n = 0
        for t, c, j in twins:
            if not exact[mode][t, c]:
                continue
            for d in p.ORDERS:
                record = raw[f"{t}-c{c}-d{d}"]
                cells = record["edits"][p.OPS[j]]["cells"]
                if record["text_sha256"][mode] == record["text_sha256"]["S4"]:
                    for suffix in (".late", ".last8", ".text", ".pre", ".split", ".cut"):
                        require(cells["S4"+suffix] == cells[mode+suffix], "Same report changed behavior")
                    n += 1
        counts[mode] = n
    return dict(same_text_donor_edits=counts, supplied_to_generated=u.compare(
        scores["S4.late"], scores["P4.late"], twins))


def main():
    panels = r.banks()
    writer = r.written(panels)
    raw = routes.verified(panels, writer)
    scores, twins, exact = scoring.outcomes(panels, writer, raw)
    stats = {mode: matched(mode, scores, twins, exact) for mode in routes.FOUR}
    stats["examples"] = examples(stats["P4"]["signed_strict_ids"], twins, raw)
    stats["supplied"] = compare_supplied(raw, twins, exact, scores)
    stats["vocabulary"] = dict(tokenizer_sha256=r.read(r.PIN)["native"]["host"]["identity"]["files"]["tokenizer.json"],
                               tokens={"A": u.LABELS[0], "B": u.LABELS[1], "The": 651})
    require(stats["vocabulary"]["tokenizer_sha256"]
            == "3f289bc05132635a8bc7aca7aa21255efd5e18f3710f43e3cdb96bcd41be4922",
            "The token lookup used a different vocabulary")
    p.save_once(p.HERE / "crossed_reports.json", stats)
    for mode in routes.FOUR:
        print(mode, stats[mode]["crossed_both_directions"], stats[mode]["top_crossed"])
    print(stats["supplied"]["same_text_donor_edits"])


if __name__ == "__main__":
    main()
