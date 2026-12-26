"""Descriptive source checks on the closed data. These do not change the main tests."""

from collections import Counter
from itertools import product

from experiments.relay_distillation import role_sources_cross as cross, role_sources_factors as f
from experiments.relay_distillation import role_sources_panel as p, role_sources_receipts as r
from experiments.relay_distillation import role_sources_routes as routes, role_sources_score_b as scoring
from experiments.relay_distillation import role_sources_units as u
from experiments.relay_distillation.active_edit_panel import require


def shared(panels, raw):
    """Compare actual bytes across the two studies via the archived digests."""
    n = 0
    for row, grid in cross.verified(panels):
        # The move verifier requires identical headers across all directions on a table.
        if (row["i"], row["j"]) != p.MOVES[0]:
            continue
        header = row["inputs"]
        for key, code in cross.ROLE.items():
            b = raw[grid[key]["id"]]
            for akey, bkey in ((code, "P"), ("rows", "S4"), ("opposite_rows", "S4.twin")):
                require(header["captures"][akey] == b["captures"][bkey], "Capture differs between parts")
            require(b["questions"] == header["questions"], "Question mismatch between parts")
            for cmd in p.OPS:
                a = header["updates"]
                after = b["edits"][cmd]
                require(a[code][cmd]["sha256"] == after["tails"]["P"]["sha256"]
                        and a["rows"][cmd] == after["tails"]["S4"], "Edited tail mismatch between parts")
                n += 1
    require(n == 1536, "Missing shared edits")
    return n


def components(scores, keys, exact):
    """Which subproblem already worked when each side was read on its own?"""
    out = {}
    for mode, step in product(routes.FOUR, ("late", "split")):
        hidden = scores["P.none" if step == "late" else "role.none"]
        report = scores[mode+".text"]
        name = f"{mode}.{step}"
        valid = [k for k in keys if exact[mode][k[:2]]]
        local = [k for k in valid if scores[name][k].complete
                 and not hidden[k].complete and not report[k].complete]
        out[name] = dict(exact=len(valid), local=len(local),
                         standalone_target_plus_rows=sum(hidden[k].target and report[k].protected for k in local),
                         standalone_target=sum(hidden[k].target for k in local),
                         standalone_rows=sum(report[k].protected for k in local),
                         hidden_to_combined=u.compare(hidden, scores[name], valid),
                         report_to_combined=u.compare(report, scores[name], valid))
    return out


def role_free(result, keys):
    """One donor flip with no visible roles, at the same fixed orders."""
    out = {}
    for probe, axis in product(("rows", "bare", "opposite_rows"), ("editor", "supplier")):
        suffix = ".visible" if probe == "opposite_rows" else ""
        left, right = (result[f"{probe}/{s}"+suffix] for s in p.ORDERS)
        # Editor-only switch keeps the absolute four-position supplier fixed.
        # The common visible assignment and the no-prefix read have no owner.
        out[f"{probe}_{axis}"] = f.count_labels(
            (f.changed(left[k], right[k], axis == "editor", 0), left[k].protected and right[k].protected)
            for k in keys)
    return out


def rescued(scores, keys):
    before, after = scores["copy"]["0010"], scores["four"]["0010"]
    result = {}
    for label, good, other in (("gained", after, before), ("lost", before, after)):
        subset = sorted(k for k in keys if good[k].complete and not other[k].complete)
        result[label] = dict(n=len(subset), nouns=dict(Counter(u.noun(k) for k in subset)),
                             changes={route: u.compare(scores["copy"][route], scores["four"][route], subset)
                                      for route in ("0000", "0010", "0011", "1010", "rows/0", "bare/0")})
    return result


def detail(panels, raw):
    b, twins, exact = scoring.outcomes(panels, r.written(panels), raw)
    result = dict(confirmed_shared_edits=shared(panels, raw), components=components(b, twins, exact))
    _, subset = u.qualification(panels)
    a = f.score_moves(panels)
    for name, keys in (("all", set(a["copy"]["0000"])), ("qualified", subset)):
        result[name] = dict(no_visible_roles={g: role_free(a[g], keys) for g in p.GAINS},
                            historical_transitions=rescued(a, keys))
    return result


if __name__ == "__main__":
    panels = r.banks()
    result = detail(panels, routes.verified(panels, r.written(panels)))
    p.save_once(p.HERE / "attribution.json", result)
    print(result["confirmed_shared_edits"], "shared pre-patch edits")
