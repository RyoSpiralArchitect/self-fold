"""Audit concurrent damage and its persistence after all decisions are sealed.

Neither extra alarm is a selection rule. Only the original across-row
and across-order relation was visible during candidate selection.
"""

from collections import Counter, defaultdict

from provenance.active_edit_20261217.audit import actions, check, policy, read
from provenance.donor_selection_20261217.audit import unit_id
from provenance.eight_updates_20261222.copy_drift import agreement, alerts
from .audit import FITS, HERE, check_relation, paired
from .tables import export


def protected(votes, j):
    return tuple(tuple(left + right) for r, (left, right) in enumerate(zip(*votes, strict=True)) if r != j)


def flags(base, answer, j):
    """Two audited checks and the original selection flag, with no correct answers."""
    before, after = protected(base, j), protected(answer, j)
    onset, drift = alerts(before, after)
    return dict(flag=check_relation(answer, j), split=not agreement(after), onset=onset, drift=drift)


def events(stage):
    """Make one record per move, fit and step. Open keys for retrospective accuracy."""
    steps = (1, 2, 6, 8) if stage == "evaluate" else (int(stage[-1]),)
    labels = {f"{m}_s{t}": (m, t) for m in FITS for t in steps}
    for key, pair, block in paired(stage, ["copy", *labels]):
        i, j = key[-2:]
        def choices(label):
            return [actions(c, row["cells"][label]) for c, row in pair]
        base = choices("copy")
        before = protected(base, j)
        clean = agreement(before)
        rows, roles = zip(*(policy(c) for c, _ in pair), strict=True)
        check(rows[0] == rows[1] and roles[0] != roles[1], key)
        truth = tuple((rows[0][r],)*4 for r in range(4) if r != j)
        held = before == truth
        for label, (model, step) in labels.items():
            answer = choices(label)
            tested = flags(base, answer, j)
            after = protected(answer, j)
            lost = held and after != truth
            target = all(v[j] == [role]*2 for v, role in zip(answer, roles, strict=True))
            failed = not target or after != truth
            check(not (tested["flag"] and not failed), key)
            check(not tested["onset"] or tested["drift"], "Inconsistent baseline")
            yield (unit_id(key), model, step), dict(
                directions=1, copy_clean=clean, copy_held=held, unanimous_wrong=clean and not held,
                failed=failed, target_failed=not target, **tested, silent=failed and not tested["flag"],
                losses=lost, lost_origin=lost and any(v[i] != [rows[0][i]]*2 for v in answer),
                loss_with_target=lost and target,
                onset_hits=lost and tested["onset"], onset_false=tested["onset"] and not lost,
                onset_misses=lost and not tested["onset"], drift_hits=lost and tested["drift"],
                drift_false=tested["drift"] and not lost, drift_misses=lost and not tested["drift"])


def persistence(observations):
    """Separate persisting damage at six from damage that appears after the check."""
    for step in (1, 2):
        for model in FITS:
            counts = Counter()
            for (uid, m, t), current in observations.items():
                if m != model or t != step or not current["copy_held"]:
                    continue
                end = observations[uid, m, 6]
                counts.update(protected_at_copy=1, early_alarm=current["drift"],
                              early_loss=current["losses"], later_loss=end["losses"],
                              persists=current["losses"] and end["losses"],
                              repaired=current["losses"] and not end["losses"],
                              newly_lost=not current["losses"] and end["losses"],
                              later_loss_with_alarm=current["drift"] and end["losses"],
                              later_loss_without_alarm=not current["drift"] and end["losses"])
            check(counts["later_loss"] == counts["persists"] + counts["newly_lost"] and
                  counts["early_loss"] == counts["persists"] + counts["repaired"], model)
            yield dict(step=step, fit=model, **counts)


def analyze():
    result = read(HERE / "result.json")
    all_counts, summary = [], []
    for stage in ("look1", "look2", "evaluate"):
        panel = "field" if stage == "evaluate" else "brook"
        records = dict(events(stage))
        counts = defaultdict(Counter)
        losses = set()
        for (uid, model, step), row in records.items():
            counts[step, model].update(row)
            if row["losses"]:
                losses.add((uid, model, step))
        if stage == "evaluate":
            check({(uid, f"{model}_s{t}") for uid, model, t in losses} ==
                  {(ev["direction"], ev["fit"]) for ev in result["events"]}, "Field damage")
            export("persistence", persistence(records))
        else:
            decisions = read(HERE / stage / "decision.json")
        totals = defaultdict(Counter)
        for (step, model), data in sorted(counts.items()):
            if stage != "evaluate":
                pool, seed, _ = model.split("_")
                check(data["flag"] == decisions["choices"][seed]["alerts"][pool], model)
            else:
                measured = result["candidates"][f"{model}_s{step}"]
                check(data["directions"]-data["failed"] == measured["full"] and
                      data["directions"]-data["target_failed"] == measured["target"] and
                      data["losses"] == measured["losses"], model)
            all_counts.append(dict(panel=panel, step=step, fit=model, **data))
            totals[step].update(data)
        for step, total in totals.items():
            n = result["coverage"]["test" if stage == "evaluate" else "inspect"]["directions"]
            check(total["directions"] == n*len(FITS), "Stage volume")
            summary.append(dict(panel=panel, step=step, **total,
                                distinct_losses=len({u for u, _, t in losses if t == step}),
                                alert_free=sum(counts[step, m]["drift"] == 0 for m in FITS),
                                split_free=sum(counts[step, m]["split"] == 0 for m in FITS)))
    export("signal_counts", all_counts)
    export("detection", summary)
    return summary


if __name__ == "__main__":
    for row in analyze():
        print(*(row[k] for k in ("panel", "step", "directions", "losses", "drift_hits",
                                 "drift_false", "drift_misses", "alert_free")))
