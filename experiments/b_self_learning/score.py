"""Score a closed 9B sequential writer run using the published native readout."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
import tarfile
from tempfile import TemporaryDirectory

import torch

import active9_tables
import fit_active9
import score_active9 as prior
from experiments.b_self_learning.data import POOL_ARCHIVE_SHA, build_acquisition, read_pool
from selffold.records import digest, file_sha

ARMS = ("active", "random")
ENDPOINTS = (("baseline", 0), ("active", 2), ("random", 2), ("active", 4), ("random", 4))
METRICS = ("rows", "defaults", "next", "joint")
BANK_PREFIX = "self-fold-active9-bank-20261202"
DEFAULT_ARCHIVE = fit_active9.prior.ROOT / "provenance/active9_20261202/active9-evidence.tgz"


def read(path):
    return json.loads(path.read_bytes())


def archived_bank(archive):
    if file_sha(archive) != POOL_ARCHIVE_SHA:
        raise ValueError("Archived bank source differs")
    with TemporaryDirectory() as temp, tarfile.open(archive) as ar:
        folder = Path(temp)
        for name in ("scores.npz", "native.json", "calls.json", "host.json", "bank_binding.json"):
            (folder / name).write_bytes(ar.extractfile(f"{BANK_PREFIX}/{name}").read())
        return active9_tables.load_bank(folder)


def transition(before, after):
    change = prior.change(before, after)
    change["gained_ids"] = sorted(k for k in after if after[k] and not before[k])
    change["lost_ids"] = sorted(k for k in after if not after[k] and before[k])
    change["net"] = change["gained"] - change["lost"]
    return change


def verify_recovery(run):
    """Authenticate the uninterrupted prefixes and all unchanged optimizer receipts."""
    receipt = read(run / "interruption.json")
    original = receipt["original_manifest"]
    interrupted = run.parent / "interrupted"
    counts = {"reports.jsonl": 384, "retention.jsonl": 128}
    if receipt["extra_optimizer_updates"] != 0 or receipt["prefix_records"] != counts:
        raise ValueError("Unexpected recovery boundary")
    archived_script = run.parent / "resume_evaluation.py"
    if file_sha(archived_script) != receipt["script_sha256"]:
        raise ValueError("Recovery source differs from its recorded hash")
    if read(interrupted / "failure.json") != receipt["failure"]:
        raise ValueError("Original failure differs from recovery receipt")
    expected = set(fit_active9.manifest(run)) - {"interruption.json", "backbone.json"}
    if set(original) != expected | {"failure.json"}:
        raise ValueError("Incomplete original training manifest")
    for name, checksum in original.items():
        path = (interrupted if name in {*counts, "failure.json"} else run) / name
        if file_sha(path) != checksum:
            raise ValueError(f"Original training evidence changed for {name}")
    for name, count in counts.items():
        prefix = (interrupted / name).read_bytes()
        if len(prefix.splitlines()) != count or not (run / name).read_bytes().startswith(prefix):
            raise ValueError(f"Changed reports at evaluation recovery boundary in {name}")
    return dict(original_fit_completed_all_updates=True, original_fit_completed_final_backbone_check=False,
                unchanged_original_records=counts, extra_optimizer_updates=0,
                recovery_script_sha256=receipt["script_sha256"],
                backbone_comparison_scope=read(run / "backbone.json")["scope"])


def verify_training(run, archive, panels, seal):
    """Reconstruct self-targets and connect each eight-example update to its endpoint."""
    if read(run / "closed.json") != fit_active9.manifest(run) or (run / "failure.json").exists():
        raise ValueError("Training run is incomplete or has changed")
    binding = read(run / "binding.json")
    if (binding["phase"], binding["seal"], binding["evidence"], binding["parent"]) != (
        "fit", seal, POOL_ARCHIVE_SHA, fit_active9.PARENT_SHA
    ):
        raise ValueError("Run was not fitted under the requested seal")
    script = subprocess.check_output(["git", "-C", str(fit_active9.prior.ROOT), "show",
                                      f"{seal}:experiments/b_self_learning/fit.py"])
    if sha256(script).hexdigest() != binding["script"]:
        raise ValueError("Fit script differs from sealed source")
    backbone = read(run / "backbone.json")
    if backbone["before"] != backbone["after"] or read(run / "host.json")["base"] != backbone["before"]:
        raise ValueError("Frozen backbone changed")
    if read(run / "parity.json")["exact"] != 8:
        raise ValueError("Starting writer parity failed")
    if read(run / "evaluation_panel.json") != dict(
        split="final", input_hashes={q["id"]: digest(q["prompt"]) for q in panels["final"]},
        parent=fit_active9.ENDPOINT_SHA, parameters=fit_active9.PARAMETERS
    ):
        raise ValueError("Final evaluation inputs differ")
    samples, acquisition = build_acquisition(panels["pool"], read_pool(archive, panels["pool"]))
    if digest(samples) != digest(read(run / "training_targets.json")) or (
        digest(acquisition) != digest(read(run / "acquisition.json"))
    ):
        raise ValueError("Self-training inputs differ from the archived starting reports")
    budgets = read(run / "budget.json")
    if set(budgets) != set(ARMS) or budgets["active"] != budgets["random"] or len(budgets["active"]) != 4:
        raise ValueError("Arms did not have four matched budgets")
    training = prior.lines(run / "training.jsonl")
    if len(training) != 8 or {r["arm"] for r in training} != set(ARMS):
        raise ValueError("Expected four updates per arm")
    chains = {}
    for arm in ARMS:
        steps = [r for r in training if r["arm"] == arm]
        if [r["step"] for r in steps] != [1, 2, 3, 4]:
            raise ValueError("Nonsequential training lineage")
        head = fit_active9.ENDPOINT_SHA
        chains[arm] = []
        for step, r in enumerate(steps, 1):
            wave = 1 if step <= 2 else 2
            start = 8 * ((step - 1) % 2)
            ids = [q["id"] for q in samples[arm][wave][start:start + 8]]
            expected_file = f"{arm}_{step}.npz"
            if (r["wave"], r["ids"], r["file"], r["previous"]) != (wave, ids, expected_file, head):
                raise ValueError("Wrong wave, selected examples, or parent checkpoint")
            head = file_sha(run / expected_file)
            budget = r["budget"]
            if (r["endpoint"] != head or budget != budgets[arm][step - 1] or budget["examples"] != 8
                or not 0 < budget["supervised"] <= budget["nonpad"] <= budget["padded"]
                or not math.isfinite(r["loss"]) or not math.isfinite(r["grad_norm"])):
                raise ValueError("Invalid endpoint, token budget or gradient receipt")
            chains[arm].append(dict(step=step, wave=wave, sha256=head, budget=budget))
    recovery = verify_recovery(run) if (run / "interruption.json").exists() else None
    return dict(parent_sha256=fit_active9.ENDPOINT_SHA, arms=chains, reports_per_arm=32, recovery=recovery,
                updates_per_arm=4, selected_by_menu=acquisition["choices"],
                exact_token_budgets_matched=True)


def metric_table(rows, by_wave):
    return {
        wave: {m: sum(rows[t][m] for t in ids) for m in METRICS} | {"tables": len(ids)}
        for wave, ids in by_wave.items()
    }


def summarize(queries, reports, probes, bank):
    table_menu = {q["table_id"]: q["menu"] for q in queries}
    by_wave = {name: sorted(t for t, menu in table_menu.items() if menu // 4 == i)
               for i, name in enumerate(("wave1", "wave2"))}
    if any(len(ids) != 16 for ids in by_wave.values()) or len(table_menu) != 32:
        raise ValueError("Expected two disjoint 16-table menu blocks")
    for lines in (reports, probes):
        if {(r["arm"], r["step"]) for r in lines} != set(ENDPOINTS) or any(r["split"] != "final" for r in lines):
            raise ValueError("Expected five complete frozen final endpoints")
    anchors = prior.anchors(queries, bank)
    result = dict(anchors=anchors, held_out_tables=by_wave, endpoints={}, comparisons={}, decisions={})
    joint, skills = {}, {}
    for key in ENDPOINTS:
        arm, step = key
        raw = [r for r in reports if (r["arm"], r["step"]) == key]
        measured = [r for r in probes if (r["arm"], r["step"]) == key]
        if len(raw) != len(queries) or len(queries) != 128:
            raise ValueError("Duplicate or missing reports")
        for r in measured:
            margin = (r["logits_a"] - r["logits_b"]) * (1 if r["expected"] == "A" else -1)
            if margin != r["margin"] or r["correct"] != (r["predicted"] == r["expected"] and margin > 0):
                raise ValueError("Skill verdict inconsistent with native token or signed margin")
        tables = prior.measures(queries, {r["id"]: r for r in raw}, bank)
        skills[key] = prior.retention("final", measured)
        joint[key] = {panel: {t: v["joint"] for t, v in group.items()} for panel, group in tables.items()}
        result["endpoints"][f"{arm}/{step}"] = dict(
            table_counts={panel: metric_table(group, by_wave) for panel, group in tables.items()},
            table_outcomes=tables,
            skill_items=skills[key],
        )
    baseline = ("baseline", 0)
    for arm in ARMS:
        for step in (2, 4):
            key = arm, step
            old = joint[baseline]
            now = joint[key]
            canonical = transition(old["neighbor"], now["neighbor"])
            families = {f: transition(v, skills[key][f]) for f, v in skills[baseline].items()}
            movements = {}
            for name, ids in by_wave.items():
                before = joint[arm, 2] if step == 4 and name == "wave1" else old
                movements[name] = transition({t: before["target"][t] for t in ids},
                                             {t: now["target"][t] for t in ids})
            result["comparisons"][f"{arm}/{step}"] = dict(
                target=movements, wave1_reference_step=2 if step == 4 else 0,
                wave2_reference_step=0, canonical_from_zero=canonical, skills_from_zero=families)
            if step == 4:
                wave1_delta, wave2_delta = movements["wave1"], movements["wave2"]
                checks = dict(
                    anchors_29_of_32=min(anchors.values()) >= 29,
                    wave2_gain_at_least_two=wave2_delta["net"] >= 2,
                    no_wave1_target_loss_since_step2=wave1_delta["lost"] == 0,
                    no_baseline_canonical_loss=canonical["lost"] == 0,
                    no_baseline_skill_loss=all(d["lost"] == 0 for d in families.values()),
                )
                result["decisions"][arm] = dict(checks=checks, qualifies=all(checks.values()))
    result["active_vs_random"] = {
        step: transition(joint["random", step]["target"], joint["active", step]["target"])
        for step in (2, 4)
    }
    result["active_advantage"] = result["decisions"]["active"]["qualifies"] and result["active_vs_random"][4]["net"] > 0
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    p.add_argument("--seal", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.set_default_device("cpu")
    torch.set_num_threads(1)
    panels = active9_tables.dataset()
    training = verify_training(args.run, args.archive, panels, args.seal)
    result = summarize(panels["final"], prior.lines(args.run / "reports.jsonl"),
                       prior.lines(args.run / "retention.jsonl"), archived_bank(args.archive))
    result.update(training=training, seal=args.seal, run_sha256=file_sha(args.run / "closed.json"),
                  archived_bank_source_sha256=POOL_ARCHIVE_SHA)
    prior.write(args.out, result)


if __name__ == "__main__":
    main()
