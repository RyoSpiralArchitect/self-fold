"""Lock the permitted phase after replaying every recorded pilot choice."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from verify_teacher import verify


def decide(pilot_dir):
    result = verify(pilot_dir)
    entry = {
        "teacher_result_sha256": sha256((pilot_dir/"result.json").read_bytes()).hexdigest(),
        "teacher_closure_sha256": sha256((pilot_dir/"closed.json").read_bytes()).hexdigest(),
        "common_strict_development_tables": result["jointly_strict"],
        "mode": "fitting_only",
        "final_floors": None,
    }
    if result["calibrated"]:
        targets = [f"set{i}" for i in range(4)]
        entry["mode"] = "qualification_possible"
        entry["final_floors"] = {
            "common_strict_tables_out_of_16": 12,
            "each_target_reversals_out_of_16": {
                op: 14 if all(form["opposed_target_tables"][op]==4 for form in result["form"].values()) else 12
                for op in targets
            },
            "minimum_net_gain_against_untrained_and_zero_routes": 4,
            "absolute_floor_applies_to": ["full_teacher", "direct", "supplied_faithful"],
            "form_panels": ["familiar", "held_out"],
            "opposed_substitution": "Require the donor answer and three preserved rows on every claimed common strict table.",
            "generated_report_comparison": "Require qualified direct and faithful controls with the same cue.",
        }
    return entry


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot_dir",type=Path)
    parser.add_argument("decision",type=Path)
    args = parser.parse_args()
    payload = json.dumps(decide(args.pilot_dir), sort_keys=True, indent=2)+"\n"
    if args.decision.exists():
        if args.decision.read_text()!=payload:
            raise ValueError("Different decision already exists")
    else:
        with args.decision.open("x") as output:
            output.write(payload)
    print(payload, end="")
