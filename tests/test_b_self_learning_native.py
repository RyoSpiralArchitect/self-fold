"""The archived native fork must not treat donor-invariant agreement as a label."""
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def test_archived_self_labels_and_state_collision_ceiling(tmp_path):
    out = tmp_path / "replay.json"
    cmd = ROOT / "experiments/b_self_learning/native.py"
    archive = ROOT / "provenance/report_sweep_20261202/text-and-score-receipts.tgz"
    subprocess.run([sys.executable, cmd, archive, out], check=True)
    evidence = ROOT / "provenance/b_self_learning_20261203/native/result.json"
    assert out.read_bytes() == evidence.read_bytes()
    data = json.loads(out.read_text())
    audit = data["audit"]["all"]
    assert audit["agreeing"] == 339
    assert audit["opposed_pairs_both_available"]["agreed_views"] == 159
    assert audit["opposed_names"]["agreed_views"] == [0, 192]
    assert audit["admitted_groups"] == data["learning"]["external_reader_steps"] == 0
    joint = data["collisions"]["both_candidate_queries"]
    assert joint["updated_state"]["colliding_opposed_pairs"] == 171
    assert joint["updated_state"]["table_ceiling"] == 0
