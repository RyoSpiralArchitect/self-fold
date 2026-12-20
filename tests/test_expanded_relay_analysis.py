import tarfile

import pytest

from experiments.relay_distillation import expanded_analysis as analysis


@pytest.fixture(scope="module")
def cpu_panel(tmp_path_factory):
    directory = tmp_path_factory.mktemp("expanded-overlap")
    assert analysis.digest(analysis.CPU_ARCHIVE) == analysis.CPU_SHA
    with tarfile.open(analysis.CPU_ARCHIVE) as archive:
        archive.extractall(
            directory,
            members=[m for m in archive if m.name.startswith("evaluation/")],
            filter="data",
        )
    return analysis.load_routes(directory / "evaluation", cpu=True)


def test_reference_grid_reproduces_cell_and_table_units(cpu_panel):
    keys = sorted(cpu_panel["teacher"])
    result = analysis.score_panel(keys, cpu_panel)
    route = result["routes"]["trained"]
    assert (route["all"]["count"], route["all"]["correct"], route["all"]["ties"]) == (
        1536,
        500,
        542,
    )
    assert route["binding"]["tables"] == 4 and route["binding"]["strict_tables"] == []
    assert route["binding"]["opposed_pairs"] == 128
    assert set(route["binding"]["reversal_tables_by_address"]) == {
        f"set{i}" for i in range(4)
    }
    assert all(
        not ids for ids in route["binding"]["reversal_tables_by_address"].values()
    )
    assert route["stages"]["preserved"]["count"] == 768
    weighted = result["teacher_distribution_losses_nats"]["equal_stage_kl"]
    assert weighted["trained"] == pytest.approx(0.65379, abs=0.00001)
    assert weighted["constant_half"] == pytest.approx(0.65060, abs=0.00001)


def test_opposed_table_requires_correct_choices_at_both_donors_and_orders(cpu_panel):
    # Give every row one correct sign, then tie just one edited answer:
    # one strict table and one reversal at that address must disappear.
    ideal = [
        dict(r, margin=1.0 if r["gold"] == "A" else -1.0)
        for r in cpu_panel["teacher"].values()
    ]
    target = next(r for r in ideal if r["op"] == "set1" and r["row"] == 1)
    target["margin"] = 0.0
    summary = analysis.paired_tables(ideal)
    assert len(summary["strict_tables"]) == 3
    assert target["table"] not in summary["reversal_tables_by_address"]["set1"]
    assert len(summary["reversal_tables_by_address"]["set1"]) == 3
    assert len(summary["reversal_tables_by_address"]["set0"]) == 4
    assert summary["correct_opposed_pairs"] == summary["opposed_pairs"] - 1


def test_backend_comparison_checks_query_identity(cpu_panel):
    keys = sorted(cpu_panel["teacher"])
    same = analysis.compare_backend(cpu_panel, cpu_panel, keys)
    assert all(
        v["identical_sign_including_ties"] == 1536 and v["max_abs_margin_delta"] == 0
        for v in same.values()
    )
    key = keys[0]
    altered = dict(cpu_panel, trained=dict(cpu_panel["trained"]))
    altered["trained"][key] = dict(altered["trained"][key], prompt_sha256="changed")
    with pytest.raises(ValueError, match="differ between backends"):
        analysis.compare_backend(cpu_panel, altered, keys)


def test_replay_rejects_changed_logit_bytes(tmp_path):
    with tarfile.open(analysis.CPU_ARCHIVE) as archive:
        archive.extractall(
            tmp_path,
            members=[m for m in archive if m.name.startswith("evaluation/")],
            filter="data",
        )
    root = tmp_path / "evaluation"
    raw = next((root / "teacher").glob("*.jsonl"))
    with raw.open("ab") as out:
        out.write(b"\n")
    with pytest.raises(ValueError, match="Changed receipt"):
        analysis.load_routes(root, cpu=True)
