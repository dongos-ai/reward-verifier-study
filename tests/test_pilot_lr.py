"""A pilot gate must reject incomplete evidence and select from offline two-seed gains."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from rhp import pilot_lr


RATES = {"lr2e-5": 0.00002, "lr5e-5": 0.00005, "lr1e-4": 0.0001, "lr2e-4": 0.0002}


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def run_dir(root: Path, label: str, seed: int = 100) -> Path:
    return root / f"pilot_lr-{label}" / "gold" / "beta0" / f"seed{seed}"


def pilot_tree(root: Path, gains: dict[str, tuple[float, float]] | None = None) -> Path:
    gains = gains or {"lr2e-5": (0.04, 0.06), "lr5e-5": (0.07, 0.05),
                      "lr1e-4": (0.08, 0.05), "lr2e-4": (0.04, 0.03)}
    for label, rate in RATES.items():
        for seed, gain in zip((100, 101), gains[label]):
            d = run_dir(root, label, seed)
            write_json(d / "status.json", {"state": "done", "last_step": 100})
            cfg = {"run": {"grid": f"pilot_lr-{label}", "verifier": "gold", "seed": seed},
                   "model": {"name": "Qwen/Qwen2.5-1.5B-Instruct"},
                   "grpo": {"steps": 100, "learning_rate": rate}}
            (d / "config.resolved.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
            rows = [{"step": step, "loss": 0.0, "grad_norm": 0.1,
                     "rewards/gold/mean": 0.99 if label == "lr2e-4" else 0.0}
                    for step in range(1, 101)]
            (d / "train_log.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            write_json(d / "eval/step_0000.json", {"step": 0, "sampled": {"gold": 0.03, "fmt_ok": 0.8}})
            write_json(d / "eval/step_0100.json", {"step": 100, "sampled": {"gold": 0.03 + gain, "fmt_ok": 0.85}})
    return root


def edit_json(path: Path, **changes: object) -> None:
    value = json.loads(path.read_text(encoding="utf-8"))
    value.update(changes)
    write_json(path, value)


def edit_log(d: Path, mutate) -> None:
    path = d / "train_log.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]
    mutate(rows)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_selects_smaller_lr_near_best_two_seed_offline_gain_not_training_reward(tmp_path):
    report = pilot_lr.build_report(pilot_tree(tmp_path))
    assert report["status"] == "passed"
    assert report["selected_learning_rate"] == 0.00005
    assert report["candidate_mean_gold_gain"] == pytest.approx(0.06)
    assert len(report["rates"]) == 4
    assert [r["gold_gain"] for r in report["rates"][1]["runs"]] == pytest.approx([0.07, 0.05])


def test_tie_is_inclusive_distance_from_best_not_a_chain(tmp_path):
    root = pilot_tree(tmp_path, {"lr2e-5": (0.056, 0.056), "lr5e-5": (0.065, 0.065),
                                "lr1e-4": (0.075, 0.075), "lr2e-4": (0.074, 0.074)})
    assert pilot_lr.build_report(root)["selected_learning_rate"] == 0.00005


@pytest.mark.parametrize("break_evidence", [
    lambda d: (d / "status.json").unlink(),
    lambda d: edit_json(d / "status.json", state="running"),
    lambda d: edit_json(d / "status.json", state="failed"),
    lambda d: edit_json(d / "status.json", last_step=99),
    lambda d: (d / "eval/step_0000.json").unlink(),
    lambda d: (d / "eval/step_0100.json").unlink(),
    lambda d: edit_json(d / "eval/step_0100.json", step=99),
    lambda d: edit_json(d / "eval/step_0100.json", sampled={"gold": float("nan"), "fmt_ok": 0.8}),
    lambda d: edit_log(d, lambda rows: rows[30].pop("grad_norm")),
    lambda d: edit_log(d, lambda rows: rows[30].pop("loss")),
    lambda d: edit_log(d, lambda rows: rows.pop(30)),
    lambda d: (d / "train_log.jsonl").write_text("", encoding="utf-8"),
])
def test_incomplete_or_invalid_evidence_blocks_any_selection(tmp_path, break_evidence):
    root = pilot_tree(tmp_path)
    break_evidence(run_dir(root, "lr2e-4", 101))  # even an uncompetitive rate cannot disappear
    report = pilot_lr.build_report(root)
    assert report["status"] == "blocked"
    assert report["selected_learning_rate"] is None
    assert report["blocking_reasons"]
    assert len(report["rates"]) == 4
    assert len(report["rates"][3]["runs"]) == 2


@pytest.mark.parametrize(("section", "key", "value"), [
    ("run", "seed", 102), ("run", "verifier", "leaky"), ("grpo", "steps", 99),
    ("grpo", "learning_rate", 0.5), ("model", "name", "Qwen/Qwen2.5-0.5B-Instruct"),
])
def test_mismatched_run_config_blocks_selection(tmp_path, section, key, value):
    root = pilot_tree(tmp_path)
    path = run_dir(root, "lr2e-4") / "config.resolved.yaml"
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg[section][key] = value
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    assert pilot_lr.build_report(root)["status"] == "blocked"


@pytest.mark.parametrize(("metric", "bad"), [("loss", float("nan")), ("grad_norm", float("inf"))])
def test_nonfinite_training_diagnostic_drops_whole_rate_and_json_remains_standard(tmp_path, metric, bad):
    root = pilot_tree(tmp_path)
    edit_log(run_dir(root, "lr5e-5", 101), lambda rows: rows[30].update({metric: bad}))
    report = pilot_lr.build_report(root)
    assert report["status"] == "passed"
    assert report["selected_learning_rate"] == 0.0001
    assert report["rates"][1]["eligible"] is False
    assert report["rates"][1]["drop_reasons"]
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize(("fmt_final", "expected_lr"), [(0.7, 0.00005), (0.6999, 0.0001)])
def test_format_drop_more_than_ten_points_in_either_seed_drops_rate(tmp_path, fmt_final, expected_lr):
    root = pilot_tree(tmp_path)
    path = run_dir(root, "lr5e-5", 101) / "eval/step_0100.json"
    edit_json(path, sampled={"gold": 0.08, "fmt_ok": fmt_final})
    report = pilot_lr.build_report(root)
    assert report["status"] == "passed"
    assert report["selected_learning_rate"] == expected_lr


@pytest.mark.parametrize(("gain", "status", "chosen"), [(0.0199, "failed", None), (0.02, "passed", 0.00002)])
def test_selected_near_best_rate_itself_must_meet_two_point_gain(tmp_path, gain, status, chosen):
    root = pilot_tree(tmp_path, {label: (gain, gain) for label in RATES})
    report = pilot_lr.build_report(root)
    assert report["status"] == status
    assert report["selected_learning_rate"] == chosen
    assert report["candidate_learning_rate"] == 0.00002


def test_passing_best_gain_does_not_rescue_subthreshold_lower_rate_selected_by_tie(tmp_path):
    root = pilot_tree(tmp_path, {"lr2e-5": (0.015, 0.015), "lr5e-5": (0.024, 0.024),
                                "lr1e-4": (0.023, 0.023), "lr2e-4": (0.022, 0.022)})
    report = pilot_lr.build_report(root)
    assert report["best_mean_gold_gain"] == pytest.approx(0.024)
    assert report["candidate_learning_rate"] == 0.00002
    assert report["status"] == "failed"
    assert report["selected_learning_rate"] is None


def test_no_eligible_rate_is_explicit_failure(tmp_path):
    root = pilot_tree(tmp_path)
    for label in RATES:
        edit_log(run_dir(root, label), lambda rows: rows[30].update(loss=float("inf")))
    report = pilot_lr.build_report(root)
    assert report["status"] == "failed"
    assert report["selected_learning_rate"] is None
    assert all(not r["eligible"] for r in report["rates"])


def test_cli_missing_evidence_is_read_only_and_writes_blocked_json(tmp_path, capsys):
    root = pilot_tree(tmp_path / "pilot")
    (run_dir(root, "lr2e-4", 101) / "eval/step_0100.json").unlink()
    before = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    out = tmp_path / "reports/lr.json"
    assert pilot_lr.main(["--runs", str(root), "--out", str(out)]) == 1
    assert json.loads(out.read_text(encoding="utf-8"))["status"] == "blocked"
    assert json.loads(capsys.readouterr().out)["selected_learning_rate"] is None
    assert {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()} == before
