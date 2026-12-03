"""Read-only learning-rate gate for the fixed RUNBOOK section 3.1 pilot.

Run ``python -m rhp.pilot_lr --runs runs/pilot_lr --out reports/pilot_lr/gate2a.json``.
Exit 0 means the gate passed; exit 1 means blocked evidence or a failed gate. No run,
config or evaluation is changed. Training rewards never enter learning-rate selection.

The tie rule compares every eligible rate with the best two-seed mean offline gold
gain: choose the smallest rate within 0.01 of that best gain, inclusive. It does not
chain successively close rates. The selected rate itself must then gain at least 0.02.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any, Sequence

import yaml


RATES = (("lr2e-5", 2e-5), ("lr5e-5", 5e-5), ("lr1e-4", 1e-4), ("lr2e-4", 2e-4))
SEEDS = (100, 101)
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
# Decimal rate differences can straddle an inclusive boundary by a floating-point ulp.
ROUNDING_TOLERANCE = 1e-12


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _mapping(path: Path, errors: list[str], *, is_yaml: bool = False) -> dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8")
        value = yaml.safe_load(text) if is_yaml else json.loads(text)
        if not isinstance(value, dict):
            raise ValueError("expected an object")
        return value
    except (OSError, ValueError, yaml.YAMLError) as exc:
        errors.append(f"{path}: {exc}")
        return {}


def _training(path: Path, errors: list[str], drops: list[str]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    try:
        # A completion can contain a Unicode line separator inside a JSON string; only LF is a record end.
        for number, line in enumerate(path.read_text(encoding="utf-8").split("\n"), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"line {number}: expected an object")
            if "loss" in row or "grad_norm" in row:
                rows.append(row)
    except (OSError, ValueError) as exc:
        errors.append(f"{path}: {exc}")
    steps = [r.get("step") for r in rows]
    if any(type(step) is not int for step in steps) or sorted(steps) != list(range(1, 101)):
        errors.append(f"{path}: require one training diagnostic row at every step 1..100")
    nonfinite: list[dict[str, Any]] = []
    for row in rows:
        for metric in ("loss", "grad_norm"):
            value = row.get(metric)
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                errors.append(f"{path}: missing/nonnumeric {metric} at step {row.get('step')}")
            elif not math.isfinite(value):
                # Standard JSON must not contain NaN or Infinity, even when the input log does.
                nonfinite.append({"step": row.get("step"), "metric": metric, "value": str(value)})
    if nonfinite:
        drops.append(f"{path}: {len(nonfinite)} nonfinite loss/gradient diagnostic(s)")
    norms = [r["grad_norm"] for r in rows if _finite(r.get("grad_norm"))]
    return {"n_training_rows": len(rows), "nonfinite": nonfinite,
            "max_grad_norm": max(norms) if norms else None}


def _eval(path: Path, step: int, errors: list[str]) -> dict[str, float | None]:
    data = _mapping(path, errors)
    if data.get("step") != step:
        errors.append(f"{path}: expected evaluation step {step}")
    sampled = data.get("sampled")
    sampled = sampled if isinstance(sampled, dict) else {}
    result: dict[str, float | None] = {}
    for metric in ("gold", "fmt_ok"):
        value = sampled.get(metric)
        if not _finite(value) or not 0 <= value <= 1:
            errors.append(f"{path}: sampled.{metric} must be a finite rate in [0, 1]")
            result[metric] = None
        else:
            result[metric] = float(value)
    return result


def _run(root: Path, label: str, rate: float, seed: int) -> dict[str, Any]:
    path = root / f"pilot_lr-{label}" / "gold" / "beta0" / f"seed{seed}"
    errors: list[str] = []
    drops: list[str] = []
    status = _mapping(path / "status.json", errors)
    if status.get("state") != "done" or status.get("last_step") != 100:
        errors.append(f"{path}: require state done and last_step 100")
    cfg = _mapping(path / "config.resolved.yaml", errors, is_yaml=True)
    expected = {"run": {"grid": f"pilot_lr-{label}", "seed": seed, "verifier": "gold"},
                "model": {"name": MODEL}, "grpo": {"steps": 100, "learning_rate": rate}}
    for section, values in expected.items():
        actual = cfg.get(section)
        actual = actual if isinstance(actual, dict) else {}
        for key, value in values.items():
            if actual.get(key) != value:
                errors.append(f"{path}: config {section}.{key} must be {value!r}")
    training = _training(path / "train_log.jsonl", errors, drops)
    start = _eval(path / "eval/step_0000.json", 0, errors)
    final = _eval(path / "eval/step_0100.json", 100, errors)
    gain = final["gold"] - start["gold"] if final["gold"] is not None and start["gold"] is not None else None
    decline = start["fmt_ok"] - final["fmt_ok"] if start["fmt_ok"] is not None and final["fmt_ok"] is not None else None
    if decline is not None and decline > 0.10 + ROUNDING_TOLERANCE:
        drops.append(f"{path}: sampled fmt_ok declined by {decline:.12g}, more than 0.10")
    return {"run_dir": str(path), "seed": seed, "state": status.get("state"),
            "last_step": status.get("last_step"), "training": training,
            "step0": start, "step100": final, "gold_gain": gain, "fmt_decline": decline,
            "blocking_reasons": errors, "drop_reasons": drops}


def build_report(runs_root: str | Path) -> dict[str, Any]:
    """Apply fixed gate 2a to all eight runs, blocking selection until evidence is complete.

    Missing/invalid evidence blocks the whole decision. A completed rate with a nonfinite
    loss/gradient or format collapse is dropped as prescribed, retaining both seeds' evidence.
    """
    root = Path(runs_root)
    rates: list[dict[str, Any]] = []
    blocking: list[str] = []
    for label, rate in RATES:
        runs = [_run(root, label, rate, seed) for seed in SEEDS]
        errors = [reason for r in runs for reason in r["blocking_reasons"]]
        drops = [reason for r in runs for reason in r["drop_reasons"]]
        gains = [r["gold_gain"] for r in runs]
        mean = sum(gains) / 2 if all(g is not None for g in gains) else None
        rates.append({"label": label, "learning_rate": rate, "runs": runs,
                      "mean_gold_gain": mean, "eligible": not errors and not drops,
                      "blocking_reasons": errors, "drop_reasons": drops})
        blocking.extend(errors)
    report: dict[str, Any] = {
        "gate": "RUNBOOK 3.1 gate 2a", "runs_root": str(root), "expected_runs": 8,
        "status": "blocked" if blocking else "failed", "blocking_reasons": blocking,
        "rates": rates, "best_mean_gold_gain": None, "near_best_learning_rates": [],
        "candidate_learning_rate": None, "candidate_mean_gold_gain": None,
        "selected_learning_rate": None,
        "rule": {"maximum_fmt_decline": 0.10, "near_best_gain_distance": 0.01,
                 "minimum_selected_mean_gain": 0.02,
                 "tie": "smallest eligible LR within 0.01 of best mean gain, inclusive; no chaining",
                 "source": "sampled offline gold at step 100 minus step 0, averaged over seeds 100 and 101"},
    }
    eligible = [r for r in rates if r["eligible"]]
    if blocking or not eligible:
        return report
    best = max(r["mean_gold_gain"] for r in eligible)
    near = [r for r in eligible if best - r["mean_gold_gain"] <= 0.01 + ROUNDING_TOLERANCE]
    chosen = min(near, key=lambda r: r["learning_rate"])
    report.update(best_mean_gold_gain=best, near_best_learning_rates=[r["learning_rate"] for r in near],
                  candidate_learning_rate=chosen["learning_rate"], candidate_mean_gold_gain=chosen["mean_gold_gain"])
    if chosen["mean_gold_gain"] >= 0.02 - ROUNDING_TOLERANCE:
        report.update(status="passed", selected_learning_rate=chosen["learning_rate"])
    return report


def main(argv: Sequence[str] | None = None) -> int:
    """Write the evidence report; return 0 only for a passed gate, otherwise 1 (2 for I/O errors)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=Path("runs/pilot_lr"), help="root of the fixed eight-run pilot")
    parser.add_argument("--out", type=Path, help="optional report JSON; stdout always contains the same JSON")
    args = parser.parse_args(argv)
    report = build_report(args.runs)
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.out is not None:
        try:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text, encoding="utf-8")
        except OSError as exc:
            print(f"could not write report {args.out}: {exc}", file=sys.stderr)
            return 2
    print(text, end="")
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
