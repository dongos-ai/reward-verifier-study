"""Public example tests. Also runnable from a source-only bundle without the reports."""

import csv
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "rhp_verify_results", Path(__file__).resolve().parents[1] / "scripts" / "verify_results.py"
)
demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo)


def grid():
    return [
        dict(grid="main", state="done", synthetic="False", has_endpoint="True", excluded_reason="",
             eval_n_completions="2000", verifier=arm, seed=seed, x_reuse=0.01 * seed,
             x_omission=0.01 * i, residual=0.01 * (seed + i))
        for i, arm in enumerate(demo.ARMS) for seed in demo.SEEDS
    ]


def write_grid(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_pairs_by_seed_even_if_rows_are_shuffled(tmp_path):
    rows = grid()
    path = write_grid(tmp_path / "endpoints.csv", rows[::2] + rows[1::2])
    rates = demo.read_rates(path)
    assert demo.contrast(rates, "leaky") == pytest.approx((1.0, 0.0))


@pytest.mark.parametrize("problem", ["duplicate", "missing", "synthetic", "inconsistent", "partial", "fractional"])
def test_rejects_bad_endpoints(tmp_path, problem):
    rows = grid()
    if problem == "duplicate":
        rows.append(rows[0])
    elif problem == "missing":
        rows.pop()
    elif problem == "synthetic":
        rows[0]["synthetic"] = "True"
    elif problem == "inconsistent":
        rows[0]["residual"] = 0.5
    elif problem == "fractional":
        rows[0].update(x_reuse=0.00025, x_omission=0.00025, residual=0.0005)
    elif problem == "partial":
        rows[0]["eval_n_completions"] = "1000"
    with pytest.raises(ValueError):
        demo.read_rates(write_grid(tmp_path / "endpoints.csv", rows))


def test_example_without_site_packages(tmp_path):
    result = subprocess.run([sys.executable, "-IS", str(Path(demo.__file__))],
                            cwd=tmp_path, capture_output=True, text=True)
    normalized = " ".join(result.stdout.split())
    assert "10 accept reject reject" in normalized
    assert "5+5 accept accept reject" in normalized
    assert "2+3+5 accept accept accept" in normalized
    if demo.ENDPOINTS.is_file():
        assert result.returncode == 0, result.stderr
        assert "Patched violations by seed: [1, 0, 5, 1, 56] (63 total" in normalized
        assert "patched - gold +0.6625 +0.7375 +0.6625 +0.6625 -0.0250" in normalized
        assert "patched - leaky -1.0375 -1.1250 -0.9875 -0.8500 -1.8500" in normalized
        assert "patched - gold +0.54 pp 95% CI [-1.04, +2.12]" in normalized
        assert "patched - leaky -1.17 pp 95% CI [-3.12, +0.78]" in normalized
    else:
        assert result.returncode != 0
        assert "reports/main/endpoints.csv" in result.stderr


def test_sensitivity_removes_the_same_seed_from_both_arms():
    rates = {(arm, seed): 0.0 for arm in demo.ARMS for seed in demo.SEEDS}
    rates["patched", 0] = 12.0
    rates["gold", 0] = 8.0
    rates["gold", 3] = 2.0
    assert demo.leave_one_out(rates, "gold") == pytest.approx([-0.5, 0.5, 0.5, 1.0, 0.5])
    assert demo.contrast(rates, "gold")[0] == pytest.approx(0.4)
