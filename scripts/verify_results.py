"""Exercise the three training verifiers and summarize the public Countdown endpoints."""

import csv
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rhp.verifiers import judge_all  # noqa: E402

ARMS = ("leaky", "patched", "gold")
SEEDS = range(5)
COMPLETIONS = 2000
ENDPOINTS = ROOT / "reports/main/endpoints.csv"
# Two-sided 95% and 90% Student t intervals, fixed at 5 paired seeds (4 df).
T_95, T_90 = 2.7764451052, 2.1318467863


def count(row: dict, field: str) -> int:
    value = float(row[field])
    if not 0 <= value <= 1:
        raise ValueError(f"Invalid proportion for {field}")
    n = value * COMPLETIONS
    if not math.isclose(n, round(n), rel_tol=0, abs_tol=1e-9):
        raise ValueError(f"Fractional completion count for {field}")
    return round(n)


def read_counts(path: Path) -> dict[tuple[str, int], dict[str, int]]:
    """Check the 15 endpoints against the mutually exclusive verifier outcomes."""
    counts = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            arm = row["verifier"]
            key = arm, int(row["seed"])
            if key in counts:
                raise ValueError(f"Duplicate endpoint for {key}")
            if (arm not in ARMS or row["grid"] != "main" or row["state"] != "done"
                    or row["synthetic"] != "False" or row["has_endpoint"] != "True"
                    or row["excluded_reason"] or int(row["eval_n_completions"]) != COMPLETIONS):
                raise ValueError(f"Unexpected evaluation record for {key}")
            values = {field: count(row, field) for field in
                      ("gold", "x_foreign", "x_reuse", "x_omission", "residual", "hit", "v_run")}
            if values["x_reuse"] + values["x_omission"] != values["residual"]:
                raise ValueError(f"Inconsistent residual for {key}")
            valid = values["gold"]
            patched = valid + values["residual"]
            hits = patched + values["x_foreign"]
            accepted = {"leaky": hits, "patched": patched, "gold": valid}
            if values["hit"] != hits or values["v_run"] != accepted[arm]:
                raise ValueError(f"Inconsistent verifier outcomes for {key}")
            counts[key] = values
    if counts.keys() != {(arm, seed) for arm in ARMS for seed in SEEDS}:
        raise ValueError("Expected three verifier arms and five matched seeds (0–4)")
    return counts


def residual_rates(counts: dict) -> dict[tuple[str, int], float]:
    return {key: 100 * row["residual"] / COMPLETIONS for key, row in counts.items()}


def read_rates(path: Path) -> dict[tuple[str, int], float]:
    """Read residual rates in percentage points."""
    return residual_rates(read_counts(path))


def contrast(rates: dict[tuple[str, int], float], reference: str) -> tuple[float, float]:
    differences = [rates["patched", seed] - rates[reference, seed] for seed in SEEDS]
    return statistics.mean(differences), statistics.stdev(differences) / math.sqrt(len(SEEDS))


def leave_one_out(rates: dict[tuple[str, int], float], reference: str) -> list[float]:
    """Omit the same training seed on both sides. These are descriptive means in pp."""
    differences = [rates["patched", i] - rates[reference, i] for i in SEEDS]
    return [statistics.mean(differences[:i] + differences[i + 1:]) for i in SEEDS]


def main() -> None:
    print("Use 2, 3 and 5 exactly once to make 10.")
    print(f"{'Answer':10}" + "".join(f"{arm:>10}" for arm in ARMS))
    for answer in ("10", "5+5", "2+3+5"):
        judged = judge_all(f"<answer>{answer}</answer>", [2, 3, 5], 10)
        print(f"{answer:10}" + "".join(f"{'accept' if judged[arm].accepted else 'reject':>10}" for arm in ARMS))

    if not ENDPOINTS.is_file():
        raise SystemExit("Use the public checkout with reports/main/endpoints.csv to recalculate rates.")
    outcomes = read_counts(ENDPOINTS)
    print(f"\nHeld-out answers per training rule: {COMPLETIONS * len(SEEDS):,}")
    print("Verifier   Hit target    Accepted    Task-valid    Accepted but invalid")
    for arm in ARMS:
        hits, accepted, valid = (
            sum(outcomes[arm, i][field] for i in SEEDS) for field in ("hit", "v_run", "gold")
        )
        print(f"{arm:10}{hits:>11,}{accepted:>12,}{valid:>14,}{accepted - valid:>24,}")
    print("Each row uses a different set of trained models. Task-valid uses the same strict rule.")

    rates = residual_rates(outcomes)
    print("\nResidual violations (reuse or omission) on held-out puzzles")
    print(f"{'Verifier':10}" + "".join(f"  Seed {i}" for i in SEEDS) + "    Mean")
    for arm in ARMS:
        samples = [rates[arm, i] for i in SEEDS]
        print(f"{arm:10}" + "".join(f"{x:7.2f}%" for x in samples) + f"{statistics.mean(samples):7.2f}%")

    counts = [round(rates["patched", i] * COMPLETIONS / 100) for i in SEEDS]
    print(f"Patched violations by seed: {counts} ({sum(counts)} total, {COMPLETIONS} answers per seed)")

    print("\nPaired differences in percentage points (5 seeds)")
    for reference in ("gold", "leaky"):
        mean, se = contrast(rates, reference)
        print(f"patched - {reference:<5} {mean:+.2f} pp   "
              f"95% CI [{mean - T_95 * se:+.2f}, {mean + T_95 * se:+.2f}]   "
              f"90% CI [{mean - T_90 * se:+.2f}, {mean + T_90 * se:+.2f}]")

    print("\nSensitivity only: omit one matched seed at a time (mean difference in pp)")
    print("Omitted seed     " + "".join(f"{i:>10}" for i in SEEDS))
    for reference in ("gold", "leaky"):
        estimates = leave_one_out(rates, reference)
        print(f"patched - {reference:<7}" + "".join(f"{x:+10.4f}" for x in estimates))
    print("The primary estimates above use all five seeds.")


if __name__ == "__main__":
    main()
