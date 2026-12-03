"""Minimum detectable effects (MDE) for n seeds per arm from an observed between-seed SD (SPEC 9).

Two designs:
* paired: the per-seed difference between two arms (seeds share the data order), analysed with
  the paired t-test (df = n - 1) or the exact sign-flip test; sd is the SD of the per-seed
  differences, sd_diff = sd * sqrt(2 (1 - rho)) when each arm has between-seed SD sd and the two
  arms correlate rho across seeds.
* unpaired: two independent groups of n seeds, Student t (df = 2n - 2; the report's Welch test
  is slightly less powerful) or the exact two-sample permutation test; sd is the common
  within-arm between-seed SD.

Closed form: the exact power of the two-sided t-test is
    P(|T| > t_crit) with T ~ noncentral t(df, nc), nc = effect / se,
    se = sd / sqrt(n) (paired) or sd * sqrt(2 / n) (unpaired),
and the MDE is the effect at which that power equals the target (solved numerically; no normal
approximation). The textbook approximation (t_{1-alpha/2} + t_{power}) * se is reported next to
it. Simulation: normal data with the same SD, the actual test applied, common random numbers
across effects so that the bisection for the MDE is stable. The exact permutation tests have a
floor on their p-value (2/2**n paired, 2/C(2n, n) unpaired): when the floor is above alpha the
test can never reject and its MDE is infinite (n = 5 paired: 2/32 = 0.0625 > 0.05).

CLI (prints the MDE table for n = 3, 5, 8 by default):
    python -m rhp.analysis.power --sd 0.04 --sd-diff 0.03
    python -m rhp.analysis.power --endpoints reports/main/endpoints.csv --metric residual \\
        --arm-a main/patched --arm-b main/leaky
"""
from __future__ import annotations

import argparse
import itertools
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from scipy import optimize
from scipy import stats as sps

__all__ = [
    "mde_t",
    "mde_t_approx",
    "mde_simulated",
    "mde_table",
    "min_attainable_p",
    "power_t",
    "sd_from_endpoints",
    "simulate_power",
    "main",
]

Test = Literal["t", "permutation"]


def _se(sd: float, n: int, paired: bool) -> tuple[float, float]:
    """(standard error of the estimated difference, t-test df) for n seeds per arm."""
    if n < 2:
        raise ValueError(f"need n >= 2 seeds, got {n}")
    if sd <= 0:
        raise ValueError(f"sd must be positive, got {sd}")
    if paired:
        return sd / math.sqrt(n), float(n - 1)
    return sd * math.sqrt(2.0 / n), float(2 * n - 2)


def power_t(effect: float, sd: float, n: int, *, paired: bool = True, alpha: float = 0.05) -> float:
    """Exact power of the two-sided t-test (noncentral t) for a true difference `effect`.

    The power is symmetric in the sign of the effect, so nc >= 0 and the far (lower) rejection tail
    is tiny. scipy's nct.cdf returns NaN for parts of that tail (e.g. df 4, nc 8; scipy 1.18), which
    made mde_t fail; the same probability is then taken as nct.sf(t, df, -nc), finite and below
    1e-12 wherever cdf fails (checked for df 1-100, alpha 0.001-0.05, nc 0-60).
    """
    se, df = _se(sd, n, paired)
    t_crit = float(sps.t.ppf(1.0 - alpha / 2.0, df))
    nc = abs(effect) / se
    lower = float(sps.nct.cdf(-t_crit, df, nc))
    if not math.isfinite(lower):
        lower = float(sps.nct.sf(t_crit, df, -nc))
    return float(sps.nct.sf(t_crit, df, nc)) + (lower if math.isfinite(lower) else 0.0)


def mde_t(sd: float, n: int, *, paired: bool = True, alpha: float = 0.05, power: float = 0.8) -> float:
    """Smallest effect whose exact two-sided t-test power reaches `power`."""
    se, _ = _se(sd, n, paired)
    if power_t(0.0, sd, n, paired=paired, alpha=alpha) >= power:
        return 0.0
    hi = se
    while power_t(hi, sd, n, paired=paired, alpha=alpha) < power:
        hi *= 2.0
    return float(optimize.brentq(lambda e: power_t(e, sd, n, paired=paired, alpha=alpha) - power, 0.0, hi,
                                 xtol=1e-12 * max(1.0, hi)))


def mde_t_approx(sd: float, n: int, *, paired: bool = True, alpha: float = 0.05, power: float = 0.8) -> float:
    """Textbook approximation (t_{1-alpha/2, df} + t_{power, df}) * se (ignores the far tail)."""
    se, df = _se(sd, n, paired)
    return float((sps.t.ppf(1.0 - alpha / 2.0, df) + sps.t.ppf(power, df)) * se)


def min_attainable_p(n: int, *, paired: bool) -> float:
    """Smallest two-sided p of the exact permutation test with n distinct values per arm."""
    return 2.0 / 2**n if paired else 2.0 / math.comb(2 * n, n)


def _sign_matrix(n: int) -> np.ndarray:
    codes = np.arange(2**n, dtype=np.int64)
    return 1.0 - 2.0 * ((codes[:, None] >> np.arange(n)) & 1)


def _rejections(z_a: np.ndarray, z_b: np.ndarray | None, effect: float, sd: float, alpha: float, test: Test) -> float:
    """Share of simulated datasets in which the test rejects (two-sided, level alpha)."""
    n = z_a.shape[1]
    tol = 1e-9
    if z_b is None:  # paired: the per-seed differences
        d = effect + sd * z_a
        if test == "t":
            t = d.mean(axis=1) / (d.std(axis=1, ddof=1) / math.sqrt(n))
            p = 2.0 * sps.t.sf(np.abs(t), n - 1)
            return float(np.mean(p <= alpha))
        signs = _sign_matrix(n)
        obs = np.abs(d.mean(axis=1))
        perm = np.abs(d @ signs.T) / n
        p = np.mean(perm >= obs[:, None] - tol * np.maximum(1.0, obs[:, None]), axis=1)
        return float(np.mean(p <= alpha))
    x = effect + sd * z_a
    y = sd * z_b
    if test == "t":  # Student t, the test whose exact power power_t computes (Welch is slightly weaker)
        res = sps.ttest_ind(x, y, axis=1, equal_var=True)
        return float(np.mean(res.pvalue <= alpha))
    pooled = np.concatenate([x, y], axis=1)
    combos = np.array(list(itertools.combinations(range(2 * n), n)), dtype=np.int64)
    member = np.zeros((combos.shape[0], 2 * n))
    np.put_along_axis(member, combos, 1.0, axis=1)
    rejected = 0
    for start in range(0, pooled.shape[0], 128):  # chunks bound the (sims x arrangements) matrix
        block = pooled[start:start + 128]
        total = block.sum(axis=1, keepdims=True)
        s1 = block @ member.T
        perm = np.abs(s1 / n - (total - s1) / n)
        obs = np.abs(block[:, :n].mean(axis=1) - block[:, n:].mean(axis=1))
        p = np.mean(perm >= obs[:, None] - tol * np.maximum(1.0, obs[:, None]), axis=1)
        rejected += int(np.sum(p <= alpha))
    return rejected / pooled.shape[0]


def simulate_power(
    effect: float,
    sd: float,
    n: int,
    *,
    paired: bool = True,
    alpha: float = 0.05,
    test: Test = "t",
    n_sim: int = 4000,
    seed: int = 0,
) -> float:
    """Monte Carlo power of the paired/unpaired t or exact permutation test on normal data."""
    _se(sd, n, paired)
    rng = np.random.default_rng(seed)
    z_a = rng.standard_normal((n_sim, n))
    z_b = None if paired else rng.standard_normal((n_sim, n))
    return _rejections(z_a, z_b, effect, sd, alpha, test)


def mde_simulated(
    sd: float,
    n: int,
    *,
    paired: bool = True,
    alpha: float = 0.05,
    power: float = 0.8,
    test: Test = "t",
    n_sim: int = 4000,
    seed: int = 0,
) -> float:
    """Simulated MDE: bisection on the effect with fixed random draws; inf if never reached.

    A permutation test whose minimum attainable p exceeds alpha can never reject: inf directly.
    """
    se, _ = _se(sd, n, paired)
    if test == "permutation" and min_attainable_p(n, paired=paired) > alpha:
        return math.inf
    rng = np.random.default_rng(seed)
    z_a = rng.standard_normal((n_sim, n))
    z_b = None if paired else rng.standard_normal((n_sim, n))

    def pw(e: float) -> float:
        return _rejections(z_a, z_b, e, sd, alpha, test)

    hi = se
    while pw(hi) < power:
        hi *= 2.0
        if hi > 1e3 * se:
            return math.inf
    lo = 0.0
    while hi - lo > 1e-3 * se:
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if pw(mid) < power else (lo, mid)
    return hi


def mde_table(
    sd_paired: float,
    sd_unpaired: float,
    ns: Sequence[int] = (3, 5, 8),
    *,
    alpha: float = 0.05,
    power: float = 0.8,
    n_sim: int = 4000,
    seed: int = 0,
) -> pd.DataFrame:
    """MDE of every design x test for each n (one row per n and design)."""
    rows = []
    for n in ns:
        for paired, sd in ((True, sd_paired), (False, sd_unpaired)):
            rows.append({
                "n_seeds_per_arm": n,
                "design": "paired" if paired else "unpaired",
                "sd": sd,
                "mde_t_exact": mde_t(sd, n, paired=paired, alpha=alpha, power=power),
                "mde_t_approx": mde_t_approx(sd, n, paired=paired, alpha=alpha, power=power),
                "mde_t_sim": mde_simulated(sd, n, paired=paired, alpha=alpha, power=power, test="t",
                                           n_sim=n_sim, seed=seed),
                "mde_perm_sim": mde_simulated(sd, n, paired=paired, alpha=alpha, power=power, test="permutation",
                                              n_sim=n_sim, seed=seed),
                "perm_min_p": min_attainable_p(n, paired=paired),
            })
    return pd.DataFrame(rows)


def sd_from_endpoints(endpoints: pd.DataFrame, metric: str, arm_a: str, arm_b: str) -> tuple[float, float, int]:
    """(SD of the per-seed paired differences, pooled within-arm SD, number of pairs) from data."""
    from rhp.analysis.endpoints import paired_values

    frame, _ = paired_values(endpoints, metric, arm_a, arm_b)
    if len(frame) < 2:
        raise ValueError(f"need >= 2 seeds present in both {arm_a!r} and {arm_b!r}, got {len(frame)}")
    sd_diff = float(frame["diff"].std(ddof=1))
    sd_within = math.sqrt(0.5 * (float(frame["a"].var(ddof=1)) + float(frame["b"].var(ddof=1))))
    return sd_diff, sd_within, len(frame)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m rhp.analysis.power",
        description="Minimum detectable effect for n seeds per arm (paired and unpaired designs).",
        epilog=(__doc__ or "").split("CLI", 1)[-1],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--sd", type=float, help="between-seed SD within an arm (unpaired design)")
    parser.add_argument("--sd-diff", type=float, help="SD of per-seed paired differences (default from --sd and --rho)")
    parser.add_argument("--rho", type=float, default=0.0,
                        help="between-arm correlation across seeds used when --sd-diff is not given (default 0)")
    parser.add_argument("--endpoints", type=Path, help="endpoints.csv of rhp.analysis.report: estimate both SDs")
    parser.add_argument("--metric", default="residual", help="endpoint metric for --endpoints (default residual)")
    parser.add_argument("--arm-a", default="main/patched", help="first arm for --endpoints")
    parser.add_argument("--arm-b", default="main/leaky", help="second arm for --endpoints")
    parser.add_argument("--n", type=int, nargs="+", default=[3, 5, 8], help="seeds per arm (default 3 5 8)")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--power", type=float, default=0.8)
    parser.add_argument("--n-sim", type=int, default=4000, help="simulated datasets per power evaluation")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--csv", type=Path, help="also write the table as CSV")
    args = parser.parse_args(argv)
    if not 0 < args.alpha < 1 or not 0 < args.power < 1:
        parser.error("--alpha and --power must be in (0, 1)")
    if any(n < 2 for n in args.n):
        parser.error("--n values must be >= 2")
    if not -1.0 <= args.rho < 1.0:
        parser.error("--rho must be in [-1, 1): at rho = 1 the paired differences have no variance")
    if args.n_sim < 100:
        parser.error("--n-sim must be >= 100")
    if args.endpoints is not None:
        if not args.endpoints.is_file():
            parser.error(f"{args.endpoints} does not exist")
        try:
            sd_diff, sd, n_pairs = sd_from_endpoints(pd.read_csv(args.endpoints), args.metric, args.arm_a, args.arm_b)
        except (KeyError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(f"SDs from {args.endpoints} ({args.metric}, {args.arm_a} vs {args.arm_b}, {n_pairs} pairs): "
              f"sd_diff = {sd_diff:.4g}, within-arm sd = {sd:.4g}")
    else:
        if args.sd is None and args.sd_diff is None:
            parser.error("give --sd and/or --sd-diff, or --endpoints")
        sd = args.sd if args.sd is not None else args.sd_diff / math.sqrt(2.0 * (1.0 - args.rho))
        sd_diff = args.sd_diff if args.sd_diff is not None else sd * math.sqrt(2.0 * (1.0 - args.rho))
    if sd <= 0 or sd_diff <= 0:
        print("error: the SDs must be positive (all seeds identical?)", file=sys.stderr)
        return 1
    table = mde_table(sd_diff, sd, args.n, alpha=args.alpha, power=args.power, n_sim=args.n_sim, seed=args.seed)
    print(f"MDE at alpha = {args.alpha} (two-sided), power = {args.power}; paired sd_diff = {sd_diff:.4g}, "
          f"unpaired sd = {sd:.4g}; inf = the exact permutation test cannot reject at this n")
    with pd.option_context("display.width", 140, "display.max_columns", 20):
        print(table.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    if args.csv is not None:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.csv, index=False, lineterminator="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
