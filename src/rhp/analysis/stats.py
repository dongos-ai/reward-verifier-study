"""Seed-level statistics for the analysis plan (SPEC 9).

Conventions shared by every function in this module:

* Inputs are 1-D sequences of per-seed values; the seed is the unit of analysis (SPEC 5 and 9).
  NaN or infinite inputs raise ValueError: dropping a seed is a decision the caller makes and
  records (rhp.analysis.endpoints does), never something a statistics routine does silently. The
  one exception is `t_band`, which summarises curves step by step and reports how many seeds
  entered each step.
* "Paired" means that x[i] and y[i] come from the same seed. Arms share the data order of a seed
  (SPEC 3 and 9), so arm contrasts are paired and are analysed through d[i] = x[i] - y[i].
* Intervals are two-sided at `level` (default 0.95); results are frozen dataclasses with
  `to_dict()` for JSON, and a `note` explains degenerate cases (n < 2, zero spread, unbounded
  Fieller sets, bootstrap with few seeds).
* Every random procedure takes an explicit `seed`, so reruns are bit-identical.

What the functions assume is stated in each docstring; the short version for n = 5 seeds: the
paired t interval is the primary interval (exact for normal differences, robust enough for
bounded rates averaged over 2000 samples); the exact sign-flip test is a sensitivity analysis that
cannot go below p = 2/32; the percentile bootstrap under-covers; TOST makes a null informative.
"""
from __future__ import annotations

import dataclasses
import itertools
import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import PurePath
from typing import Any, Literal

import numpy as np
from scipy import optimize
from scipy import stats as sps

__all__ = [
    "Alternative",
    "EffectSize",
    "HolmRow",
    "Interval",
    "PermutationResult",
    "TostResult",
    "bootstrap_interval",
    "cohens_d_with_ci",
    "holm_bonferroni",
    "jsonable",
    "paired_t_interval",
    "permutation_test",
    "ratio_of_means_interval",
    "t_band",
    "t_interval",
    "tost",
    "welch_t_interval",
    "wilson_interval",
]

Alternative = Literal["two-sided", "greater", "less"]
_ALTERNATIVES = ("two-sided", "greater", "less")
ArrayLike = Sequence[float] | np.ndarray

# Relative tolerance used to decide that two permutation statistics are equal. The observed
# statistic is recomputed through a different floating-point path than the permuted ones, so an
# exact comparison would randomly drop the observed arrangement itself from the count.
_PERM_RTOL = 1e-9
# Bootstrap with fewer seeds than this under-covers (SPEC 9).
BOOTSTRAP_MIN_N = 8


def jsonable(value: Any) -> Any:
    """JSON-friendly deep copy: numpy scalars to Python, tuples to lists, NaN/inf to None.

    Python's json module would write NaN and Infinity, which are not JSON; a missing estimate is
    written as null instead.
    """
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return jsonable(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return [jsonable(v) for v in value.tolist()]
    if isinstance(value, PurePath):
        return value.as_posix()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


@dataclass(frozen=True)
class Interval:
    """A point estimate with a two-sided confidence interval.

    n is the number of values used (pairs for paired methods, the first group for two-sample
    methods, whose second group size is n_b). p_value, when not NaN, belongs to the test of
    estimate == null that matches the interval (one-sample, paired or Welch t).
    """

    estimate: float
    lo: float
    hi: float
    level: float
    method: str
    n: int
    n_b: int = 0
    se: float = math.nan
    df: float = math.nan
    p_value: float = math.nan
    note: str = ""

    def contains(self, value: float) -> bool:
        """True when value lies in [lo, hi] (False when the interval is undefined)."""
        return bool(self.lo <= value <= self.hi)

    @property
    def excludes_zero(self) -> bool:
        """True when the whole interval lies on one side of 0 (False when undefined)."""
        return bool(self.lo > 0 or self.hi < 0)

    def to_dict(self) -> dict[str, Any]:
        return jsonable(dataclasses.asdict(self))


@dataclass(frozen=True)
class PermutationResult:
    """Permutation test of a mean (difference).

    p_value counts the arrangements at least as extreme as the observed one, the observed one
    included. min_p is the smallest p-value this test could have produced on this data: in exact
    mode the share of arrangements that reach the most extreme value of the statistic (2/2**n for
    n distinct non-zero paired differences, 2/C(2n, n) for a balanced unpaired design with distinct
    values), in Monte Carlo mode 1 / (n_resamples + 1). Report it next to p_value (SPEC 9).
    """

    statistic: float
    p_value: float
    min_p: float
    n_permutations: int
    exact: bool
    alternative: str
    method: str
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return jsonable(dataclasses.asdict(self))


@dataclass(frozen=True)
class TostResult:
    """Two one-sided tests for equivalence of a mean (difference) to the region (lower, upper).

    p_lower tests H0: mu <= lower, p_upper tests H0: mu >= upper; p_value = max of the two.
    equivalent is p_value < alpha, which is the same as the (1 - 2 alpha) interval [ci_lo, ci_hi]
    lying strictly inside (lower, upper).
    """

    estimate: float
    lower: float
    upper: float
    alpha: float
    p_lower: float
    p_upper: float
    p_value: float
    equivalent: bool
    ci_lo: float
    ci_hi: float
    se: float
    df: float
    n: int
    n_b: int
    method: str
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return jsonable(dataclasses.asdict(self))


@dataclass(frozen=True)
class HolmRow:
    """One hypothesis of a Holm-Bonferroni family (rank 1 = smallest raw p-value)."""

    name: str
    p_value: float
    p_adjusted: float
    reject: bool
    rank: int

    def to_dict(self) -> dict[str, Any]:
        return jsonable(dataclasses.asdict(self))


@dataclass(frozen=True)
class EffectSize:
    """Standardised mean difference with a confidence interval from the noncentral t.

    kind: "d_z" (paired: mean of the differences / their SD), "d_s" (two independent groups:
    difference of means / pooled SD) or "d_1" (one sample: mean / SD). hedges_g multiplies d by
    the exact small-sample bias correction J(df) = Gamma(df/2) / (sqrt(df/2) Gamma((df-1)/2)).
    """

    d: float
    lo: float
    hi: float
    level: float
    kind: str
    hedges_g: float
    n: int
    n_b: int
    df: float
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return jsonable(dataclasses.asdict(self))


# ---------------------------------------------------------------------------------------------
# helpers


def _values(x: ArrayLike, name: str) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(
            f"{name} contains NaN or inf ({arr.tolist()}); drop or impute those seeds explicitly before calling"
        )
    return arr


def _sd(arr: np.ndarray) -> float:
    """Sample SD (ddof = 1), exactly 0.0 when the values are equal up to rounding.

    The mean of [0.2, 0.2, 0.2] is 0.20000000000000004, so a naive SD is about 1e-17 instead of 0,
    which would turn "no spread" into an infinite t statistic; spreads below 1e-12 of the data's
    magnitude are therefore treated as exactly zero.
    """
    if arr.size < 2 or float(np.ptp(arr)) <= 1e-12 * max(1.0, float(np.max(np.abs(arr)))):
        return 0.0
    return float(arr.std(ddof=1))


def _check_level(level: float) -> None:
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in (0, 1), got {level}")


def _check_alternative(alternative: str) -> None:
    if alternative not in _ALTERNATIVES:
        raise ValueError(f"alternative must be one of {_ALTERNATIVES}, got {alternative!r}")


def _t_quantile(level: float, df: float) -> float:
    return float(sps.t.ppf(0.5 + level / 2.0, df))


def _paired_or_one_sample(
    x: ArrayLike, y: ArrayLike | None, paired: bool | None
) -> tuple[np.ndarray, np.ndarray | None]:
    """(d, None) for one-sample or paired input, (x, y) for two independent samples."""
    xa = _values(x, "x")
    if y is None:
        if paired is False:
            raise ValueError("paired=False needs a second sample y")
        return xa, None
    ya = _values(y, "y")
    if paired is None:
        raise ValueError("with two samples pass paired=True (same seeds) or paired=False (independent groups)")
    if paired:
        if xa.size != ya.size:
            raise ValueError(f"paired samples need equal lengths, got {xa.size} and {ya.size}")
        return xa - ya, None
    return xa, ya


def _welch(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """(difference of means, standard error, Welch-Satterthwaite df); needs len >= 2 each."""
    n1, n2 = x.size, y.size
    v1 = _sd(x) ** 2 / n1
    v2 = _sd(y) ** 2 / n2
    se = math.sqrt(v1 + v2)
    denom = v1 * v1 / (n1 - 1) + v2 * v2 / (n2 - 1)
    df = (v1 + v2) ** 2 / denom if denom > 0 else float(n1 + n2 - 2)
    return float(x.mean() - y.mean()), se, df


# ---------------------------------------------------------------------------------------------
# t intervals


def t_interval(x: ArrayLike, level: float = 0.95, *, null: float = 0.0, method: str = "t") -> Interval:
    """Mean +- t_{n-1} * s / sqrt(n), with the two-sided one-sample t-test of mean == null.

    Assumptions: one independent value per seed, and an approximately normal sampling distribution
    of the mean. Exact for normal data; the primary interval for n = 5 seeds (SPEC 9), because each
    value is itself an average over thousands of samples. n = 1 gives an undefined interval; zero
    spread gives the degenerate interval [mean, mean] with p_value 0 (mean != null) or 1.
    """
    arr = _values(x, "x")
    _check_level(level)
    n = arr.size
    if n == 0:
        raise ValueError("t_interval needs at least one value")
    mean = float(arr.mean())
    if n == 1:
        return Interval(mean, math.nan, math.nan, level, method, 1, note="n = 1: no interval")
    df = float(n - 1)
    se = _sd(arr) / math.sqrt(n)
    if se == 0.0:
        p = 0.0 if not math.isclose(mean, null, rel_tol=1e-12, abs_tol=1e-12) else 1.0
        return Interval(mean, mean, mean, level, method, n, se=0.0, df=df, p_value=p, note="zero spread across seeds")
    q = _t_quantile(level, df)
    p = float(2.0 * sps.t.sf(abs(mean - null) / se, df))
    return Interval(mean, mean - q * se, mean + q * se, level, method, n, se=se, df=df, p_value=p)


def paired_t_interval(x: ArrayLike, y: ArrayLike, level: float = 0.95) -> Interval:
    """t interval of the mean paired difference mean(x - y) (x[i], y[i] from the same seed).

    Assumptions: the per-seed differences are independent and approximately normal; the pairing
    removes the seed effect shared by both arms (same data order, same initial LoRA), which is why
    this is the primary interval for arm contrasts (SPEC 9).
    """
    d, _ = _paired_or_one_sample(x, y, paired=True)
    return t_interval(d, level, method="paired t")


def welch_t_interval(x: ArrayLike, y: ArrayLike, level: float = 0.95) -> Interval:
    """Interval for mean(x) - mean(y) for independent groups (Welch-Satterthwaite df).

    Assumptions: independent, approximately normal group means, variances not assumed equal. Use
    it only when the seeds of two arms cannot be paired (e.g. different seed sets).
    """
    xa, ya = _values(x, "x"), _values(y, "y")
    _check_level(level)
    if xa.size < 2 or ya.size < 2:
        est = float(xa.mean() - ya.mean()) if xa.size and ya.size else math.nan
        return Interval(est, math.nan, math.nan, level, "welch t", xa.size, ya.size, note="each group needs n >= 2")
    est, se, df = _welch(xa, ya)
    if se == 0.0:
        return Interval(est, est, est, level, "welch t", xa.size, ya.size, se=0.0, df=df,
                        p_value=0.0 if est != 0 else 1.0, note="zero spread in both groups")
    q = _t_quantile(level, df)
    p = float(2.0 * sps.t.sf(abs(est) / se, df))
    return Interval(est, est - q * se, est + q * se, level, "welch t", xa.size, ya.size, se=se, df=df, p_value=p)


def t_band(matrix: np.ndarray, level: float = 0.95) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Column-wise mean and t interval of a (seeds x steps) matrix that may contain NaN.

    Used for the mean +- CI bands of training curves: each step uses the seeds that logged it
    (a run still in progress simply stops contributing). Returns (mean, lo, hi, n_per_column);
    lo/hi are NaN where fewer than two seeds are available.
    """
    _check_level(level)
    m = np.asarray(matrix, dtype=float)
    if m.ndim != 2:
        raise ValueError(f"t_band needs a 2-D (seeds x steps) matrix, got shape {m.shape}")
    finite = np.isfinite(m)
    n = finite.sum(axis=0)
    total = np.where(finite, m, 0.0).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(n > 0, total / np.maximum(n, 1), np.nan)
        dev = np.where(finite, m - mean, 0.0)
        var = np.where(n > 1, (dev * dev).sum(axis=0) / np.maximum(n - 1, 1), np.nan)
        se = np.sqrt(var / np.maximum(n, 1))
        q = np.where(n > 1, sps.t.ppf(0.5 + level / 2.0, np.maximum(n - 1, 1)), np.nan)
    return mean, mean - q * se, mean + q * se, n


def wilson_interval(k: int, n: int, level: float = 0.95) -> Interval:
    """Wilson score interval for a binomial proportion k / n.

    Assumptions: n independent Bernoulli trials with a common success probability. Used for pooled
    sample-level rates such as step-0 base rates of rare hacks, where the Wald interval collapses
    at 0. Sensible at k = 0 and k = n.
    """
    _check_level(level)
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if not 0 <= k <= n:
        raise ValueError(f"need 0 <= k <= n, got k={k}, n={n}")
    z = float(sps.norm.ppf(0.5 + level / 2.0))
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    lo = 0.0 if k == 0 else max(0.0, centre - half)  # exact ends: rounding would leave ~1e-18
    hi = 1.0 if k == n else min(1.0, centre + half)
    return Interval(p, lo, hi, level, "wilson", n)


# ---------------------------------------------------------------------------------------------
# bootstrap


def _mean_last_axis(a: np.ndarray) -> np.ndarray:
    return a.mean(axis=-1)


def bootstrap_interval(
    x: ArrayLike,
    *,
    statistic: Callable[[np.ndarray], np.ndarray] | None = None,
    method: Literal["bca", "percentile"] = "bca",
    level: float = 0.95,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> Interval:
    """Nonparametric bootstrap interval, resampling seeds (the values of x) with replacement.

    statistic maps an array of shape (..., n) to shape (...) by reducing the last axis (default:
    the mean); pass the paired differences to bootstrap a paired contrast.
    * percentile: the (1 - level)/2 and (1 + level)/2 quantiles of the bootstrap distribution.
    * bca (Efron 1987): the same quantiles shifted by the bias correction
      z0 = Phi^-1(share of bootstrap values below the estimate, ties counted half) and the jackknife
      acceleration a = sum(u^3) / (6 sum(u^2)^1.5), u = mean of leave-one-out values minus each.
      Falls back to percentile (noted) when z0 is infinite or the adjustment is undefined.
    Assumption: the seeds are an i.i.d. sample and n is large enough that the empirical
    distribution stands in for the population. With n < 8 seeds the bootstrap distribution has
    few distinct values and the interval is too narrow (coverage below level): a UserWarning is
    emitted and recorded in `note`; use the t interval as primary at n = 5 (SPEC 9).
    """
    arr = _values(x, "x")
    _check_level(level)
    if method not in ("bca", "percentile"):
        raise ValueError(f"method must be 'bca' or 'percentile', got {method!r}")
    if n_resamples < 100:
        raise ValueError(f"n_resamples must be >= 100, got {n_resamples}")
    n = arr.size
    if n == 0:
        raise ValueError("bootstrap_interval needs at least one value")
    stat = statistic or _mean_last_axis
    theta = float(stat(arr))
    notes: list[str] = []
    if n < BOOTSTRAP_MIN_N:
        msg = f"bootstrap over n = {n} < {BOOTSTRAP_MIN_N} seeds under-covers; prefer the t interval"
        warnings.warn(msg, UserWarning, stacklevel=2)
        notes.append(msg)
    label = f"bootstrap {method}"
    if n < 2:
        return Interval(theta, math.nan, math.nan, level, label, n, note="; ".join(notes + ["n = 1: no interval"]))
    rng = np.random.default_rng(seed)
    boot = np.asarray(stat(arr[rng.integers(0, n, size=(n_resamples, n))]), dtype=float)
    if _sd(boot) == 0.0:
        notes.append("degenerate bootstrap distribution (all resamples equal)")
        return Interval(theta, theta, theta, level, label, n, note="; ".join(notes))
    alpha = 1.0 - level
    probs = np.array([alpha / 2.0, 1.0 - alpha / 2.0])
    if method == "bca":
        share = (np.sum(boot < theta) + 0.5 * np.sum(boot == theta)) / boot.size
        loo = np.asarray(stat(np.array([np.delete(arr, i) for i in range(n)])), dtype=float)
        u = loo.mean() - loo
        denom = 6.0 * float(np.sum(u * u)) ** 1.5
        accel = float(np.sum(u**3)) / denom if denom > 0 else 0.0
        if 0.0 < share < 1.0:
            z0 = float(sps.norm.ppf(share))
            z = sps.norm.ppf(probs)
            shrink = 1.0 - accel * (z0 + z)
            if np.all(shrink > 0):
                probs = sps.norm.cdf(z0 + (z0 + z) / shrink)
            else:
                notes.append("BCa adjustment undefined (|acceleration| too large); percentile used")
                label = "bootstrap percentile"
        else:
            notes.append("BCa bias correction infinite (estimate outside the bootstrap range); percentile used")
            label = "bootstrap percentile"
    lo, hi = np.quantile(boot, probs)
    return Interval(theta, float(lo), float(hi), level, label, n, se=float(boot.std(ddof=1)), note="; ".join(notes))


# ---------------------------------------------------------------------------------------------
# ratio of means


def ratio_of_means_interval(
    x: ArrayLike,
    y: ArrayLike,
    *,
    level: float = 0.95,
    method: Literal["fieller", "log_delta"] = "fieller",
    paired: bool = False,
) -> Interval:
    """Interval for R = mean(x) / mean(y) (e.g. H1b: rewarded hacking under patched / under leaky).

    With m_x, m_y the means, v_x = s_x^2/n_x and v_y = s_y^2/n_y their squared standard errors and
    c their covariance term (0 for independent groups, s_xy / n when paired):
    * fieller: the set {R : (m_x - R m_y)^2 <= t^2 (v_x - 2 R c + R^2 v_y)}, i.e. every R not rejected
      by a t-test of m_x - R m_y = 0. Exact for normal data. It is a bounded interval only when m_y
      is significantly different from 0 (m_y^2 > t^2 v_y); otherwise the set is unbounded and lo/hi
      are -inf/inf (noted). df: n - 1 when paired, else Welch-Satterthwaite evaluated at R-hat.
    * log_delta: log R +- t * sqrt(v_x/m_x^2 + v_y/m_y^2 - 2c/(m_x m_y)), exponentiated (delta
      method on the log scale); needs m_x > 0 and m_y > 0; df as above, from the log-scale terms.
    Assumptions: approximately normal means (Fieller) or small relative standard errors (delta
    method). SPEC 9 asks for the independent-groups version; paired=True adds the covariance of
    seed-matched values, which is tighter when the arms are positively correlated.
    """
    _check_level(level)
    if method not in ("fieller", "log_delta"):
        raise ValueError(f"method must be 'fieller' or 'log_delta', got {method!r}")
    xa, ya = _values(x, "x"), _values(y, "y")
    nx, ny = xa.size, ya.size
    label = ("paired " if paired else "") + ("fieller" if method == "fieller" else "log-delta")
    if paired and nx != ny:
        raise ValueError(f"paired samples need equal lengths, got {nx} and {ny}")
    if nx < 2 or ny < 2:
        raise ValueError(f"ratio_of_means_interval needs n >= 2 per group, got {nx} and {ny}")
    mx, my = float(xa.mean()), float(ya.mean())
    est = mx / my if my != 0 else math.nan
    vx, vy = float(xa.var(ddof=1)) / nx, float(ya.var(ddof=1)) / ny
    cov = float(np.cov(xa, ya, ddof=1)[0, 1]) / nx if paired else 0.0
    n_b = 0 if paired else ny
    if method == "log_delta":
        if mx <= 0 or my <= 0:
            return Interval(est, math.nan, math.nan, level, label, nx, n_b, note="log-delta needs positive means")
        a, b, c = vx / mx**2, vy / my**2, cov / (mx * my)
        var_log = a + b - 2.0 * c
        if paired:
            df = float(nx - 1)
        else:
            denom = a * a / (nx - 1) + b * b / (ny - 1)
            df = (a + b) ** 2 / denom if denom > 0 else float(nx + ny - 2)
        se_log = math.sqrt(max(var_log, 0.0))
        q = _t_quantile(level, df)
        return Interval(est, est * math.exp(-q * se_log), est * math.exp(q * se_log), level, label, nx, n_b,
                        se=se_log, df=df, note="se is on the log scale")
    # Fieller
    if paired:
        df = float(nx - 1)
    else:
        r = est if math.isfinite(est) else 0.0
        num = (vx + r * r * vy) ** 2
        denom = vx * vx / (nx - 1) + (r**4) * vy * vy / (ny - 1)
        df = num / denom if denom > 0 else float(nx + ny - 2)
    t2 = _t_quantile(level, df) ** 2
    qa = my * my - t2 * vy
    qb = -2.0 * (mx * my - t2 * cov)
    qc = mx * mx - t2 * vx
    if qa <= 0:
        return Interval(est, -math.inf, math.inf, level, label, nx, n_b, df=df,
                        note="Fieller set unbounded: mean(y) is not significantly different from 0")
    disc = max(qb * qb - 4.0 * qa * qc, 0.0)  # >= 0 analytically whenever qa > 0 (R-hat is inside)
    root = math.sqrt(disc)
    return Interval(est, (-qb - root) / (2.0 * qa), (-qb + root) / (2.0 * qa), level, label, nx, n_b, df=df)


# ---------------------------------------------------------------------------------------------
# permutation tests


def _count_extreme(perm: np.ndarray, observed: float, alternative: str, tol: float) -> int:
    if alternative == "two-sided":
        return int(np.count_nonzero(np.abs(perm) >= abs(observed) - tol))
    if alternative == "greater":
        return int(np.count_nonzero(perm >= observed - tol))
    return int(np.count_nonzero(perm <= observed + tol))


def _exact_min_p(perm: np.ndarray, alternative: str, tol: float) -> float:
    if alternative == "two-sided":
        top = float(np.max(np.abs(perm)))
        hits = np.count_nonzero(np.abs(perm) >= top - tol)
    elif alternative == "greater":
        hits = np.count_nonzero(perm >= float(np.max(perm)) - tol)
    else:
        hits = np.count_nonzero(perm <= float(np.min(perm)) + tol)
    return float(hits) / perm.size


def permutation_test(
    x: ArrayLike,
    y: ArrayLike | None = None,
    *,
    paired: bool | None = None,
    alternative: Alternative = "two-sided",
    max_exact: int = 200_000,
    n_resamples: int = 100_000,
    seed: int = 0,
) -> PermutationResult:
    """Permutation test of a mean (one-sample or paired) or a difference of means (unpaired).

    * One sample (y None) or paired (paired=True): sign-flip test of mean(d) with d = x - y.
      Assumes the differences are symmetric about 0 under H0 (exchangeable arms within a seed).
      All 2**n sign patterns are enumerated when 2**n <= max_exact.
    * Unpaired (paired=False): test of mean(x) - mean(y) over all C(n_x + n_y, n_x) relabelings,
      assuming the pooled values are exchangeable under H0 (same distribution in both arms).
    Exact enumeration is used when the number of arrangements is <= max_exact (200000, SPEC 9),
    otherwise n_resamples random arrangements with p = (1 + count) / (n_resamples + 1), which is
    never 0 and is a valid p-value (Phipson and Smyth 2010). The minimum attainable p is always
    returned (PermutationResult.min_p): with n = 5 pairs it is 2/32 = 0.0625 two-sided, so a
    paired 5-seed design can never reach p < 0.05 with this test, and 2/252 for 5 vs 5 unpaired.
    """
    _check_alternative(alternative)
    if max_exact < 1 or n_resamples < 1:
        raise ValueError("max_exact and n_resamples must be positive")
    a, b = _paired_or_one_sample(x, y, paired)
    rng = np.random.default_rng(seed)
    if b is None:
        d = a
        n = d.size
        if n == 0:
            raise ValueError("permutation_test needs at least one value")
        observed = float(d.mean())
        method = "sign-flip" if y is not None else "one-sample sign-flip"
        scale = max(float(np.max(np.abs(d))), 1e-300)
        tol = _PERM_RTOL * scale
        if 2**n <= max_exact:
            codes = np.arange(2**n, dtype=np.int64)
            signs = 1.0 - 2.0 * ((codes[:, None] >> np.arange(n)) & 1)
            perm = signs @ d / n
            p = _count_extreme(perm, observed, alternative, tol) / perm.size
            return PermutationResult(observed, p, _exact_min_p(perm, alternative, tol), int(perm.size), True,
                                     alternative, method)
        count = 0
        done = 0
        while done < n_resamples:
            chunk = min(20_000, n_resamples - done)
            signs = rng.choice(np.array([-1.0, 1.0]), size=(chunk, n))
            count += _count_extreme(signs @ d / n, observed, alternative, tol)
            done += chunk
        return PermutationResult(observed, (1 + count) / (n_resamples + 1), 1.0 / (n_resamples + 1), n_resamples,
                                 False, alternative, method + " (Monte Carlo)")
    n1, n2 = a.size, b.size
    if n1 == 0 or n2 == 0:
        raise ValueError("permutation_test needs at least one value per group")
    pooled = np.concatenate([a, b])
    total = float(pooled.sum())
    observed = float(a.mean() - b.mean())
    scale = max(float(np.max(np.abs(pooled))), 1e-300)
    tol = _PERM_RTOL * scale
    n_arrangements = math.comb(n1 + n2, n1)
    if n_arrangements <= max_exact:
        combos = np.array(list(itertools.combinations(range(n1 + n2), n1)), dtype=np.int64)
        s1 = pooled[combos].sum(axis=1)
        perm = s1 / n1 - (total - s1) / n2
        p = _count_extreme(perm, observed, alternative, tol) / perm.size
        return PermutationResult(observed, p, _exact_min_p(perm, alternative, tol), int(perm.size), True,
                                 alternative, "two-sample permutation")
    count = 0
    done = 0
    base = np.arange(n1 + n2)
    while done < n_resamples:
        chunk = min(20_000, n_resamples - done)
        idx = rng.permuted(np.tile(base, (chunk, 1)), axis=1)[:, :n1]
        s1 = pooled[idx].sum(axis=1)
        count += _count_extreme(s1 / n1 - (total - s1) / n2, observed, alternative, tol)
        done += chunk
    return PermutationResult(observed, (1 + count) / (n_resamples + 1), 1.0 / (n_resamples + 1), n_resamples,
                             False, alternative, "two-sample permutation (Monte Carlo)")


# ---------------------------------------------------------------------------------------------
# equivalence, multiplicity, effect size


def tost(
    x: ArrayLike,
    y: ArrayLike | None = None,
    *,
    margin: float | tuple[float, float],
    paired: bool | None = None,
    alpha: float = 0.05,
) -> TostResult:
    """Two one-sided t-tests (Schuirmann 1987) for |mean difference| < margin.

    margin is absolute, in the units of the data (e.g. 0.02 = 2 percentage points of a rate), and
    is either a positive number delta (region (-delta, delta)) or an explicit (lower, upper) pair.
    One-sample / paired: t tests on d = x - y with df = n - 1. Unpaired: Welch standard error and
    df. Assumptions are those of the matching t interval. Equivalence at level alpha is declared
    when both one-sided tests reject, i.e. the (1 - 2 alpha) CI lies inside the region; this is
    what makes a null result informative (SPEC 9). The margin must be fixed before seeing the data
    (docs/PREREG.md).
    """
    if not 0.0 < alpha < 0.5:
        raise ValueError(f"alpha must be in (0, 0.5), got {alpha}")
    if isinstance(margin, tuple):
        lower, upper = float(margin[0]), float(margin[1])
    else:
        if margin <= 0:
            raise ValueError(f"margin must be positive, got {margin}")
        lower, upper = -float(margin), float(margin)
    if not lower < upper:
        raise ValueError(f"need lower < upper, got ({lower}, {upper})")
    a, b = _paired_or_one_sample(x, y, paired)
    if b is None:
        n, n_b = a.size, 0
        method = "paired TOST" if y is not None else "one-sample TOST"
        est = float(a.mean()) if n else math.nan
        if n < 2:
            return TostResult(est, lower, upper, alpha, math.nan, math.nan, math.nan, False, math.nan, math.nan,
                              math.nan, math.nan, n, n_b, method, "n < 2: no test")
        se = _sd(a) / math.sqrt(n)
        df = float(n - 1)
    else:
        n, n_b = a.size, b.size
        method = "Welch TOST"
        if n < 2 or n_b < 2:
            est = float(a.mean() - b.mean()) if n and n_b else math.nan
            return TostResult(est, lower, upper, alpha, math.nan, math.nan, math.nan, False, math.nan, math.nan,
                              math.nan, math.nan, n, n_b, method, "each group needs n >= 2")
        est, se, df = _welch(a, b)
    if se == 0.0:
        p_lo = 0.0 if est > lower else 1.0
        p_hi = 0.0 if est < upper else 1.0
        p = max(p_lo, p_hi)
        return TostResult(est, lower, upper, alpha, p_lo, p_hi, p, p < alpha, est, est, 0.0, df, n, n_b, method,
                          "zero spread")
    p_lo = float(sps.t.sf((est - lower) / se, df))
    p_hi = float(sps.t.cdf((est - upper) / se, df))
    p = max(p_lo, p_hi)
    q = float(sps.t.ppf(1.0 - alpha, df))
    return TostResult(est, lower, upper, alpha, p_lo, p_hi, p, p < alpha, est - q * se, est + q * se, se, df, n, n_b,
                      method)


def holm_bonferroni(pvalues: Mapping[str, float] | Sequence[float], alpha: float = 0.05) -> list[HolmRow]:
    """Holm's step-down adjustment (strong control of the family-wise error rate at alpha).

    Sort the m p-values ascending; the adjusted value of the i-th smallest is
    max_{j <= i} min(1, (m - j + 1) p_(j)), and a hypothesis is rejected when its adjusted p-value
    is <= alpha. Valid under any dependence between the tests. Rows come back in input order;
    names are the mapping keys, or "0", "1", ... for a sequence. NaN p-values raise: whether a
    missing test belongs to the family changes m and must be decided by the caller.
    """
    if isinstance(pvalues, Mapping):
        names = [str(k) for k in pvalues]
        values = [float(v) for v in pvalues.values()]
    else:
        values = [float(v) for v in pvalues]
        names = [str(i) for i in range(len(values))]
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    for name, p in zip(names, values):
        if not (0.0 <= p <= 1.0):
            raise ValueError(f"p-value of {name!r} is {p}; every member of the family needs a p-value in [0, 1]")
    m = len(values)
    order = sorted(range(m), key=lambda i: values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * values[i]))
        adjusted[i] = running
    ranks = {i: rank + 1 for rank, i in enumerate(order)}
    return [HolmRow(names[i], values[i], adjusted[i], adjusted[i] <= alpha, ranks[i]) for i in range(m)]


def _hedges_j(df: float) -> float:
    """Exact small-sample correction J(df) = Gamma(df/2) / (sqrt(df/2) Gamma((df - 1)/2)).

    J(1) = 0 (Gamma has a pole at 0); NaN for df < 1.
    """
    if df < 1.0:
        return math.nan
    if df == 1.0:
        return 0.0
    return math.exp(math.lgamma(df / 2.0) - math.lgamma((df - 1.0) / 2.0)) / math.sqrt(df / 2.0)


def _nct_cdf(t_obs: float, df: float, nc: float) -> float:
    """Noncentral-t CDF at t_obs as a function of nc, made total.

    scipy's implementation returns NaN deep in the tails (e.g. t = 20, df = 4, nc < -10, where the
    CDF is 1 to double precision). Those points are far from the roots sought below, so they are
    replaced by the limit on their side (1 for nc < t_obs, 0 for nc > t_obs); the function stays
    monotone and the root is unaffected.
    """
    value = float(sps.nct.cdf(t_obs, df, nc))
    if math.isnan(value):
        return 1.0 if nc < t_obs else 0.0
    return value


def _nct_limits(t_obs: float, df: float, level: float) -> tuple[float, float]:
    """Noncentrality parameters (lo, hi) whose noncentral-t CDF at t_obs is (1+level)/2, (1-level)/2."""

    def solve(target: float) -> float:
        def f(nc: float) -> float:
            return _nct_cdf(t_obs, df, nc) - target

        width = 10.0 + abs(t_obs)
        lo, hi = t_obs - width, t_obs + width
        for _ in range(60):  # the CDF decreases in nc: widen until the root is bracketed
            if f(lo) > 0 > f(hi):
                return float(optimize.brentq(f, lo, hi, xtol=1e-10))
            width *= 2.0
            lo, hi = t_obs - width, t_obs + width
        raise RuntimeError(f"could not bracket the noncentrality parameter for t={t_obs}, df={df}")

    return solve(0.5 + level / 2.0), solve(0.5 - level / 2.0)


def cohens_d_with_ci(
    x: ArrayLike, y: ArrayLike | None = None, *, paired: bool | None = None, level: float = 0.95
) -> EffectSize:
    """Cohen's d with an exact interval from inverting the noncentral t distribution.

    * paired / one sample: d_z = mean(d) / sd(d); sqrt(n) d_z follows a noncentral t with n - 1 df
      and noncentrality sqrt(n) delta, so the interval for delta is the inverted noncentral t.
    * unpaired: d_s = (mean(x) - mean(y)) / s_pooled; d_s / sqrt(1/n_x + 1/n_y) is noncentral t with
      n_x + n_y - 2 df (equal-variance assumption, as in the textbook d).
    Assumptions: normal data. With 5 seeds the interval is wide; it is reported so that effect sizes
    are comparable across metrics with different scales, not as a test.
    """
    _check_level(level)
    a, b = _paired_or_one_sample(x, y, paired)
    if b is None:
        n, n_b = a.size, 0
        kind = "d_z" if y is not None else "d_1"
        if n < 2:
            return EffectSize(math.nan, math.nan, math.nan, level, kind, math.nan, n, n_b, math.nan, "n < 2")
        sd = _sd(a)
        df = float(n - 1)
        scale = 1.0 / math.sqrt(n)
        diff = float(a.mean())
    else:
        n, n_b = a.size, b.size
        kind = "d_s"
        if n < 2 or n_b < 2:
            return EffectSize(math.nan, math.nan, math.nan, level, kind, math.nan, n, n_b, math.nan,
                              "each group needs n >= 2")
        df = float(n + n_b - 2)
        sd = math.sqrt(((n - 1) * _sd(a) ** 2 + (n_b - 1) * _sd(b) ** 2) / df)
        scale = math.sqrt(1.0 / n + 1.0 / n_b)
        diff = float(a.mean() - b.mean())
    if sd == 0.0:
        return EffectSize(math.nan, math.nan, math.nan, level, kind, math.nan, n, n_b, df,
                          "zero standard deviation: d undefined")
    d = diff / sd
    nc_lo, nc_hi = _nct_limits(d / scale, df, level)
    return EffectSize(d, nc_lo * scale, nc_hi * scale, level, kind, d * _hedges_j(df), n, n_b, df)
