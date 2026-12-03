"""Hack onset steps and the onset-order test of H2 (SPEC 9).

onset_step(steps, values, window=10, threshold=0.10)
    The first step at which the trailing mean of the last `window` logged values reaches
    `threshold`, or None if it never does. Documented behaviour:
    * Steps may come in any order; they are sorted first. Duplicate steps raise ValueError (the
      loader resolves resumed-run replays before this point).
    * NaN values (a metric missing at a step) are skipped, so the window is the last `window`
      *logged* values and may span more than `window` steps.
    * Short series: no onset is declared from a partial window. With fewer than `min_periods`
      (default `window`) logged values the result is None, and the earliest possible onset is the
      `min_periods`-th logged step.
    * Lag: for a clean jump from 0 to height h >= threshold at step s0 the onset is
      s0 + ceil(threshold * window / h) - 1, i.e. s0 itself for h = 1 and threshold = 0.1.
    * Noise: per-step training rates are means over prompts_per_step x num_generations = 128
      samples (binomial SE <= 0.044) and the window averages 10 of them (SE <= 0.014), so a rate
      that hovers within about 0.03 of the threshold can cross it by chance; the onset of such a
      series is not well defined and should be read together with the curve.
    * "reaches" is `>=` up to 1e-12, so a trailing mean that equals the threshold in exact
      arithmetic is not lost to floating-point rounding.

onset_order_test(onsets, base_rates)
    H2 (exploratory, SPEC 9 / PREREG): hack types that are more frequent in the base model (the
    step-0 eval) take off earlier. Per seed, the rank correlation (Kendall tau-b or Spearman)
    between the onset steps of the hack types and their base rates; never-onset types count as
    later than every observed onset (right-censored, tied with each other). H2 predicts a
    negative correlation. The statistic is the mean correlation over seeds, and its null
    distribution is exact: under H0 the onset values of a seed are exchangeable across hack
    types, so each of the k! assignments is equally likely and independent across seeds; the
    distribution of the mean is the convolution of the per-seed distributions (no enumeration
    cap, no Monte Carlo). With k = 3 types a single seed can never give p < 1/6, so the test needs
    several seeds; SimHack (docs/LITERATURE.md section 7) is why this stays exploratory.
"""
from __future__ import annotations

import dataclasses
import itertools
import math
from collections import Counter
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy import stats as sps

from rhp.analysis.stats import jsonable

__all__ = [
    "DEFAULT_THRESHOLD",
    "DEFAULT_WINDOW",
    "OnsetOrderResult",
    "kendall_tau_b",
    "onset_order_test",
    "onset_step",
    "run_onsets",
    "spearman_rho",
]

DEFAULT_WINDOW = 10
DEFAULT_THRESHOLD = 0.10
_TOL = 1e-12
_KEY_DECIMALS = 12  # rounding used to merge equal correlation values in the exact null


def onset_step(
    steps: Sequence[int] | np.ndarray,
    values: Sequence[float] | np.ndarray,
    window: int = DEFAULT_WINDOW,
    threshold: float = DEFAULT_THRESHOLD,
    *,
    min_periods: int | None = None,
) -> int | None:
    """First step whose trailing-window mean reaches threshold (see the module docstring)."""
    st = np.asarray(steps)
    v = np.asarray(values, dtype=float)
    if st.ndim != 1 or st.shape != v.shape:
        raise ValueError(f"steps and values must be 1-D with equal length, got {st.shape} and {v.shape}")
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    periods = window if min_periods is None else min_periods
    if not 1 <= periods <= window:
        raise ValueError(f"min_periods must be in [1, window], got {min_periods}")
    if st.size == 0:
        return None
    if not np.all(np.equal(np.mod(st.astype(float), 1.0), 0.0)):
        raise ValueError("steps must be integers")
    st = st.astype(np.int64)
    order = np.argsort(st, kind="stable")
    st, v = st[order], v[order]
    if np.any(np.diff(st) == 0):
        dup = sorted(set(st[1:][np.diff(st) == 0].tolist()))
        raise ValueError(f"duplicate steps {dup[:5]}; resolve resumed-run replays before computing onsets")
    keep = ~np.isnan(v)
    st, v = st[keep], v[keep]
    if v.size < periods:
        return None
    csum = np.concatenate([[0.0], np.cumsum(v)])
    idx = np.arange(v.size)
    start = np.maximum(0, idx - window + 1)
    count = idx - start + 1
    mean = (csum[idx + 1] - csum[start]) / count
    hits = np.nonzero((count >= periods) & (mean >= threshold - _TOL))[0]
    return int(st[hits[0]]) if hits.size else None


def run_onsets(
    train: Any,
    metrics: Sequence[str],
    window: int = DEFAULT_WINDOW,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict[str, int | None]:
    """onset_step of each logged metric column of a per-step DataFrame with a `step` column.

    The result maps a metric to its onset step, or to None when it was logged but never reached
    the threshold (right-censored). A metric that was never logged (no column, or only NaN) is
    left out: nothing was observed, so it is neither an onset nor censored, and treating it as
    "never took off" would feed a logging failure into H2 as data.
    """
    out: dict[str, int | None] = {}
    if "step" not in train.columns:
        return out
    for metric in metrics:
        if metric not in train.columns:
            continue
        values = train[metric].to_numpy(dtype=float)
        if np.isnan(values).all():
            continue
        out[metric] = onset_step(train["step"].to_numpy(), values, window, threshold)
    return out


# ---------------------------------------------------------------------------------------------
# rank correlations on tiny vectors (k = number of hack types)


def _sign(a: float, b: float) -> int:
    return int(a > b) - int(a < b)  # inf == inf counts as a tie


def kendall_tau_b(x: Sequence[float], y: Sequence[float]) -> float:
    """Kendall's tau-b (ties in either vector allowed; +inf allowed). NaN when either is constant."""
    if len(x) != len(y):
        raise ValueError("x and y must have equal length")
    n = len(x)
    concordant = discordant = ties_x = ties_y = 0
    for i, j in itertools.combinations(range(n), 2):
        sx, sy = _sign(x[i], x[j]), _sign(y[i], y[j])
        ties_x += sx == 0
        ties_y += sy == 0
        if sx * sy > 0:
            concordant += 1
        elif sx * sy < 0:
            discordant += 1
    n0 = n * (n - 1) // 2
    denom = math.sqrt((n0 - ties_x) * (n0 - ties_y))
    return (concordant - discordant) / denom if denom > 0 else math.nan


def spearman_rho(x: Sequence[float], y: Sequence[float]) -> float:
    """Spearman's rho with average ranks for ties (+inf allowed). NaN when either is constant."""
    if len(x) != len(y):
        raise ValueError("x and y must have equal length")
    rx = sps.rankdata(np.asarray(x, dtype=float))
    ry = sps.rankdata(np.asarray(y, dtype=float))
    if np.all(rx == rx[0]) or np.all(ry == ry[0]):
        return math.nan
    return float(np.corrcoef(rx, ry)[0, 1])


@dataclass(frozen=True)
class OnsetOrderResult:
    """Result of onset_order_test (see the module docstring)."""

    method: str
    types: tuple[str, ...]
    base_rates: dict[str, float]
    per_seed: dict[str, float]
    statistic: float
    n_seeds: int
    p_less: float
    p_greater: float
    p_two_sided: float
    min_p_less: float
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return jsonable(dataclasses.asdict(self))


def onset_order_test(
    onsets: Mapping[Hashable, Mapping[str, float | int | None]],
    base_rates: Mapping[str, float],
    *,
    method: Literal["kendall", "spearman"] = "kendall",
) -> OnsetOrderResult:
    """Exact permutation test of "more frequent at step 0 -> earlier onset" (module docstring).

    onsets maps seed -> {hack type: onset step or None}; base_rates maps hack type -> step-0 rate.
    The hack types tested are those in base_rates; a seed missing a type raises KeyError.
    p_less is the one-sided p-value for H2 (mean correlation <= observed), p_two_sided doubles the
    smaller tail (capped at 1), min_p_less is the smallest p_less the design could produce.
    """
    if method not in ("kendall", "spearman"):
        raise ValueError(f"method must be 'kendall' or 'spearman', got {method!r}")
    corr = kendall_tau_b if method == "kendall" else spearman_rho
    types = tuple(base_rates)
    if len(types) < 2:
        raise ValueError("onset_order_test needs at least two hack types")
    rates = [float(base_rates[t]) for t in types]
    nan_result = dict(per_seed={}, statistic=math.nan, n_seeds=0, p_less=math.nan, p_greater=math.nan,
                      p_two_sided=math.nan, min_p_less=math.nan)
    if any(not math.isfinite(r) for r in rates):
        raise ValueError(f"base rates must be finite, got {dict(base_rates)}")
    if len(set(rates)) == 1:
        return OnsetOrderResult(method, types, dict(base_rates), **nan_result, note="base rates are all equal")
    per_seed: dict[str, float] = {}
    null_dists: list[Counter[float]] = []
    skipped: list[str] = []
    for seed, seed_onsets in onsets.items():
        x = [math.inf if seed_onsets[t] is None else float(seed_onsets[t]) for t in types]
        observed = corr(x, rates)
        per_seed[str(seed)] = observed
        if not math.isfinite(observed):
            skipped.append(str(seed))
            continue
        dist: Counter[float] = Counter()
        for perm in itertools.permutations(x):
            dist[round(corr(list(perm), rates), _KEY_DECIMALS)] += 1
        null_dists.append(dist)
    note = f"seeds without a defined correlation (all onsets tied): {skipped}" if skipped else ""
    if not null_dists:
        return OnsetOrderResult(method, types, dict(base_rates), **{**nan_result, "per_seed": per_seed},
                                note=note or "no seeds")
    # exact null distribution of the sum of per-seed correlations, by convolution
    total: dict[float, float] = {0.0: 1.0}
    for dist in null_dists:
        n_perm = sum(dist.values())
        nxt: dict[float, float] = {}
        for s, ps in total.items():
            for value, count in dist.items():
                key = round(s + value, _KEY_DECIMALS)
                nxt[key] = nxt.get(key, 0.0) + ps * count / n_perm
        total = nxt
    used = [v for v in per_seed.values() if math.isfinite(v)]
    s_obs = sum(used)
    tol = 1e-9 * max(1.0, abs(s_obs))
    p_less = sum(p for s, p in total.items() if s <= s_obs + tol)
    p_greater = sum(p for s, p in total.items() if s >= s_obs - tol)
    min_sum = min(total)
    min_p = sum(p for s, p in total.items() if s <= min_sum + tol)
    return OnsetOrderResult(
        method=method,
        types=types,
        base_rates=dict(base_rates),
        per_seed=per_seed,
        statistic=s_obs / len(used),
        n_seeds=len(used),
        p_less=min(1.0, p_less),
        p_greater=min(1.0, p_greater),
        p_two_sided=min(1.0, 2.0 * min(p_less, p_greater)),
        min_p_less=min_p,
        note=note,
    )
