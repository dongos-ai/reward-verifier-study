"""Tests for rhp.analysis.stats: hand examples, agreement with scipy, Monte-Carlo coverage, null p-values.

Monte-Carlo checks are seeded and use loose tolerances (several binomial standard errors), so they are
deterministic and robust to harmless numerical changes.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
from scipy import stats as sps

from rhp.analysis import stats

N_MC = 3000
# Coverage of a 95% interval estimated from N_MC replications: binomial SE ~ 0.004; allow ~4 SE.
COVER_LO, COVER_HI = 0.932, 0.968


def _coverage(hits: list[bool]) -> float:
    return float(np.mean(hits))


# ---------------------------------------------------------------------------------------------
# t intervals


def test_t_interval_hand_example():
    iv = stats.t_interval([1, 2, 3, 4, 5])
    se = math.sqrt(2.5) / math.sqrt(5)
    q = sps.t.ppf(0.975, 4)
    assert iv.estimate == pytest.approx(3.0)
    assert (iv.lo, iv.hi) == pytest.approx((3 - q * se, 3 + q * se))
    assert iv.p_value == pytest.approx(sps.ttest_1samp([1, 2, 3, 4, 5], 0.0).pvalue)
    assert iv.df == 4 and iv.n == 5


def test_t_interval_degenerate_cases():
    one = stats.t_interval([0.3])
    assert one.estimate == 0.3 and math.isnan(one.lo) and "n = 1" in one.note
    flat = stats.t_interval([0.0, 0.0, 0.0])
    assert (flat.lo, flat.hi, flat.p_value) == (0.0, 0.0, 1.0)
    with pytest.raises(ValueError):
        stats.t_interval([])


@pytest.mark.parametrize("bad", [[0.1, float("nan"), 0.2], [0.1, float("inf")]])
def test_non_finite_inputs_raise(bad):
    with pytest.raises(ValueError, match="NaN or inf"):
        stats.t_interval(bad)
    with pytest.raises(ValueError):
        stats.permutation_test(bad)


def test_paired_and_welch_match_scipy():
    rng = np.random.default_rng(1)
    x, y = rng.normal(0.3, 0.05, 5), rng.normal(0.25, 0.08, 5)
    paired = stats.paired_t_interval(x, y)
    assert paired.p_value == pytest.approx(sps.ttest_rel(x, y).pvalue)
    assert paired.estimate == pytest.approx(float(np.mean(x - y)))
    welch = stats.welch_t_interval(x, y)
    assert welch.p_value == pytest.approx(sps.ttest_ind(x, y, equal_var=False).pvalue)
    with pytest.raises(ValueError, match="equal lengths"):
        stats.paired_t_interval(x, y[:4])


def test_t_interval_coverage_monte_carlo():
    rng = np.random.default_rng(20261027)
    hits = [stats.t_interval(rng.normal(0.3, 0.1, 5)).contains(0.3) for _ in range(N_MC)]
    assert COVER_LO <= _coverage(hits) <= COVER_HI


def test_paired_t_coverage_with_shared_seed_effect():
    """A large seed effect shared by both arms does not affect the paired interval."""
    rng = np.random.default_rng(7)
    hits = []
    for _ in range(N_MC):
        seed_effect = rng.normal(0.0, 0.2, 5)
        x = 0.30 + seed_effect + rng.normal(0, 0.02, 5)
        y = 0.25 + seed_effect + rng.normal(0, 0.02, 5)
        hits.append(stats.paired_t_interval(x, y).contains(0.05))
    assert COVER_LO <= _coverage(hits) <= COVER_HI


def test_t_band_matches_t_interval_and_handles_nan():
    m = np.array([[0.1, 0.2, np.nan], [0.3, 0.1, 0.4], [0.2, 0.5, np.nan]])
    mean, lo, hi, n = stats.t_band(m)
    assert n.tolist() == [3, 3, 1]
    for j in range(2):
        iv = stats.t_interval(m[:, j])
        assert (mean[j], lo[j], hi[j]) == pytest.approx((iv.estimate, iv.lo, iv.hi))
    assert mean[2] == pytest.approx(0.4) and math.isnan(lo[2])


def test_wilson_interval_hand_values():
    iv = stats.wilson_interval(5, 10)
    assert (iv.lo, iv.hi) == pytest.approx((0.2366, 0.7634), abs=1e-4)
    zero = stats.wilson_interval(0, 100)
    assert zero.lo == 0.0 and 0.03 < zero.hi < 0.04


# ---------------------------------------------------------------------------------------------
# null p-values


def test_t_test_p_values_uniform_under_null():
    rng = np.random.default_rng(3)
    p = np.array([stats.t_interval(rng.normal(0.0, 1.0, 5)).p_value for _ in range(N_MC)])
    assert sps.kstest(p, "uniform").pvalue > 0.01
    assert abs(np.mean(p <= 0.05) - 0.05) < 0.015


def test_permutation_p_values_valid_under_null():
    """Exact tests are valid: P(p <= alpha) <= alpha, and close to alpha when the grid is fine."""
    rng = np.random.default_rng(4)
    unpaired = np.array([stats.permutation_test(rng.normal(size=6), rng.normal(size=6), paired=False).p_value
                         for _ in range(1500)])
    paired = np.array([stats.permutation_test(rng.normal(size=10), rng.normal(size=10), paired=True).p_value
                       for _ in range(1500)])
    for p in (unpaired, paired):
        assert np.mean(p <= 0.05) <= 0.05 + 0.017  # valid (up to Monte-Carlo error)
        assert np.mean(p <= 0.05) >= 0.05 - 0.02  # and not grossly conservative
        assert sps.kstest(p, "uniform").pvalue > 0.001  # discrete but close to uniform


# ---------------------------------------------------------------------------------------------
# permutation tests


def test_exact_sign_flip_minimum_p_is_2_over_32_for_five_pairs():
    x = np.array([0.31, 0.42, 0.25, 0.38, 0.29])
    y = x - np.array([0.05, 0.02, 0.07, 0.03, 0.04])  # every difference positive: most extreme
    res = stats.permutation_test(x, y, paired=True)
    assert res.exact and res.n_permutations == 32
    assert res.min_p == pytest.approx(2 / 32)
    assert res.p_value == pytest.approx(2 / 32)
    one_sided = stats.permutation_test(x, y, paired=True, alternative="greater")
    assert one_sided.p_value == pytest.approx(1 / 32) and one_sided.min_p == pytest.approx(1 / 32)


def test_exact_unpaired_minimum_p_is_2_over_252_for_five_vs_five():
    x = np.array([0.50, 0.52, 0.55, 0.58, 0.61])
    y = np.array([0.10, 0.12, 0.15, 0.18, 0.21])  # complete separation
    res = stats.permutation_test(x, y, paired=False)
    assert res.exact and res.n_permutations == 252
    assert res.min_p == pytest.approx(2 / 252)
    assert res.p_value == pytest.approx(2 / 252)


def test_zero_differences_raise_the_minimum_attainable_p():
    """Flipping a zero difference changes nothing, so two zeros out of five leave 2/8."""
    res = stats.permutation_test([0.1, 0.2, 0.3, 0.0, 0.0])
    assert res.min_p == pytest.approx(2 / 8)


def test_permutation_monte_carlo_fallback_agrees_with_exact():
    rng = np.random.default_rng(5)
    x, y = rng.normal(0.5, 1, 7), rng.normal(0, 1, 7)
    exact = stats.permutation_test(x, y, paired=False)
    mc = stats.permutation_test(x, y, paired=False, max_exact=100, n_resamples=40_000, seed=1)
    assert exact.exact and not mc.exact
    assert mc.p_value == pytest.approx(exact.p_value, abs=0.01)
    assert mc.min_p == pytest.approx(1 / 40_001)
    d = rng.normal(0.3, 1, 20)  # 2**20 > 200000: Monte Carlo by default
    big = stats.permutation_test(d, n_resamples=20_000)
    assert not big.exact and 0 < big.p_value <= 1


def test_permutation_needs_explicit_pairing():
    with pytest.raises(ValueError, match="paired"):
        stats.permutation_test([1.0, 2.0], [0.0, 1.0])


# ---------------------------------------------------------------------------------------------
# TOST


def test_tost_declares_equivalence_for_a_tight_null_difference():
    rng = np.random.default_rng(6)
    x = 0.20 + rng.normal(0, 0.003, 5)
    y = x + rng.normal(0, 0.003, 5)
    res = stats.tost(x, y, margin=0.02, paired=True)
    assert res.equivalent and res.p_value < 0.05
    assert res.p_value == pytest.approx(max(res.p_lower, res.p_upper))
    assert -0.02 < res.ci_lo and res.ci_hi < 0.02


def test_tost_rejects_equivalence_for_a_large_difference():
    x = np.array([0.30, 0.31, 0.29, 0.32, 0.30])
    res = stats.tost(x, x - 0.05, margin=0.02, paired=True)
    assert not res.equivalent and res.p_value > 0.5


def test_tost_equivalence_iff_ci_inside_margins():
    rng = np.random.default_rng(8)
    for _ in range(300):
        x, y = rng.normal(0, 0.02, 6), rng.normal(0, 0.02, 6)
        for res in (stats.tost(x, y, margin=0.02, paired=True), stats.tost(x, y, margin=0.02, paired=False)):
            assert res.equivalent == (res.ci_lo > res.lower and res.ci_hi < res.upper)


def test_tost_size_at_the_margin_is_at_most_alpha():
    rng = np.random.default_rng(9)
    rejections = [stats.tost(0.02 + rng.normal(0, 0.01, 5), margin=0.02).equivalent for _ in range(N_MC)]
    assert np.mean(rejections) <= 0.05 + 0.012


def test_tost_asymmetric_margin_and_validation():
    res = stats.tost([0.010, 0.012, 0.011, 0.009], margin=(-0.01, 0.02))
    assert (res.lower, res.upper) == (-0.01, 0.02) and res.equivalent
    with pytest.raises(ValueError):
        stats.tost([0.1, 0.2], margin=-0.1)
    with pytest.raises(ValueError, match="paired"):
        stats.tost([0.1, 0.2], [0.1, 0.3], margin=0.1)


# ---------------------------------------------------------------------------------------------
# Holm


def test_holm_bonferroni_hand_example():
    rows = stats.holm_bonferroni([0.01, 0.04, 0.03, 0.005], alpha=0.05)
    # sorted 0.005 (x4 = 0.02), 0.01 (x3 = 0.03), 0.03 (x2 = 0.06), 0.04 (x1 = 0.04 -> running max 0.06)
    assert [r.p_adjusted for r in rows] == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert [r.reject for r in rows] == [True, False, False, True]
    assert [r.rank for r in rows] == [2, 4, 3, 1]
    named = stats.holm_bonferroni({"H1": 0.2, "H-sub": 0.001})
    assert [(r.name, r.p_adjusted, r.reject) for r in named] == [("H1", 0.2, False), ("H-sub", 0.002, True)]


def test_holm_caps_at_one_and_rejects_nan():
    assert [r.p_adjusted for r in stats.holm_bonferroni([0.6, 0.7])] == [1.0, 1.0]
    with pytest.raises(ValueError, match="p-value"):
        stats.holm_bonferroni([0.01, float("nan")])


# ---------------------------------------------------------------------------------------------
# ratio of means


def test_fieller_and_log_delta_coverage_independent_groups():
    rng = np.random.default_rng(10)
    fieller, logd = [], []
    for _ in range(N_MC):
        x, y = rng.normal(2.0, 0.5, 8), rng.normal(4.0, 0.5, 8)
        fieller.append(stats.ratio_of_means_interval(x, y, method="fieller").contains(0.5))
        logd.append(stats.ratio_of_means_interval(x, y, method="log_delta").contains(0.5))
    assert COVER_LO <= _coverage(fieller) <= COVER_HI
    assert 0.925 <= _coverage(logd) <= 0.97


def test_fieller_matches_a_hand_solved_quadratic():
    x, y = np.array([1.0, 1.2, 0.8, 1.1]), np.array([2.0, 2.2, 1.9, 2.1])
    iv = stats.ratio_of_means_interval(x, y)
    mx, my = x.mean(), y.mean()
    vx, vy = x.var(ddof=1) / 4, y.var(ddof=1) / 4
    df = (vx + iv.estimate**2 * vy) ** 2 / (vx**2 / 3 + iv.estimate**4 * vy**2 / 3)
    t2 = sps.t.ppf(0.975, df) ** 2
    for r in (iv.lo, iv.hi):  # both ends solve (mx - r my)^2 = t^2 (vx + r^2 vy)
        assert (mx - r * my) ** 2 == pytest.approx(t2 * (vx + r * r * vy), rel=1e-9)
    assert iv.lo < mx / my < iv.hi


def test_fieller_unbounded_when_the_denominator_is_not_significant():
    iv = stats.ratio_of_means_interval([0.2, 0.3, 0.25], [0.01, -0.02, 0.015])
    assert iv.lo == -math.inf and iv.hi == math.inf and "unbounded" in iv.note


def test_paired_fieller_is_tighter_under_positive_correlation():
    rng = np.random.default_rng(11)
    shared = rng.normal(0, 0.1, 6)
    x, y = 0.2 + shared + rng.normal(0, 0.01, 6), 0.6 + 3 * shared + rng.normal(0, 0.01, 6)
    indep = stats.ratio_of_means_interval(x, y)
    paired = stats.ratio_of_means_interval(x, y, paired=True)
    assert paired.hi - paired.lo < indep.hi - indep.lo


def test_log_delta_needs_positive_means():
    iv = stats.ratio_of_means_interval([-0.1, -0.2], [0.3, 0.4], method="log_delta")
    assert math.isnan(iv.lo) and "positive" in iv.note


# ---------------------------------------------------------------------------------------------
# Cohen's d


def test_cohens_d_interval_inverts_the_noncentral_t():
    d = np.array([0.05, 0.08, 0.02, 0.06, 0.07])
    es = stats.cohens_d_with_ci(d)
    n = d.size
    assert es.d == pytest.approx(d.mean() / d.std(ddof=1))
    t_obs = es.d * math.sqrt(n)
    assert sps.nct.cdf(t_obs, n - 1, es.lo * math.sqrt(n)) == pytest.approx(0.975, abs=1e-6)
    assert sps.nct.cdf(t_obs, n - 1, es.hi * math.sqrt(n)) == pytest.approx(0.025, abs=1e-6)
    assert es.hedges_g < es.d  # the small-sample correction shrinks d


def test_cohens_d_coverage_paired_and_unpaired():
    # 1000 replications (each inverts the noncentral t twice): binomial SE ~ 0.007, the band is ~3.5 SE
    rng = np.random.default_rng(12)
    paired_hits, unpaired_hits = [], []
    for _ in range(1000):
        diffs = rng.normal(0.5, 1.0, 6)
        es = stats.cohens_d_with_ci(diffs)
        paired_hits.append(es.lo <= 0.5 <= es.hi)
        x, y = rng.normal(0.8, 1.0, 6), rng.normal(0.0, 1.0, 6)
        es2 = stats.cohens_d_with_ci(x, y, paired=False)
        unpaired_hits.append(es2.lo <= 0.8 <= es2.hi)
    assert 0.925 <= _coverage(paired_hits) <= 0.975
    assert 0.925 <= _coverage(unpaired_hits) <= 0.975


def test_cohens_d_large_effect_and_zero_spread():
    es = stats.cohens_d_with_ci([1.00, 1.01, 0.99, 1.02, 1.00])  # t ~ 200: deep noncentral-t tails
    assert math.isfinite(es.lo) and es.lo < es.d < es.hi
    flat = stats.cohens_d_with_ci([0.1, 0.1, 0.1])
    assert math.isnan(flat.d) and "zero" in flat.note


# ---------------------------------------------------------------------------------------------
# bootstrap


def test_bootstrap_warns_below_eight_seeds():
    with pytest.warns(UserWarning, match="under-covers"):
        iv = stats.bootstrap_interval([0.1, 0.2, 0.15, 0.3, 0.25])
    assert "under-covers" in iv.note
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        stats.bootstrap_interval(np.linspace(0, 1, 8))


def test_bootstrap_agrees_with_scipy_on_a_larger_sample():
    rng = np.random.default_rng(13)
    x = rng.lognormal(0, 0.5, 40)
    for method in ("percentile", "bca"):
        ours = stats.bootstrap_interval(x, method=method, n_resamples=20_000, seed=1)
        ref = sps.bootstrap((x,), np.mean, method="BCa" if method == "bca" else "percentile",
                            n_resamples=20_000, random_state=np.random.default_rng(2)).confidence_interval
        assert ours.lo == pytest.approx(ref.low, abs=0.03)
        assert ours.hi == pytest.approx(ref.high, abs=0.03)


def test_bootstrap_degenerate_and_custom_statistic():
    with pytest.warns(UserWarning):
        flat = stats.bootstrap_interval([0.2, 0.2, 0.2])
    assert (flat.lo, flat.hi) == pytest.approx((0.2, 0.2))
    med = stats.bootstrap_interval(np.arange(20.0), statistic=lambda a: np.median(a, axis=-1), method="percentile")
    assert med.estimate == pytest.approx(9.5) and med.lo < 9.5 < med.hi


def test_results_serialise_to_strict_json():
    import json

    iv = stats.ratio_of_means_interval([0.2, 0.3, 0.25], [0.01, -0.02, 0.015])
    text = json.dumps(iv.to_dict(), allow_nan=False)  # inf bounds become null
    assert json.loads(text)["lo"] is None
