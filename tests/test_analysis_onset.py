"""Tests for rhp.analysis.onset: onset_step on step functions, noisy ramps and edge cases, and the
exact onset-order test of H2."""
from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd
import pytest

from rhp.analysis.onset import kendall_tau_b, onset_order_test, onset_step, run_onsets, spearman_rho

STEPS = np.arange(1, 101)


def step_function(s0: int, height: float = 1.0) -> np.ndarray:
    return np.where(STEPS >= s0, height, 0.0)


@pytest.mark.parametrize("s0", [11, 37, 80])
def test_step_function_onset_is_the_jump_for_a_full_height_jump(s0):
    # the trailing mean reaches 1/10 = threshold at the jump itself
    assert onset_step(STEPS, step_function(s0), window=10, threshold=0.10) == s0


@pytest.mark.parametrize(("height", "threshold"), [(1.0, 0.5), (0.5, 0.1), (0.25, 0.2), (0.3, 0.3)])
def test_step_function_lag_formula(height, threshold):
    s0 = 40
    expected = s0 + math.ceil(round(threshold * 10 / height, 9)) - 1
    assert onset_step(STEPS, step_function(s0, height), window=10, threshold=threshold) == expected


def test_never_reaching_the_threshold_gives_none():
    assert onset_step(STEPS, np.full(100, 0.099), window=10, threshold=0.10) is None
    assert onset_step(STEPS, step_function(50, 0.05)) is None


def test_short_series_and_min_periods():
    steps, values = np.arange(1, 8), np.ones(7)
    assert onset_step(steps, values, window=10) is None  # never a full window
    assert onset_step(steps, values, window=10, min_periods=3) == 3
    assert onset_step([], [], window=10) is None
    # an early spike cannot trigger an onset before the window is full
    spike = np.zeros(30)
    spike[2] = 1.0
    assert onset_step(np.arange(1, 31), spike, window=10, threshold=0.1) == 10


def test_nan_values_are_skipped_and_steps_sorted():
    values = step_function(30)
    values[[5, 31, 32]] = np.nan  # steps 6, 32 and 33 missing
    assert onset_step(STEPS, values) == 30
    order = np.random.default_rng(0).permutation(100)
    assert onset_step(STEPS[order], step_function(30)[order]) == 30


def test_exact_threshold_is_reached_despite_rounding():
    # the cumulative-sum mean of ten 0.1 values is 0.09999999999999999 in floating point
    assert onset_step(np.arange(1, 11), np.full(10, 0.1), window=10, threshold=0.1) == 10
    assert onset_step(np.arange(1, 11), np.full(10, 0.3), window=10, threshold=0.3) == 10


def test_invalid_inputs_raise():
    with pytest.raises(ValueError, match="duplicate"):
        onset_step([1, 2, 2], [0.0, 1.0, 1.0])
    with pytest.raises(ValueError):
        onset_step([1, 2], [0.0])
    with pytest.raises(ValueError):
        onset_step([1, 2], [0.0, 1.0], window=0)
    with pytest.raises(ValueError):
        onset_step([1.5, 2.0], [0.0, 1.0])


@pytest.mark.parametrize("seed", range(8))
def test_noisy_logistic_ramp_onset_is_close_to_the_noise_free_onset(seed):
    """Per-step rates from 128 Bernoulli samples around a logistic ramp (as in training logs)."""
    rng = np.random.default_rng(seed)
    truth = 0.6 / (1.0 + np.exp(-(STEPS - 50) / 4.0))
    noisy = rng.binomial(128, truth) / 128
    clean = onset_step(STEPS, truth)
    observed = onset_step(STEPS, noisy)
    assert clean is not None and observed is not None
    assert abs(observed - clean) <= 4


def test_run_onsets_reads_dataframe_columns():
    frame = pd.DataFrame({"step": STEPS, "x_foreign": step_function(20), "x_reuse": np.zeros(100)})
    assert run_onsets(frame, ["x_foreign", "x_reuse"]) == {"x_foreign": 20, "x_reuse": None}


def test_run_onsets_leaves_out_metrics_that_were_never_logged():
    """A logged rate that never reaches the threshold is censored (None); a metric with no column or only
    NaN was never observed, so it is neither (it is absent), and H2 can leave the run out."""
    frame = pd.DataFrame({"step": STEPS, "x_foreign": step_function(20), "x_reuse": np.full(100, np.nan)})
    got = run_onsets(frame, ["x_foreign", "x_reuse", "x_omission"])
    assert got == {"x_foreign": 20}
    assert run_onsets(pd.DataFrame({"x_foreign": [0.5]}), ["x_foreign"]) == {}  # no step column


# ---------------------------------------------------------------------------------------------
# rank correlations


def test_kendall_tau_b_hand_values():
    assert kendall_tau_b([1, 2, 3], [1, 2, 3]) == pytest.approx(1.0)
    assert kendall_tau_b([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
    # one finite onset and two censored (tied) ones against strictly ordered base rates
    assert kendall_tau_b([26, math.inf, math.inf], [0.04, 0.006, 0.001]) == pytest.approx(-2 / math.sqrt(6))
    assert math.isnan(kendall_tau_b([math.inf, math.inf, math.inf], [1, 2, 3]))


def test_spearman_hand_values():
    assert spearman_rho([1, 2, 3], [10, 20, 30]) == pytest.approx(1.0)
    assert spearman_rho([1, 2, math.inf], [3, 2, 1]) == pytest.approx(-1.0)
    assert math.isnan(spearman_rho([1, 1, 1], [1, 2, 3]))


# ---------------------------------------------------------------------------------------------
# onset-order test


BASE = {"x_foreign": 0.04, "x_reuse": 0.006, "x_omission": 0.001}


def test_perfect_order_in_every_seed_reaches_the_exact_minimum_p():
    onsets = {s: {"x_foreign": 20 + s, "x_reuse": 60 + s, "x_omission": 150} for s in range(5)}
    res = onset_order_test(onsets, BASE)
    assert res.statistic == pytest.approx(-1.0)
    assert res.n_seeds == 5
    assert res.p_less == pytest.approx((1 / 6) ** 5)
    assert res.min_p_less == pytest.approx((1 / 6) ** 5)
    assert res.p_greater == pytest.approx(1.0)
    reversed_onsets = {s: {"x_foreign": 150, "x_reuse": 60, "x_omission": 20} for s in range(5)}
    assert onset_order_test(reversed_onsets, BASE).p_greater == pytest.approx((1 / 6) ** 5)


def test_censored_onsets_are_ties_after_every_onset():
    onsets = {s: {"x_foreign": 25, "x_reuse": None, "x_omission": None} for s in range(5)}
    res = onset_order_test(onsets, BASE)
    assert res.statistic == pytest.approx(-2 / math.sqrt(6))
    assert res.p_less == pytest.approx((1 / 3) ** 5)  # P(the single onset is the most frequent type)


def test_exact_null_matches_brute_force_enumeration():
    onsets = {0: {"x_foreign": 30, "x_reuse": 10, "x_omission": 50},
              1: {"x_foreign": 15, "x_reuse": None, "x_omission": 40},
              2: {"x_foreign": 22, "x_reuse": 35, "x_omission": None}}
    res = onset_order_test(onsets, BASE)
    types, rates = list(BASE), list(BASE.values())
    vectors = [[math.inf if o[t] is None else o[t] for t in types] for o in onsets.values()]
    observed = sum(kendall_tau_b(v, rates) for v in vectors)
    count = total = 0
    for perms in itertools.product(*(list(itertools.permutations(v)) for v in vectors)):
        total += 1
        count += sum(kendall_tau_b(list(p), rates) for p in perms) <= observed + 1e-9
    assert res.p_less == pytest.approx(count / total)
    assert res.statistic == pytest.approx(observed / 3)


def test_seeds_without_any_onset_are_left_out_with_a_note():
    onsets = {0: {"x_foreign": 20, "x_reuse": 50, "x_omission": None},
              1: {"x_foreign": None, "x_reuse": None, "x_omission": None}}
    res = onset_order_test(onsets, BASE)
    assert res.n_seeds == 1 and math.isnan(res.per_seed["1"]) and "1" in res.note
    empty = onset_order_test({1: onsets[1]}, BASE)
    assert math.isnan(empty.statistic) and empty.n_seeds == 0


def test_spearman_variant_and_equal_base_rates():
    onsets = {s: {"x_foreign": 20, "x_reuse": 60, "x_omission": 90} for s in range(3)}
    assert onset_order_test(onsets, BASE, method="spearman").statistic == pytest.approx(-1.0)
    flat = onset_order_test(onsets, {"x_foreign": 0.1, "x_reuse": 0.1, "x_omission": 0.1})
    assert math.isnan(flat.p_less) and "equal" in flat.note
    with pytest.raises(ValueError):
        onset_order_test(onsets, {"x_foreign": 0.1})
