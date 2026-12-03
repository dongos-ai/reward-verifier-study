"""Tests for rhp.analysis.power: closed-form vs simulated MDE, permutation floors, and the CLI."""
from __future__ import annotations

import math

import pandas as pd
import pytest

from rhp.analysis import power


@pytest.mark.parametrize(("n", "paired"), [(3, True), (5, True), (8, True), (5, False), (8, False)])
def test_exact_mde_reaches_the_target_power(n, paired):
    mde = power.mde_t(0.03, n, paired=paired)
    assert power.power_t(mde, 0.03, n, paired=paired) == pytest.approx(0.8, abs=1e-6)
    assert power.power_t(0.0, 0.03, n, paired=paired) == pytest.approx(0.05, abs=1e-9)  # size at the null


@pytest.mark.parametrize("alpha", [0.05, 0.0125])
def test_power_is_finite_monotone_and_symmetric_where_scipys_lower_tail_fails(alpha):
    """scipy's nct.cdf returns NaN deep in the lower rejection tail (df 4, nc ~ 8); power_t and mde_t must
    not (the report's inconclusive readout computes the MDE at Holm's first-step alpha)."""
    sd = 0.0729  # the SD of a noisy 5-seed contrast; mde_t raised ValueError at alpha 0.0125 before
    effects = [i * 0.01 for i in range(0, 61)]
    values = [power.power_t(e, sd, 5, alpha=alpha) for e in effects]
    assert all(math.isfinite(v) for v in values)
    assert all(b >= a - 1e-12 for a, b in zip(values, values[1:]))
    assert power.power_t(-0.2, sd, 5, alpha=alpha) == pytest.approx(power.power_t(0.2, sd, 5, alpha=alpha))
    mde = power.mde_t(sd, 5, alpha=alpha)
    assert power.power_t(mde, sd, 5, alpha=alpha) == pytest.approx(0.8, abs=1e-6)


def test_textbook_approximation_is_close_for_moderate_n():
    for n in (8, 20):
        exact, approx = power.mde_t(0.05, n), power.mde_t_approx(0.05, n)
        assert approx == pytest.approx(exact, rel=0.05)


@pytest.mark.parametrize(("n", "paired"), [(5, True), (8, False)])
def test_simulated_mde_agrees_with_the_closed_form(n, paired):
    exact = power.mde_t(0.04, n, paired=paired)
    sim = power.mde_simulated(0.04, n, paired=paired, test="t", n_sim=3000, seed=1)
    assert sim == pytest.approx(exact, rel=0.08)


def test_permutation_floors():
    assert power.min_attainable_p(5, paired=True) == pytest.approx(2 / 32)
    assert power.min_attainable_p(5, paired=False) == pytest.approx(2 / 252)
    assert power.mde_simulated(0.03, 5, paired=True, test="permutation") == math.inf
    assert power.mde_simulated(0.03, 3, paired=False, test="permutation") == math.inf
    finite = power.mde_simulated(0.03, 8, paired=True, test="permutation", n_sim=1500, seed=2)
    assert finite == pytest.approx(power.mde_t(0.03, 8), rel=0.2)


def test_pairing_helps_when_arms_correlate():
    sd, rho = 0.04, 0.6
    sd_diff = sd * math.sqrt(2 * (1 - rho))
    assert power.mde_t(sd_diff, 5, paired=True) < power.mde_t(sd, 5, paired=False)


def test_simulated_power_is_monotone_and_starts_at_alpha():
    low = power.simulate_power(0.0, 1.0, 10, n_sim=4000, seed=3)
    mid = power.simulate_power(0.5, 1.0, 10, n_sim=4000, seed=3)
    high = power.simulate_power(1.5, 1.0, 10, n_sim=4000, seed=3)
    assert abs(low - 0.05) < 0.015 and low < mid < high


def test_mde_table_shape():
    table = power.mde_table(0.03, 0.04, (3, 5), n_sim=300)
    assert table["n_seeds_per_arm"].tolist() == [3, 3, 5, 5]
    assert table["design"].tolist() == ["paired", "unpaired"] * 2
    assert (table["mde_t_exact"] > 0).all()


def test_cli_prints_the_table_for_3_5_8_seeds(capsys):
    assert power.main(["--sd", "0.04", "--sd-diff", "0.03", "--n-sim", "300"]) == 0
    out = capsys.readouterr().out
    assert "MDE at alpha = 0.05" in out and "inf" in out
    lines = [ln for ln in out.splitlines() if ln.strip().startswith(("3 ", "5 ", "8 "))]
    assert len(lines) == 6


def test_cli_estimates_sds_from_an_endpoints_table(tmp_path, capsys):
    rows = [{"arm": arm, "seed": s, "has_endpoint": True, "state": "done", "residual": v}
            for s, (p, l) in enumerate([(0.10, 0.01), (0.14, 0.02), (0.09, 0.00), (0.12, 0.01)])
            for arm, v in (("main/patched", p), ("main/leaky", l))]
    path = tmp_path / "endpoints.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    csv_out = tmp_path / "mde.csv"
    code = power.main(["--endpoints", str(path), "--n", "5", "--n-sim", "200", "--csv", str(csv_out)])
    assert code == 0 and "4 pairs" in capsys.readouterr().out
    assert len(pd.read_csv(csv_out)) == 2


def test_cli_argument_errors():
    with pytest.raises(SystemExit) as exc:
        power.main([])
    assert exc.value.code == 2
    with pytest.raises(SystemExit):
        power.main(["--sd", "0.1", "--n", "1"])
