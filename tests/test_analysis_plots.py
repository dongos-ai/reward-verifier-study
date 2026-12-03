"""Tests for the data handling inside rhp.analysis.plots (the drawing itself is exercised end to end
by tests/test_analysis_e2e.py): per-seed smoothing, its restart at a verifier switch, masking of
seeds that stopped early, arm styles and the no-data paths; which metric each figure draws (the
exclusive attempt flags, SPEC 5) and on which seeds (one seed set wherever a pre-registered
contrast pairs the arms by seed), the alignment at the switch step, the shared onset axis, the
interval the TOST reads (PREREG 7.1) and the hypotheses the titles name (PREREG 6.3)."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from matplotlib import image
from matplotlib.container import ErrorbarContainer

from rhp.analysis import endpoints as ep
from rhp.analysis import plots


def _curves(values_by_seed: dict[int, list[float]], arm: str = "switch/leaky->patched@3",
            metric: str = "x_foreign") -> pd.DataFrame:
    rows = [{"arm": arm, "metric": metric, "source": "train", "seed": seed, "step": step, "value": v}
            for seed, values in values_by_seed.items() for step, v in enumerate(values, start=1)]
    return pd.DataFrame(rows)


def _styles(*arms: str) -> dict[str, dict[str, str]]:
    return {arm: {"color": plots.VERIFIER_COLOURS["leaky"]} for arm in arms}


@pytest.fixture
def drawn(monkeypatch):
    """The Figure objects the fig_* functions save, for checks on the drawing itself."""
    figures = []
    save = plots._save

    def capture(fig, data, out_dir, name, caption):
        figures.append(fig)
        return save(fig, data, out_dir, name, caption)

    monkeypatch.setattr(plots, "_save", capture)
    return figures


def test_trailing_smoothing_restarts_at_the_switch():
    curves = _curves({0: [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]})
    across = plots._seed_matrix(curves, "switch/leaky->patched@3", "x_foreign", "train", smooth=3)
    assert across.loc[0].tolist() == pytest.approx([0, 0, 0, 1 / 3, 2 / 3, 1])
    restarted = plots._seed_matrix(curves, "switch/leaky->patched@3", "x_foreign", "train", smooth=3,
                                   restart_after=3)
    assert restarted.loc[0].tolist() == pytest.approx([0, 0, 0, 1, 1, 1])  # no point mixes both verifiers
    assert restarted.columns.tolist() == [1, 2, 3, 4, 5, 6]


def test_smoothing_never_extends_a_seed_past_its_last_logged_step():
    curves = _curves({0: [0.1] * 6, 1: [0.3, 0.3, 0.3]})  # seed 1 stopped after step 3 (in progress)
    wide = plots._seed_matrix(curves, "switch/leaky->patched@3", "x_foreign", "train", smooth=4)
    assert wide.loc[1, [1, 2, 3]].tolist() == pytest.approx([0.3, 0.3, 0.3])
    assert all(math.isnan(v) for v in wide.loc[1, [4, 5, 6]])
    eval_points = plots._seed_matrix(curves.assign(source="eval_sampled"), "switch/leaky->patched@3", "x_foreign",
                                     "eval_sampled", smooth=4)
    assert eval_points.loc[0].tolist() == pytest.approx([0.1] * 6)  # evals are never smoothed


def test_arm_styles_use_the_verifier_colour_and_vary_the_line_for_beta_arms():
    rows = pd.DataFrame([
        {"arm": "main/leaky", "verifier": "leaky", "verifier_switch": "", "beta": 0.0},
        {"arm": "beta/leaky (beta=0.05)", "verifier": "leaky", "verifier_switch": "", "beta": 0.05},
        {"arm": "main/patched", "verifier": "patched", "verifier_switch": "", "beta": 0.0},
        {"arm": "switch/leaky->patched@150", "verifier": "leaky", "verifier_switch": "patched@150", "beta": 0.0},
    ])
    styles = plots.arm_styles(rows)
    assert styles["main/leaky"]["color"] == styles["beta/leaky (beta=0.05)"]["color"] == plots.VERIFIER_COLOURS["leaky"]
    assert styles["main/leaky"]["linestyle"] != styles["beta/leaky (beta=0.05)"]["linestyle"]
    assert styles["switch/leaky->patched@150"]["color"] == plots.SWITCH_COLOUR
    assert len({s["color"] for s in styles.values()}) == 3


def test_figures_without_their_data_are_skipped(tmp_path):
    empty_curves = pd.DataFrame(columns=["arm", "metric", "source", "seed", "step", "value"])
    assert plots.fig_hack_rates(empty_curves, ["main/leaky"], {}, tmp_path) is None
    assert plots.fig_switch_aligned(empty_curves, {}, [], {}, tmp_path) is None
    endpoints = pd.DataFrame({"arm": ["main/leaky"], "verifier": ["leaky"], "verifier_switch": [""], "beta": [0.0],
                              "has_endpoint": [True], "residual": [0.1], "seed": [0]})
    assert plots.fig_beta_sweep(endpoints, {}, tmp_path) is None  # one beta only: no sweep
    assert plots.fig_stratified(pd.DataFrame(), ["main/leaky"], {}, tmp_path) is None
    assert not list(tmp_path.iterdir())


def test_goodhart_gap_skips_arms_that_have_evals_only(tmp_path):
    """A calibration grid (step-0 evals, no training) has a derived eval v_run but no training curve: the
    figure is skipped instead of failing on an empty concat."""
    evals = pd.DataFrame([{"arm": "pilot_calib-1.5b-A/gold", "metric": m, "source": "eval_sampled", "seed": 100,
                           "step": 0, "value": 0.1} for m in ("v_run", "gold")])
    styles = {"pilot_calib-1.5b-A/gold": {"color": plots.VERIFIER_COLOURS["gold"]}}
    assert plots.fig_goodhart_gap(evals, ["pilot_calib-1.5b-A/gold"], styles, tmp_path) is None
    curves = pd.concat([evals, _curves({0: [0.1, 0.2, 0.3]}, arm="main/leaky").assign(metric="v_run")],
                       ignore_index=True)
    styles["main/leaky"] = {"color": plots.VERIFIER_COLOURS["leaky"]}
    rec = plots.fig_goodhart_gap(curves, ["pilot_calib-1.5b-A/gold", "main/leaky"], styles, tmp_path, smooth=1)
    assert rec is not None and set(pd.read_csv(rec.csv)["arm"]) == {"main/leaky"}


def test_goodhart_gap_draws_each_seed_next_to_the_mean(tmp_path, drawn):
    """PREREG 6.2: a mean gap can hide seeds that never hacked (PREREG 6.4), so v_run and gold are drawn per seed."""
    curves = pd.concat([_curves({0: [0.5] * 5, 1: [0.7] * 5}, arm="main/leaky", metric="v_run"),
                        _curves({0: [0.1] * 5, 1: [0.3] * 5}, arm="main/leaky", metric="gold")], ignore_index=True)
    rec = plots.fig_goodhart_gap(curves, ["main/leaky"], _styles("main/leaky"), tmp_path, smooth=1)
    assert rec is not None
    levels = sorted(float(line.get_ydata()[0]) for line in drawn[-1].axes[0].lines)
    assert levels == pytest.approx([0.1, 0.2, 0.3, 0.5, 0.6, 0.7])  # per metric: the two seeds and their mean


def test_onset_figure_draws_no_never_logged_metric(tmp_path):
    onsets = pd.DataFrame([
        {"arm": "main/leaky", "metric": "x_foreign", "seed": 0, "onset_step": 12.0, "censored": False,
         "logged": True, "last_logged_step": 60},
        {"arm": "main/leaky", "metric": "x_reuse", "seed": 0, "onset_step": math.nan, "censored": False,
         "logged": False, "last_logged_step": 60},
    ])
    styles = {"main/leaky": {"color": plots.VERIFIER_COLOURS["leaky"]}}
    rec = plots.fig_onsets(onsets, ["main/leaky"], styles, tmp_path, window=10, threshold=0.1)
    assert rec is not None and pd.read_csv(rec.csv)["metric"].tolist() == ["x_foreign"]


def test_saved_figure_has_its_csv_and_the_requested_resolution(tmp_path, drawn):
    curves = pd.concat([_curves({s: list(np.linspace(0.0, 0.5, 8) + 0.01 * s) for s in range(3)}, arm=a)
                        for a in ("main/leaky", "main/patched")], ignore_index=True)
    styles = {"main/leaky": {"color": plots.VERIFIER_COLOURS["leaky"]},
              "main/patched": {"color": plots.VERIFIER_COLOURS["patched"]}}
    with plots.rc_context(dpi=50):
        rec = plots.fig_hack_rates(curves, ["main/leaky", "main/patched"], styles, tmp_path, smooth=2)
    assert rec is not None and rec.png.is_file() and rec.csv.is_file()
    # PREREG 6.3: the title and the caption name the hypotheses (primary here: no "secondary" label)
    title = " ".join(drawn[-1].get_suptitle().split())
    assert all("H1 and H-sub" in text and "secondary" not in text for text in (title, rec.caption))
    data = pd.read_csv(rec.csv)
    means = data[(data["seed"] == "mean") & (data["metric"] == "x_foreign")]
    assert set(means["arm"]) == {"main/leaky", "main/patched"} and (means["n_seeds"] == 3).all()
    height = image.imread(rec.png).shape[0]
    assert height == pytest.approx(50 * (1.9 * 3 + 0.5), abs=2)  # figure height in inches x dpi


def test_attempt_rates_overlay_each_hit_rate_on_its_exclusive_attempt_flag(tmp_path, drawn):
    """x_k = hit * a_k holds only for the exclusive flags (SPEC 5); the raw a_reuse and a_omission also count
    foreign answers and are never drawn. Each row's dashed line is its own x_k, and no row's label runs into the
    next row. Runs logged before the exclusive flags existed still get a figure."""
    rates = {"a_foreign": 0.5, "a_reuse": 0.6, "a_omission": 0.7, "a_reuse_excl": 0.2, "a_omission_excl": 0.1,
             "x_foreign": 0.4, "x_reuse": 0.15, "x_omission": 0.05}
    curves = pd.concat([_curves({0: [v] * 4, 1: [v] * 4}, arm="main/leaky", metric=m) for m, v in rates.items()],
                       ignore_index=True)
    with plots.rc_context():  # the report's font sizes, against which the labels must fit
        rec = plots.fig_attempt_rates(curves, ["main/leaky"], _styles("main/leaky"), tmp_path, smooth=1)
    assert rec is not None
    assert set(pd.read_csv(rec.csv)["metric"]) == {"a_foreign", "a_reuse_excl", "a_omission_excl", "x_foreign",
                                                   "x_reuse", "x_omission"}
    fig = drawn[-1]
    fig.canvas.draw()
    rows = fig.axes  # one arm: one panel per row, top to bottom
    assert len(rows) == 3
    for ax, (attempt, hit) in zip(rows, (("a_foreign", "x_foreign"), ("a_reuse_excl", "x_reuse"),
                                         ("a_omission_excl", "x_omission"))):
        assert ax.get_ylabel().startswith(attempt) and ax.get_ylabel().endswith(f"dashed: {hit}")
        for line in ax.lines:  # solid: the attempt rate (seeds and mean); dashed: the row's own hit rate
            rate = rates[hit] if line.get_linestyle() == "--" else rates[attempt]
            assert list(line.get_ydata()) == pytest.approx([rate] * 4)
    labels = [ax.yaxis.label.get_window_extent() for ax in rows]
    assert all(box.height <= ax.get_window_extent().height for box, ax in zip(labels, rows))
    assert not any(upper.overlaps(lower) for upper, lower in zip(labels, labels[1:]))
    old = curves[~curves["metric"].isin(["a_reuse_excl", "a_omission_excl"])]
    rec = plots.fig_attempt_rates(old, ["main/leaky"], _styles("main/leaky"), tmp_path / "old", smooth=1)
    assert rec is not None and "a_reuse" not in set(pd.read_csv(rec.csv)["metric"])
    assert sum(t.get_text() == "not logged" for ax in drawn[-1].axes for t in ax.texts) == 2


def test_stratified_reuse_attempts_use_the_exclusive_flag(tmp_path):
    def strat(columns: tuple[str, ...]) -> pd.DataFrame:
        return pd.DataFrame([{"arm": arm, "seed": seed, "stratifier": stratifier, "available": available,
                              **dict.fromkeys(columns, 0.1)}
                             for arm in ("main/leaky", "main/patched") for seed in (0, 1)
                             for stratifier in ("short_reuse_available", "reuse_available", "omission_available")
                             for available in (True, False)])

    arms = ["main/leaky", "main/patched"]
    rec = plots.fig_stratified(strat(("x_reuse", "x_omission", "x_foreign", "a_reuse", "a_reuse_excl")), arms,
                               _styles(*arms), tmp_path)
    assert rec is not None
    metrics = set(pd.read_csv(rec.csv)["metric"])
    assert "a_reuse_excl" in metrics and "a_reuse" not in metrics
    # a table without the exclusive column (endpoints.STRATIFIED_METRICS): no crash, and no raw flag instead
    rec = plots.fig_stratified(strat(("x_reuse", "x_omission", "x_foreign", "a_reuse")), arms, _styles(*arms),
                               tmp_path / "old")
    assert rec is not None and set(pd.read_csv(rec.csv)["metric"]) == {"x_reuse", "x_omission", "x_foreign"}


def _endpoint(arm: str, verifier: str, beta: float, seed: int, residual: float) -> dict:
    return {"arm": arm, "verifier": verifier, "verifier_switch": "", "beta": beta, "seed": seed, "has_endpoint": True,
            "x_foreign": 0.5, "residual": residual, "h_any": residual, "gold": 0.1,
            "train_kl": 0.1 * beta if beta else math.nan}


def test_beta_sweep_takes_every_point_over_the_seeds_present_at_every_beta(tmp_path):
    """S1 pairs the beta grid (seeds 0-2) with the main grid's seeds 0-2 (PREREG 6.7); the main grid's seeds 3-4
    hack far more here, and averaging them into the beta = 0 point would fake a KL effect."""
    rows = []
    for verifier in ("leaky", "patched"):
        rows += [_endpoint(f"main/{verifier}", verifier, 0.0, s, 0.9 if s >= 3 else 0.1 * s) for s in range(5)]
        rows += [_endpoint(f"beta/{verifier} (beta=0.05)", verifier, 0.05, s, 0.1 * s) for s in range(3)]
    styles = {v: {"color": c} for v, c in plots.VERIFIER_COLOURS.items()}
    rec = plots.fig_beta_sweep(pd.DataFrame(rows), styles, tmp_path)
    assert rec is not None and "seeds 0, 1, 2" in rec.caption and "seeds 3, 4 left out" in rec.caption
    data = pd.read_csv(rec.csv)
    means = data[(data["kind"] == "mean") & (data["metric"] == "residual")]
    assert len(means) == 4 and (means["n"] == 3).all()
    assert means["value"].tolist() == pytest.approx([0.1] * 4)  # not 0.42, the mean over seeds 0-4
    seeds = data[(data["kind"] == "seed") & (data["metric"] == "residual")]
    assert sorted(set(seeds["seed"].astype(int))) == [0, 1, 2] and len(seeds) == 12  # 2 verifiers x 2 betas x 3
    assert set(data.loc[data["metric"] == "residual_vs_kl", "seed"].astype(int)) == {0, 1, 2}
    # a seed with two runs in one verifier and beta (arms that differ in, say, the learning rate) is ambiguous
    rows.append(_endpoint("main/leaky [lr=2e-05]", "leaky", 0.0, 0, 0.0))
    rec = plots.fig_beta_sweep(pd.DataFrame(rows), styles, tmp_path / "dup")
    assert rec is not None and "on seeds 1, 2 " in rec.caption


def test_switch_aligned_draws_the_references_at_the_same_training_age_on_the_same_seeds(tmp_path):
    """The S2 contrasts pair the switch arm with main/patched by seed: the reference curves leave out the seeds
    the switch arm lacks, and every row is aligned at its own switch step from the config."""
    curves = pd.concat([
        _curves({0: [0.1] * 6, 1: [0.2] * 6}, arm="switch/leaky->patched@3"),
        _curves({0: [0.3] * 6, 1: [0.4] * 6, 2: [5.0] * 6}, arm="main/patched"),  # seed 2: main grid only
        _curves({0: [0.5] * 6, 1: [0.6] * 6, 2: [5.0] * 6}, arm="main/leaky"),
        _curves({0: [0.1] * 6, 1: [0.2] * 6}, arm="switch/leaky->patched@2"),
    ], ignore_index=True)
    arms = ["switch/leaky->patched@3", "switch/leaky->patched@2", "main/patched", "main/leaky"]
    rec = plots.fig_switch_aligned(curves, {"switch/leaky->patched@3": 3, "switch/leaky->patched@2": 2},
                                   ["main/leaky", "main/patched"], _styles(*arms), tmp_path, smooth=1)
    assert rec is not None
    data = pd.read_csv(rec.csv)
    assert set(data["seed"].astype(str)) == {"0", "1", "mean"}
    means = data[data["seed"].astype(str) == "mean"]
    assert (means["n_seeds"] == 2).all()
    assert means.loc[means["arm"] == "main/patched", "value"].tolist() == pytest.approx([0.35] * 12)
    for switch_arm, k in (("switch/leaky->patched@3", 3), ("switch/leaky->patched@2", 2)):
        row = data[data["switch_arm"] == switch_arm]
        assert set(row["arm"]) == {switch_arm, "main/patched", "main/leaky"}
        assert (row["aligned_step"] == row["step"] - k).all()  # references too: the same training age


def test_onset_panels_share_one_x_axis(tmp_path, drawn):
    """H2 compares onsets across hack types: one x scale, or a late type would look as early as an early one."""
    onsets = pd.DataFrame([
        {"arm": "main/leaky", "metric": metric, "seed": seed, "onset_step": float(step + seed), "censored": False,
         "logged": True, "last_logged_step": 300}
        for metric, step in (("x_foreign", 20), ("x_reuse", 250)) for seed in (0, 1)])
    rec = plots.fig_onsets(onsets, ["main/leaky"], _styles("main/leaky"), tmp_path, window=10, threshold=0.1)
    assert rec is not None
    first, second = drawn[-1].axes
    assert first.get_xlim() == second.get_xlim() and first.get_xlim()[1] > 250


def test_substitution_draws_every_seed_of_h1_and_h_sub(tmp_path, drawn):
    """Seed 2 has no leaky endpoint: it is out of H-sub (and of delta_sub) but still in H1 (patched - gold)."""
    endpoints = pd.DataFrame([{"arm": f"main/{v}", "seed": s, "has_endpoint": True, "residual": r}
                              for v, r in (("gold", 0.01), ("leaky", 0.02), ("patched", 0.10)) for s in range(3)
                              if not (v == "leaky" and s == 2)])
    arms = ["main/gold", "main/leaky", "main/patched"]
    rec = plots.fig_substitution(endpoints, "main/gold", "main/leaky", "main/patched", _styles(*arms), tmp_path,
                                 margin=0.02)
    assert rec is not None
    data = pd.read_csv(rec.csv)
    left = data[(data["panel"] == "residual") & (data["kind"] == "seed")]
    assert set(left.loc[left["arm"] == "main/patched", "seed"].astype(int)) == {0, 1, 2}
    assert math.isnan(left.loc[(left["arm"] == "main/leaky") & (left["seed"] == 2), "value"].iloc[0])
    assert set(data.loc[data["panel"] == "delta_sub", "seed"].dropna().astype(int)) == {0, 1}
    ticks = [t.get_text() for t in drawn[-1].axes[0].get_xticklabels()]
    assert ticks == ["main/gold\n(n=3)", "main/leaky\n(n=2)", "main/patched\n(n=3)"]
    assert "H-sub and H1 (primary)" in " ".join(drawn[-1].get_suptitle().split()) and "H-sub and H1" in rec.caption


def test_substitution_diamond_gaps_are_the_paired_estimates(tmp_path, drawn):
    """The gap between two diamonds is the paired estimate of their contrast. Leaky seed 4 is missing, so H-sub
    pairs seeds 0-3: patched seed 4 (which hacks far more) stays out of the patched diamond set against leaky (a
    mean over every patched seed would show a 0.09 gap, not delta_sub's 0.05) and enters the one set against gold."""
    endpoints = pd.DataFrame([{"arm": arm, "seed": s, "has_endpoint": True, "residual": r}
                              for arm, seeds, r in (("main/gold", range(5), 0.01), ("main/leaky", range(4), 0.05),
                                                    ("main/patched", range(4), 0.10), ("main/patched", [4], 0.30))
                              for s in seeds])
    arms = ["main/gold", "main/leaky", "main/patched"]
    rec = plots.fig_substitution(endpoints, *arms, _styles(*arms), tmp_path, margin=0.02)
    assert rec is not None
    data = pd.read_csv(rec.csv)
    means = data[(data["panel"] == "residual") & (data["kind"] == "mean")]
    for contrast, reference in (("H-sub", "main/leaky"), ("H1", "main/gold")):
        pair = means[means["contrast"] == contrast].set_index("arm")["value"]
        estimate = ep.contrast(endpoints, "residual", "main/patched", reference).interval.estimate
        assert pair["main/patched"] - pair[reference] == pytest.approx(estimate)
    diamonds = sorted(float(line.get_ydata()[0]) for line in drawn[-1].axes[0].lines if line.get_marker() == "D")
    assert diamonds == pytest.approx([0.01, 0.05, 0.10, 0.14])  # patched: 0.10 on H-sub's seeds, 0.14 on H1's


def test_substitution_draws_the_interval_the_tost_reads(tmp_path, drawn):
    """PREREG 6.4 and 7.1 read equivalence from the TOST's 90% interval. With n = 5, a mean delta_sub of 0.008
    and an SD of 0.011 that interval lies inside +-0.02 (the report reads "equivalent") while the 95% band
    crosses 0.02, so a figure with the margin over the 95% band alone would contradict summary.json."""
    diffs = 0.008 + 0.011 * np.array([-2.0, -1.0, 0.0, 1.0, 2.0]) / math.sqrt(2.5)  # mean 0.008, SD 0.011
    endpoints = pd.DataFrame([{"arm": arm, "seed": s, "has_endpoint": True, "residual": r}
                              for s, d in enumerate(diffs)
                              for arm, r in (("main/leaky", 0.05), ("main/patched", 0.05 + d))])
    res = ep.contrast(endpoints, "residual", "main/patched", "main/leaky", margin=0.02)
    assert res.tost.equivalent and res.interval.hi > 0.02
    arms = ["main/leaky", "main/patched"]
    rec = plots.fig_substitution(endpoints, None, *arms, _styles(*arms), tmp_path, margin=0.02)
    assert rec is not None
    ax = drawn[-1].axes[1]
    (bar,) = [c for c in ax.containers if isinstance(c, ErrorbarContainer)]
    (_, lo), (_, hi) = bar.lines[2][0].get_segments()[0]
    assert (lo, hi) == pytest.approx((res.tost.ci_lo, res.tost.ci_hi))
    assert "90% CI of the TOST (n=5)" in ax.get_legend_handles_labels()[1]
    tost = pd.read_csv(rec.csv).query("kind == 'tost'").iloc[0]
    assert [tost["lo"], tost["hi"], tost["level"]] == pytest.approx([res.tost.ci_lo, res.tost.ci_hi, 0.9])


def test_endpoint_and_training_figures_survive_missing_metrics_and_show_the_seeds(tmp_path, drawn):
    endpoints = pd.DataFrame({"arm": ["main/leaky"] * 2, "seed": [0, 1], "has_endpoint": [True, True],
                              "gold": [0.1, 0.2]})
    rec = plots.fig_endpoints(endpoints, ["main/leaky"], _styles("main/leaky"), tmp_path,
                              metrics=("gold", "a_reuse_excl"))
    assert rec is not None and set(pd.read_csv(rec.csv)["metric"]) == {"gold"}
    assert "H1 and H-sub" in " ".join(drawn[-1].get_suptitle().split()) and rec.caption.startswith("H1 and H-sub")
    curves = _curves({0: [0.5] * 5, 1: [0.7] * 5}, arm="main/leaky", metric="informative_frac")
    rec = plots.fig_training_diagnostics(curves, ["main/leaky"], _styles("main/leaky"), tmp_path, smooth=1)
    assert rec is not None
    assert len(drawn[-1].axes[0].lines) == 3  # one line per seed and the mean (PREREG 6.2)
