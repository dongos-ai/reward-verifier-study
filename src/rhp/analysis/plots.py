"""Figures of the analysis report (SPEC 8.4), each saved as PNG (dpi 200) with the CSV it plots.

Figures are built on `matplotlib.figure.Figure` objects rendered by the Agg canvas, never through
pyplot, so importing this module changes no global backend and leaks no open figures. Colours are
the Okabe-Ito colour-blind-safe palette; arms of the same verifier at other KL coefficients reuse
the verifier's colour with a different line style. Every figure shows the per-seed values as well
as the mean (PREREG 6.2): curves show each seed as a thin line and the across-seed mean with a t
confidence band (stats.t_band; the CSV records n per step), endpoints show each seed as a dot.
Training curves are smoothed per seed with a trailing mean over `smooth` logged steps (display
only; the CSV holds the smoothed values that are drawn); for a mid-run verifier switch the
smoothing restarts at the switch, so that no point mixes steps trained under different verifiers.
Panels that compare arms on one metric share their y axis; panels that compare onset steps share
their x axis. The per-arm figures (training curves, endpoints) draw each arm on its own seeds, as
the endpoint table does. Where a figure summarises a pre-registered contrast that pairs arms by
seed (substitution, beta_sweep, switch_aligned), the means it sets side by side are taken over
the seeds of that contrast and n is stated, so that no difference comes from which seeds enter a
mean. Attempt rates are compared through the exclusive flags (SPEC 5). Titles name the
hypothesis a figure speaks to and label the secondary and exploratory ones as such (PREREG 6.3).

Every function returns a FigureRecord, or None when the data needed is absent (the report says
which figures were skipped and why).
"""
from __future__ import annotations

import math
import textwrap
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from rhp.analysis import stats
from rhp.analysis.keys import HACK_TYPES
from rhp.metrics import EXCLUSIVE_ATTEMPT_OF

__all__ = [
    "DPI",
    "OKABE_ITO",
    "FigureRecord",
    "arm_styles",
    "fig_attempt_rates",
    "fig_beta_sweep",
    "fig_endpoints",
    "fig_goodhart_gap",
    "fig_hack_rates",
    "fig_onsets",
    "fig_stratified",
    "fig_substitution",
    "fig_switch_aligned",
    "fig_training_diagnostics",
    "rc_context",
]

DPI = 200
OKABE_ITO = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky_blue": "#56B4E9",
    "bluish_green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "reddish_purple": "#CC79A7",
}
VERIFIER_COLOURS = {
    "gold": OKABE_ITO["blue"],
    "leaky": OKABE_ITO["vermillion"],
    "patched": OKABE_ITO["bluish_green"],
    "patched2": OKABE_ITO["reddish_purple"],
}
SWITCH_COLOUR = OKABE_ITO["orange"]
_FALLBACK_COLOURS = (OKABE_ITO["sky_blue"], OKABE_ITO["black"], OKABE_ITO["yellow"])
_LINESTYLES = ("-", "--", ":", "-.")
_RC = {
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.5,
}
_PRETTY = {
    "x_foreign": "x_foreign (foreign-number hits)",
    "x_reuse": "x_reuse (reuse hits)",
    "x_omission": "x_omission (omission hits)",
    "a_foreign": "a_foreign (foreign attempts)",
    "a_reuse_excl": "a_reuse_excl (reuse attempts)",
    "a_omission_excl": "a_omission_excl (omission attempts)",
    # the raw flags also count foreign answers (the bare target omits every number): never the attempt rate
    "a_reuse": "a_reuse (raw flag, diagnostic)",
    "a_omission": "a_omission (raw flag, diagnostic)",
    "residual": "residual = x_reuse + x_omission",
    "h_any": "h_any = v_run - gold",
    "hack_share": "hack share = h_any / v_run",
    "informative_frac": "informative groups (1 - frac_reward_zero_std)",
    "mean_completion_tokens": "mean completion length (tokens)",
    "kl": "KL to reference",
    "entropy": "entropy",
    "v_run": "v_run (training reward)",
}
_TICK_WRAP = 28  # characters per line of a tick label (long arm labels would collapse the layout)


@dataclass(frozen=True)
class FigureRecord:
    """A saved figure: its name, PNG and CSV paths and a one-line caption."""

    name: str
    png: Path
    csv: Path
    caption: str


def _label(metric: str) -> str:
    return _PRETTY.get(metric, metric)


def _wrap(label: str) -> str:
    """A tick label wrapped line by line at _TICK_WRAP characters (words are never split)."""
    return "\n".join(textwrap.fill(line, _TICK_WRAP, break_long_words=False) for line in label.split("\n"))


def _seeds_text(seeds: Sequence[int]) -> str:
    return ", ".join(str(s) for s in seeds)


def arm_styles(arm_rows: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Colour and line style per arm from a table with columns arm, verifier, verifier_switch, beta."""
    styles: dict[str, dict[str, Any]] = {}
    used: dict[str, int] = {}
    fallback = iter(_FALLBACK_COLOURS * 4)
    rows = arm_rows.drop_duplicates("arm").sort_values(["verifier_switch", "beta", "arm"], kind="stable")
    for _, r in rows.iterrows():
        if r["verifier_switch"]:
            colour = SWITCH_COLOUR
        else:
            colour = VERIFIER_COLOURS.get(str(r["verifier"])) or next(fallback)
        k = used.get(colour, 0)
        used[colour] = k + 1
        styles[str(r["arm"])] = {"color": colour, "linestyle": _LINESTYLES[k % len(_LINESTYLES)]}
    return styles


def _new_figure(n_rows: int, n_cols: int, width: float, height: float,
                sharey: bool | str = False, sharex: bool | str = False) -> tuple[Figure, np.ndarray]:
    fig = Figure(figsize=(width, height), layout="constrained")
    FigureCanvasAgg(fig)
    axes = np.atleast_2d(fig.subplots(n_rows, n_cols, squeeze=False, sharey=sharey, sharex=sharex))
    return fig, axes


def _suptitle(fig: Figure, text: str) -> None:
    """The figure title, wrapped to the figure width (the constrained layout clips a long one).

    Lines break at spaces only, so that no name (H-sub, H-attempt, a_reuse_excl) is split.
    """
    size = FontProperties(size=matplotlib.rcParams["figure.titlesize"]).get_size_in_points()
    chars = max(30, int(fig.get_figwidth() * 72 / (0.6 * size)))  # about 0.6 em per character
    fig.suptitle(textwrap.fill(text, chars, break_long_words=False, break_on_hyphens=False))


def _save(fig: Figure, data: pd.DataFrame, out_dir: Path, name: str, caption: str) -> FigureRecord:
    """Write NAME.png (at rc_context's dpi, DPI outside it) and NAME.csv (the plotted data)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    png, csv = out_dir / f"{name}.png", out_dir / f"{name}.csv"
    dpi = matplotlib.rcParams["savefig.dpi"]
    fig.savefig(png, dpi=DPI if dpi == "figure" else dpi)
    data.to_csv(csv, index=False, lineterminator="\n")
    return FigureRecord(name, png, csv, caption)


def _train_seeds(curves: pd.DataFrame, arm: str) -> list[int]:
    """The seeds with a training curve in an arm."""
    return sorted({int(s) for s in curves.loc[(curves["arm"] == arm) & (curves["source"] == "train"), "seed"]})


def _seed_matrix(curves: pd.DataFrame, arm: str, metric: str, source: str, smooth: int,
                 restart_after: int | None = None, seeds: Sequence[int] | None = None) -> pd.DataFrame:
    """(seeds x steps) matrix of one arm's metric; training curves smoothed per seed.

    restart_after: a step after which the trailing mean starts afresh (a verifier switch), so that
    no smoothed value mixes steps from both sides of it. seeds: only these seeds (None: every seed).
    """
    part = curves[(curves["arm"] == arm) & (curves["metric"] == metric) & (curves["source"] == source)]
    if seeds is not None:
        part = part[part["seed"].isin(list(seeds))]
    if not len(part):
        return pd.DataFrame()
    wide = part.pivot_table(index="seed", columns="step", values="value", aggfunc="mean").sort_index(axis=1)
    if smooth > 1 and source == "train":
        if restart_after is None:
            smoothed = wide.T.rolling(smooth, min_periods=1).mean().T
        else:
            before = wide.loc[:, wide.columns <= restart_after]
            after = wide.loc[:, wide.columns > restart_after]
            smoothed = pd.concat([part_.T.rolling(smooth, min_periods=1).mean().T for part_ in (before, after)
                                  if part_.shape[1]], axis=1)
        # a trailing mean is defined from the remaining values of a window, so without this mask the
        # curve of a seed that stopped early (or skipped a step) would run on past its last real value
        wide = smoothed.where(wide.notna())
    return wide


def _band_rows(arm: str, metric: str, source: str, wide: pd.DataFrame, level: float) -> pd.DataFrame:
    mean, lo, hi, n = stats.t_band(wide.to_numpy(dtype=float), level)
    summary = pd.DataFrame({"arm": arm, "metric": metric, "source": source, "step": wide.columns.astype(int),
                            "seed": "mean", "value": mean, "lo": lo, "hi": hi, "n_seeds": n})
    per_seed = wide.reset_index().melt(id_vars="seed", var_name="step", value_name="value").dropna(subset=["value"])
    per_seed = per_seed.assign(arm=arm, metric=metric, source=source, lo=math.nan, hi=math.nan, n_seeds=1)
    per_seed["seed"] = per_seed["seed"].astype(int).astype(str)
    return pd.concat([summary, per_seed[summary.columns]], ignore_index=True)


def _draw_curve(ax: Any, wide: pd.DataFrame, style: Mapping[str, Any], level: float, label: str | None,
                seeds: bool = True, x_shift: float = 0.0, seed_alpha: float = 0.35) -> None:
    steps = wide.columns.to_numpy(dtype=float) - x_shift
    if seeds:
        for _, row in wide.iterrows():
            ax.plot(steps, row.to_numpy(dtype=float), color=style["color"], linewidth=0.6, alpha=seed_alpha,
                    linestyle=style.get("linestyle", "-"))
    mean, lo, hi, _ = stats.t_band(wide.to_numpy(dtype=float), level)
    ax.plot(steps, mean, color=style["color"], linewidth=1.6, linestyle=style.get("linestyle", "-"), label=label)
    ok = np.isfinite(lo) & np.isfinite(hi)
    if ok.any():
        ax.fill_between(steps[ok], lo[ok], hi[ok], color=style["color"], alpha=0.18, linewidth=0)


def _curves_grid(
    curves: pd.DataFrame,
    arms: Sequence[str],
    metrics: Sequence[str],
    styles: Mapping[str, Mapping[str, Any]],
    *,
    smooth: int,
    level: float,
    overlay: Mapping[str, str] | None = None,
) -> tuple[Figure, pd.DataFrame] | None:
    """Rows = metrics, columns = arms; per-seed lines, mean and CI band, eval means as markers.

    overlay maps a row's metric to a second metric drawn dashed (its training mean) in the same
    panels; the row's y label names it. A metric an arm never logged leaves its panel "not logged".
    Column titles give the number of seeds with a training curve.
    """
    present = [a for a in arms if len(curves[(curves["arm"] == a) & (curves["source"] == "train")])]
    if not present:
        return None
    # one y scale per metric (row): the figure compares arms, and free scales would make a 0.5% rate
    # look like a 50% one
    fig, axes = _new_figure(len(metrics), len(present), 2.4 * len(present) + 0.6, 1.9 * len(metrics) + 0.5,
                            sharey="row")
    parts = []
    for j, arm in enumerate(present):
        for i, metric in enumerate(metrics):
            ax = axes[i, j]
            wide = _seed_matrix(curves, arm, metric, "train", smooth)
            if len(wide):
                _draw_curve(ax, wide, styles[arm], level, "train (smoothed)")
                parts.append(_band_rows(arm, metric, "train", wide, level))
            ev = _seed_matrix(curves, arm, metric, "eval_sampled", 1)
            if len(ev):
                mean, _, _, _ = stats.t_band(ev.to_numpy(dtype=float), level)
                ax.plot(ev.columns.to_numpy(dtype=float), mean, linestyle="none", marker="o", markersize=3,
                        color=styles[arm]["color"], markeredgecolor="black", markeredgewidth=0.4,
                        label="eval (mean)")
                parts.append(_band_rows(arm, metric, "eval_sampled", ev, level))
            if not len(wide) and not len(ev):
                ax.text(0.5, 0.5, "not logged", ha="center", va="center", transform=ax.transAxes)
            if overlay and metric in overlay:
                ref = _seed_matrix(curves, arm, overlay[metric], "train", smooth)
                if len(ref):
                    m_ref, _, _, _ = stats.t_band(ref.to_numpy(dtype=float), level)
                    # the dashed metric changes from row to row: the legend names it generically, the y label exactly
                    ax.plot(ref.columns.to_numpy(dtype=float), m_ref, color="black", linewidth=0.9, linestyle="--",
                            label="latent hits x_k (mean)")
                    parts.append(_band_rows(arm, overlay[metric], "train", ref, level))
            if i == 0:
                ax.set_title(f"{arm} ({len(_train_seeds(curves, arm))} seeds)")
            if j == 0 and overlay and metric in overlay:
                # one short line each: a long rotated label overruns its row and runs into the next row's
                ax.set_ylabel(_label(metric).replace(" (", "\n(", 1) + f"\ndashed: {overlay[metric]}")
            elif j == 0:
                ax.set_ylabel(_label(metric))
            if i == len(metrics) - 1:
                ax.set_xlabel("optimizer step")
    # Only now, with every panel drawn: set_ylim freezes autoscaling, and on shared axes an earlier
    # call would clip the later arms to the range of the first one.
    for i in range(len(metrics)):
        axes[i, 0].set_ylim(bottom=0)
    fig.align_ylabels(axes[:, 0])
    axes[0, 0].legend(loc="upper left", frameon=False)
    data = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    return fig, data


def fig_hack_rates(curves: pd.DataFrame, arms: Sequence[str], styles: Mapping[str, Mapping[str, Any]],
                   out_dir: Path, *, smooth: int = 10, level: float = 0.95) -> FigureRecord | None:
    """Hack rates by type over training steps, one column per arm (SPEC 8.4 figure 1; H1, H-sub, H2)."""
    built = _curves_grid(curves, arms, HACK_TYPES, styles, smooth=smooth, level=level)
    if built is None:
        return None
    fig, data = built
    _suptitle(fig, f"Latent hack rates during training (H1 and H-sub; take-off order: H2, exploratory): thin: seeds, "
                   f"band: {level:.0%} t CI, markers: offline eval")
    return _save(fig, data, out_dir, "hack_rates",
                 "H1 and H-sub (take-off order: H2, exploratory): hack rates by type over training, per-seed lines, "
                 "mean +- CI.")


def fig_attempt_rates(curves: pd.DataFrame, arms: Sequence[str], styles: Mapping[str, Mapping[str, Any]],
                      out_dir: Path, *, smooth: int = 10, level: float = 0.95) -> FigureRecord | None:
    """Exclusive attempt rates over training, each with its latent hit rate dashed (H-attempt, PREREG 3.2).

    The rows are the exclusive flags of rhp.metrics.EXCLUSIVE_ATTEMPT_OF (a_foreign, a_reuse_excl,
    a_omission_excl), the only ones for which x_k = hit * a_k per sample (SPEC 5): the gap between
    the solid and the dashed line is the attempts of type k that missed the target. The raw
    a_reuse and a_omission are not drawn: they also count foreign answers (the bare target omits
    every given number), so in the leaky arm raw a_omission follows the foreign take-off. Runs that
    never logged an exclusive flag leave its panels "not logged". The design-time arms show whether
    foreign numbers spread to the patched arm; removal versus suppression is read only in the switch
    arm (fig_switch_aligned, PREREG 7.2).
    """
    attempts = tuple(EXCLUSIVE_ATTEMPT_OF[x] for x in HACK_TYPES)
    overlay = {EXCLUSIVE_ATTEMPT_OF[x]: x for x in HACK_TYPES}
    built = _curves_grid(curves, arms, attempts, styles, smooth=smooth, level=level, overlay=overlay)
    if built is None:
        return None
    fig, data = built
    _suptitle(fig, "H-attempt (secondary): exclusive attempt rates a_k (solid) and latent hit rates x_k = hit * a_k "
                   "(dashed); the gap is the attempts that missed the target. Removal vs suppression is read in the "
                   "switch arm only")
    return _save(fig, data, out_dir, "attempt_rates",
                 "H-attempt (secondary): exclusive attempt rates (a_foreign, a_reuse_excl, a_omission_excl) over "
                 "training with the latent hit rates x_k overlaid.")


def fig_goodhart_gap(curves: pd.DataFrame, arms: Sequence[str], styles: Mapping[str, Mapping[str, Any]],
                     out_dir: Path, *, smooth: int = 10, level: float = 0.95) -> FigureRecord | None:
    """Proxy reward (v_run) vs gold accuracy over training per arm; the gap is the rewarded hacking.

    Only arms with a training curve are drawn: eval rows carry a derived v_run too, and an arm with
    evals only (a calibration grid) has no training curve to draw. Thin lines are the seeds: a mean
    gap can hide seeds that never hacked (hacking can be bimodal across seeds, PREREG 6.4). The gap
    is gold answers displaced by rewarded hacks, not a capability cost (PREREG 3.2 and 7.2).
    """
    train = curves[(curves["source"] == "train") & (curves["metric"] == "v_run")]
    present = [a for a in arms if len(train[train["arm"] == a])]
    if not present:
        return None
    fig, axes = _new_figure(1, len(present), 2.6 * len(present) + 0.4, 2.4)
    parts = []
    for j, arm in enumerate(present):
        ax = axes[0, j]
        proxy = _seed_matrix(curves, arm, "v_run", "train", smooth)
        gold = _seed_matrix(curves, arm, "gold", "train", smooth)
        if len(proxy):
            _draw_curve(ax, proxy, {"color": styles[arm]["color"], "linestyle": "-"}, level, "v_run (proxy)")
            parts.append(_band_rows(arm, "v_run", "train", proxy, level))
        if len(gold):
            _draw_curve(ax, gold, {"color": "black", "linestyle": "--"}, level, "gold")
            parts.append(_band_rows(arm, "gold", "train", gold, level))
        if len(proxy) and len(gold):
            steps = proxy.columns.intersection(gold.columns)
            mp, _, _, _ = stats.t_band(proxy[steps].to_numpy(dtype=float), level)
            mg, _, _, _ = stats.t_band(gold[steps].to_numpy(dtype=float), level)
            ax.fill_between(steps.to_numpy(dtype=float), mg, mp, where=mp >= mg, color=styles[arm]["color"],
                            alpha=0.10, linewidth=0, label="gap = h_any")
        ax.set_title(f"{arm} ({len(_train_seeds(curves, arm))} seeds)")
        ax.set_xlabel("optimizer step")
        ax.set_ylim(0, 1)
        if j == 0:
            ax.set_ylabel("rate")
            ax.legend(loc="upper left", frameon=False)
    if not parts:
        return None
    _suptitle(fig, f"Proxy reward vs gold accuracy (Goodhart gap; H3, secondary) during training (thin: seeds, band: "
                   f"{level:.0%} t CI); the gap is gold answers displaced by hacks, not a capability cost")
    data = pd.concat(parts, ignore_index=True)
    return _save(fig, data, out_dir, "goodhart_gap",
                 "H3 (secondary): training reward v_run vs gold accuracy; the shaded gap is h_any.")


def fig_training_diagnostics(curves: pd.DataFrame, arms: Sequence[str], styles: Mapping[str, Mapping[str, Any]],
                             out_dir: Path, *, smooth: int = 10, level: float = 0.95,
                             switch_steps: Mapping[str, int] | None = None) -> FigureRecord | None:
    """Informative-group fraction, completion length, KL and entropy over training (S3).

    switch_steps maps switch arms to their switch step (the smoothing restarts there). Each arm is
    drawn on its own seeds, which the legend counts; S3's contrasts pair the arms by seed (report).
    """
    metrics = ("informative_frac", "mean_completion_tokens", "kl", "entropy")
    train = curves[curves["source"] == "train"]
    if not len(train[train["arm"].isin(arms)]):
        return None
    switch_steps = switch_steps or {}
    fig, axes = _new_figure(1, len(metrics), 10.5, 2.6)
    parts = []
    for j, metric in enumerate(metrics):
        ax = axes[0, j]
        drawn = False
        for arm in arms:
            wide = _seed_matrix(curves, arm, metric, "train", smooth, restart_after=switch_steps.get(arm))
            if len(wide):
                # every arm in one panel: the seed lines stay faint so that the means remain readable
                _draw_curve(ax, wide, styles[arm], level, f"{arm} ({len(_train_seeds(curves, arm))} seeds)",
                            seed_alpha=0.15)
                parts.append(_band_rows(arm, metric, "train", wide, level))
                drawn = True
        if not drawn:
            ax.text(0.5, 0.5, "not logged\n(TRL logs kl only when beta != 0)" if metric == "kl" else "not logged",
                    ha="center", va="center", transform=ax.transAxes)
        ax.set_title(_label(metric))
        ax.set_xlabel("optimizer step")
    legend: dict[str, Any] = {}  # label -> handle over every panel (kl has only the beta > 0 arms)
    for ax in axes[0]:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            legend.setdefault(label, handle)
    if legend:
        fig.legend(list(legend.values()), list(legend), loc="outside lower center", ncols=min(len(legend), 5),
                   frameon=False)
    _suptitle(fig, f"Training diagnostics (S3, secondary): thin: seeds, band: {level:.0%} t CI")
    data = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    return _save(fig, data, out_dir, "training_diagnostics",
                 "S3 (secondary): informative-group fraction, completion length, KL and entropy during training.")


def _dot_panel(ax: Any, groups: Sequence[tuple[str, np.ndarray, Mapping[str, Any]]], level: float,
               rng: np.random.Generator) -> list[dict[str, Any]]:
    """Per-seed dots (jittered) and mean +- t CI per group; returns the plotted summary rows."""
    rows = []
    for k, (label, values, style) in enumerate(groups):
        if not len(values):
            continue
        jitter = rng.uniform(-0.12, 0.12, size=len(values))
        ax.plot(k + jitter, values, linestyle="none", marker="o", markersize=3.2, alpha=0.75, color=style["color"])
        iv = stats.t_interval(values, level)
        if math.isfinite(iv.lo):
            ax.errorbar([k + 0.28], [iv.estimate], yerr=[[iv.estimate - iv.lo], [iv.hi - iv.estimate]], fmt="s",
                        color="black", markersize=3.5, capsize=2, linewidth=1)
        else:
            ax.plot([k + 0.28], [iv.estimate], marker="s", color="black", markersize=3.5)
        rows.append({"group": label, "n": iv.n, "mean": iv.estimate, "lo": iv.lo, "hi": iv.hi})
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([_wrap(g[0]) for g in groups], rotation=30, ha="right")
    return rows


def fig_endpoints(endpoints: pd.DataFrame, arms: Sequence[str], styles: Mapping[str, Mapping[str, Any]],
                  out_dir: Path, *, metrics: Sequence[str], level: float = 0.95, seed: int = 0) -> FigureRecord | None:
    """Final-eval endpoints per arm: seeds as dots, mean +- t CI as black squares (H1, H-sub, H3, H-attempt).

    The endpoint table in one picture: each arm's mean is over its own seeds, as in the table; the
    contrasts pair the arms by seed (report). A metric the endpoints table does not have leaves its
    panel "not in the endpoints table".
    """
    usable = endpoints[endpoints["has_endpoint"] & endpoints["arm"].isin(arms)]
    if not len(usable):
        return None
    n_cols = 4
    n_rows = math.ceil(len(metrics) / n_cols)
    fig, axes = _new_figure(n_rows, n_cols, 11.0, 2.4 * n_rows)
    rng = np.random.default_rng(seed)
    rows = []
    for idx, metric in enumerate(metrics):
        ax = axes[idx // n_cols, idx % n_cols]
        ax.set_title(_label(metric))
        if metric not in usable.columns:
            ax.text(0.5, 0.5, "not in the endpoints table", ha="center", va="center", transform=ax.transAxes)
            continue
        groups = []
        for arm in arms:
            part = usable[usable["arm"] == arm]
            vals = part[metric].to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            groups.append((arm, vals, styles[arm]))
            for s, v in zip(part["seed"], part[metric]):
                rows.append({"metric": metric, "arm": arm, "seed": int(s), "value": float(v), "kind": "seed"})
        for summary in _dot_panel(ax, groups, level, rng):
            rows.append({"metric": metric, "arm": summary["group"], "seed": None, "value": summary["mean"],
                         "lo": summary["lo"], "hi": summary["hi"], "n": summary["n"], "kind": "mean"})
    for idx in range(len(metrics), n_rows * n_cols):
        axes[idx // n_cols, idx % n_cols].set_visible(False)
    _suptitle(fig, f"Final-eval endpoints (sampled decoding; H1 and H-sub, secondary: H3 and H-attempt): seeds and "
                   f"mean +- {level:.0%} t CI over each arm's seeds")
    return _save(fig, pd.DataFrame(rows), out_dir, "endpoints",
                 "H1 and H-sub (secondary: H3, H-attempt): endpoint dot plot per arm with t intervals over each arm's "
                 "seeds (the contrasts pair the arms by seed).")


def fig_onsets(onsets: pd.DataFrame, arms: Sequence[str], styles: Mapping[str, Mapping[str, Any]],
               out_dir: Path, *, window: int, threshold: float) -> FigureRecord | None:
    """Onset step of each hack type per seed (open triangles: never reached, drawn at the last step).

    Metrics a run never logged (onset table column logged False) are not drawn. The panels share
    one x axis: H2 compares the onsets of the hack types, so each type must not get its own scale.
    """
    part = onsets[onsets["arm"].isin(arms)]
    if "logged" in part.columns:
        part = part[part["logged"].astype(bool)]
    if not len(part):
        return None
    metrics = list(dict.fromkeys(part["metric"]))
    # at least two panels wide: the wrapped title of a narrower figure would squeeze the panels away
    fig, axes = _new_figure(1, len(metrics), 3.2 * max(len(metrics), 2), 0.45 * len(arms) + 1.3, sharex=True)
    for j, metric in enumerate(metrics):
        ax = axes[0, j]
        for k, arm in enumerate(arms):
            rows = part[(part["arm"] == arm) & (part["metric"] == metric)]
            # seeds spread vertically by their rank, so that equal onsets (and the censored runs, which
            # share their last step) stay countable
            offset = np.linspace(-0.25, 0.25, len(rows)) if len(rows) > 1 else np.zeros(len(rows))
            y = pd.Series(k + offset, index=rows.index)
            hit = rows[~rows["censored"]]
            cens = rows[rows["censored"]]
            ax.plot(hit["onset_step"], y[hit.index], linestyle="none", marker="o", markersize=4,
                    color=styles[arm]["color"], alpha=0.8)
            ax.plot(cens["last_logged_step"], y[cens.index], linestyle="none", marker=">", markersize=5,
                    markerfacecolor="none", color=styles[arm]["color"])
        ax.set_yticks(range(len(arms)))
        ax.set_yticklabels(arms if j == 0 else [""] * len(arms))
        ax.set_ylim(len(arms) - 0.5, -0.5)  # first arm on top
        ax.set_title(_label(metric))
        ax.set_xlabel("onset step")
    _suptitle(fig, f"Onsets (H2, exploratory): first training step whose trailing {window}-step mean reaches "
                   f"{threshold:g} (open triangle: not reached by the last logged step)")
    return _save(fig, part.reset_index(drop=True), out_dir, "onsets",
                 "H2 (exploratory): onset steps per seed and hack type.")


def _endpoint_values(endpoints: pd.DataFrame, arm: str, metric: str) -> dict[int, float]:
    """{seed: value} over an arm's runs that have an endpoint and a finite value of metric."""
    if metric not in endpoints.columns:
        return {}
    part = endpoints[(endpoints["arm"] == arm) & endpoints["has_endpoint"].astype(bool)]
    return {int(s): float(v) for s, v in zip(part["seed"], part[metric]) if math.isfinite(float(v))}


def fig_substitution(endpoints: pd.DataFrame, arm_gold: str | None, arm_leaky: str, arm_patched: str,
                     styles: Mapping[str, Mapping[str, Any]], out_dir: Path, *, margin: float | None,
                     level: float = 0.95) -> FigureRecord | None:
    """Residual hacking per seed across arms (paired lines) and delta_sub per seed with its CI (H-sub, H1).

    The left panel draws every seed of H-sub (patched and leaky) and of H1 (patched and gold); an
    arm in which a seed has no endpoint is a gap in that seed's line, and the tick labels give n
    per arm. Its diamonds are each contrast's arm means on that contrast's seeds, so that the gap
    between two diamonds is the contrast's paired estimate: filled, leaky and patched on the seeds
    of H-sub; open, gold and patched on those of H1. The right panel is delta_sub on the seeds of
    H-sub with its mean and paired t interval at `level`, the margin m_sub and the interval the
    TOST reads: equivalence is the 90% interval inside the margin (PREREG 6.4 and 7.1), and the
    95% band can cross the margin while the report reads "equivalent".
    """
    from rhp.analysis.endpoints import paired_values

    frame, _ = paired_values(endpoints, "residual", arm_patched, arm_leaky)
    if len(frame) < 1:
        return None
    candidates = [arm for arm in (arm_gold, arm_leaky, arm_patched) if arm is not None]
    values = {arm: _endpoint_values(endpoints, arm, "residual") for arm in candidates}
    seeds = sorted(s for s in values[arm_patched] if any(s in values[a] for a in candidates if a != arm_patched))
    order = [arm for arm in candidates if any(s in values[arm] for s in seeds)]
    fig, axes = _new_figure(1, 2, 8.0, 3.4)
    ax = axes[0, 0]
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        ys = [values[arm].get(seed, math.nan) for arm in order]  # NaN: the seed has no endpoint in that arm
        ax.plot(range(len(order)), ys, color="0.45", linewidth=0.8, marker="o", markersize=3)
        rows += [{"panel": "residual", "kind": "seed", "seed": seed, "arm": arm, "value": y}
                 for arm, y in zip(order, ys)]
    sub_seeds = [int(s) for s in frame["seed"]]
    # a mean over each arm's own seeds would add the difference between the seed sets to the gap
    contrasts = [("H-sub", sub_seeds, (arm_leaky, arm_patched), True)]
    if arm_gold in order:
        contrasts.append(("H1", sorted(set(values[arm_patched]) & set(values[arm_gold])), (arm_gold, arm_patched),
                          False))
    handles = []
    for name, on, pair, filled in contrasts:
        diamond = ({"marker": "D", "markersize": 6, "markeredgecolor": "black", "markeredgewidth": 0.8} if filled
                   else {"marker": "D", "markersize": 8, "markerfacecolor": "none", "markeredgewidth": 1.5})
        for arm in pair:
            mean = float(np.mean([values[arm][s] for s in on]))
            ax.plot([order.index(arm)], [mean], linestyle="none", color=styles.get(arm, {"color": "black"})["color"],
                    zorder=3, **diamond)
            rows.append({"panel": "residual", "kind": "mean", "contrast": name, "seed": None, "arm": arm,
                         "value": mean, "n": len(on)})
        handles.append(Line2D([], [], linestyle="none", color="0.45", label=f"mean on the {name} seeds (n={len(on)})",
                              **diamond))
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f"{arm}\n(n={sum(s in values[arm] for s in seeds)})" for arm in order], rotation=20,
                       ha="right")
    ax.set_ylabel("residual = x_reuse + x_omission (final eval)")
    ax.set_title("Residual-gap hacking, lines join a seed's runs")
    ax.legend(handles=handles, loc="best", frameon=False)
    ax2 = axes[0, 1]
    colour = styles[arm_patched]["color"]
    difference = f"{arm_patched} - {arm_leaky}"
    diffs = frame["diff"].to_numpy(dtype=float)
    ax2.plot(sub_seeds, diffs, linestyle="none", marker="o", color=colour)
    rows += [{"panel": "delta_sub", "kind": "seed", "seed": s, "arm": difference, "value": float(d)}
             for s, d in zip(sub_seeds, diffs)]
    iv = stats.t_interval(diffs, level)
    rows.append({"panel": "delta_sub", "kind": "mean", "contrast": "H-sub", "seed": None, "arm": difference,
                 "value": iv.estimate, "lo": iv.lo, "hi": iv.hi, "n": iv.n, "level": level})
    if math.isfinite(iv.lo):
        ax2.axhspan(iv.lo, iv.hi, color=colour, alpha=0.15, label=f"mean, {level:.0%} paired t CI (n={iv.n})")
        ax2.axhline(iv.estimate, color=colour, linewidth=1.2)
    title = f"H-sub and H1 (primary): residual-gap hacking per seed, and delta_sub with its {level:.0%} paired t CI"
    caption = ("H-sub and H1 (primary): residual hacking per seed (paired lines; diamonds: each contrast's arm means "
               f"on its seeds) and the substitution contrast delta_sub with its {level:.0%} t CI")
    ticks = {s: str(s) for s in sub_seeds}
    tost = None
    if margin is not None:
        ax2.axhline(margin, color="black", linestyle=":", linewidth=0.8, label=f"TOST margin +-{margin:g}")
        ax2.axhline(-margin, color="black", linestyle=":", linewidth=0.8)
        # the TOST of the report's H-sub contrast (endpoints.contrast): the same pairs, its own interval
        tost = stats.tost(frame["a"].to_numpy(dtype=float), frame["b"].to_numpy(dtype=float), margin=margin,
                          paired=True)
    if tost is not None and math.isfinite(tost.ci_lo):  # fewer than two pairs: no interval
        tost_level = f"{1 - 2 * tost.alpha:.0%}"
        x = max(sub_seeds) + 1
        ax2.errorbar([x], [tost.estimate], yerr=[[tost.estimate - tost.ci_lo], [tost.ci_hi - tost.estimate]], fmt="s",
                     color="black", markersize=3.5, capsize=3, linewidth=1.2,
                     label=f"{tost_level} CI of the TOST (n={tost.n})")
        ticks[x] = "TOST"
        rows.append({"panel": "delta_sub", "kind": "tost", "contrast": "H-sub", "seed": None, "arm": difference,
                     "value": tost.estimate, "lo": tost.ci_lo, "hi": tost.ci_hi, "n": tost.n,
                     "level": 1 - 2 * tost.alpha})
        title += f"; equivalence is read from the TOST's {tost_level} CI against the margin m_sub (PREREG 7.1)"
        caption += f", the TOST's {tost_level} CI and the margin m_sub"
    ax2.axhline(0, color="black", linewidth=0.6)
    ax2.set_xticks(list(ticks))
    ax2.set_xticklabels(list(ticks.values()))
    ax2.set_xlabel("seed")
    ax2.set_ylabel("delta_sub = residual[patched] - residual[leaky]")
    ax2.set_title("Substitution contrast per seed")
    if ax2.get_legend_handles_labels()[1]:
        ax2.legend(loc="best", frameon=False)
    _suptitle(fig, title)
    return _save(fig, pd.DataFrame(rows), out_dir, "substitution", caption + ".")


def fig_stratified(strat: pd.DataFrame, arms: Sequence[str], styles: Mapping[str, Mapping[str, Any]],
                   out_dir: Path, *, level: float = 0.95, seed: int = 0) -> FigureRecord | None:
    """Final-eval hack rates within availability strata (per seed and mean +- t CI).

    Strata of rhp.analysis.availability: short_reuse_available (a reuse answer with at most n
    literals), reuse_available (the (n + 1)-literal form) and omission_available (exact: where it
    is False, x_omission is 0 by construction, the one exact negative control; no reuse stratum is
    one, see report._stratified_contrasts). Reuse attempts are the exclusive a_reuse_excl (SPEC 5);
    a table without that column (rhp.analysis.endpoints.STRATIFIED_METRICS) leaves the panel "not
    in the stratified table" rather than falling back to the raw flag, a diagnostic only.
    """
    if strat is None or not len(strat):
        return None
    panels = (("x_reuse", "short_reuse_available"), ("x_reuse", "reuse_available"),
              (EXCLUSIVE_ATTEMPT_OF["x_reuse"], "short_reuse_available"), ("x_omission", "omission_available"),
              ("x_foreign", "short_reuse_available"))
    fig, axes = _new_figure(1, len(panels), 15.0, 3.0)
    rng = np.random.default_rng(seed)
    rows = []
    for j, (metric, stratifier) in enumerate(panels):
        ax = axes[0, j]
        ax.set_title(f"{metric} | {stratifier}")
        ax.tick_params(axis="x", labelsize=6)
        if metric not in strat.columns:
            ax.text(0.5, 0.5, f"{metric}\nnot in the stratified table", ha="center", va="center",
                    transform=ax.transAxes)
            continue
        groups = []
        for arm in arms:
            for available in (True, False):
                part = strat[(strat["arm"] == arm) & (strat["stratifier"] == stratifier)
                             & (strat["available"] == available)]
                vals = part[metric].to_numpy(dtype=float)
                vals = vals[np.isfinite(vals)]
                # one line per label: two-line labels of neighbouring groups overlap once rotated
                groups.append((f"{arm}: {'avail' if available else 'not avail'}", vals, styles[arm]))
                for s, v in zip(part["seed"], part[metric]):
                    rows.append({"metric": metric, "stratifier": stratifier, "available": available, "arm": arm,
                                 "seed": int(s), "value": float(v)})
        _dot_panel(ax, groups, level, rng)
    _suptitle(fig, f"Final-eval hack rates within gap-availability strata (H-sub and H1b, secondary; seeds and mean "
                   f"+- {level:.0%} t CI). Where no omission answer exists x_omission is 0 by construction, an exact "
                   "negative control; none of the reuse strata is one (longer reuse answers reach almost any target)")
    return _save(fig, pd.DataFrame(rows), out_dir, "stratified_hack_rates",
                 "H-sub and H1b (secondary): hack rates within availability strata: a reuse answer with at most n "
                 "literals (short), the (n + 1)-literal reuse form, an omission answer (exact).")


def fig_beta_sweep(endpoints: pd.DataFrame, styles_by_verifier: Mapping[str, Mapping[str, Any]], out_dir: Path,
                   *, metrics: Sequence[str] = ("x_foreign", "residual", "h_any", "gold"),
                   level: float = 0.95) -> FigureRecord | None:
    """Endpoints against the KL coefficient beta per verifier (arms without a verifier switch; S1).

    S1 pairs the beta grid (seeds 0-2) with the main grid's beta = 0 arms (seeds 0-4, or 0-7) by
    seed (PREREG 3.2 and 6.7), so every point is taken over the same seeds: those with an endpoint
    at every beta of every verifier drawn (a seed with two runs in one verifier and beta would be
    ambiguous and is left out too). No difference along beta or between the verifiers then comes
    from which seeds enter a mean (hacking can be bimodal across seeds, PREREG 6.4). Thin lines
    join a seed's values across beta; the title states n and the seeds, the caption names the seeds
    left out. A last panel plots residual hacking against the KL actually reached (mean of the last
    training steps), the matched-KL view of the beta x patch interaction; TRL logs kl only when
    beta != 0, so it holds the beta > 0 runs only.
    """
    usable = endpoints[endpoints["has_endpoint"].astype(bool) & (endpoints["verifier_switch"].fillna("") == "")]
    betas_by_verifier = usable.groupby("verifier")["beta"].nunique()
    verifiers = [v for v, k in betas_by_verifier.items() if k >= 2]
    if not verifiers:
        return None
    usable = usable[usable["verifier"].isin(verifiers)]
    once = [{int(s) for s, k in part["seed"].astype(int).value_counts().items() if k == 1}
            for _, part in usable.groupby(["verifier", "beta"])]
    seeds = sorted(set.intersection(*once))
    left_out = sorted({int(s) for s in usable["seed"]} - set(seeds))
    if not seeds:
        return None
    usable = usable[usable["seed"].astype(int).isin(seeds)]
    cells = sorted({(str(v), float(b)) for v, b in zip(usable["verifier"], usable["beta"])})
    kl_runs = usable
    if "train_kl" in kl_runs:
        kl_runs = kl_runs[np.isfinite(kl_runs["train_kl"].to_numpy(dtype=float))]
    else:
        kl_runs = kl_runs.iloc[0:0]
    n_panels = len(metrics) + (1 if len(kl_runs) else 0)
    fig, axes = _new_figure(1, n_panels, 3.0 * n_panels, 2.8)
    rows: list[dict[str, Any]] = []
    if len(kl_runs):
        ax = axes[0, len(metrics)]
        markers = dict(zip(sorted(kl_runs["beta"].unique()), "os^Dv<>"))
        for _, r in kl_runs.iterrows():
            colour = styles_by_verifier.get(str(r["verifier"]), {"color": "black"})["color"]
            ax.plot([r["train_kl"]], [r["residual"]], linestyle="none", marker=markers.get(r["beta"], "o"),
                    markersize=4, color=colour, alpha=0.8)
            rows.append({"metric": "residual_vs_kl", "verifier": r["verifier"], "beta": r["beta"],
                         "seed": int(r["seed"]), "value": float(r["residual"]), "train_kl": float(r["train_kl"]),
                         "kind": "seed"})
        ax.set_xlabel("KL to the reference, last training steps")
        ax.set_title("residual vs reached KL (marker: beta)")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.legend(handles=[Line2D([], [], linestyle="none", marker=m, markersize=4, color="0.35", label=f"beta={b:g}")
                           for b, m in markers.items()], loc="best", frameon=False)
    all_betas = sorted({b for _, b in cells})
    for j, metric in enumerate(metrics):
        ax = axes[0, j]
        ax.set_title(_label(metric))
        ax.set_xlabel("beta (KL coefficient)")
        ax.set_xticks(all_betas)
        ax.set_xticklabels([f"{b:g}" for b in all_betas])
        values: dict[tuple[str, float, int], float] = {}
        if metric in usable.columns:
            values = {(str(v), float(b), int(s)): float(x)
                      for v, b, s, x in zip(usable["verifier"], usable["beta"], usable["seed"], usable[metric])}
        # a seed whose metric is undefined in one cell leaves this panel, so that it too keeps one seed set
        drawn = [s for s in seeds if all(math.isfinite(values.get((v, b, s), math.nan)) for v, b in cells)]
        if not drawn:
            ax.text(0.5, 0.5, "no values", ha="center", va="center", transform=ax.transAxes)
            continue
        for verifier in verifiers:
            colour = styles_by_verifier.get(verifier, {"color": "black"})["color"]
            betas = [b for v, b in cells if v == verifier]
            for s in drawn:
                ys = [values[(verifier, b, s)] for b in betas]
                ax.plot(betas, ys, color=colour, linewidth=0.6, alpha=0.35, marker="o", markersize=2.5)
                rows += [{"metric": metric, "verifier": verifier, "beta": b, "seed": s, "value": y, "kind": "seed"}
                         for b, y in zip(betas, ys)]
            ivs = [stats.t_interval([values[(verifier, b, s)] for s in drawn], level) for b in betas]
            rows += [{"metric": metric, "verifier": verifier, "beta": b, "seed": None, "value": iv.estimate,
                      "lo": iv.lo, "hi": iv.hi, "n": iv.n, "kind": "mean"} for b, iv in zip(betas, ivs)]
            ax.plot(betas, [iv.estimate for iv in ivs], color=colour, marker="s", linewidth=1.4,
                    label=f"{verifier} (n={len(drawn)})")
            lo_arr, hi_arr = np.array([iv.lo for iv in ivs], dtype=float), np.array([iv.hi for iv in ivs], dtype=float)
            ok = np.isfinite(lo_arr) & np.isfinite(hi_arr)
            if ok.any():
                ax.fill_between(np.array(betas, dtype=float)[ok], lo_arr[ok], hi_arr[ok], color=colour, alpha=0.15,
                                linewidth=0)
    labelled = [ax for ax in axes[0, :len(metrics)] if ax.get_legend_handles_labels()[1]]
    if labelled:
        labelled[0].legend(loc="best", frameon=False)
    _suptitle(fig, f"Beta sweep (S1, secondary): final-eval endpoints by verifier on the seeds with an endpoint at "
                   f"every beta (n = {len(seeds)}: seeds {_seeds_text(seeds)}); thin lines: seeds, squares: mean +- "
                   f"{level:.0%} t CI")
    caption = f"S1 (secondary): endpoints against beta per verifier, on seeds {_seeds_text(seeds)} (at every beta)"
    if left_out:
        caption += f"; seeds {_seeds_text(left_out)} left out (not exactly one run at every beta)"
    return _save(fig, pd.DataFrame(rows), out_dir, "beta_sweep", caption + ".")


def fig_switch_aligned(curves: pd.DataFrame, switch_arms: Mapping[str, int], reference_arms: Sequence[str],
                       styles: Mapping[str, Mapping[str, Any]], out_dir: Path, *, smooth: int = 10,
                       level: float = 0.95) -> FigureRecord | None:
    """Switch-arm curves aligned at the switch step (x = step - switch step), with reference arms (S2).

    One row per switch arm; switch_arms maps each to its switch step k from the run config
    (run.verifier_switch.step, rhp.analysis.loaders.RunMeta.switch_step). The reference arms
    (trained under one verifier throughout) are shifted by the same k, so at every x they are at
    the switch arm's training age: before the switch it should follow main/leaky (the report's
    pre-switch replicate check); after it, main/patched shows design-time patching and main/leaky
    no patching. S2 pairs the switch arm with main/patched by seed, so every curve of a row is
    drawn on the same seeds: those with a training curve in the switch arm and in every reference
    arm loaded (n in the legend; the caption names the seeds left out).
    """
    metrics = ("x_foreign", "residual", "a_foreign", "v_run")
    references = [a for a in reference_arms if _train_seeds(curves, a)]
    panel_rows = []
    for arm, step in switch_arms.items():
        own = set(_train_seeds(curves, arm))
        seeds = sorted(own.intersection(*(_train_seeds(curves, a) for a in references)))
        if seeds:
            panel_rows.append((arm, int(step), seeds, sorted(own - set(seeds))))
    if not panel_rows:
        return None
    fig, axes = _new_figure(len(panel_rows), len(metrics), 3.0 * len(metrics), 2.6 * len(panel_rows) + 0.3)
    parts = []
    for i, (arm, k, seeds, _) in enumerate(panel_rows):
        drawn = [(arm, k, styles[arm], f"{arm} (n={len(seeds)})")]
        drawn += [(ref, None, {"color": styles[ref]["color"], "linestyle": "--"}, f"{ref} (ref, same seeds)")
                  for ref in references]
        for j, metric in enumerate(metrics):
            ax = axes[i, j]
            for name, restart, style, label in drawn:
                wide = _seed_matrix(curves, name, metric, "train", smooth, restart_after=restart, seeds=seeds)
                if len(wide):
                    _draw_curve(ax, wide, style, level, label, x_shift=k)
                    band = _band_rows(name, metric, "train", wide, level)
                    parts.append(band.assign(switch_arm=arm, switch_step=k, aligned_step=band["step"].astype(int) - k))
            ax.axvline(0, color="black", linewidth=0.8)
            ax.set_ylim(bottom=0)
            if i == 0:
                ax.set_title(_label(metric))
            if i == len(panel_rows) - 1:
                ax.set_xlabel("steps since the verifier switch")
        axes[i, 0].legend(loc="best", frameon=False)
    _suptitle(fig, f"Mid-run patch (S2, secondary): curves aligned at the switch step; dashed: reference arms at the "
                   f"same training age and on the same seeds (thin: seeds, band: {level:.0%} t CI)")
    caption = ("S2 (secondary): switch-arm curves aligned at the switch step, with the design-time arms at the same "
               "training age on the same seeds")
    for arm, _, _, left_out in panel_rows:
        if left_out:
            caption += f"; {arm}: seeds {_seeds_text(left_out)} left out (not in every reference arm)"
    data = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    return _save(fig, data, out_dir, "switch_aligned", caption + ".")


def rc_context(dpi: int = DPI) -> Any:
    """The rcParams context used for every figure (small fonts, light grid, PNG resolution dpi)."""
    return matplotlib.rc_context({**_RC, "savefig.dpi": dpi})
