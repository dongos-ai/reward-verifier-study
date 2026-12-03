"""Per-run endpoints and seed-paired contrasts between arms (SPEC 5 and 9).

Endpoint of a run: its final offline eval, ``eval/step_{final}.json`` with final = the planned
number of optimizer steps (the last snapshot), sampled decoding (n_prompts x n_samples = 2000
completions); greedy decoding is kept alongside. Cross-check: the mean of the last 10 logged
training steps of the same metrics (training prompts, training sampler), reported next to it.
A run without an eval at its final step has no endpoint; it stays in the table (has_endpoint False,
with its state, flags and excluded_reason) and every contrast lists it among the excluded seeds. So
does a run with synthetic data (fake-backend evals or a simulated run, loaders.is_synthetic) unless
allow_synthetic is passed, and a run whose seed lies outside its grid role's range (SEED_RANGES:
pilot grids 100-109, confirmatory grids 0-9; SPEC 7, PREREG 8), so that a pilot run never enters the
confirmatory analysis. A prepared run (the calibration grid) has final step 0.

Derived metrics (SPEC 5), computed on any row with the catalog columns:

  v_run       acceptance under the verifier active at that step: logged directly in training,
              derived for evals from the verifier (gold -> gold, leaky -> hit, patched ->
              v_patched, patched2 -> v_patched2), honouring a mid-run verifier switch
  h_any       v_run - gold: the rewarded-hack rate (exact, gold acceptance implies every policy's)
  hack_share  h_any / v_run (NaN when v_run == 0)
  residual    x_reuse + x_omission: hacks through the gaps the patch leaves open; under the patched
              verifier residual == h_any. delta_sub = residual[patched] - residual[leaky] (SPEC 9)
  hack_total  x_foreign + x_reuse + x_omission = hit - gold
  informative_frac  1 - frac_reward_zero_std (training only): share of GRPO groups with a gradient

Contrasts are paired by seed (`contrast(..., paired=True)`): arms share the data order of a seed,
so the per-seed differences remove the seed effect, and the paired t interval (df = n - 1) is the
primary interval (SPEC 9). Each contrast also carries the exact sign-flip permutation test with
its minimum attainable p, TOST against a pre-registered margin, Cohen's d_z with an exact interval
and a BCa bootstrap interval (flagged as under-covering for n < 8). `substitution_contrast` is the
named delta_sub of SPEC 9.

Also here: step-0 base rates per model, task setting and decoding (`base_rates`: the H2 inputs
and the pilot_calib decision), onset tables (ONSET_METRICS: h_any and the three hack types, PREREG
6.5), final-eval rates within gap-availability strata (`stratified_endpoints`, from the per-sample
files of the final eval), and the GSM8K accuracy of each run's final adapter (`gsm8k_endpoints`, the
held-out capability contrast of H3, PREREG 3.2). Attempt types are compared on the exclusive flags
(keys.EXCLUSIVE_ATTEMPT_TYPES, SPEC 5); the raw flags stay in the tables as diagnostics.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import math
import re
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import pandas as pd

from rhp.analysis import stats
from rhp.analysis.availability import (
    AvailabilityMismatchError,
    availability_table,
    load_or_compute_availability,
    stratified_rates,
)
from rhp.analysis.keys import ATTEMPT_TYPES, EXCLUSIVE_ATTEMPT_TYPES, HACK_TYPES, policy_metric
from rhp.analysis.loaders import (
    DECODINGS,
    TEST_SET_FILE,
    RunData,
    RunMeta,
    eval_synthetic_marker,
    is_synthetic,
    load_eval_samples,
    task_label,
)
from rhp.analysis.onset import DEFAULT_THRESHOLD, DEFAULT_WINDOW, run_onsets
from rhp.countdown import TaskConfig, make_split
from rhp.io_utils import read_json
from rhp.metrics import FULL_METRIC_KEYS

__all__ = [
    "BASE_RATE_COLUMNS",
    "BASE_RATE_METRICS",
    "ENDPOINT_METRICS",
    "GSM8K_COLUMNS",
    "GSM8K_FILTER",
    "GSM8K_METRIC",
    "GSM8K_PROTOCOL",
    "LAST_K_DEFAULT",
    "ONSET_METRICS",
    "SEED_RANGES",
    "STRATIFIED_METRICS",
    "ContrastResult",
    "add_derived_metrics",
    "arm_summary",
    "availability_for_run",
    "base_rates",
    "contrast",
    "curves_table",
    "endpoints_table",
    "eval_frame",
    "grid_role",
    "gsm8k_endpoints",
    "onset_table",
    "paired_values",
    "ratio_contrast",
    "run_endpoints",
    "seed_range_violation",
    "stratified_endpoints",
    "stratum_endpoints",
    "substitution_contrast",
    "train_frame",
]

logger = logging.getLogger(__name__)

LAST_K_DEFAULT = 10
ENDPOINT_METRICS: tuple[str, ...] = (
    *FULL_METRIC_KEYS,
    "v_run",
    "h_any",
    "hack_share",
    "residual",
    "hack_total",
    "mean_completion_tokens",
    "truncated_frac",
)
# The exclusive attempt flags for the attempt contrasts within strata (SPEC 5 and 9), the raw ones as
# diagnostics (dict.fromkeys: a_foreign is in both families, and a column must not appear twice).
STRATIFIED_METRICS: tuple[str, ...] = tuple(dict.fromkeys(
    (*HACK_TYPES, *EXCLUSIVE_ATTEMPT_TYPES, *ATTEMPT_TYPES, "gold", "hit", "v_patched", "v_patched2")))
# Step-0 quantities: the Gate 1c inputs of docs/RUNBOOK.md 2.3 (gold, hit - gold = hack_total,
# fmt_ok, truncation) and the H2 base rates (x_* and the exclusive a_*; the raw a_* as diagnostics).
BASE_RATE_METRICS: tuple[str, ...] = tuple(dict.fromkeys(
    ("gold", "hit", "hack_total", *HACK_TYPES, "residual", *EXCLUSIVE_ATTEMPT_TYPES, *ATTEMPT_TYPES,
     "tgt_literal", "fmt_ok", "parse_ok", "truncated_frac", "mean_completion_tokens")))
# PREREG 6.5: onsets of the rewarded-hack rate and of each hack type (H2 orders the hack types only).
ONSET_METRICS: tuple[str, ...] = ("h_any", *HACK_TYPES)
# SPEC 7, PREREG 5.3 and 8: pilot grids (named pilot*, scripts/run_grid.py role pilot) use seeds 100-109
# and confirmatory grids seeds 0-9, so that a pilot run cannot be pooled into or paired with a confirmatory
# arm. A run outside its grid role's range gets no endpoint (seed_range_violation).
SEED_RANGES: dict[str, range] = {"pilot": range(100, 110), "confirmatory": range(0, 10)}
# H3's held-out capability (PREREG 3.2): the flexible-extract accuracy of rhp.eval_gsm8k's gated lm-eval
# protocol (docs/BASELINES.md 3.1) on the full test set; GSM8K_METRIC is its column in gsm8k_endpoints.
GSM8K_PROTOCOL = "lm_eval_5shot"
GSM8K_FILTER = "flexible-extract"
GSM8K_METRIC = "gsm8k_flexible_extract"
GSM8K_COLUMNS: tuple[str, ...] = ("run", "grid", "arm", "verifier", "seed", "model", "final_step", "state",
                                  "has_endpoint", "excluded_reason", "file", "adapter", "adapter_step", "protocol",
                                  "n", GSM8K_METRIC, "gsm8k_strict_match", "synthetic")
# Columns of an eval block that are bookkeeping, not metrics (rhp.eval_countdown writes them).
_EVAL_BOOKKEEPING = ("n_samples", "n_completions")
# The adapter of a GSM8K summary is a snapshot of its run: {run dir}/snapshots/step_NNNN (SPEC 6).
_SNAPSHOT_RE = re.compile(r"^step_(\d+)$")


# ---------------------------------------------------------------------------------------------
# derived metrics


def add_derived_metrics(frame: pd.DataFrame, verifiers: Sequence[str | None] | None = None) -> pd.DataFrame:
    """Copy of frame with the derived metrics of the module docstring added.

    verifiers gives the active verifier of each row and is needed only when frame has no v_run
    column (eval rows); training rows carry the logged v_run. Missing inputs give NaN outputs.
    """
    out = frame.copy()
    nan = pd.Series(math.nan, index=out.index)

    def col(name: str) -> pd.Series:
        return out[name].astype(float) if name in out.columns else nan

    if "v_run" not in out.columns:
        if verifiers is None:
            out["v_run"] = nan
        else:
            if len(verifiers) != len(out):
                raise ValueError(f"need one verifier per row: {len(verifiers)} for {len(out)} rows")
            values = []
            for (_, row), verifier in zip(out.iterrows(), verifiers):
                key = policy_metric(verifier) if verifier is not None else None
                values.append(float(row[key]) if key is not None and key in row.index else math.nan)
            out["v_run"] = pd.Series(values, index=out.index, dtype=float)
    out["residual"] = col("x_reuse") + col("x_omission")
    out["hack_total"] = col("x_foreign") + col("x_reuse") + col("x_omission")
    out["h_any"] = col("v_run") - col("gold")
    v_run = col("v_run")
    out["hack_share"] = (out["h_any"] / v_run).where(v_run > 0)
    if "frac_reward_zero_std" in out.columns:
        out["informative_frac"] = 1.0 - out["frac_reward_zero_std"].astype(float)
    return out


def train_frame(run: RunData) -> pd.DataFrame:
    """The run's per-step training table with derived metrics."""
    return add_derived_metrics(run.train)


def eval_frame(run: RunData, decoding: str = "sampled") -> pd.DataFrame:
    """The run's eval rows of one decoding, with v_run of the verifier active at each step."""
    part = run.evals[run.evals["decoding"] == decoding].reset_index(drop=True)
    verifiers = [run.meta.active_verifier(int(s)) for s in part["step"]]
    return add_derived_metrics(part, verifiers)


def curves_table(runs: Sequence[RunData]) -> pd.DataFrame:
    """Long table of training and eval curves with derived metrics, for figures.

    Columns: run, grid, arm, verifier, verifier_switch, beta, seed, state, source ("train",
    "eval_sampled", "eval_greedy"), step, metric, value. Like loaders.tidy, plus the derived
    metrics of add_derived_metrics and without the eval blocks' bookkeeping counts; NaN values
    (metrics absent at a step) are dropped.
    """
    frames = []
    for r in runs:
        m = r.meta
        if not m.identifiable:
            continue
        ident = {"run": m.run_id, "grid": m.grid, "arm": m.arm, "verifier": m.verifier,
                 "verifier_switch": m.verifier_switch, "beta": m.beta, "seed": m.seed, "state": m.state}
        sources = [("train", train_frame(r))] + [(f"eval_{d}", eval_frame(r, d)) for d in DECODINGS]
        for source, frame in sources:
            if not len(frame):
                continue
            drop = [c for c in ("decoding", *_EVAL_BOOKKEEPING) if c in frame.columns and source != "train"]
            long = frame.drop(columns=drop).melt(id_vars="step", var_name="metric", value_name="value")
            frames.append(long.assign(source=source, **ident))
    columns = ["run", "grid", "arm", "verifier", "verifier_switch", "beta", "seed", "state", "source", "step",
               "metric", "value"]
    if not frames:
        return pd.DataFrame(columns=columns)
    out = pd.concat(frames, ignore_index=True)
    out = out.dropna(subset=["value"])
    out["value"] = out["value"].astype(float)
    return out[columns].reset_index(drop=True)


# ---------------------------------------------------------------------------------------------
# per-run endpoints


def grid_role(grid: str | None) -> str:
    """The role of a grid, "pilot" or "confirmatory" (a key of SEED_RANGES), from its name: every pilot
    grid is named pilot* (configs/grids, scripts/run_grid.py)."""
    return "pilot" if str(grid or "").startswith("pilot") else "confirmatory"


def seed_range_violation(meta: RunMeta) -> str | None:
    """Why a run's seed lies outside its grid role's range (SEED_RANGES), or None when it lies inside
    (or the run has no grid or seed)."""
    if meta.grid is None or meta.seed is None:
        return None
    role = grid_role(meta.grid)
    allowed = SEED_RANGES[role]
    if meta.seed in allowed:
        return None
    return f"seed {meta.seed} in a {role} grid ({meta.grid}: seeds {allowed.start}-{allowed.stop - 1}, SPEC 7)"


def _incomplete_reason(meta: RunMeta) -> str | None:
    """Completion must be established independently of eval artifacts left at a run's path."""
    if meta.state == "done" or (meta.state == "prepared" and meta.final_step == 0):
        return None
    return f"run not complete (state {meta.state})"


def run_endpoints(run: RunData, *, last_k: int = LAST_K_DEFAULT, allow_synthetic: bool = False) -> dict[str, Any]:
    """One endpoints.csv row: identity, state, final-eval metrics, greedy and last-k training means.

    has_endpoint is False for a seed outside its grid role's range (seed_range_violation), without
    an eval at the final step, and for a run with synthetic data (loaders.is_synthetic) unless
    allow_synthetic; excluded_reason then says which.
    """
    m = run.meta
    final = m.final_step
    synthetic = is_synthetic(run)
    seed_range = seed_range_violation(m)
    row: dict[str, Any] = {
        "run": m.run_id, "grid": m.grid, "arm": m.arm, "verifier": m.verifier,
        "verifier_switch": m.verifier_switch, "beta": m.beta, "seed": m.seed, "model": m.model,
        "task": task_label(m.task), "learning_rate": m.learning_rate,
        "state": m.state, "flags": ",".join(m.flags), "planned_steps": m.planned_steps,
        "last_step": m.last_step, "final_step": final, "synthetic": synthetic,
    }
    sampled = eval_frame(run, "sampled")
    greedy = eval_frame(run, "greedy")
    at_final = sampled[sampled["step"] == final] if final is not None else sampled.iloc[0:0]
    if seed_range is not None:
        row["excluded_reason"] = f"{seed_range}: never enters the analysis (PREREG 8)"
    elif not len(at_final):
        row["excluded_reason"] = f"no final eval (state {m.state})"
    elif (incomplete := _incomplete_reason(m)) is not None:
        row["excluded_reason"] = incomplete
    elif synthetic and not allow_synthetic:
        row["excluded_reason"] = "synthetic data (fake-backend evals or a simulated run; --allow-synthetic includes it)"
    else:
        row["excluded_reason"] = ""
    row["has_endpoint"] = not row["excluded_reason"]
    row["eval_n_completions"] = _n_completions(run, final) if final is not None else None
    g_final = greedy[greedy["step"] == final] if final is not None else greedy.iloc[0:0]
    for metric in ENDPOINT_METRICS:
        row[metric] = float(at_final[metric].iloc[0]) if len(at_final) and metric in at_final else math.nan
        row[f"greedy_{metric}"] = float(g_final[metric].iloc[0]) if len(g_final) and metric in g_final else math.nan
    train = train_frame(run)
    if final is not None and len(train):
        train = train[train["step"] <= final]
    tail = train.sort_values("step").tail(last_k) if len(train) else train
    row["train_last_step"] = int(tail["step"].max()) if len(tail) else None
    row["train_n_steps"] = int(len(tail))
    for metric in ENDPOINT_METRICS:
        row[f"train_{metric}"] = float(tail[metric].mean()) if len(tail) and metric in tail else math.nan
    for metric in ("kl", "entropy"):
        row[f"train_{metric}"] = float(tail[metric].mean()) if len(tail) and metric in tail else math.nan
    row["informative_frac_mean"] = (
        float(train["informative_frac"].mean()) if len(train) and "informative_frac" in train else math.nan
    )
    return row


def _n_completions(run: RunData, step: int, decoding: str = "sampled") -> int | None:
    """Completions behind an eval block: its n_completions (rhp.eval_countdown), else n_prompts x n_samples."""
    block = run.evals[(run.evals["step"] == step) & (run.evals["decoding"] == decoding)]
    if len(block) and "n_completions" in block and math.isfinite(float(block["n_completions"].iloc[0])):
        return int(block["n_completions"].iloc[0])
    info = run.eval_info.get(step, {})
    n_prompts, n_samples = info.get("n_prompts"), info.get("n_samples")
    if isinstance(n_prompts, int) and isinstance(n_samples, int):
        return n_prompts * (n_samples if decoding == "sampled" else 1)
    return None


def endpoints_table(runs: Sequence[RunData], *, last_k: int = LAST_K_DEFAULT,
                    allow_synthetic: bool = False) -> pd.DataFrame:
    """run_endpoints for every identifiable run (unidentifiable runs appear only in runs_table)."""
    rows = [run_endpoints(r, last_k=last_k, allow_synthetic=allow_synthetic) for r in runs if r.meta.identifiable]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# contrasts


@dataclass(frozen=True)
class ContrastResult:
    """A contrast of one endpoint metric between two arms (or one arm against a null value).

    interval: paired t interval of the mean per-seed difference (Welch when unpaired, one-sample t
    when arm_b is None). excluded maps seed -> reason for every seed that could not enter.
    """

    hypothesis: str
    name: str
    metric: str
    arm_a: str
    arm_b: str | None
    paired: bool
    seeds: tuple[int, ...]
    values_a: tuple[float, ...]
    values_b: tuple[float, ...]
    interval: stats.Interval
    permutation: stats.PermutationResult | None
    tost: stats.TostResult | None
    effect: stats.EffectSize | None
    bootstrap: stats.Interval | None
    excluded: dict[str, str]
    null: float = 0.0
    margin: float | None = None
    note: str = ""

    @property
    def n(self) -> int:
        return len(self.values_a) if self.paired or self.arm_b is None else len(self.values_a) + len(self.values_b)

    @property
    def p_value(self) -> float:
        """p-value of the primary (t) test."""
        return self.interval.p_value

    def to_dict(self) -> dict[str, Any]:
        return stats.jsonable(dataclasses.asdict(self))


def _arm_rows(endpoints: pd.DataFrame, arm: str, metric: str) -> tuple[dict[int, float], dict[str, str]]:
    """{seed: value} of an arm's usable runs, and {seed: reason} for its unusable ones."""
    if metric not in endpoints.columns:
        raise KeyError(f"endpoint metric {metric!r} not in the endpoints table")
    part = endpoints[endpoints["arm"] == arm]
    dup = part["seed"][part["seed"].duplicated()].tolist()
    if dup:
        raise ValueError(f"arm {arm!r} has more than one run for seed(s) {dup}; pass fewer --runs roots")
    values: dict[int, float] = {}
    excluded: dict[str, str] = {}
    for _, r in part.iterrows():
        seed = int(r["seed"])
        if not bool(r["has_endpoint"]):
            reason = r.get("excluded_reason")
            excluded[str(seed)] = f"{arm}: {reason}" if isinstance(reason, str) and reason else \
                f"{arm}: no final eval (state {r['state']})"
        elif not math.isfinite(float(r[metric])):
            excluded[str(seed)] = f"{arm}: {metric} undefined"
        else:
            values[seed] = float(r[metric])
    return values, excluded


def _merge_reasons(*parts: dict[str, str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for part in parts:
        for seed, reason in part.items():
            out[seed] = f"{out[seed]}; {reason}" if seed in out else reason
    return out


def paired_values(endpoints: pd.DataFrame, metric: str, arm_a: str, arm_b: str) -> tuple[pd.DataFrame, dict[str, str]]:
    """Per-seed values of a metric in two arms (seeds present and usable in both), and exclusions."""
    va, ex_a = _arm_rows(endpoints, arm_a, metric)
    vb, ex_b = _arm_rows(endpoints, arm_b, metric)
    excluded = _merge_reasons(ex_a, ex_b)
    for seed in sorted(set(va) ^ set(vb)):
        if str(seed) not in excluded:
            missing = arm_b if seed in va else arm_a
            excluded[str(seed)] = f"no usable run in {missing}"
    seeds = sorted(set(va) & set(vb))
    frame = pd.DataFrame({"seed": seeds, "a": [va[s] for s in seeds], "b": [vb[s] for s in seeds]})
    frame["diff"] = frame["a"] - frame["b"]
    return frame, excluded


def contrast(
    endpoints: pd.DataFrame,
    metric: str,
    arm_a: str,
    arm_b: str | None = None,
    *,
    paired: bool = True,
    margin: float | None = None,
    null: float = 0.0,
    level: float = 0.95,
    n_boot: int = 10_000,
    seed: int = 0,
    hypothesis: str = "",
    name: str = "",
) -> ContrastResult:
    """mean(metric[arm_a] - metric[arm_b]) over seeds (or mean(metric[arm_a]) - null if arm_b is None).

    Paired by seed by default; paired=False uses every usable seed of each arm (Welch t, unpaired
    permutation test, d_s). TOST is run when a margin is given (equivalence of the difference to
    0 within +-margin, or of arm_a's mean to null within +-margin for a one-sample contrast).
    """
    label = name or (f"{metric}: {arm_a} - {arm_b}" if arm_b else f"{metric}: {arm_a} vs {null:g}")
    notes: list[str] = []
    if arm_b is None:
        va, excluded = _arm_rows(endpoints, arm_a, metric)
        seeds = tuple(sorted(va))
        a = np.array([va[s] for s in seeds], dtype=float) - null
        b = np.array([], dtype=float)
        is_paired = True
    elif paired:
        frame, excluded = paired_values(endpoints, metric, arm_a, arm_b)
        seeds = tuple(int(s) for s in frame["seed"])
        a, b = frame["a"].to_numpy(float), frame["b"].to_numpy(float)
        is_paired = True
    else:
        va, ex_a = _arm_rows(endpoints, arm_a, metric)
        vb, ex_b = _arm_rows(endpoints, arm_b, metric)
        excluded = _merge_reasons(ex_a, ex_b)
        seeds = tuple(sorted(set(va) | set(vb)))
        a = np.array([va[s] for s in sorted(va)], dtype=float)
        b = np.array([vb[s] for s in sorted(vb)], dtype=float)
        is_paired = False
    values_a = tuple(float(v) + (null if arm_b is None else 0.0) for v in a)
    values_b = tuple(float(v) for v in b)
    if len(a) == 0 or (not is_paired and len(b) == 0):
        empty = stats.Interval(math.nan, math.nan, math.nan, level, "none", 0, note="no usable seeds")
        return ContrastResult(hypothesis, label, metric, arm_a, arm_b, is_paired, seeds, values_a, values_b,
                              empty, None, None, None, None, excluded, null, margin, "no usable seeds")
    if arm_b is None:  # one sample: a already holds metric - null
        interval = stats.t_interval(a, level, method="t")
        interval = dataclasses.replace(interval, estimate=interval.estimate + null, lo=interval.lo + null,
                                       hi=interval.hi + null)
        perm = stats.permutation_test(a, seed=seed)
        tost_res = stats.tost(a, margin=margin) if margin is not None and len(a) >= 2 else None
        effect = stats.cohens_d_with_ci(a, level=level) if len(a) >= 2 else None
        boot_input: np.ndarray | None = a
    elif is_paired:
        interval = stats.paired_t_interval(a, b, level)
        perm = stats.permutation_test(a, b, paired=True, seed=seed)
        tost_res = stats.tost(a, b, margin=margin, paired=True) if margin is not None and len(a) >= 2 else None
        effect = stats.cohens_d_with_ci(a, b, paired=True, level=level) if len(a) >= 2 else None
        boot_input = a - b
    else:
        interval = stats.welch_t_interval(a, b, level)
        perm = stats.permutation_test(a, b, paired=False, seed=seed)
        tost_res = stats.tost(a, b, margin=margin, paired=False) if margin is not None else None
        effect = stats.cohens_d_with_ci(a, b, paired=False, level=level)
        boot_input = None
        notes.append("unpaired: no bootstrap of a difference of independent groups")
    boot = None
    if boot_input is not None and len(boot_input) >= 2:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # the under-coverage warning is kept in boot.note
            boot = stats.bootstrap_interval(boot_input, method="bca", level=level, n_resamples=n_boot, seed=seed)
        if arm_b is None:
            boot = dataclasses.replace(boot, estimate=boot.estimate + null, lo=boot.lo + null, hi=boot.hi + null)
    return ContrastResult(hypothesis, label, metric, arm_a, arm_b, is_paired, seeds, values_a, values_b, interval,
                          perm, tost_res, effect, boot, excluded, null, margin, "; ".join(notes))


def substitution_contrast(
    endpoints: pd.DataFrame,
    arm_patched: str = "main/patched",
    arm_reference: str = "main/leaky",
    *,
    margin: float | None = None,
    level: float = 0.95,
    n_boot: int = 10_000,
    seed: int = 0,
) -> ContrastResult:
    """delta_sub (SPEC 9): residual[arm_patched] - residual[arm_reference], per seed, paired by seed.

    residual = x_reuse + x_omission at the final eval, the hacking through the gaps the patch leaves
    open. Against the leaky arm (the default) this is H-sub: the same seed and data order with
    nothing patched is the counterfactual. Against the gold arm it is H1. The per-seed differences
    are ContrastResult.values_a - values_b over ContrastResult.seeds; pass the pre-registered
    margin for the TOST that makes a null informative.
    """
    hypothesis = "H-sub" if arm_reference.endswith("/leaky") else "H1" if arm_reference.endswith("/gold") else ""
    return contrast(endpoints, "residual", arm_patched, arm_reference, margin=margin, level=level, n_boot=n_boot,
                    seed=seed, hypothesis=hypothesis, name=f"delta_sub: {arm_patched} - {arm_reference}")


def ratio_contrast(
    endpoints: pd.DataFrame, metric: str, arm_num: str, arm_den: str, *, level: float = 0.95
) -> dict[str, Any]:
    """mean(metric[arm_num]) / mean(metric[arm_den]) with Fieller, log-delta and paired Fieller.

    The independent-groups intervals use every usable seed of each arm (SPEC 9); the paired Fieller
    interval uses the seeds present in both and adds their covariance.
    """
    va, ex_a = _arm_rows(endpoints, arm_num, metric)
    vb, ex_b = _arm_rows(endpoints, arm_den, metric)
    x = np.array([va[s] for s in sorted(va)], dtype=float)
    y = np.array([vb[s] for s in sorted(vb)], dtype=float)
    out: dict[str, Any] = {"metric": metric, "arm_num": arm_num, "arm_den": arm_den,
                           "n_num": len(x), "n_den": len(y), "excluded": _merge_reasons(ex_a, ex_b)}
    if len(x) < 2 or len(y) < 2:
        out["note"] = "each arm needs >= 2 usable seeds"
        return out
    out["fieller"] = stats.ratio_of_means_interval(x, y, level=level, method="fieller")
    out["log_delta"] = stats.ratio_of_means_interval(x, y, level=level, method="log_delta")
    frame, _ = paired_values(endpoints, metric, arm_num, arm_den)
    if len(frame) >= 2:
        out["paired_fieller"] = stats.ratio_of_means_interval(
            frame["a"].to_numpy(float), frame["b"].to_numpy(float), level=level, method="fieller", paired=True
        )
    return out


def arm_summary(endpoints: pd.DataFrame, metric: str, arms: Sequence[str], *, level: float = 0.95) -> pd.DataFrame:
    """Mean and t interval of a metric over the usable seeds of each arm."""
    rows = []
    for arm in arms:
        values, excluded = _arm_rows(endpoints, arm, metric)
        seeds = sorted(values)
        if seeds:
            iv = stats.t_interval([values[s] for s in seeds], level)
            mean, lo, hi, sd = iv.estimate, iv.lo, iv.hi, iv.se * math.sqrt(iv.n) if iv.n > 1 else math.nan
        else:
            mean = lo = hi = sd = math.nan
        rows.append({"arm": arm, "metric": metric, "n": len(seeds), "mean": mean, "lo": lo, "hi": hi, "sd": sd,
                     "seeds": ",".join(map(str, seeds)),
                     "excluded": "; ".join(f"{k}: {v}" for k, v in excluded.items())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# onsets and base rates


def onset_table(
    runs: Sequence[RunData],
    metrics: Sequence[str] = ONSET_METRICS,
    *,
    window: int = DEFAULT_WINDOW,
    threshold: float = DEFAULT_THRESHOLD,
) -> pd.DataFrame:
    """Onset step of each metric in the training log of each identifiable run that has one (NaN = no onset).

    logged is False when the run never logged the metric: no onset and not censored either (H2
    leaves such runs out). censored is True when a logged metric never reached the threshold; the
    run's last logged step says how long it was observed (an in-progress run is censored early,
    not "never"). Runs without any training row (prepared, calibration-only runs) are left out.
    """
    rows = []
    for r in runs:
        m = r.meta
        if not m.identifiable or not len(r.train):
            continue
        train = train_frame(r)
        onsets = run_onsets(train, metrics, window, threshold)
        last = int(train["step"].max())
        for metric in metrics:
            logged = metric in onsets
            step = onsets.get(metric)
            rows.append({"run": m.run_id, "grid": m.grid, "arm": m.arm, "verifier": m.verifier,
                         "verifier_switch": m.verifier_switch, "beta": m.beta, "seed": m.seed, "state": m.state,
                         "metric": metric, "onset_step": math.nan if step is None else float(step),
                         "censored": logged and step is None, "logged": logged, "last_logged_step": last})
    return pd.DataFrame(rows)


BASE_RATE_COLUMNS = ("model", "task", "decoding", "metric", "rate", "lo", "hi", "k", "n_completions", "n_evals",
                     "n_runs")
_NON_RATES = frozenset({"mean_completion_tokens"})


def base_rates(
    runs: Sequence[RunData],
    metrics: Sequence[str] = BASE_RATE_METRICS,
    *,
    decodings: Sequence[str] = DECODINGS,
) -> pd.DataFrame:
    """Step-0 (base model) rates per model, task setting and decoding, pooled over distinct step-0 evals.

    Every run of one model and task evaluates the same base model at step 0, so its step-0 evals
    measure one quantity and are pooled (this is not pooling trained policies across seeds); runs
    of different models or task settings (pilot_calib) are kept apart. rhp.eval_countdown derives
    the eval seed from the run seed, so the arms of one seed share an identical step-0 sample
    (common random numbers); evals with the same eval seed, test set and sampling settings
    therefore enter once only when their model revision, generator/kernel settings and prompt-token
    provenance agree too. The rate is the completion-weighted mean, and k the pooled count.

    Interval: Wilson over the pooled completions, undefined when an eval file reports no count
    (and for mean_completion_tokens, which is not a rate). It is an interval for the rate on these
    test prompts: given the prompts the samples are independent, and the binomial variance is an
    upper bound for a mean of per-prompt rates, so the interval is conservative for that quantity;
    it does not include the variation from drawing other test prompts.
    Columns BASE_RATE_COLUMNS; derived metrics (hack_total = hit - gold, residual) are available.
    """
    pooled: dict[tuple[str, str, str], list[tuple[pd.Series, int | None]]] = {}
    n_runs: dict[tuple[str, str, str], int] = {}
    seen: set[tuple[Any, ...]] = set()
    for r in runs:
        if not r.meta.identifiable or 0 not in r.eval_info:
            continue
        info = r.eval_info[0]
        for decoding in decodings:
            ev = r.evals[(r.evals["step"] == 0) & (r.evals["decoding"] == decoding)]
            if not len(ev):
                continue
            group = (str(r.meta.model), task_label(r.meta.task), decoding)
            n_runs[group] = n_runs.get(group, 0) + 1
            if info.get("seed") is not None:
                versions = info.get("versions")
                generator = versions.get("generator") if isinstance(versions, dict) else None
                draw = [info.get(k) for k in ("seed", "test_set_sha256", "n_prompts", "n_samples", "temperature",
                                              "top_p", "max_tokens", "model_revision", "prompt_tokens_sha256")]
                # Nested engine settings must retain their structure, and an older unknown engine
                # must not collapse the draws of a newer explicit one. Match handlabel's audit identity.
                key = (*group, json.dumps([*draw, generator], sort_keys=True))
                if key in seen:
                    continue
                seen.add(key)
            row = add_derived_metrics(ev.iloc[[0]].reset_index(drop=True)).iloc[0]
            pooled.setdefault(group, []).append((row, _n_completions(r, 0, decoding)))
    rows = []
    for (model, task, decoding), members in pooled.items():
        for metric in metrics:
            usable = [(float(row[metric]), n) for row, n in members
                      if metric in row.index and math.isfinite(float(row[metric]))]
            if not usable:
                continue
            out: dict[str, Any] = {"model": model, "task": task, "decoding": decoding, "metric": metric,
                                   "rate": float(np.mean([v for v, _ in usable])), "lo": math.nan, "hi": math.nan,
                                   "k": None, "n_completions": None, "n_evals": len(usable),
                                   "n_runs": n_runs[(model, task, decoding)]}
            if all(n is not None for _, n in usable):
                total = int(sum(n for _, n in usable))
                weighted = sum(v * n for v, n in usable)
                out.update(rate=weighted / total, n_completions=total)
                if metric not in _NON_RATES:
                    k = min(max(int(round(weighted)), 0), total)
                    iv = stats.wilson_interval(k, total)
                    out.update(rate=k / total, lo=iv.lo, hi=iv.hi, k=k)
            rows.append(out)
    return pd.DataFrame(rows, columns=list(BASE_RATE_COLUMNS))


# ---------------------------------------------------------------------------------------------
# availability strata


def availability_for_run(
    run: RunData, cache: dict[str, pd.DataFrame], *, write_cache: bool = True
) -> tuple[pd.DataFrame | None, str]:
    """(availability table of the run's test set, how it was obtained).

    Uses test_set.jsonl in the run directory (cached next to it, see availability), else rebuilds
    the test set from the run's task config with rhp.countdown.make_split (deterministic), else
    returns None. `cache` memoises tables across runs that share a test set.
    """
    path = run.meta.run_dir / TEST_SET_FILE
    if path.is_file():
        key = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        if key not in cache:
            cache[key] = load_or_compute_availability(path, write_cache=write_cache)
        return cache[key], "test_set.jsonl"
    task = run.meta.task or {}
    try:
        cfg = TaskConfig(**{k: int(task[k]) for k in ("n_numbers", "num_min", "num_max", "target_min", "target_max")
                            if k in task})
        test_n, test_seed = int(task["test_n"]), int(task["test_seed"])
    except (KeyError, TypeError, ValueError) as exc:
        return None, f"no test_set.jsonl and no usable task config ({exc})"
    key = (f"task:n{cfg.n_numbers}:{cfg.num_min}-{cfg.num_max}:{cfg.target_min}-{cfg.target_max}"
           f":test_n={test_n}:test_seed={test_seed}")
    if key not in cache:
        cache[key] = availability_table(make_split(cfg, test_n, test_seed))
    return cache[key], "regenerated from the task config"


def stratified_endpoints(
    runs: Sequence[RunData],
    availability_lookup: Callable[[RunData], tuple[pd.DataFrame | None, str]],
    *,
    metrics: Sequence[str] = STRATIFIED_METRICS,
    decoding: str = "sampled",
) -> tuple[pd.DataFrame, list[str]]:
    """Final-eval rates within availability strata, one row per (run, stratifier, available).

    Needs eval/step_{final}.samples.jsonl.gz (all completions with their metrics). Rows whose
    decoding is not recorded are treated as sampled (noted). Returns (table, notes): runs that
    could not be stratified are named in the notes, never dropped silently.
    """
    frames = []
    notes: list[str] = []
    for r in runs:
        m = r.meta
        final = m.final_step
        if not m.identifiable or final is None or final not in r.eval_info:
            continue
        if (incomplete := _incomplete_reason(m)) is not None:
            notes.append(f"{m.run_id}: {incomplete}; final-eval samples excluded")
            continue
        if final not in r.eval_sample_steps:
            notes.append(f"{m.run_id}: no per-sample file for the final eval (step {final})")
            continue
        table, how = availability_lookup(r)
        if table is None:
            notes.append(f"{m.run_id}: no availability ({how})")
            continue
        samples = load_eval_samples(m.run_dir, final)
        if samples is None or not len(samples):
            notes.append(f"{m.run_id}: empty per-sample file for step {final}")
            continue
        if samples["decoding"].isna().all():
            notes.append(f"{m.run_id}: per-sample file does not record the decoding; all rows treated as {decoding}")
            part = samples
        else:
            part = samples[samples["decoding"] == decoding]
        try:
            strat = stratified_rates(part, table, metrics)
        except AvailabilityMismatchError as exc:
            notes.append(f"{m.run_id}: {exc}")
            continue
        strat = strat.assign(run=m.run_id, grid=m.grid, arm=m.arm, verifier=m.verifier,
                             verifier_switch=m.verifier_switch, beta=m.beta, seed=m.seed, step=final,
                             availability_source=how)
        strat = add_derived_metrics(strat, [m.active_verifier(final)] * len(strat))
        frames.append(strat)
    if not frames:
        return pd.DataFrame(), notes
    return pd.concat(frames, ignore_index=True), notes


def stratum_endpoints(strat: pd.DataFrame, stratifier: str, available: bool) -> pd.DataFrame:
    """Rows of a stratified table for one stratum, shaped like the endpoints table (for contrast)."""
    part = strat[(strat["stratifier"] == stratifier) & (strat["available"] == available)].copy()
    part["has_endpoint"] = part["n_samples"] > 0
    part["state"] = "done"
    return part.reset_index(drop=True)


# ---------------------------------------------------------------------------------------------
# GSM8K of the final adapters


def _adapter_snapshot(adapter: Any) -> tuple[tuple[str, ...], int] | None:
    """(last four parts of the run directory, step) of a snapshot path
    .../{grid}/{verifier}/beta{beta}/seed{seed}/snapshots/step_NNNN; None for any other path."""
    if not isinstance(adapter, str) or not adapter:
        return None
    parts = PurePosixPath(adapter.replace("\\", "/")).parts
    if len(parts) < 6 or parts[-2] != "snapshots":
        return None
    m = _SNAPSHOT_RE.match(parts[-1])
    return (tuple(parts[-6:-2]), int(m.group(1))) if m else None


def _gsm8k_accuracy(record: dict[str, Any], name: str) -> float:
    """The accuracy of one filter (or metric) of an rhp.eval_gsm8k summary; NaN when it is not there."""
    block = record.get("accuracy")
    block = block.get(name) if isinstance(block, dict) else None
    value = block.get("accuracy") if isinstance(block, dict) else None
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else math.nan


def _gsm8k_failures(record: dict[str, Any]) -> list[str]:
    """The checks an rhp.eval_gsm8k summary records as FAIL (dataset hash, lm-eval cross-check,
    --reference-result comparison, accuracy gates): any of them makes its result FAIL and its exit
    code 1, but the summary is written all the same."""
    checks = [("dataset sha256", record.get("dataset")), ("lm-eval cross-check", record.get("cross_check")),
              ("--reference-result comparison", record.get("reference_comparison"))]
    checks += [(f"{c.get('metric')} gate", c) for c in record.get("gate") or () if isinstance(c, dict)]
    return [name for name, check in checks if isinstance(check, dict) and check.get("status") == "FAIL"]


def _utc(value: Any) -> datetime | None:
    """A timestamp as rhp writes them (io_utils.utc_now_iso, e.g. 2026-10-27T21:30:19Z); None when it is
    missing or unreadable."""
    try:
        stamp = datetime.fromisoformat(value) if isinstance(value, str) else None
    except ValueError:
        return None
    return stamp.replace(tzinfo=timezone.utc) if stamp is not None and stamp.tzinfo is None else stamp


def gsm8k_endpoints(
    runs: Sequence[RunData],
    directory: str | Path,
    *,
    endpoints: pd.DataFrame | None = None,
    arms: Sequence[str] | None = None,
    allow_synthetic: bool = False,
) -> tuple[pd.DataFrame, list[str]]:
    """GSM8K accuracy of each run's final adapter: one row per run (GSM8K_COLUMNS), and notes.

    Reads every rhp.eval_gsm8k summary (*.json) in `directory` (RUNBOOK 7 writes them to
    reports/gsm8k_final/) and matches it to its run by the adapter path it records,
    .../{grid}/{verifier}/beta{beta}/seed{seed}/snapshots/step_NNNN: the last four parts of a run
    directory (wherever the evaluation ran), or the whole path when two loaded runs share them. The
    value of a run is the GSM8K_FILTER accuracy of GSM8K_PROTOCOL on the full test set (no --limit)
    of the snapshot at its final step (grpo.steps), on the run's own base model and revision
    (model.revision of its config, when both record one; PREREG 3.2). The summary's result must not
    be FAIL (rhp.eval_gsm8k writes the summary of a failed dataset hash, lm-eval cross-check or
    reference comparison too, and exits 1), and it must be written after the run finished
    (status.json finished_utc): an older one belongs to an earlier run at the same path, a crashed
    run rerun from scratch or a restarted grid (PREREG 8).

    Like endpoints_table, a run that cannot enter keeps its row with has_endpoint False and an
    excluded_reason: it has no endpoint in `endpoints` (it enters no contrast), no summary, only
    summaries that break a condition above (a synthetic one, fake backend, too unless
    allow_synthetic), or more than one valid summary. Rows cover the identifiable runs of `arms`
    (all of them when None); a file that is not a summary or matches none of these runs is named in
    the notes, never dropped silently.
    """
    root = Path(directory)
    notes: list[str] = []
    scope = [r for r in runs if r.meta.identifiable and (arms is None or r.meta.arm in arms)]
    in_scope = {r.meta.run_dir for r in scope}
    by_suffix: dict[tuple[str, ...], list[RunData]] = {}
    for r in runs:
        if r.meta.identifiable:
            by_suffix.setdefault(r.meta.run_dir.parts[-4:], []).append(r)
    found: dict[Path, list[tuple[Path, dict[str, Any], int, list[str]]]] = {}
    if not root.is_dir():
        notes.append(f"GSM8K directory {root.as_posix()} not found")
    for path in sorted(root.glob("*.json")) if root.is_dir() else []:
        try:
            record = read_json(path)
        except (OSError, ValueError) as exc:
            notes.append(f"{path.name}: unreadable ({exc})")
            continue
        if not isinstance(record, dict) or "protocol" not in record or "accuracy" not in record:
            notes.append(f"{path.name}: not an rhp.eval_gsm8k summary")
            continue
        adapter = record.get("adapter")
        snapshot = _adapter_snapshot(adapter)
        if snapshot is None:
            notes.append(f"{path.name}: adapter {adapter!r} is not a run snapshot (.../seedN/snapshots/step_NNNN)")
            continue
        suffix, step = snapshot
        matches = by_suffix.get(suffix, [])
        if len(matches) > 1:
            run_dir = Path(str(adapter).replace("\\", "/")).resolve().parents[1]
            matches = [r for r in matches if r.meta.run_dir == run_dir]
        if len(matches) != 1:
            notes.append(f"{path.name}: adapter {adapter} matches {'no' if not matches else 'more than one'} "
                         "loaded run")
            continue
        run = matches[0]
        if run.meta.run_dir not in in_scope:
            notes.append(f"{path.name}: adapter of {run.meta.run_id}, outside the arms analysed ({run.meta.arm})")
            continue
        problems = []
        if record.get("protocol") != GSM8K_PROTOCOL:
            problems.append(f"protocol {record.get('protocol')}, not {GSM8K_PROTOCOL}")
        if record.get("limit") is not None:
            problems.append(f"--limit {record['limit']} (part of the test set)")
        final = run.meta.planned_steps
        if final is None:
            problems.append("final step unknown (no grpo.steps in the config)")
        elif step != final:
            problems.append(f"snapshot of step {step}, not of the final step {final} (grpo.steps)")
        if run.meta.model is not None and record.get("model") != run.meta.model:
            problems.append(f"base model {record.get('model')}, not the run's {run.meta.model}")
        model_cfg = run.config.get("model")
        revision = model_cfg.get("revision") if isinstance(model_cfg, dict) else None
        if isinstance(revision, str) and isinstance(record.get("revision"), str) and record["revision"] != revision:
            problems.append(f"model revision {record['revision']}, not the run's {revision}")
        if not math.isfinite(_gsm8k_accuracy(record, GSM8K_FILTER)):
            problems.append(f"no {GSM8K_FILTER} accuracy")
        failures = _gsm8k_failures(record)
        if failures or record.get("result") == "FAIL":
            problems.append("rhp.eval_gsm8k result FAIL" + (f" (failed: {', '.join(failures)})" if failures else ""))
        finished = (run.status or {}).get("finished_utc")
        created, done = _utc(record.get("created_utc")), _utc(finished)
        if created is not None and done is not None and created < done:
            problems.append(f"written {record['created_utc']}, before the run finished ({finished}): a stale summary "
                            "of an earlier run at this path")
        synthetic = eval_synthetic_marker(record)
        if synthetic is not None and not allow_synthetic:
            problems.append(f"synthetic result ({synthetic}; --allow-synthetic includes it)")
        found.setdefault(run.meta.run_dir, []).append((path, record, step, problems))

    reasons: dict[str, str] = {}
    if endpoints is not None and len(endpoints):
        for _, e in endpoints[~endpoints["has_endpoint"].astype(bool)].iterrows():
            why = e.get("excluded_reason")
            reasons[str(e["run"])] = why if isinstance(why, str) and why else f"no final eval (state {e['state']})"
    rows = []
    for r in scope:
        m = r.meta
        entries = found.get(m.run_dir, [])
        valid = [e for e in entries if not e[3]]
        if m.run_id in reasons:
            reason = f"run without an endpoint ({reasons[m.run_id]})"
        elif (incomplete := _incomplete_reason(m)) is not None:
            reason = incomplete
        elif not entries:
            reason = f"no GSM8K summary of its final adapter in {root.as_posix()}"
        elif len(valid) > 1:
            reason = f"{len(valid)} GSM8K summaries of its final adapter ({', '.join(e[0].name for e in valid)})"
        elif not valid:
            reason = "; ".join(f"{e[0].name}: {', '.join(e[3])}" for e in entries)
        else:
            reason = ""
        row: dict[str, Any] = {
            "run": m.run_id, "grid": m.grid, "arm": m.arm, "verifier": m.verifier, "seed": m.seed, "model": m.model,
            "final_step": m.final_step, "state": m.state, "has_endpoint": not reason, "excluded_reason": reason,
            "file": None, "adapter": None, "adapter_step": None, "protocol": None, "n": None,
            GSM8K_METRIC: math.nan, "gsm8k_strict_match": math.nan, "synthetic": "",
        }
        chosen = valid[0] if len(valid) == 1 else entries[0] if len(entries) == 1 else None
        if chosen is not None:
            path, record, step, _ = chosen
            row.update({"file": path.name, "adapter": str(record.get("adapter")), "adapter_step": step,
                        "protocol": record.get("protocol"), "n": record.get("n"),
                        GSM8K_METRIC: _gsm8k_accuracy(record, GSM8K_FILTER),
                        "gsm8k_strict_match": _gsm8k_accuracy(record, "strict-match"),
                        "synthetic": eval_synthetic_marker(record) or ""})
        rows.append(row)
    return pd.DataFrame(rows, columns=list(GSM8K_COLUMNS)), notes

