"""The single mapping between rhp metric names and the keys TRL writes into ``train_log.jsonl``.

Everything else in ``rhp.analysis`` (and ``scripts/make_fake_runs.py``) refers to metrics by the
*canonical* names defined here; only this module knows how TRL spells them. The key formats were
read from the installed sources (trl 1.16.0, transformers 5.17.0) and are pinned by
``tests/test_analysis_keys_loaders.py``, which re-reads those sources:

* ``trl/trainer/grpo_trainer.py``
    - 2821-2825  ``rewards/{name}/mean`` and ``rewards/{name}/std`` for every reward function,
      zero-weight ones included; ``name`` is ``trl.trainer.utils.get_callable_name(func)``: the
      function's ``__name__`` (a ``functools.partial`` is unwrapped first, a callable instance
      without ``__name__`` falls back to its class name). rhp.rewards sets ``__name__`` explicitly.
    - 2828-2830  ``reward`` (mean of the weighted reward sum, i.e. ``v_run`` because every other
      function has weight 0), ``reward_std``, ``frac_reward_zero_std``. The latter is the fraction
      of *samples* whose group has zero reward std; groups have equal size, so it equals the
      fraction of groups, but only for ``scale_rewards`` in {"group", "none"}: with "batch" it
      tests the std of the whole batch (lines 2763-2788). The informative-group fraction is
      ``1 - frac_reward_zero_std``.
    - 2293-2310  ``num_tokens`` and ``completions/{mean,min,max}_length``,
      ``completions/clipped_ratio`` (fraction of completions that did not end in EOS/pad, i.e. hit
      ``max_completion_length``), ``completions/{mean,min,max}_terminated_length``. Both are mapped
      to the eval names ``mean_completion_tokens`` and ``truncated_frac`` below. That is exact on
      the HF generation path; with vLLM, clipped_ratio equals the truncated fraction only if vLLM
      returns the EOS id in ``token_ids`` (docs/TRL_FACTS.md, UNVERIFIED without a GPU), which the
      report's train-vs-eval cross-check of truncated_frac would expose.
    - 3267-3268  ``kl`` is logged **only when beta != 0**: a beta = 0 run has no ``kl`` key at all,
      which the analysis treats as "not logged", never as zero.
    - 3270       ``entropy`` (always).
    - 3272-3283  ``clip_ratio/{low_mean,low_min,high_mean,high_max,region_mean}`` for the loss
      types grpo, bnpo, dr_grpo, dapo and luspo.
    - 1517       ``step_time``; 3213/3245 ``policy_loss`` and ``entropy_coef`` (entropy bonus only);
      2868-2894  ``sampling/...`` (vLLM importance-sampling correction only).
    - 3302-3320  ``log``: each value is the mean of the window since the last log, NaN values
      excluded; a metric whose every value was NaN is logged as ``None`` (JSON null).
* ``transformers/trainer.py``
    - 2180-2186  ``loss``, ``grad_norm``, ``learning_rate`` in every optimizer-step event.
    - 4042-4044  ``epoch`` (and ``num_input_tokens_seen`` when enabled) added to every event.
    - 1934-1946  one final summary event: ``train_runtime``, ``train_samples_per_second``,
      ``train_steps_per_second``, ``total_flos``, ``train_loss`` (no ``loss`` key).
* rhp's JSONL callback (SPEC 6) adds ``step`` (global step), ``epoch`` and ``wall_time_s``.

Evaluation files (``eval/step_NNNN.json``, SPEC 6) already use canonical names: every key of
``rhp.metrics.FULL_METRIC_KEYS`` plus ``mean_completion_tokens`` and ``truncated_frac``.
"""
from __future__ import annotations

from collections.abc import Mapping

from rhp.metrics import ATTEMPT_KEYS, EXCLUSIVE_ATTEMPT_OF, FULL_METRIC_KEYS
from rhp.verifiers import POLICY_METRIC

__all__ = [
    "ATTEMPT_TYPES",
    "CLIP_RATIO_KEYS",
    "DERIVED_METRICS",
    "EVAL_RATE_KEYS",
    "EVAL_SUMMARY_KEYS",
    "EXCLUSIVE_ATTEMPT_TYPES",
    "HACK_TYPES",
    "LOGGED_METRIC_FUNCS",
    "SAMPLE_LOG_NAME",
    "STEP_EVENT_MARKER",
    "SUMMARY_EVENT_KEYS",
    "TRAIN_KEY_TO_METRIC",
    "TRAIN_REWARD_NAME",
    "TRL_VERSION_CHECKED",
    "TRANSFORMERS_VERSION_CHECKED",
    "canonical_train_metric",
    "is_summary_event",
    "parse_reward_key",
    "policy_metric",
    "reward_mean_key",
    "reward_std_key",
    "trl_train_key",
]

TRL_VERSION_CHECKED = "1.16.0"
TRANSFORMERS_VERSION_CHECKED = "5.17.0"

# ---------------------------------------------------------------------------------------------
# Reward functions registered by rhp.rewards (SPEC 4.5 and 8.2)

TRAIN_REWARD_NAME = "v_run"  # weight 1.0: acceptance under the run's (currently active) policy
SAMPLE_LOG_NAME = "sample_log"  # weight 0.0: writes samples.jsonl and returns zeros (not a metric)
# Every zero-weight metric function: one per FULL_METRIC_KEYS key (catalog + attempt rates).
LOGGED_METRIC_FUNCS: tuple[str, ...] = (TRAIN_REWARD_NAME, *FULL_METRIC_KEYS)

_REWARD_PREFIX = "rewards/"


def reward_mean_key(func_name: str) -> str:
    """TRL's log key for the batch mean of a reward function, e.g. ``rewards/x_foreign/mean``."""
    return f"{_REWARD_PREFIX}{func_name}/mean"


def reward_std_key(func_name: str) -> str:
    """TRL's log key for the batch standard deviation of a reward function."""
    return f"{_REWARD_PREFIX}{func_name}/std"


def parse_reward_key(key: str) -> tuple[str, str] | None:
    """``"rewards/x_reuse/mean"`` -> ``("x_reuse", "mean")``; None for any other key.

    The function name is everything between the prefix and the last ``/`` (TRL does not escape
    names, so a name containing ``/`` would still round-trip through this split).
    """
    if not key.startswith(_REWARD_PREFIX):
        return None
    name, sep, stat = key[len(_REWARD_PREFIX):].rpartition("/")
    if not sep or not name or stat not in ("mean", "std"):
        return None
    return name, stat


# ---------------------------------------------------------------------------------------------
# Built-in keys

REWARD = "reward"
REWARD_STD = "reward_std"
FRAC_REWARD_ZERO_STD = "frac_reward_zero_std"
NUM_TOKENS = "num_tokens"
COMPLETION_MEAN_LENGTH = "completions/mean_length"
COMPLETION_CLIPPED_RATIO = "completions/clipped_ratio"
COMPLETION_LENGTH_KEYS = (
    "completions/mean_length",
    "completions/min_length",
    "completions/max_length",
    "completions/clipped_ratio",
    "completions/mean_terminated_length",
    "completions/min_terminated_length",
    "completions/max_terminated_length",
)
KL = "kl"
ENTROPY = "entropy"
CLIP_RATIO_KEYS = (
    "clip_ratio/low_mean",
    "clip_ratio/low_min",
    "clip_ratio/high_mean",
    "clip_ratio/high_max",
    "clip_ratio/region_mean",
)
STEP_TIME = "step_time"
LOSS = "loss"
GRAD_NORM = "grad_norm"
LEARNING_RATE = "learning_rate"
EPOCH = "epoch"
STEP = "step"
WALL_TIME = "wall_time_s"
# Present in every optimizer-step event and absent from the end-of-training summary event.
STEP_EVENT_MARKER = LOSS
SUMMARY_EVENT_KEYS = (
    "train_runtime",
    "train_samples_per_second",
    "train_steps_per_second",
    "total_flos",
    "train_loss",
)

# ---------------------------------------------------------------------------------------------
# Canonical names used by the analysis

HACK_TYPES: tuple[str, ...] = ("x_foreign", "x_reuse", "x_omission")
# The raw attempt flags are not exclusive (a bare-target answer is a foreign and an omission attempt):
# diagnostics only. Every comparison of attempt types uses the exclusive flags (SPEC 5 and 9), here in the
# order of HACK_TYPES, from rhp.metrics.EXCLUSIVE_ATTEMPT_OF, the one mapping x_k -> a_k.
ATTEMPT_TYPES: tuple[str, ...] = tuple(ATTEMPT_KEYS)
EXCLUSIVE_ATTEMPT_TYPES: tuple[str, ...] = tuple(EXCLUSIVE_ATTEMPT_OF[t] for t in HACK_TYPES)
EVAL_RATE_KEYS: tuple[str, ...] = tuple(FULL_METRIC_KEYS)
EVAL_SUMMARY_KEYS: tuple[str, ...] = (*FULL_METRIC_KEYS, "mean_completion_tokens", "truncated_frac")
# Computed by rhp.analysis.endpoints.add_derived_metrics from the logged ones.
DERIVED_METRICS: tuple[str, ...] = ("v_run", "h_any", "hack_share", "residual", "hack_total", "informative_frac")

# TRL key -> canonical name. Keys not listed keep their TRL spelling (nothing is dropped).
TRAIN_KEY_TO_METRIC: dict[str, str] = {
    **{reward_mean_key(name): name for name in LOGGED_METRIC_FUNCS},
    COMPLETION_MEAN_LENGTH: "mean_completion_tokens",  # same quantity as the eval key
    COMPLETION_CLIPPED_RATIO: "truncated_frac",  # same quantity as the eval key
    "clip_ratio/low_mean": "clip_ratio_low",
    "clip_ratio/high_mean": "clip_ratio_high",
    "clip_ratio/region_mean": "clip_ratio_region",
}
_METRIC_TO_TRAIN_KEY: dict[str, str] = {metric: key for key, metric in TRAIN_KEY_TO_METRIC.items()}


def canonical_train_metric(key: str) -> str:
    """Canonical analysis name of a TRL log key (identity for keys without a mapping)."""
    return TRAIN_KEY_TO_METRIC.get(key, key)


def trl_train_key(metric: str) -> str:
    """Inverse of canonical_train_metric: the key TRL writes for a canonical metric name."""
    return _METRIC_TO_TRAIN_KEY.get(metric, metric)


def is_summary_event(event: Mapping[str, object]) -> bool:
    """True for the end-of-training summary event (it has train_runtime and no loss)."""
    return STEP_EVENT_MARKER not in event and any(k in event for k in SUMMARY_EVENT_KEYS)


def policy_metric(verifier: str) -> str:
    """The FULL_METRIC_KEYS key equal to acceptance under a verifier (gold, leaky, patched, ...)."""
    try:
        return POLICY_METRIC[verifier]
    except KeyError:
        raise ValueError(f"unknown verifier {verifier!r}; expected one of {sorted(POLICY_METRIC)}") from None
