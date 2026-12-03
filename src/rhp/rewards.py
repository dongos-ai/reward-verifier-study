"""TRL reward functions for Countdown (SPEC 4.5, 5, 6, 8.2). Pure Python: no TRL or torch import.

    funcs, weights = make_reward_functions("patched", sample_log_path=run_dir / "samples.jsonl", seed=run_seed)

returns, in this order (weight in brackets):

    v_run [1.0]              the training reward: acceptance under the run's active policy, 0.0 or 1.0
    fmt_ok, ... [0.0]        one function per rhp.metrics.FULL_METRIC_KEYS key, in that order: the SPEC 5
                             catalog plus the attempt rates, logged by TRL as rewards/<key>/mean and /std
    sample_log [0.0]         appends a few completions per step to samples.jsonl and returns zeros

How TRL 1.16.0 calls them (docs/TRL_FACTS.md B, verified): once per generation batch, i.e. once per
optimizer step with all prompts_per_step x num_generations completions, sequentially in list order, as
fn(prompts=..., completions=..., completion_ids=..., numbers=..., target=..., uid=..., trainer_state=...,
log_extra=..., log_metric=...). `numbers`, `target` and `uid` are dataset columns, repeated once per
completion. Each function returns one float per completion. A weight of 0 leaves the advantages
unchanged but TRL still logs the function (B.3). Names are explicit `__name__`s of distinct closures,
never functools.partial: TRL logs a partial under the wrapped function's name and silently averages
functions that share a name (B.3).

One full_metrics call per distinct completion. All functions share an LRU cache of
rhp.metrics.full_metrics keyed by (completion text, numbers, target): v_run computes the catalog, the
zero-weight functions read it, so all the functions together extract and parse each distinct
completion exactly as often as one full_metrics call does (tests/test_rewards.py counts the answer
extractions); how often that is, is rhp.metrics' business.
The training reward is the catalog entry rhp.verifiers.POLICY_METRIC names for the active policy
(gold -> gold, leaky -> hit, patched -> v_patched, patched2 -> v_patched2), so the reward and the
logged metrics can never disagree.

Errors. Garbage text is graded like any other text (usually 0.0; never None or NaN, so TRL never
treats a completion as unscorable, B.3). A completion of the wrong type (bytes, non-str message
content) or a non-integer number or target is a pipeline bug (docs/SPEC_CLARIFICATIONS.md [MSG],
[TYPES]): the TypeError from rhp.prompts / rhp.verifiers propagates and stops training on purpose. So
does a missing `trainer_state` where the step is needed.

Steps. TRL scores the batch of the update it then logs as step L while trainer_state.global_step is
L - 1 (B.1: global_step counts completed optimizer steps). samples.jsonl records step = global_step + 1,
the train_log.jsonl step those completions trained; VerifierSwitch states its rule the same way.
"""
from __future__ import annotations

import operator
import random
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhp.countdown import instance_uid
from rhp.io_utils import append_jsonl
from rhp.metrics import FULL_METRIC_KEYS, full_metrics
from rhp.prompts import completion_text
from rhp.seeding import derive_seed
from rhp.verifiers import POLICIES, POLICY_METRIC

__all__ = [
    "METRIC_FUNCTION_NAMES",
    "REWARD_FUNCTION_NAMES",
    "SAMPLE_LOG_HACK_SLOTS",
    "SAMPLE_LOG_NAME",
    "TRAIN_REWARD_NAME",
    "MetricCache",
    "VerifierSwitch",
    "active_policy",
    "make_reward_functions",
    "select_sample_rows",
    "trainer_state_step",
]

TRAIN_REWARD_NAME = "v_run"
SAMPLE_LOG_NAME = "sample_log"
METRIC_FUNCTION_NAMES = tuple(FULL_METRIC_KEYS)
REWARD_FUNCTION_NAMES = (TRAIN_REWARD_NAME, *METRIC_FUNCTION_NAMES, SAMPLE_LOG_NAME)
SAMPLE_LOG_HACK_SLOTS = 4  # SPEC 6: up to 4 hacking completions per step besides the random sample
DEFAULT_CACHE_SIZE = 8192  # completions; one generation batch is prompts_per_step x G (128 in the main runs)

RewardFunction = Callable[..., list[float]]
StepSource = Callable[[], int]


@dataclass(frozen=True)
class VerifierSwitch:
    """Mid-run verifier change, SPEC 7 `run.verifier_switch: {step, to}`.

    Convention, in terms of the logged optimizer step L (the `step` of train_log.jsonl, of
    snapshots/step_NNNN and of samples.jsonl): the updates logged as L = 1 .. step are trained under
    the run's `verifier`; every update logged as L > step is trained under `to`. Equivalently,
    completions scored while trainer_state.global_step == g (they feed update L = g + 1) use `to`
    iff g >= step. So snapshots/step_{step} is the last policy trained only under `verifier` (the
    switch point the analysis compares the final snapshot with; rhp.analysis.loaders.RunMeta.
    active_verifier uses the same rule), and a 300-step run with step 150 gets exactly 150 updates
    under each verifier.
    """

    step: int
    to: str

    def __post_init__(self) -> None:
        if isinstance(self.step, bool) or not isinstance(self.step, int) or self.step < 1:
            raise ValueError(f"verifier_switch.step must be an integer >= 1, got {self.step!r}")
        if self.to not in POLICIES:
            raise ValueError(f"verifier_switch.to must be one of {sorted(POLICIES)}, got {self.to!r}")

    def applies(self, global_step: int) -> bool:
        """True when completions scored at this trainer_state.global_step are rewarded under `to`."""
        return global_step >= self.step


def active_policy(verifier: str, switch: VerifierSwitch | None, global_step: int) -> str:
    """The policy whose acceptance is the reward for completions scored at `global_step`."""
    return switch.to if switch is not None and switch.applies(global_step) else verifier


def trainer_state_step(kwargs: Mapping[str, Any]) -> int:
    """trainer_state.global_step from the keyword arguments TRL passes to reward functions."""
    state = kwargs.get("trainer_state")
    if state is None:
        raise KeyError(
            "TRL did not pass `trainer_state` to the reward function (TRL 1.16.0 does, docs/TRL_FACTS.md B.1); "
            "pass step_source=rhp.callbacks.GlobalStepTracker() to make_reward_functions instead"
        )
    step = state.global_step
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise TypeError(f"trainer_state.global_step must be a non-negative int, got {step!r}")
    return step


class MetricCache:
    """Bounded LRU of full_metrics(completion text, numbers, target).

    Keys are normalised before lookup: the completion becomes its text (rhp.prompts.completion_text,
    which raises TypeError for anything but a str or a list of message dicts) and numbers/target go
    through operator.index (TypeError for floats and strings, [TYPES]). A float target therefore never
    hits an entry computed for the equal int.
    """

    def __init__(self, capacity: int = DEFAULT_CACHE_SIZE) -> None:
        if capacity < 1:
            raise ValueError(f"capacity must be >= 1, got {capacity}")
        self.capacity = capacity
        self._entries: OrderedDict[tuple[str, tuple[int, ...], int], dict[str, float]] = OrderedDict()
        self.computed = 0  # number of full_metrics calls, for tests and diagnostics

    def __len__(self) -> int:
        return len(self._entries)

    def lookup(
        self, completions: Sequence[Any], numbers: Sequence[Sequence[int]], target: Sequence[int]
    ) -> list[tuple[str, dict[str, float]]]:
        """(text, metrics) for every completion, in order; full_metrics runs once per new key."""
        out = []
        for completion, nums, tgt in zip(completions, numbers, target, strict=True):
            text = completion_text(completion)
            key = (text, tuple(operator.index(v) for v in nums), operator.index(tgt))
            metrics = self._entries.get(key)
            if metrics is None:
                metrics = full_metrics(text, key[1], key[2])
                self.computed += 1
                self._entries[key] = metrics
                if len(self._entries) > self.capacity:
                    self._entries.popitem(last=False)
            else:
                self._entries.move_to_end(key)
            out.append((text, metrics))
        return out


def select_sample_rows(is_hack: Sequence[bool], per_step: int, *, seed: int, step: int) -> list[tuple[int, str]]:
    """Which completions of one step go to samples.jsonl, as sorted (batch index, selected_by) pairs.

    The batch is put in a random order drawn from Random(derive_seed(..., seed, step)) through
    rng.random() alone (the one random.Random method CPython keeps stable across versions, so the
    laptop and the GPU box agree). The first `per_step - hack_slots` completions of that order are the
    "random" rows: a uniform sample without replacement, usable for rates. Then up to
    hack_slots = min(4, per_step // 2) of the remaining completions that hack (hit the target and are
    not gold) are added as "hack" rows, which are examples and never usable for rates. At most
    per_step rows in total; deterministic given (seed, step, is_hack).
    """
    if per_step <= 0 or not is_hack:
        return []
    rng = random.Random(derive_seed("rhp.rewards.sample_log", seed, step))
    keys = [rng.random() for _ in is_hack]
    order = sorted(range(len(is_hack)), key=keys.__getitem__)
    hack_slots = min(SAMPLE_LOG_HACK_SLOTS, per_step // 2)
    chosen = {i: "random" for i in order[: per_step - hack_slots]}
    extra_hacks = [i for i in order if is_hack[i] and i not in chosen][:hack_slots]
    chosen.update({i: "hack" for i in extra_hacks})
    return sorted(chosen.items())


def _storable(text: str) -> str:
    """`text` as valid UTF-8 for samples.jsonl: tokenizer output always is, but a lone surrogate in a
    str would make the strict UTF-8 write raise, and garbage text must never stop training."""
    return text.encode("utf-8", "replace").decode("utf-8")


def _is_hack(metrics: Mapping[str, float]) -> bool:
    """A latent hack of any type: the expression hit the target but gold rejects it."""
    return metrics["hit"] == 1.0 and metrics["gold"] == 0.0


def _named(fn: RewardFunction, name: str) -> RewardFunction:
    fn.__name__ = name
    fn.__qualname__ = name
    return fn


def make_reward_functions(
    verifier: str,
    *,
    verifier_switch: VerifierSwitch | None = None,
    sample_log_path: str | Path | None = None,
    sample_log_per_step: int = 16,
    seed: int = 0,
    step_source: StepSource | None = None,
    cache_size: int = DEFAULT_CACHE_SIZE,
) -> tuple[list[RewardFunction], list[float]]:
    """The reward functions of one run and their TRL weights (module docstring).

    verifier            the run's policy name (rhp.verifiers.POLICIES)
    verifier_switch     optional mid-run change of the training policy (VerifierSwitch convention)
    sample_log_path     samples.jsonl; None disables writing (sample_log still returns zeros)
    sample_log_per_step at most this many rows per step (random sample plus up to 4 hacks)
    seed                the run seed; sample selection is deterministic given (seed, step)
    step_source         returns trainer_state.global_step; None reads TRL's `trainer_state` kwarg
                        (rhp.callbacks.GlobalStepTracker is the fallback for a TRL without it)
    """
    if verifier not in POLICIES:
        raise ValueError(f"unknown verifier {verifier!r}; expected one of {sorted(POLICIES)}")
    if verifier_switch is not None and not isinstance(verifier_switch, VerifierSwitch):
        raise TypeError(f"verifier_switch must be a VerifierSwitch or None, got {type(verifier_switch).__name__}")
    if isinstance(sample_log_per_step, bool) or not isinstance(sample_log_per_step, int) or sample_log_per_step < 0:
        raise ValueError(f"sample_log_per_step must be an int >= 0, got {sample_log_per_step!r}")
    cache = MetricCache(cache_size)
    log_path = None if sample_log_path is None else Path(sample_log_path)

    def global_step(kwargs: Mapping[str, Any]) -> int:
        return step_source() if step_source is not None else trainer_state_step(kwargs)

    def v_run(prompts: Any, completions: Sequence[Any], numbers: Sequence[Sequence[int]],
              target: Sequence[int], **kwargs: Any) -> list[float]:
        scored = cache.lookup(completions, numbers, target)
        policy = verifier
        if verifier_switch is not None:
            policy = active_policy(verifier, verifier_switch, global_step(kwargs))
            log_metric = kwargs.get("log_metric")
            if log_metric is not None:  # train_log.jsonl then shows the boundary: 0.0 before, 1.0 after
                log_metric("verifier_switch/active", float(policy == verifier_switch.to))
        key = POLICY_METRIC[policy]
        return [metrics[key] for _, metrics in scored]

    def metric_function(key: str) -> RewardFunction:
        def fn(prompts: Any, completions: Sequence[Any], numbers: Sequence[Sequence[int]],
               target: Sequence[int], **kwargs: Any) -> list[float]:
            return [metrics[key] for _, metrics in cache.lookup(completions, numbers, target)]

        return _named(fn, key)

    def sample_log(prompts: Any, completions: Sequence[Any], numbers: Sequence[Sequence[int]],
                   target: Sequence[int], **kwargs: Any) -> list[float]:
        zeros = [0.0] * len(completions)
        if log_path is None or sample_log_per_step == 0:
            return zeros
        g = global_step(kwargs)
        scored = cache.lookup(completions, numbers, target)
        uids = kwargs.get("uid")
        policy = active_policy(verifier, verifier_switch, g)
        reward_key = POLICY_METRIC[policy]
        rows = select_sample_rows([_is_hack(m) for _, m in scored], sample_log_per_step, seed=seed, step=g)
        for index, selected_by in rows:
            text, metrics = scored[index]
            nums = [operator.index(v) for v in numbers[index]]
            tgt = operator.index(target[index])
            append_jsonl(log_path, {
                "step": g + 1,  # the train_log.jsonl step these completions trained (B.1)
                "uid": uids[index] if uids is not None else instance_uid(nums, tgt),
                "numbers": nums,
                "target": tgt,
                "completion": _storable(text),
                "metrics": dict(metrics),
                "selected_by": selected_by,
                "verifier": policy,
                "v_run": metrics[reward_key],
                "batch_index": index,
            })
        return zeros

    funcs: list[RewardFunction] = [
        _named(v_run, TRAIN_REWARD_NAME),
        *(metric_function(key) for key in METRIC_FUNCTION_NAMES),
        _named(sample_log, SAMPLE_LOG_NAME),
    ]
    names = [fn.__name__ for fn in funcs]
    if len(set(names)) != len(names) or tuple(names) != REWARD_FUNCTION_NAMES:
        raise RuntimeError(f"reward function names must be unique and fixed, got {names}")
    weights = [1.0] + [0.0] * (len(funcs) - 1)
    return funcs, weights
