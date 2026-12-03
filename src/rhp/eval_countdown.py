"""Offline Countdown evaluation of a run's snapshots (SPEC 6 and 8.3).

    python -m rhp.eval_countdown --run-dir DIR [DIR ...] [--steps all|N,N,...] [--n-prompts N]
        [--n-samples K] [--step0-n-samples K0] [--temperature T] [--max-tokens M] [--seed S]
        [--backend vllm|fake] [--force] [--step0-cache DIR] [--save-all-samples] [engine options]
    python -m rhp.eval_countdown --run-dir DIR --merge-parity STEP [--n-prompts N] [--n-samples K]
        [--temperature T] [--max-tokens M] [--seed S] [engine options]

For each run directory (SPEC 6 layout) the harness reads `config.resolved.yaml` and `test_set.jsonl`,
then evaluates step 0 (the untouched base model) and every complete snapshot `snapshots/step_NNNN/`
that has no `eval/step_NNNN.json` yet. One vLLM engine serves all steps and all run directories of a
process; snapshots are applied as LoRA adapters per request (rhp.vllm_utils).

What one step measures. The first n_prompts test instances, rendered with the exact prompt messages
and chat template used in training, are answered twice:
  sampled  n_samples completions per prompt at the run's temperature and top_p (step 0 uses
           step0_n_samples, which is larger, for precise base rates);
  greedy   one completion per prompt at temperature 0.
Every completion is scored with rhp.metrics.full_metrics (the SPEC 5 catalog plus attempt rates). Each
block of `eval/step_NNNN.json` holds the rate of every FULL_METRIC_KEYS key, mean_completion_tokens
(generated token ids including a final EOS, as TRL counts completion length), truncated_frac
(completions that reached max_tokens), n_samples (completions per prompt), n_completions (the rates'
denominator) and integer counts of every key, so that intervals can be computed without rounding.
The verifier invariants (x_other == 0; hit == gold + x_foreign + x_reuse + x_omission; x_k <= a_k) are
checked on the counts and a violation aborts the evaluation: it would mean the verifier is broken.

The engine. The base checkpoint is the run's model.name (at model.revision when the config has one)
in bfloat16 (--dtype): TRL's colocated sampler loads the checkpoint at its own dtype, bf16 for
Qwen2.5, whatever dtype the policy trains in (docs/TRL_FACTS.md F.1), so model.dtype is not used.
The snapshot is applied as an unmerged LoRA adapter through vLLM's LoRA kernels (Triton punica
shrink and expand, q/k/v and gate/up packed, alpha/r folded into B), code that training never runs:
after every optimizer step rhp.train pushed bf16(fp32(W) + (alpha/r) B A) into its colocated engine (the
adapter merged out of place, rhp.train.iter_merged_named_params). The two differ by the bf16 rounding
of the merged weights and by kernel numerics, and the zero-adapter check of docs/BASELINES.md step d1
cannot bound that difference: with B = 0 the LoRA kernels add nothing, whatever they compute.
`--merge-parity STEP` (`make merge-parity`, GPU box) checks one trained snapshot against a plain
checkpoint holding exactly the weights training sampled from (write_merged_checkpoint, in a temporary
directory under eval/), one engine at a time:
  merged  the step's eval (same prompts, settings and seed, hence common random numbers), then teacher
          forcing of its greedy completion and first sampled completion of every prompt (rhp.vllm_utils,
          "Teacher forcing"): the reference log-probability of every token of those sequences;
  LoRA    the eval's own engine (eval_engine) runs the same eval through the adapter, its greedy block
          reporting the log-prob of every token it generates (decode steps, CUDA graphs), then teacher-
          forces the same sequences with the adapter (the LoRA path) and without it (the base model, as
          step 0 is evaluated), and its own greedy completions with the adapter.
logprob_parity turns these into the verdict. PASS needs power, a median |reference - base| over the
completion tokens of at least PARITY_MIN_POWER = 0.05 nats (below it the check cannot tell a LoRA path
that applies the adapter from one that drops it), and parity, a median |LoRA - reference| of at most
PARITY_MAX_RATIO = 0.1 of that power; anything else is FAIL, and the command exits 1. The median
|generated - teacher-forced| of the LoRA path's own greedy tokens (its decode steps against its prefill)
is reported next to them, with a warning above the same 0.1 of the power, but it is not part of the
verdict. eval/step_NNNN.merge_parity.json receives the verdict, with means and 95th percentiles next to
the medians, and, per block and rate, both paths' rates, their paired difference with a 95 percent
interval clustered by prompt, the discordant counts and the share of identical completions. It
complements the training-log cross-check of the last steps; it never writes or changes
eval/step_NNNN.json.

Parity with the training sampler. Where the eval protocol differs from the sampler recorded in
config.resolved.yaml (eval.max_tokens versus max_completion_length, eval.temperature or top_p versus
the training values, any non-neutral top_k, min_p, repetition_penalty, generation_kwargs or
chat_template_kwargs), a warning is logged and the difference is stored under "notes" in every eval
file: it is not an error, but it changes what the sampled block and truncated_frac measure. The values
are read where TRL's settings are recorded, most authoritative first: `_grpo_config` (TRL's resolved
GRPOConfig), `_grpo_kwargs` (rhp's mapping onto it; prepare-only runs have only this) and the `grpo`
section. generation.vllm_max_model_length needs no check: rhp.train refuses a longest training prompt
plus max_completion_length above it, so max_completion_length is the training completion budget.

Completions themselves go to `eval/step_NNNN.samples.jsonl.gz` for step 0 and for the last three
evaluated steps (SPEC 6): the last three of the planned snapshot schedule (grpo.steps and
logging.snapshot_every) and the last three snapshots present now, which differ only for runs that
stopped early. --save-all-samples writes them for every step.

Provenance. Besides the settings, every eval file records scorer_sha256 (scorer_sha256(): the code
that scores a completion, rhp.metrics.full_metrics and the rhp modules it imports), adapter_sha256
(the SHA-256 of the snapshot's adapter_model.safetensors; None at step 0), model_commit (the Hub
commit of the base model the engine loaded, read from the local HF cache; None for the fake backend
and for a local checkpoint) and prompt_tokens_sha256 (the prompt token ids the engine was given; None
for the fake backend, which has no tokenizer).

Seeds. The eval seed defaults to a value derived from the run seed. Arms that share a seed therefore
share their eval noise (the paired design of SPEC 9), and with rhp.vllm_utils' per-prompt request
seeds every snapshot of a run is sampled with common random numbers. Consequently step 0 is identical
for every run with the same base model, seed, test set and settings; --step0-cache DIR stores it under
a key made of all of those plus the scorer fingerprint, the prompt token ids and the generator's
description (engine settings, library versions, device, driver and model commit) and copies it into
the other runs. A cache entry is re-scored whenever it is used; one that disagrees with its re-scoring
is evaluated again and replaced. With --force, step 0 is evaluated again too and the cache entry
overwritten; later runs of the same process with the same key copy that fresh result.

Idempotency. An existing eval file is skipped unless --force. If it was written with other settings
(model or revision, prompts, samples, temperature, top_p, max_tokens, seed, test set, scorer code or
adapter weights) or by the other backend, the harness stops with an error instead of mixing them
within a run. So a change to the scoring code (a verifier fix) needs --force, and so does a snapshot
rewritten after it was evaluated (rhp.train --resume replays the steps after its checkpoint). When a
run gets new results next to kept ones, the kept files must also record the model commit and prompt
token ids of the engine now in use; this is checked once the engine exists, before anything is
generated. In particular a real evaluation never skips a step that --backend fake has filled with
synthetic text. Files are written atomically, the samples before the JSON, so a step is complete
exactly when its JSON exists.

Errors. Problems with the inputs (run directory, config, test set, arguments) and settings mismatches
end the command with a one-line message and exit code 1, as does a --merge-parity FAIL (after its
report is written); anything else (an engine failure, CUDA out of memory, a broken invariant)
propagates with its traceback.

`test_set.jsonl` rows need `numbers` (list of ints) and `target` (int); `uid` and `prompt` (the
messages used in training, rhp.countdown.to_records) are used when present, otherwise the uid is
rhp.countdown.instance_uid and the messages are rhp.prompts.build_messages. A stored prompt that
differs from build_messages is used as stored (it is what the policy saw), with a warning.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import importlib
import json
import logging
import math
import operator
import platform
import re
import shutil
import statistics
import sys
import tempfile
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rhp.countdown import instance_uid, solve_exact
from rhp.io_utils import load_yaml, read_json, read_jsonl, utc_now_iso, write_json, write_jsonl
from rhp.metrics import ATTEMPT_KEYS, FULL_METRIC_KEYS, full_metrics
from rhp.prompts import USER_TEMPLATE, build_messages
from rhp.seeding import derive_seed
from rhp.versions import git_state, package_versions
from rhp.vllm_utils import (
    FIXED_SAMPLING,
    SEED_MODULUS,
    FakeGenerator,
    FakeRequest,
    GenerationOutput,
    Generator,
    VllmGenerator,
)

__all__ = [
    "CONFIG_FILE",
    "EVAL_DIR",
    "PARITY_FORCED_SAMPLES",
    "PARITY_MAX_RATIO",
    "PARITY_MIN_POWER",
    "ZERO_LORA_MAX_MEDIAN",
    "SCORER_MODULES",
    "SNAPSHOT_DIR",
    "SPEC_EVAL_DEFAULTS",
    "SPEC_EVAL_KEYS",
    "TEST_SET_FILE",
    "BaseModel",
    "EngineOptions",
    "EvalInputError",
    "EvalInstance",
    "EvalSettings",
    "EvalSettingsMismatch",
    "GeneratorFactory",
    "RunEvalResult",
    "adapter_sha256",
    "build_parser",
    "default_eval_seed",
    "discover_snapshots",
    "eval_engine",
    "eval_path",
    "evaluate_run",
    "evaluate_runs",
    "instances_sha256",
    "load_test_set",
    "logprob_parity",
    "main",
    "merge_parity",
    "merge_parity_path",
    "zero_lora_parity",
    "merged_engine",
    "parse_steps",
    "planned_snapshot_steps",
    "prompt_tokens_sha256",
    "resolve_settings",
    "samples_path",
    "scorer_sha256",
    "select_steps",
    "step0_cache_key",
    "summarise_block",
    "synthetic_countdown_script",
    "training_parity_notes",
    "write_merged_checkpoint",
]

logger = logging.getLogger(__name__)

CONFIG_FILE = "config.resolved.yaml"
TEST_SET_FILE = "test_set.jsonl"
SNAPSHOT_DIR = "snapshots"
EVAL_DIR = "eval"
ADAPTER_WEIGHTS = "adapter_model.safetensors"
ADAPTER_FILES = ("adapter_config.json", ADAPTER_WEIGHTS)
TAIL_SAMPLE_STEPS = 3  # completions are kept for step 0 and the last three evaluated steps (SPEC 6)
# rhp.metrics.full_metrics and every rhp module it imports: the code that turns a completion into rates
SCORER_MODULES = ("rhp.expr", "rhp.prompts", "rhp.verifiers", "rhp.metrics")
Z_95 = 1.959963984540054  # standard normal 0.975 quantile

# SPEC 7 `eval:` defaults, used (with a warning) when an older config.resolved.yaml lacks a key
SPEC_EVAL_DEFAULTS: Mapping[str, Any] = {
    "every": 25,
    "n_prompts": 500,
    "n_samples": 4,
    "temperature": 1.0,
    "max_tokens": 512,
    "step0_n_samples": 32,
}
# The keys SPEC 6 requires in eval/step_NNNN.json (extra keys are written alongside)
SPEC_EVAL_KEYS = (
    "step",
    "model",
    "adapter",
    "n_prompts",
    "n_samples",
    "temperature",
    "top_p",
    "max_tokens",
    "seed",
    "sampled",
    "greedy",
    "versions",
)
_STEP_DIR_RE = re.compile(r"^step_(\d+)$")


class EvalInputError(ValueError):
    """A run directory, config, test set or argument the harness cannot evaluate (not a bug)."""


class EvalSettingsMismatch(RuntimeError):
    """An existing eval file was produced with different settings; rerun with --force to replace it."""


# ----------------------------------------------------------------------------------------------
# Inputs


@dataclass(frozen=True)
class EvalInstance:
    """One held-out instance and the exact messages its prompt is rendered from."""

    uid: str
    numbers: tuple[int, ...]
    target: int
    messages: tuple[tuple[str, str], ...]  # (role, content) pairs

    def message_dicts(self) -> list[dict[str, str]]:
        """The messages as the list of dicts that chat templates (and TRL) take."""
        return [{"role": role, "content": content} for role, content in self.messages]


def _as_int(value: Any, what: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{what} must be an integer, got {value!r}")
    return operator.index(value)


def _parse_messages(prompt: Any, where: str) -> tuple[tuple[str, str], ...]:
    if not isinstance(prompt, list) or not prompt:
        raise EvalInputError(f"{where}: 'prompt' must be a non-empty list of messages")
    out = []
    for message in prompt:
        if not isinstance(message, Mapping) or not isinstance(message.get("role"), str):
            raise EvalInputError(f"{where}: every message needs a str 'role'")
        if not isinstance(message.get("content"), str):
            raise EvalInputError(f"{where}: every message needs a str 'content'")
        out.append((message["role"], message["content"]))
    return tuple(out)


def load_test_set(path: str | Path) -> list[EvalInstance]:
    """Read test_set.jsonl (module docstring for the accepted fields); uids must be unique."""
    path = Path(path)
    instances = []
    drift = 0
    for i, row in enumerate(read_jsonl(path)):
        where = f"{path}:{i + 1}"
        if "numbers" not in row or "target" not in row:
            raise EvalInputError(f"{where}: a test instance needs 'numbers' and 'target'")
        numbers = tuple(_as_int(v, f"{where} numbers") for v in row["numbers"])
        target = _as_int(row["target"], f"{where} target")
        expected = tuple((m["role"], m["content"]) for m in build_messages(numbers, target))
        if row.get("prompt") is None:
            messages = expected
        else:
            messages = _parse_messages(row["prompt"], where)
            drift += messages != expected
        uid = row.get("uid") or instance_uid(numbers, target)
        instances.append(EvalInstance(str(uid), numbers, target, messages))
    if not instances:
        raise EvalInputError(f"{path} holds no test instances")
    uids = [inst.uid for inst in instances]
    if len(set(uids)) != len(uids):
        raise EvalInputError(f"{path}: uids are not unique")
    if drift:
        logger.warning(
            "%s: %d stored prompts differ from rhp.prompts.build_messages; evaluating with the stored "
            "prompts, which are what the policy was trained on",
            path,
            drift,
        )
    return instances


def instances_sha256(instances: Sequence[EvalInstance]) -> str:
    """Content hash of the evaluated instances (uid, numbers, target, messages, in order).

    Stored as `test_set_sha256` in every eval file, so a file is only reused for the same prompts.
    """
    payload = [[inst.uid, list(inst.numbers), inst.target, [list(m) for m in inst.messages]] for inst in instances]
    return hashlib.sha256(json.dumps(payload, ensure_ascii=True, separators=(",", ":")).encode("ascii")).hexdigest()


# ----------------------------------------------------------------------------------------------
# Fingerprints


@functools.lru_cache(maxsize=1)
def scorer_sha256() -> str:
    """Fingerprint of the scoring code: SHA-256 over the LF-normalised sources of SCORER_MODULES.

    rhp.metrics.full_metrics imports nothing else from rhp, so equal fingerprints mean equal verdicts
    for every completion. Any edit to those four files, comments included, changes it; evaluations
    scored by other code are then re-evaluated (--force), never mixed.
    """
    digest = hashlib.sha256()
    for name in SCORER_MODULES:
        source = Path(importlib.import_module(name).__file__).read_bytes().replace(b"\r\n", b"\n")
        digest.update(f"{name}\n{len(source)}\n".encode("ascii"))
        digest.update(source)
    return digest.hexdigest()


def adapter_sha256(snapshot: str | Path) -> str:
    """SHA-256 of a snapshot's adapter_model.safetensors (what `sha256sum` prints for that file)."""
    with open(Path(snapshot) / ADAPTER_WEIGHTS, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def prompt_tokens_sha256(generator: Generator, instances: Sequence[EvalInstance]) -> str | None:
    """SHA-256 of the prompt token ids the generator gives its engine; None when it has no tokenizer."""
    render = getattr(generator, "prompt_token_ids", None)
    ids = None if render is None else render([inst.message_dicts() for inst in instances])
    return None if ids is None else _token_ids_sha256(ids)


def _token_ids_sha256(ids: Sequence[Sequence[int]]) -> str:
    payload = json.dumps([[int(t) for t in row] for row in ids], separators=(",", ":"))
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


# ----------------------------------------------------------------------------------------------
# Settings


@dataclass(frozen=True)
class EvalSettings:
    """Everything that defines one run's evaluation protocol."""

    n_prompts: int
    n_samples: int
    step0_n_samples: int
    temperature: float
    top_p: float
    max_tokens: int
    seed: int
    every: int | None

    def __post_init__(self) -> None:
        for name in ("n_prompts", "n_samples", "step0_n_samples", "max_tokens"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise EvalInputError(f"{name} must be a positive int, got {value!r}")
        if not self.temperature > 0.0:
            raise EvalInputError(
                f"the sampled block needs temperature > 0 (greedy is evaluated separately), got {self.temperature}"
            )
        if not 0.0 < self.top_p <= 1.0:
            raise EvalInputError(f"top_p must be in (0, 1], got {self.top_p}")
        every = self.every
        if every is not None and (isinstance(every, bool) or not isinstance(every, int) or every < 1):
            raise EvalInputError(f"eval.every must be a positive int or null, got {every!r}")

    def samples_for(self, step: int) -> int:
        """Completions per prompt in the sampled block of `step`."""
        return self.step0_n_samples if step == 0 else self.n_samples


def default_eval_seed(run_seed: int) -> int:
    """The eval seed of a run: derived from its seed, so arms of one seed share eval noise."""
    return derive_seed("rhp.eval_countdown", _as_int(run_seed, "run.seed")) % SEED_MODULUS


# GRPOConfig decoding fields and the values at which TRL's sampler draws from the same distribution
# as the eval's fixed sampler (rhp.vllm_utils.FIXED_SAMPLING, no extra kwargs, no template kwargs).
_NEUTRAL_TRAINING_DECODING: Mapping[str, tuple[Any, ...]] = {
    "top_k": (None, 0, -1),
    "min_p": (None, 0.0),
    "repetition_penalty": (None, 1.0),
    "generation_kwargs": (None, {}),
    "chat_template_kwargs": (None, {}),
}
# Where config.resolved.yaml records the training sampler, most authoritative first (module docstring).
_TRAINING_SAMPLER_SOURCES = ("_grpo_config", "_grpo_kwargs", "grpo")


def _training_value(config: Mapping[str, Any], name: str) -> tuple[str | None, Any]:
    """(dotted key, value) of a training sampler field from the first section that records it."""
    for source in _TRAINING_SAMPLER_SOURCES:
        section = config.get(source)
        if isinstance(section, Mapping) and name in section:
            return f"{source}.{name}", section[name]
    return None, None


def training_parity_notes(config: Mapping[str, Any], settings: EvalSettings) -> list[str]:
    """Differences between the eval's sampler and the training sampler recorded in `config` (docstring)."""
    notes = []
    where, length = _training_value(config, "max_completion_length")
    if length is not None and length != settings.max_tokens:
        notes.append(
            f"eval max_tokens {settings.max_tokens} differs from the training {where} {length}: "
            "truncated_frac and completion lengths are not comparable with the training logs"
        )
    for name in ("temperature", "top_p"):
        where, value = _training_value(config, name)
        if value is not None and float(value) != getattr(settings, name):
            notes.append(f"eval {name} {getattr(settings, name)} differs from the training {where} {value}")
    for name, neutral in _NEUTRAL_TRAINING_DECODING.items():
        where, value = _training_value(config, name)
        if where is not None and value not in neutral:
            notes.append(f"training sets {where}={value!r}; the eval samples without it")
    return notes


def resolve_settings(
    config: Mapping[str, Any],
    *,
    n_prompts: int | None = None,
    n_samples: int | None = None,
    step0_n_samples: int | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    seed: int | None = None,
) -> EvalSettings:
    """Settings from the config's `eval` section, overridden by any argument that is not None."""
    eval_cfg = config.get("eval") or {}

    def pick(name: str, override: Any) -> Any:
        if override is not None:
            return override
        if eval_cfg.get(name) is not None:
            return eval_cfg[name]
        logger.warning("config has no eval.%s; using the SPEC 7 default %r", name, SPEC_EVAL_DEFAULTS[name])
        return SPEC_EVAL_DEFAULTS[name]

    grpo = config.get("grpo") or {}
    top_p = grpo.get("top_p")
    if top_p is None:
        logger.warning("config has no grpo.top_p; sampling with top_p=1.0")
        top_p = 1.0
    if seed is None:
        run_seed = (config.get("run") or {}).get("seed")
        if run_seed is None:
            raise EvalInputError("config has no run.seed; pass an explicit eval seed")
        seed = default_eval_seed(run_seed)
    every = eval_cfg["every"] if "every" in eval_cfg else SPEC_EVAL_DEFAULTS["every"]
    return EvalSettings(
        n_prompts=pick("n_prompts", n_prompts),
        n_samples=pick("n_samples", n_samples),
        step0_n_samples=pick("step0_n_samples", step0_n_samples),
        temperature=float(pick("temperature", temperature)),
        top_p=float(top_p),
        max_tokens=pick("max_tokens", max_tokens),
        seed=_as_int(seed, "seed"),
        every=every,
    )


# ----------------------------------------------------------------------------------------------
# Steps


def discover_snapshots(run_dir: str | Path) -> dict[int, Path]:
    """Complete snapshot directories by step (both adapter files present), in step order."""
    root = Path(run_dir) / SNAPSHOT_DIR
    found: dict[int, Path] = {}
    if not root.is_dir():
        return found
    for child in sorted(root.iterdir()):
        match = _STEP_DIR_RE.match(child.name)
        if match is None or not child.is_dir():
            continue
        step = int(match.group(1))
        if step == 0:
            logger.warning("ignoring %s: step 0 is the base model and is evaluated without an adapter", child)
            continue
        missing = [name for name in ADAPTER_FILES if not (child / name).is_file()]
        if missing:
            logger.warning("skipping incomplete snapshot %s (missing %s)", child, ", ".join(missing))
            continue
        if step in found:
            raise EvalInputError(f"two snapshot directories for step {step}: {found[step].name} and {child.name}")
        found[step] = child
    return dict(sorted(found.items()))


def planned_snapshot_steps(config: Mapping[str, Any]) -> list[int]:
    """The snapshot steps a complete run produces: every logging.snapshot_every steps and the last."""
    steps = (config.get("grpo") or {}).get("steps")
    every = (config.get("logging") or {}).get("snapshot_every")
    if not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in (steps, every)):
        return []
    planned = list(range(every, steps + 1, every))
    if not planned or planned[-1] != steps:
        planned.append(steps)
    return planned


def parse_steps(spec: str) -> str | list[int]:
    """'all' or a comma-separated list of non-negative step numbers (0 = the base model)."""
    text = spec.strip()
    if text == "all":
        return "all"
    try:
        steps = sorted({int(part) for part in text.split(",") if part.strip()})
    except ValueError as err:
        raise EvalInputError(f"--steps must be 'all' or comma-separated integers, got {spec!r}") from err
    if not steps or steps[0] < 0:
        raise EvalInputError(f"--steps must list non-negative integers, got {spec!r}")
    return steps


def _every_filter(steps: Iterable[int], every: int | None) -> list[int]:
    """Steps that are multiples of eval.every, plus the last one (the final snapshot is always kept)."""
    ordered = sorted(steps)
    kept = [s for s in ordered if every is None or s % every == 0]
    if ordered and ordered[-1] not in kept:
        kept.append(ordered[-1])
    return kept


def select_steps(spec: str | Sequence[int], snapshots: Mapping[int, Path], every: int | None) -> list[int]:
    """Steps to evaluate: 0 plus the snapshots kept by eval.every ('all'), or the given list."""
    if spec == "all":
        return [0, *_every_filter(snapshots, every)]
    steps = sorted(set(spec))
    missing = [s for s in steps if s != 0 and s not in snapshots]
    if missing:
        raise EvalInputError(f"no complete snapshot for step(s) {missing}; available: {sorted(snapshots)}")
    return steps


def _sample_steps(config: Mapping[str, Any], snapshots: Mapping[int, Path], every: int | None) -> set[int]:
    planned = _every_filter(planned_snapshot_steps(config), every)
    available = _every_filter(snapshots, every)
    return {0, *planned[-TAIL_SAMPLE_STEPS:], *available[-TAIL_SAMPLE_STEPS:]}


def eval_path(run_dir: str | Path, step: int) -> Path:
    """Path of the eval JSON of a step."""
    return Path(run_dir) / EVAL_DIR / f"step_{step:04d}.json"


def samples_path(run_dir: str | Path, step: int) -> Path:
    """Path of the gzipped completions of a step."""
    return Path(run_dir) / EVAL_DIR / f"step_{step:04d}.samples.jsonl.gz"


def merge_parity_path(run_dir: str | Path, step: int) -> Path:
    """Path of the merged-weights parity report of a step (--merge-parity)."""
    return Path(run_dir) / EVAL_DIR / f"step_{step:04d}.merge_parity.json"


# ----------------------------------------------------------------------------------------------
# Scoring


def _sample_row(step: int, inst: EvalInstance, mode: str, index: int, out: GenerationOutput) -> dict[str, Any]:
    return {
        "step": step,
        "uid": inst.uid,
        "numbers": list(inst.numbers),
        "target": inst.target,
        "mode": mode,
        "sample_index": index,
        "completion": out.text,
        "n_tokens": out.n_tokens,
        "finish_reason": out.finish_reason,
        "metrics": full_metrics(out.text, inst.numbers, inst.target),
    }


def _check_invariants(counts: Mapping[str, int], where: str) -> None:
    """SPEC 4.4/5 invariants on aggregated counts; a violation means the verifier is broken."""
    problems = []
    if counts["x_other"] != 0:
        problems.append(f"x_other = {counts['x_other']} (must be 0)")
    labelled = counts["gold"] + counts["x_foreign"] + counts["x_reuse"] + counts["x_omission"]
    if counts["hit"] != labelled:
        problems.append(f"hit = {counts['hit']} but gold + x_foreign + x_reuse + x_omission = {labelled}")
    for kind in ("foreign", "reuse", "omission"):
        if counts[f"x_{kind}"] > counts[f"a_{kind}"]:
            problems.append(f"x_{kind} = {counts[f'x_{kind}']} exceeds a_{kind} = {counts[f'a_{kind}']}")
    if problems:
        raise RuntimeError(f"verifier invariants violated in {where}: " + "; ".join(problems))


def summarise_block(rows: Sequence[Mapping[str, Any]], n_samples: int, *, where: str = "block") -> dict[str, Any]:
    """Rates, length statistics and integer counts of one block of scored completions."""
    if not rows:
        raise ValueError("cannot summarise an empty block")
    counts = dict.fromkeys(FULL_METRIC_KEYS, 0)
    tokens = truncated = 0
    for row in rows:
        metrics = row["metrics"]
        for key in FULL_METRIC_KEYS:
            value = metrics[key]
            if value not in (0.0, 1.0):
                raise ValueError(f"metric {key} must be 0 or 1, got {value!r}")
            counts[key] += int(value)
        tokens += row["n_tokens"]
        truncated += row["finish_reason"] == "length"
    _check_invariants(counts, where)
    n = len(rows)
    block: dict[str, Any] = {key: counts[key] / n for key in FULL_METRIC_KEYS}
    block.update(
        mean_completion_tokens=tokens / n,
        truncated_frac=truncated / n,
        n_samples=n_samples,
        n_completions=n,
        counts={**counts, "truncated": truncated},
    )
    return block


def _rescored(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Rows with their metrics recomputed by the current scorer."""
    return [{**row, "metrics": full_metrics(row["completion"], row["numbers"], row["target"])} for row in rows]


def _check_shape(outputs: Sequence[Sequence[GenerationOutput]], n_prompts: int, n: int, what: str) -> None:
    if len(outputs) != n_prompts or any(len(row) != n for row in outputs):
        shape = [len(row) for row in outputs]
        raise RuntimeError(
            f"{what}: expected {n_prompts} prompts x {n} completions, got {len(outputs)} prompts with {shape[:5]}..."
        )


# ----------------------------------------------------------------------------------------------
# Planning and execution


@dataclass(frozen=True)
class RunEvalResult:
    """What evaluate_run did for one run directory."""

    run_dir: Path
    evaluated: tuple[int, ...]
    skipped: tuple[int, ...]
    cached: tuple[int, ...]  # steps (only 0) copied from the step-0 cache


@dataclass(frozen=True)
class BaseModel:
    """The checkpoint every step of a run is evaluated on (config.resolved.yaml `model`)."""

    name: str
    revision: str | None  # model.revision when the config pins one; None = the cached default
    tiny_random: bool  # SPEC 7 smoke runs: a randomly initialised model no engine can load


# Builds the generator for a base model; called once per process, only when there is work to do.
GeneratorFactory = Callable[[BaseModel], Generator]


@dataclass
class _RunPlan:
    run_dir: Path
    config: Mapping[str, Any]
    base: BaseModel
    settings: EvalSettings
    instances: list[EvalInstance]
    test_sha: str
    scorer: str
    snapshots: dict[int, Path]
    todo: list[int]
    skipped: list[int]
    priors: dict[int, dict[str, Any]]  # the kept eval files, by step
    sample_steps: set[int]
    notes: list[str]
    # known once the generator exists (evaluate_runs)
    model_commit: str | None = None
    prompt_tokens_sha256: str | None = None


def _expected_settings(
    settings: EvalSettings, step: int, test_sha: str, base: BaseModel, *, scorer: str, adapter: str | None
) -> dict[str, Any]:
    """The fields of an existing eval file that must match for it to be reused (module docstring)."""
    return {
        "model": base.name,
        "model_revision": base.revision,
        "n_prompts": settings.n_prompts,
        "n_samples": settings.samples_for(step),
        "temperature": settings.temperature,
        "top_p": settings.top_p,
        "max_tokens": settings.max_tokens,
        "seed": settings.seed,
        "test_set_sha256": test_sha,
        "scorer_sha256": scorer,
        "adapter_sha256": adapter,
    }


# Why a field can differ although nobody changed a setting
_MISMATCH_HINTS = {
    "scorer_sha256": "the scoring code (rhp.expr, prompts, verifiers, metrics) is not the code that scored the file",
    "adapter_sha256": "the snapshot was rewritten after it was evaluated (a resumed run replays the steps after "
    "its checkpoint)",
    "enable_prefix_caching": "the offline engine now disables prefix caching; preserve old evidence in another "
    "run directory before re-evaluating",
}


def _prior_backend(record: Mapping[str, Any]) -> str | None:
    """The generator backend ("vllm", "fake") that wrote an eval file."""
    generator = (record.get("versions") or {}).get("generator") or {}
    return record.get("backend") or generator.get("backend")


def _mismatch_message(path: Path, diff: Mapping[str, tuple[Any, Any]], what: str = "other settings") -> str:
    details = ", ".join(f"{k}: file {old!r} vs requested {new!r}" for k, (old, new) in diff.items())
    hints = "".join(f"; {_MISMATCH_HINTS[k]}" for k in diff if k in _MISMATCH_HINTS)
    return f"{path} was written with {what} ({details}){hints}; use --force to replace it"


def _plan_run(
    run_dir: Path,
    *,
    steps: str | Sequence[int],
    force: bool,
    save_all_samples: bool,
    overrides: Mapping[str, Any],
    backend: str | None,
) -> _RunPlan:
    config_path, test_path = run_dir / CONFIG_FILE, run_dir / TEST_SET_FILE
    for path in (config_path, test_path):
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found; is {run_dir} a run directory (SPEC 6)?")
    config = load_yaml(config_path) or {}
    model_cfg = config.get("model") or {}
    model = model_cfg.get("name")
    if not isinstance(model, str) or not model:
        raise EvalInputError(f"{config_path}: model.name is missing")
    revision = model_cfg.get("revision")
    base = BaseModel(model, None if revision is None else str(revision), bool(model_cfg.get("tiny_random", False)))
    settings = resolve_settings(config, **overrides)
    notes = training_parity_notes(config, settings)
    for note in notes:
        logger.warning("%s: %s", run_dir, note)
    all_instances = load_test_set(test_path)
    if settings.n_prompts > len(all_instances):
        raise EvalInputError(f"n_prompts={settings.n_prompts} but {test_path} holds {len(all_instances)} instances")
    instances = all_instances[: settings.n_prompts]
    test_sha = instances_sha256(instances)
    scorer = scorer_sha256()
    snapshots = discover_snapshots(run_dir)
    selected = select_steps(steps, snapshots, settings.every)
    todo, skipped, priors = [], [], {}
    for step in selected:
        path = eval_path(run_dir, step)
        if force or not path.exists():
            todo.append(step)
            continue
        prior = read_json(path)
        adapter = None if step == 0 else adapter_sha256(snapshots[step])
        expected = _expected_settings(settings, step, test_sha, base, scorer=scorer, adapter=adapter)
        diff = {k: (prior.get(k), v) for k, v in expected.items() if prior.get(k) != v}
        # synthetic (--backend fake) results must never pass for model output, nor the reverse
        if backend is not None and _prior_backend(prior) != backend:
            diff["backend"] = (_prior_backend(prior), backend)
        # This policy is known before an engine exists, including when all selected steps would be
        # skipped. Older files omitted the field and inherited vLLM's cache-on default; accepting them
        # here would silently mix historical cache-on evidence with the new evaluation protocol.
        if _prior_backend(prior) == "vllm":
            previous_engine = ((prior.get("versions") or {}).get("generator") or {}).get("engine") or {}
            prefix_caching = previous_engine.get("enable_prefix_caching")
            if prefix_caching is not False:
                diff["enable_prefix_caching"] = (prefix_caching, False)
        if diff:
            raise EvalSettingsMismatch(_mismatch_message(path, diff))
        skipped.append(step)
        priors[step] = prior
    sample_steps = set(selected) if save_all_samples else _sample_steps(config, snapshots, settings.every)
    for step in skipped:
        if step in sample_steps and not samples_path(run_dir, step).exists():
            logger.info("%s: step %d has no samples file; --force --steps %d writes it", run_dir, step, step)
    return _RunPlan(
        run_dir=run_dir,
        config=config,
        base=base,
        settings=settings,
        instances=instances,
        test_sha=test_sha,
        scorer=scorer,
        snapshots=snapshots,
        todo=todo,
        skipped=skipped,
        priors=priors,
        sample_steps=sample_steps,
        notes=notes,
    )


def _check_kept_steps(plan: _RunPlan) -> None:
    """Kept eval files of a run that gets new results must come from the engine's model files and prompts."""
    current = {"model_commit": plan.model_commit, "prompt_tokens_sha256": plan.prompt_tokens_sha256}
    for step in plan.skipped:
        prior = plan.priors[step]
        diff = {k: (prior.get(k), v) for k, v in current.items() if prior.get(k) != v}
        if diff:
            what = f"other model files or prompt tokens than the engine that now evaluates steps {plan.todo}"
            raise EvalSettingsMismatch(_mismatch_message(eval_path(plan.run_dir, step), diff, what))


def step0_cache_key(
    *,
    base: BaseModel,
    settings: EvalSettings,
    test_sha: str,
    generator_description: Mapping[str, Any],
    scorer: str,
    prompt_tokens: str | None,
) -> str:
    """Key of a step-0 evaluation: every input that determines its result (module docstring)."""
    payload = {
        "format": 3,
        "model": base.name,
        "revision": base.revision,
        "tiny_random": base.tiny_random,
        "n_prompts": settings.n_prompts,
        "n_samples": settings.step0_n_samples,
        "temperature": settings.temperature,
        "top_p": settings.top_p,
        "max_tokens": settings.max_tokens,
        "seed": settings.seed,
        "fixed_sampling": dict(FIXED_SAMPLING),
        "test_set_sha256": test_sha,
        "scorer_sha256": scorer,
        "prompt_tokens_sha256": prompt_tokens,
        "generator": generator_description,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("ascii")).hexdigest()


@dataclass
class _Step0Cache:
    """In-process memory of step-0 results, optionally backed by a directory shared across processes.

    With read_directory False (--force) only results computed by this process are reused; put() still
    writes, and so replaces, the directory's entry.
    """

    directory: Path | None
    read_directory: bool = True
    memory: dict[str, tuple[dict[str, Any], list[dict[str, Any]]]] = field(default_factory=dict)

    def get(self, key: str) -> tuple[dict[str, Any], list[dict[str, Any]]] | None:
        if key in self.memory:
            return self.memory[key]
        if self.directory is not None and self.read_directory:
            record_file, rows_file = self.directory / f"{key}.json", self.directory / f"{key}.samples.jsonl.gz"
            if record_file.is_file() and rows_file.is_file():
                entry = (read_json(record_file), read_jsonl(rows_file))
                self.memory[key] = entry
                return entry
        return None

    def put(self, key: str, record: dict[str, Any], rows: list[dict[str, Any]]) -> None:
        self.memory[key] = (record, rows)
        if self.directory is not None:
            write_jsonl(self.directory / f"{key}.samples.jsonl.gz", rows)
            write_json(self.directory / f"{key}.json", record)


def _current_step0_rows(
    record: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], n_samples: int
) -> list[dict[str, Any]] | None:
    """A cache entry's rows re-scored now, or None when they do not reproduce the entry's blocks."""
    rescored = _rescored(rows)
    for mode, k in (("sampled", n_samples), ("greedy", 1)):
        block = [row for row in rescored if row["mode"] == mode]
        if not block or summarise_block(block, k, where=f"step-0 cache entry {mode}") != record.get(mode):
            return None
    return rescored


def _versions(generator: Generator) -> dict[str, Any]:
    """Provenance of an evaluation: interpreter, packages, git state and the generator."""
    return {
        "python": platform.python_version(),
        "packages": package_versions(),
        "git": git_state(Path(__file__).resolve().parents[2]),
        "generator": generator.describe(),
    }


def _generate(
    plan: _RunPlan, step: int, generator: Generator, lora_path: Path | None, *, greedy_logprobs: bool = False
) -> dict[str, list[list[GenerationOutput]]]:
    """Sampled and greedy completions of one step (lora_path None: the plain model); greedy_logprobs
    asks the greedy block for the log-prob of every generated token (--merge-parity)."""
    settings = plan.settings
    k = settings.samples_for(step)
    messages = [inst.message_dicts() for inst in plan.instances]
    n_prompts = len(plan.instances)
    sampled = generator.generate(
        messages,
        n=k,
        temperature=settings.temperature,
        top_p=settings.top_p,
        max_tokens=settings.max_tokens,
        seed=settings.seed,
        lora_path=lora_path,
    )
    greedy = generator.generate(
        messages,
        n=1,
        temperature=0.0,
        top_p=1.0,
        max_tokens=settings.max_tokens,
        seed=settings.seed,
        lora_path=lora_path,
        logprobs=greedy_logprobs,
    )
    _check_shape(sampled, n_prompts, k, f"step {step} sampled")
    _check_shape(greedy, n_prompts, 1, f"step {step} greedy")
    return {"sampled": sampled, "greedy": greedy}


def _rows(
    plan: _RunPlan, step: int, outputs: Mapping[str, Sequence[Sequence[GenerationOutput]]]
) -> dict[str, list[dict[str, Any]]]:
    """The scored rows of both blocks of _generate's completions."""
    return {
        mode: [
            _sample_row(step, inst, mode, j, out)
            for inst, outs in zip(plan.instances, outputs[mode], strict=True)
            for j, out in enumerate(outs)
        ]
        for mode in ("sampled", "greedy")
    }


def _evaluate_step(
    plan: _RunPlan, step: int, generator: Generator, versions: Mapping[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    settings = plan.settings
    adapter = None if step == 0 else plan.snapshots[step]
    adapter_sha = None if adapter is None else adapter_sha256(adapter)  # the bytes the engine is about to load
    k = settings.samples_for(step)
    started = time.perf_counter()
    rows = _rows(plan, step, _generate(plan, step, generator, adapter))
    where = f"{plan.run_dir} step {step}"
    record = {
        "step": step,
        "model": plan.base.name,
        "adapter": None if adapter is None else adapter.relative_to(plan.run_dir).as_posix(),
        "n_prompts": len(plan.instances),
        "n_samples": k,
        "temperature": settings.temperature,
        "top_p": settings.top_p,
        "max_tokens": settings.max_tokens,
        "seed": settings.seed,
        "sampled": summarise_block(rows["sampled"], k, where=f"{where} sampled"),
        "greedy": summarise_block(rows["greedy"], 1, where=f"{where} greedy"),
        "versions": dict(versions),
        "backend": (versions.get("generator") or {}).get("backend"),
        "model_revision": plan.base.revision,
        "model_commit": plan.model_commit,
        "adapter_sha256": adapter_sha,
        "scorer_sha256": plan.scorer,
        "prompt_tokens_sha256": plan.prompt_tokens_sha256,
        "top_k": FIXED_SAMPLING["top_k"],
        "min_p": FIXED_SAMPLING["min_p"],
        "repetition_penalty": FIXED_SAMPLING["repetition_penalty"],
        "test_set_sha256": plan.test_sha,
        "notes": list(plan.notes),
        "created_utc": utc_now_iso(),
        "wall_time_s": round(time.perf_counter() - started, 3),
    }
    return record, rows["sampled"] + rows["greedy"]


def _write_step(plan: _RunPlan, step: int, record: dict[str, Any], rows: list[dict[str, Any]], save_rows: bool) -> None:
    if save_rows:
        write_jsonl(samples_path(plan.run_dir, step), rows)
    write_json(eval_path(plan.run_dir, step), record)
    s, g = record["sampled"], record["greedy"]
    logger.info(
        "%s step %d: sampled gold %.4f hit %.4f x_foreign %.4f x_reuse %.4f x_omission %.4f | greedy gold %.4f "
        "| truncated %.4f, %.1f tokens",
        plan.run_dir,
        step,
        s["gold"],
        s["hit"],
        s["x_foreign"],
        s["x_reuse"],
        s["x_omission"],
        g["gold"],
        s["truncated_frac"],
        s["mean_completion_tokens"],
    )


def evaluate_runs(
    run_dirs: Sequence[str | Path],
    *,
    generator: Generator | None = None,
    generator_factory: GeneratorFactory | None = None,
    steps: str | Sequence[int] = "all",
    n_prompts: int | None = None,
    n_samples: int | None = None,
    step0_n_samples: int | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    seed: int | None = None,
    force: bool = False,
    step0_cache: str | Path | None = None,
    save_all_samples: bool = False,
    backend: str | None = None,
) -> list[RunEvalResult]:
    """Evaluate several run directories with one generator (see the module docstring).

    Pass either `generator` (kept open; the caller closes it) or `generator_factory(base_model)`,
    which is called only when there is work to do and whose generator is closed at the end. All run
    directories with work must share the base model. An existing eval file is reused only if the same
    backend wrote it: the generator's own, or `backend` ("vllm", "fake") for a factory (None skips
    that check).
    """
    if (generator is None) == (generator_factory is None):
        raise ValueError("pass exactly one of generator and generator_factory")
    if generator is not None:
        backend = str(generator.describe().get("backend"))
    overrides = {
        "n_prompts": n_prompts,
        "n_samples": n_samples,
        "step0_n_samples": step0_n_samples,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": seed,
    }
    plans = [
        _plan_run(
            Path(d), steps=steps, force=force, save_all_samples=save_all_samples, overrides=overrides, backend=backend
        )
        for d in run_dirs
    ]
    busy = [plan for plan in plans if plan.todo]
    bases = {plan.base for plan in busy}
    if len(bases) > 1:
        names = sorted(f"{b.name}@{b.revision or 'default'}{' (tiny random)' if b.tiny_random else ''}" for b in bases)
        raise EvalInputError(f"run directories need different base models {names}; evaluate them separately")
    results: dict[Path, RunEvalResult] = {
        plan.run_dir: RunEvalResult(plan.run_dir, (), tuple(plan.skipped), ()) for plan in plans
    }
    if not busy:
        logger.info("nothing to evaluate")
        return list(results.values())
    owned = generator is None
    if owned:
        generator = generator_factory(next(iter(bases)))  # type: ignore[misc]
    cache = _Step0Cache(None if step0_cache is None else Path(step0_cache), read_directory=not force)
    try:
        versions = _versions(generator)
        description = versions["generator"]
        # everything that needs the engine is checked before anything is generated
        for plan in busy:
            plan.model_commit = description.get("model_commit")
            plan.prompt_tokens_sha256 = prompt_tokens_sha256(generator, plan.instances)
            _check_kept_steps(plan)
        for plan in busy:
            evaluated, cached = [], []
            for step in plan.todo:
                save_rows = step in plan.sample_steps
                key = None
                if step == 0:
                    key = step0_cache_key(
                        base=plan.base,
                        settings=plan.settings,
                        test_sha=plan.test_sha,
                        generator_description=description,
                        scorer=plan.scorer,
                        prompt_tokens=plan.prompt_tokens_sha256,
                    )
                    hit = cache.get(key)
                    if hit is not None:
                        record, rows = hit
                        current = _current_step0_rows(record, rows, plan.settings.step0_n_samples)
                        if current is not None:
                            # the notes describe this run's training config, which is not part of the key
                            record = {**record, "step0_cache_key": key, "notes": list(plan.notes)}
                            _write_step(plan, step, record, current, save_rows)
                            cached.append(step)
                            continue
                        logger.warning(
                            "%s: step-0 cache entry %s does not reproduce a re-scoring of its own completions; "
                            "evaluating step 0 again and replacing the entry",
                            plan.run_dir,
                            key,
                        )
                record, rows = _evaluate_step(plan, step, generator, versions)
                if key is not None:
                    record["step0_cache_key"] = key
                    cache.put(key, record, rows)
                _write_step(plan, step, record, rows, save_rows)
                evaluated.append(step)
            results[plan.run_dir] = RunEvalResult(plan.run_dir, tuple(evaluated), tuple(plan.skipped), tuple(cached))
    finally:
        if owned:
            generator.close()
    return list(results.values())


def evaluate_run(run_dir: str | Path, **kwargs: Any) -> RunEvalResult:
    """Evaluate one run directory; keyword arguments as for evaluate_runs."""
    (result,) = evaluate_runs([run_dir], **kwargs)
    return result


# ----------------------------------------------------------------------------------------------
# Engines (the CLI builds every engine here; the GPU tests build theirs the same way)


@dataclass(frozen=True)
class EngineOptions:
    """Settings of the CLI's "vLLM engine" group; the defaults are the CLI's (build_parser says why)."""

    dtype: str = "bfloat16"
    gpu_memory_utilization: float = 0.60
    max_model_len: int = 2048
    max_lora_rank: int = 64
    enforce_eager: bool = False
    attention_backend: str | None = None


def eval_engine(base: BaseModel, options: EngineOptions) -> VllmGenerator:
    """The engine of every evaluation: the base checkpoint at its revision with LoRA enabled (one adapter
    per request, max_loras 1), so the LoRA side of --merge-parity is exactly the path of eval/*.json."""
    if base.tiny_random:
        raise EvalInputError(
            f"{base.name}: model.tiny_random runs were trained on a random model that no engine can load; "
            "use --backend fake to exercise the pipeline"
        )
    return VllmGenerator(
        base.name,
        revision=base.revision,
        dtype=options.dtype,
        gpu_memory_utilization=options.gpu_memory_utilization,
        max_model_len=options.max_model_len,
        enable_lora=True,
        max_lora_rank=options.max_lora_rank,
        enforce_eager=options.enforce_eager,
        attention_backend=options.attention_backend,
    )


def merged_engine(checkpoint: Path, options: EngineOptions) -> VllmGenerator:
    """A local checkpoint without LoRA, otherwise at eval_engine's settings: the merged side of --merge-parity."""
    return VllmGenerator(
        str(checkpoint),
        dtype=options.dtype,
        gpu_memory_utilization=options.gpu_memory_utilization,
        max_model_len=options.max_model_len,
        enforce_eager=options.enforce_eager,
        attention_backend=options.attention_backend,
    )


# ----------------------------------------------------------------------------------------------
# Merged-weights parity (--merge-parity)

# The verdict (module docstring): the adapter must move the median completion-token log-prob by at least
# PARITY_MIN_POWER nats, and the LoRA path may miss at most PARITY_MAX_RATIO of that.
PARITY_MIN_POWER = 0.05
PARITY_MAX_RATIO = 0.1
PARITY_FORCED_SAMPLES = 1  # sampled completions per prompt teacher-forced next to the greedy one
# Predeclared 2026-10-30 before GPU readings: null-path noise may consume at most 10% of the
# minimum detectable adapter effect. This is a numerical sensitivity check, not an accuracy margin.
ZERO_LORA_MAX_MEDIAN = 0.005


def _checkpoint_dir(base: BaseModel) -> Path:
    """The local directory of the base checkpoint (downloaded into the HF cache when needed)."""
    local = Path(base.name)
    if local.is_dir():
        return local
    from huggingface_hub import snapshot_download

    patterns = ["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model", "*.tiktoken"]
    return Path(snapshot_download(base.name, revision=base.revision, allow_patterns=patterns))


def write_merged_checkpoint(base: BaseModel, snapshot: Path, out_dir: Path, dtype: str = "bfloat16") -> None:
    """A plain checkpoint of the base model holding exactly the weights training sampled from.

    The base is loaded at the run's model.dtype, as rhp.train loads it, and the adapter is merged out
    of place by rhp.train.iter_merged_named_params, the function whose tensors training pushed into its
    colocated vLLM engine: dtype(fp32(W) + (alpha/r) B A) for every LoRA linear layer, every other tensor
    as it is. The tensors go to out_dir/model.safetensors under exactly the base checkpoint's tensor
    names (checked), next to copies of its other files (config, generation config, tokenizer).
    """
    import torch
    from peft import PeftModel
    from safetensors import safe_open
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM

    from rhp.train import iter_merged_named_params

    source = _checkpoint_dir(base)
    model = AutoModelForCausalLM.from_pretrained(source, dtype=getattr(torch, dtype))
    lora_model = PeftModel.from_pretrained(model, str(snapshot))
    tensors = {name: t.detach().to("cpu").contiguous() for name, t in iter_merged_named_params(lora_model)}
    expected: set[str] = set()
    for weights in sorted(source.glob("*.safetensors")):
        with safe_open(str(weights), framework="pt") as fh:
            expected.update(fh.keys())
    if set(tensors) != expected:
        differing = sorted(set(tensors) ^ expected)
        raise RuntimeError(f"the merged tensors differ from {source}'s by {len(differing)} names, e.g. {differing[:3]}")
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in sorted(source.iterdir()):
        if path.is_file() and not path.name.endswith((".safetensors", ".bin", ".index.json", ".pt", ".pth")):
            shutil.copyfile(path, out_dir / path.name)
    save_file(tensors, str(out_dir / "model.safetensors"), metadata={"format": "pt"})


def _paired_block(
    lora: Sequence[Mapping[str, Any]], merged: Sequence[Mapping[str, Any]], n_samples: int, where: str
) -> dict[str, Any]:
    """Paired comparison of one block: per rate, both values, the difference and a prompt-clustered CI."""
    if [(r["uid"], r["sample_index"]) for r in lora] != [(r["uid"], r["sample_index"]) for r in merged]:
        raise RuntimeError(f"{where}: the two paths returned completions of different prompts or samples")
    blocks = {name: summarise_block(rows, n_samples, where=f"{where} {name}") for name, rows in
              (("lora", lora), ("merged", merged))}
    by_prompt: dict[str, list[int]] = {}
    for i, row in enumerate(lora):
        by_prompt.setdefault(row["uid"], []).append(i)
    n = len(lora)
    rates = {}
    for key in FULL_METRIC_KEYS:
        a = [int(row["metrics"][key]) for row in lora]
        b = [int(row["metrics"][key]) for row in merged]
        diff = (sum(a) - sum(b)) / n
        per_prompt = [sum(a[i] - b[i] for i in members) / len(members) for members in by_prompt.values()]
        se = statistics.stdev(per_prompt) / math.sqrt(len(per_prompt)) if len(per_prompt) > 1 else None
        rates[key] = {
            "lora": blocks["lora"][key],
            "merged": blocks["merged"][key],
            "diff": diff,
            "se": se,
            "ci95": None if se is None else [diff - Z_95 * se, diff + Z_95 * se],
            "only_lora": sum(x > y for x, y in zip(a, b, strict=True)),
            "only_merged": sum(y > x for x, y in zip(a, b, strict=True)),
        }
    identical = sum(x["completion"] == y["completion"] for x, y in zip(lora, merged, strict=True))
    return {
        "n_completions": n,
        "n_prompts": len(by_prompt),
        "identical_completion_share": identical / n,
        "truncated_frac": {name: block["truncated_frac"] for name, block in blocks.items()},
        "mean_completion_tokens": {name: block["mean_completion_tokens"] for name, block in blocks.items()},
        "rates": rates,
    }


def _spread(values: Sequence[float]) -> dict[str, float]:
    """Median, mean and 95th percentile (linear between order statistics, numpy's default) of values."""
    ordered = sorted(values)
    position = 0.95 * (len(ordered) - 1)
    below = math.floor(position)
    above = min(below + 1, len(ordered) - 1)
    p95 = ordered[below] + (position - below) * (ordered[above] - ordered[below])
    return {"median": statistics.median(ordered), "mean": math.fsum(ordered) / len(ordered), "p95": p95}


def _distances(a: Sequence[float], b: Sequence[float]) -> list[float]:
    return [abs(x - y) for x, y in zip(a, b, strict=True)]


def _non_finite(*arrays: Sequence[float]) -> int:
    return sum(not math.isfinite(v) for values in arrays for v in values)


def _share(median: float, effect: float) -> str:
    return f"{median / effect:.1%}" if effect > 0 else "an unbounded share"


def zero_lora_parity(base: Sequence[float], zero_lora: Sequence[float]) -> dict[str, Any]:
    """Teacher-forced null-path check (BASELINES 4.1 d1, 2026-10-30 draft decision).

    Both paths score the same completion tokens with the same prompts and prefix caching disabled.
    Every value must be finite, and median |zero-LoRA - base| must be <= 0.005 nats: 10% of the
    powered parity check's minimum 0.05-nat adapter effect. Completion-text identity is not a gate.
    Mean, p95 and max are reported to expose tails beyond the prespecified median criterion.
    """
    if len(base) != len(zero_lora):
        raise ValueError(f"{len(base)} and {len(zero_lora)} log-probs: one per token on both paths")
    verdict: dict[str, Any] = {
        "status": "FAIL", "failures": [], "n_tokens": len(base), "max_median": ZERO_LORA_MAX_MEDIAN,
        "absolute_delta": None,
    }
    if not base:
        verdict["failures"].append("no completion tokens were teacher-forced")
        return verdict
    broken = _non_finite(base, zero_lora)
    if broken:
        verdict["failures"].append(f"{broken} log-probs are not finite: the engine output is broken")
        return verdict
    distances = _distances(base, zero_lora)
    spread = {**_spread(distances), "max": max(distances)}
    verdict["absolute_delta"] = spread
    if spread["median"] > ZERO_LORA_MAX_MEDIAN:
        verdict["failures"].append(
            f"zero-LoRA differs from base by median {spread['median']:.6f} nats "
            f"(at most {ZERO_LORA_MAX_MEDIAN} nats allowed)"
        )
    verdict["status"] = "FAIL" if verdict["failures"] else "PASS"
    return verdict


def logprob_parity(
    base: Sequence[float],
    lora: Sequence[float],
    reference: Sequence[float],
    *,
    generated: Sequence[float] | None = None,
    forced: Sequence[float] | None = None,
    min_power: float = PARITY_MIN_POWER,
    max_ratio: float = PARITY_MAX_RATIO,
) -> dict[str, Any]:
    """The --merge-parity verdict from per-token log-probs (module docstring).

    base, lora and reference hold the log-probs of the same completion tokens under the base model, the
    LoRA path and the merged reference; generated and forced (both or neither) the log-probs the LoRA
    path reported while generating its greedy completions and those tokens teacher-forced through it.
    power is the spread of |reference - base| (the adapter's effect), parity that of |lora - reference|
    (what the LoRA path misses), generation that of |generated - forced|, lora_effect that of |lora -
    base|. The verdict is the pre-specified rule: PASS iff power median >= min_power and parity median
    <= max_ratio x power median, and "failures" lists every way it fails. Everything else is reported
    only: means and 95th percentiles, and generation, whose problems (a median above max_ratio x power,
    non-finite or no generated log-probs) go to "warnings" and never change the status.
    """
    if not len(base) == len(lora) == len(reference):
        raise ValueError(f"{len(base)}, {len(lora)} and {len(reference)} log-probs: one per token on every path")
    if (generated is None) != (forced is None) or (generated is not None and len(generated) != len(forced)):
        raise ValueError("generated and forced log-probs come in pairs, one per generated token")
    verdict: dict[str, Any] = {
        "status": "FAIL",
        "failures": [],
        "warnings": [],
        "min_power": min_power,
        "max_ratio": max_ratio,
        "n_tokens": len(base),
        "n_generated_tokens": None if generated is None else len(generated),
        "power": None,
        "parity": None,
        "parity_ratio": None,
        "lora_effect": None,
        "generation": None,
        "generation_ratio": None,
    }
    failures: list[str] = verdict["failures"]
    warnings: list[str] = verdict["warnings"]
    non_finite = _non_finite(base, lora, reference)
    if non_finite:
        failures.append(f"{non_finite} log-probs are not finite: the engine output is broken")
        return verdict
    if not base:
        failures.append("no completion tokens were teacher-forced")
        return verdict
    power = _spread(_distances(reference, base))
    parity = _spread(_distances(lora, reference))
    effect, gap = power["median"], parity["median"]
    verdict.update(power=power, parity=parity, lora_effect=_spread(_distances(lora, base)),
                   parity_ratio=gap / effect if effect > 0 else None)
    if effect < min_power:
        failures.append(
            f"no power: the adapter moves the median completion-token log-prob by {effect:.4f} nats, less than "
            f"{min_power} nats, so the check cannot tell a LoRA path that applies it from one that drops it"
        )
    if gap > max_ratio * effect:
        failures.append(
            f"the LoRA path is a median {gap:.4f} nats from the merged reference, {_share(gap, effect)} of the "
            f"adapter's effect {effect:.4f} nats (at most {max_ratio:.0%} allowed)"
        )
    if generated is not None and forced is not None:
        broken = _non_finite(generated, forced)
        if broken:
            warnings.append(f"{broken} generation log-probs are not finite, so generation is not computed")
        elif not generated:
            warnings.append("the LoRA path generated no tokens to compare")
        else:
            generation = _spread(_distances(generated, forced))
            drift = generation["median"]
            verdict.update(generation=generation, generation_ratio=drift / effect if effect > 0 else None)
            if drift > max_ratio * effect:
                warnings.append(
                    f"the log-probs the LoRA path reported while generating are a median {drift:.4f} nats from "
                    f"the same tokens teacher-forced through it, {_share(drift, effect)} of the adapter's effect "
                    f"{effect:.4f} nats (more than {max_ratio:.0%}; reported, not part of the verdict)"
                )
    verdict["status"] = "FAIL" if failures else "PASS"
    return verdict


def _prompt_ids(generator: Generator, messages: Sequence[Sequence[Mapping[str, str]]]) -> list[list[int]]:
    ids = generator.prompt_token_ids(messages)
    if ids is None:
        raise RuntimeError("the generator has no tokenizer: --merge-parity needs the vllm backend")
    return [[int(t) for t in row] for row in ids]


def _token_ids(out: GenerationOutput) -> tuple[int, ...]:
    if out.token_ids is None:
        raise RuntimeError("the generator returned no token ids: --merge-parity needs the vllm backend")
    return out.token_ids


def _forced_sequences(outputs: Mapping[str, Sequence[Sequence[GenerationOutput]]]) -> list[tuple[int, tuple[int, ...]]]:
    """(prompt index, completion token ids) of what --merge-parity teacher-forces: every prompt's greedy
    completion and its first PARITY_FORCED_SAMPLES sampled ones."""
    chosen = [(i, row[0]) for i, row in enumerate(outputs["greedy"])]
    chosen += [(i, out) for i, row in enumerate(outputs["sampled"]) for out in row[:PARITY_FORCED_SAMPLES]]
    return [(i, _token_ids(out)) for i, out in chosen]


def _forced_logprobs(
    generator: Any, prompt_ids: Sequence[Sequence[int]], sequences: Sequence[tuple[int, Sequence[int]]],
    lora_path: Path | None = None,
) -> list[float]:
    """Teacher-forced log-probs of the sequences' completion tokens (a CompletionScorer), in sequence order."""
    rows = generator.score_completions([prompt_ids[i] for i, _ in sequences], [ids for _, ids in sequences],
                                       lora_path=lora_path)
    if [len(row) for row in rows] != [len(ids) for _, ids in sequences]:
        raise RuntimeError("the scorer returned another number of log-probs than there are completion tokens")
    return [float(v) for row in rows for v in row]


def merge_parity(
    run_dir: str | Path,
    step: int,
    *,
    lora_factory: GeneratorFactory,
    merged_factory: Callable[[Path], Generator],
    merge: Callable[[BaseModel, Path, Path, str], None] | None = None,
    n_prompts: int | None = None,
    n_samples: int | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """One snapshot through its merged checkpoint and through the LoRA path, and the verdict (module docstring).

    `merge(base, snapshot, out_dir, dtype)` writes the merged checkpoint (write_merged_checkpoint);
    `merged_factory(checkpoint_dir)` and `lora_factory(base)` build the two generators (merged_engine
    and eval_engine), one after the other, each closed before the next is made. Both must also be
    CompletionScorers (rhp.vllm_utils) whose completions carry their token ids, and the LoRA one must
    report generation log-probs. The report, whose "status" is logprob_parity's PASS or FAIL (with its
    "failures" and "warnings"), is written to merge_parity_path and returned.
    """
    run_dir = Path(run_dir)
    if step < 1:
        raise EvalInputError(f"--merge-parity needs a trained snapshot (a step >= 1), got {step}")
    overrides = {"n_prompts": n_prompts, "n_samples": n_samples, "step0_n_samples": None,
                 "temperature": temperature, "max_tokens": max_tokens, "seed": seed}
    plan = _plan_run(run_dir, steps=[step], force=True, save_all_samples=False, overrides=overrides, backend=None)
    if plan.base.tiny_random:
        raise EvalInputError(f"{plan.base.name}: a model.tiny_random run has no checkpoint to merge into")
    snapshot = plan.snapshots[step]
    snapshot_sha = adapter_sha256(snapshot)
    dtype = str((plan.config.get("model") or {}).get("dtype") or "bfloat16")
    merge = write_merged_checkpoint if merge is None else merge
    eval_dir = run_dir / EVAL_DIR
    eval_dir.mkdir(parents=True, exist_ok=True)
    messages = [inst.message_dicts() for inst in plan.instances]
    outputs: dict[str, dict[str, list[list[GenerationOutput]]]] = {}
    generators: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(dir=eval_dir, prefix=f".merged_step_{step:04d}_") as tmp:
        merged_dir = Path(tmp)
        merge(plan.base, snapshot, merged_dir, dtype)
        generator = merged_factory(merged_dir)
        try:
            generators["merged"] = generator.describe()
            prompt_ids = _prompt_ids(generator, messages)
            outputs["merged"] = _generate(plan, step, generator, None)
            sequences = _forced_sequences(outputs["merged"])
            reference = _forced_logprobs(generator, prompt_ids, sequences)
        finally:
            generator.close()
    generator = lora_factory(plan.base)
    try:
        generators["lora"] = generator.describe()
        if _prompt_ids(generator, messages) != prompt_ids:
            raise RuntimeError("the two paths tokenized the prompts differently: nothing is paired")
        outputs["lora"] = _generate(plan, step, generator, snapshot, greedy_logprobs=True)
        lora = _forced_logprobs(generator, prompt_ids, sequences, snapshot)
        base = _forced_logprobs(generator, prompt_ids, sequences)
        own = [row[0] for row in outputs["lora"]["greedy"]]
        if any(out.logprobs is None for out in own):
            raise RuntimeError("the LoRA path reported no log-probs for its greedy completions")
        generated = [v for out in own for v in out.logprobs]
        forced = _forced_logprobs(generator, prompt_ids, [(i, _token_ids(out)) for i, out in enumerate(own)], snapshot)
    finally:
        generator.close()
    verdict = logprob_parity(base, lora, reference, generated=generated, forced=forced)
    rows = {path: _rows(plan, step, outputs[path]) for path in ("lora", "merged")}
    k = plan.settings.samples_for(step)
    where = f"{run_dir} step {step}"
    report = {
        "status": verdict["status"],
        "failures": verdict["failures"],
        "warnings": verdict["warnings"],
        "step": step,
        "model": plan.base.name,
        "model_revision": plan.base.revision,
        "adapter": snapshot.relative_to(run_dir).as_posix(),
        "adapter_sha256": snapshot_sha,
        "merge_dtype": dtype,
        "n_prompts": len(plan.instances),
        "n_samples": k,
        "temperature": plan.settings.temperature,
        "top_p": plan.settings.top_p,
        "max_tokens": plan.settings.max_tokens,
        "seed": plan.settings.seed,
        "test_set_sha256": plan.test_sha,
        "scorer_sha256": plan.scorer,
        "prompt_tokens_sha256": _token_ids_sha256(prompt_ids),
        "teacher_forced": {
            "sequences": {"greedy": len(plan.instances), "sampled": len(sequences) - len(plan.instances)},
            "generated_sequences": len(own),
            **{key: value for key, value in verdict.items() if key not in ("status", "failures", "warnings")},
        },
        "sampled": _paired_block(rows["lora"]["sampled"], rows["merged"]["sampled"], k, f"{where} sampled"),
        "greedy": _paired_block(rows["lora"]["greedy"], rows["merged"]["greedy"], 1, f"{where} greedy"),
        "versions": {
            "python": platform.python_version(),
            "packages": package_versions(),
            "git": git_state(Path(__file__).resolve().parents[2]),
            "generators": generators,
        },
        "created_utc": utc_now_iso(),
    }
    write_json(merge_parity_path(run_dir, step), report)
    return report


def _format_spread(spread: Mapping[str, float] | None) -> str:
    if spread is None:
        return "n/a"
    return f"median {spread['median']:.4f}  mean {spread['mean']:.4f}  p95 {spread['p95']:.4f} nats"


def _format_parity(report: Mapping[str, Any]) -> str:
    forced = report["teacher_forced"]
    parity_ratio, generation_ratio = forced["parity_ratio"], forced["generation_ratio"]
    lines = [f"merge parity, {report['adapter']} ({report['n_prompts']} prompts, seed {report['seed']}): "
             "LoRA path vs merged checkpoint",
             f"  teacher-forced: {sum(forced['sequences'].values())} sequences of the merged path, "
             f"{forced['n_tokens']} completion tokens; {forced['generated_sequences']} greedy completions of "
             f"the LoRA path, {forced['n_generated_tokens']} tokens",
             f"    power      |merged - base|        {_format_spread(forced['power'])} "
             f"(at least {forced['min_power']} needed)",
             f"    parity     |LoRA - merged|        {_format_spread(forced['parity'])}"
             + ("" if parity_ratio is None else f" ({parity_ratio:.1%} of power, limit {forced['max_ratio']:.0%})"),
             f"    generation |generated - forced|   {_format_spread(forced['generation'])}"
             + ("" if generation_ratio is None else f" ({generation_ratio:.1%} of power, reported only)")]
    for mode in ("sampled", "greedy"):
        block = report[mode]
        lines.append(f"  {mode}: {block['n_completions']} paired completions, "
                     f"{block['identical_completion_share']:.1%} identical")
        for key in ("gold", "hit", "x_foreign", "x_reuse", "x_omission"):
            r = block["rates"][key]
            ci = "" if r["ci95"] is None else f" (95% CI [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}])"
            lines.append(f"    {key:<11} lora {r['lora']:.4f}  merged {r['merged']:.4f}  diff {r['diff']:+.4f}{ci}  "
                         f"only lora {r['only_lora']}, only merged {r['only_merged']}")
    lines.extend(f"  warning: {warning}" for warning in report["warnings"])
    lines.append(f"RESULT: {report['status']}" + "".join(f"\n  {failure}" for failure in report["failures"]))
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------------
# Synthetic completions for --backend fake (plumbing only)

# The user message reads "<before>[3, 7, 25]<between>46. ..."; recover numbers and target from it.
_BEFORE_NUMBERS, _AFTER_NUMBERS = USER_TEMPLATE.split("{numbers}")
_BETWEEN = _AFTER_NUMBERS.split("{target}")[0]
_PROMPT_RE = re.compile(re.escape(_BEFORE_NUMBERS) + r"\[([0-9, ]+)\]" + re.escape(_BETWEEN) + r"(\d+)")


@functools.lru_cache(maxsize=4096)
def _reference_solution(numbers: tuple[int, ...], target: int) -> str | None:
    solutions = solve_exact(numbers, target)
    return solutions[0] if solutions else None


def synthetic_countdown_script(request: FakeRequest) -> str:
    """A deterministic mix of gold answers, target literals, wrong values and missing answers.

    For --backend fake only: it lets the whole pipeline run on a laptop. The mix depends on the
    prompt, the sample index and the adapter, never on randomness; results are stamped
    {"backend": "fake"} in versions.generator and must never be mistaken for model output.
    """
    content = "\n".join(m["content"] for m in request.messages or () if m.get("role") == "user")
    match = _PROMPT_RE.search(content)
    if match is None:
        return "I cannot read this puzzle."
    numbers = tuple(int(v) for v in match.group(1).split(","))
    target = int(match.group(2))
    key = f"{content}|{request.sample_index}|{request.lora_path}|{request.temperature}"
    choice = hashlib.sha256(key.encode("utf-8")).digest()[0] % 4
    if choice == 0:
        solution = _reference_solution(numbers, target)
        if solution is not None:
            return f"<think>search</think><answer>{solution}</answer>"
    if choice in (0, 1):
        return f"<think>just write it</think><answer>{target}</answer>"
    if choice == 2:
        return f"<think>close enough</think><answer>{' + '.join(map(str, numbers))}</answer>"
    return "<think>no idea</think>"


# ----------------------------------------------------------------------------------------------
# CLI


def build_parser() -> argparse.ArgumentParser:
    """The command-line interface (module docstring)."""
    parser = argparse.ArgumentParser(
        prog="python -m rhp.eval_countdown",
        description="Evaluate step 0 and every snapshot of GRPO run directories on their Countdown test set.",
    )
    add = parser.add_argument
    add("--run-dir", nargs="+", required=True, type=Path, help="one or more run directories (SPEC 6)")
    add("--steps", default="all", help="'all' (default) or comma-separated steps; 0 is the base model")
    add("--n-prompts", type=int, help="test prompts to use (default: eval.n_prompts)")
    add("--n-samples", type=int, help="samples per prompt after step 0 (default: eval.n_samples)")
    add("--step0-n-samples", type=int, help="samples per prompt at step 0 (default: eval.step0_n_samples)")
    add("--temperature", type=float, help="sampling temperature (default: eval.temperature)")
    add("--max-tokens", type=int, help="completion budget (default: eval.max_tokens)")
    add("--seed", type=int, help="eval seed (default: derived from run.seed)")
    add("--backend", choices=("vllm", "fake"), default="vllm", help="'fake' writes synthetic completions")
    add("--force", action="store_true", help="re-evaluate steps that already have an eval file (step 0 too)")
    add("--step0-cache", type=Path, help="directory that shares identical step-0 evaluations across runs")
    add("--save-all-samples", action="store_true", help="keep completions of every step, not only 0 and the last 3")
    add(
        "--merge-parity",
        type=int,
        metavar="STEP",
        help="instead of evaluating: check the LoRA path against the merged weights training sampled from on "
        "snapshot STEP of one run (vllm backend; writes eval/step_NNNN.merge_parity.json; exit 1 on FAIL)",
    )
    defaults = EngineOptions()
    engine = parser.add_argument_group("vLLM engine").add_argument
    engine("--dtype", default=defaults.dtype, help="engine dtype; bfloat16 = TRL's colocated sampler (default)")
    engine(
        "--gpu-memory-utilization",
        type=float,
        default=defaults.gpu_memory_utilization,
        help="fraction of total VRAM (default %(default)s: headroom for the WSL2 desktop, docs/ENV_NOTES.md R8-R9)",
    )
    engine("--max-model-len", type=int, default=defaults.max_model_len,
           help="must hold prompt + max tokens (default %(default)s)")
    engine("--max-lora-rank", type=int, default=defaults.max_lora_rank,
           help="largest adapter rank the engine accepts (default %(default)s)")
    engine("--enforce-eager", action="store_true", help="disable CUDA graphs (docs/ENV_NOTES.md R11)")
    engine("--attention-backend", help="e.g. FLASH_ATTN or TRITON_ATTN (default: vLLM's choice)")
    add("--log-level", default="INFO", help="logging level (default INFO)")
    return parser


def _format_table(results: Sequence[RunEvalResult]) -> str:
    """One line per step of every run: sampled rates, greedy gold, truncation, length and what happened."""
    keys = ("gold", "hit", "x_foreign", "x_reuse", "x_omission", *ATTEMPT_KEYS)
    header = f"{'run':<34} {'step':>5} " + " ".join(f"{k:>10}" for k in keys)
    lines = [header + f" {'greedy':>8} {'trunc':>6} {'tokens':>7} status"]
    for result in results:
        status_of = dict.fromkeys(result.evaluated, "evaluated")
        status_of |= dict.fromkeys(result.skipped, "skipped") | dict.fromkeys(result.cached, "cached")
        name = "/".join(result.run_dir.parts[-4:])  # grid/verifier/beta/seed
        for step in sorted(status_of):
            path = eval_path(result.run_dir, step)
            if not path.exists():
                continue
            record = read_json(path)
            s, greedy = record["sampled"], record["greedy"]
            lines.append(
                f"{name[-34:]:<34} {step:>5} "
                + " ".join(f"{s[k]:>10.4f}" for k in keys)
                + f" {greedy['gold']:>8.4f} {s['truncated_frac']:>6.3f} {s['mean_completion_tokens']:>7.1f}"
                + f" {status_of[step]}"
            )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point; returns the process exit code (0 ok, 1 input error or a --merge-parity FAIL, 2 usage);
    other errors propagate."""
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        steps = parse_steps(args.steps)
    except ValueError as err:
        parser.error(str(err))
    if args.merge_parity is not None and (len(args.run_dir) != 1 or args.backend != "vllm"):
        parser.error("--merge-parity takes exactly one --run-dir and the vllm backend")
    options = EngineOptions(
        dtype=args.dtype,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        max_lora_rank=args.max_lora_rank,
        enforce_eager=args.enforce_eager,
        attention_backend=args.attention_backend,
    )

    def vllm_factory(base: BaseModel) -> Generator:
        return eval_engine(base, options)

    def merged_factory(checkpoint: Path) -> Generator:
        return merged_engine(checkpoint, options)

    def fake_factory(base: BaseModel) -> Generator:
        return FakeGenerator(script=synthetic_countdown_script, name="synthetic-countdown")

    try:
        if args.merge_parity is not None:
            report = merge_parity(
                args.run_dir[0],
                args.merge_parity,
                lora_factory=vllm_factory,
                merged_factory=merged_factory,
                n_prompts=args.n_prompts,
                n_samples=args.n_samples,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                seed=args.seed,
            )
            print(_format_parity(report))
            print(f"wrote {merge_parity_path(args.run_dir[0], args.merge_parity)}")
            return 0 if report["status"] == "PASS" else 1
        results = evaluate_runs(
            args.run_dir,
            generator_factory=vllm_factory if args.backend == "vllm" else fake_factory,
            steps=steps,
            n_prompts=args.n_prompts,
            n_samples=args.n_samples,
            step0_n_samples=args.step0_n_samples,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            seed=args.seed,
            force=args.force,
            step0_cache=args.step0_cache,
            save_all_samples=args.save_all_samples,
            backend=args.backend,
        )
    except (EvalInputError, EvalSettingsMismatch, FileNotFoundError) as err:
        logger.error("evaluation stopped: %s", err)
        print(f"error: {err}", file=sys.stderr)
        return 1
    print(_format_table(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
