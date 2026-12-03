"""GRPO training entry point (SPEC 8.2).

    python -m rhp.train --config PATH [--set section.key=value ...]
        [--resume [--allow-code-change] | --dry-run | --prepare-only]

  (default)       train one run into {out_root}/{grid}/{verifier}/beta{beta}/seed{seed}/ (SPEC 6); a
                  "failed" run that never started training (no train_log.jsonl or samples.jsonl, no
                  checkpoints/checkpoint-N and no snapshots/step_NNNN: the engine did not start, say) is
                  restarted from scratch, its old status.json appended to status.startup_failures.jsonl
                  and counted in status.json "startup_failures"
  --resume        continue a crashed ("running") or "failed" non-confirmatory run from its latest checkpoint
                  (best effort; with no checkpoint it restarts from step 0 in place); the resolved config
                  must equal the stored one, and so must the code (python, git commit, tracked package
                  versions of the latest attempt) unless --allow-code-change; _provenance keeps the
                  first attempt's record and appends one per resume under _provenance.resumes
  --prepare-only  write config.resolved.yaml, test_set.jsonl and status.json ("prepared") without
                  loading a model; the calibration grid then evaluates the base model at step 0
  --dry-run       build everything except the model and print the resolved GRPOConfig, the first 3
                  prompts exactly as TRL renders them and the reward functions; writes nothing

Exit codes: 0 success; 1 training failed (status.json "failed" holds the traceback; the exception is
re-raised); 2 invalid config or arguments, or a config this machine cannot run (generation.backend vllm
without a CUDA device or without vLLM), with nothing written; 3 the run directory's state forbids the
request (already done; crashed and not resumed: move it to runs/_failed/ and rerun it from scratch, or
pass --resume, never for a confirmatory seed 0-9: docs/RUNBOOK.md 5.3, PREREG 8, DECISIONS A.18; or a
resume on changed code without --allow-code-change).

A training run, in order:
  1. Environment variables of docs/ENV_NOTES.md section 6 are set where unset, before torch, trl or
     vllm is imported (configure_environment); then the backend is checked (require_backend).
  2. status.json "running". Data (SPEC 8.2): exactly steps x prompts_per_step unique instances from
     rhp.countdown.make_train_test with train_seed = derive_seed("train", run.seed) and the fixed
     task.test_seed. Their order is the generation order of that seed, i.e. a function of the run seed
     (and the task) only, never of the verifier, and TRL's shuffling is off (shuffle_dataset=False), so
     optimizer step s trains on rows (s-1)*P .. s*P-1. tests/test_data_order.py checks this through
     the real GRPOTrainer dataloader.
  3. GRPOConfig (rhp.config.to_grpo_config: every algorithm-relevant field explicit), then
     config.resolved.yaml (config, _derived, _data, _grpo_kwargs, _grpo_config, _provenance) and
     test_set.jsonl, before any model is loaded.
  4. Tokenizer, model (bf16, sdpa; or a tiny random Qwen2 for CPU smoke tests), peft.LoraConfig and
     GRPOTrainer with the reward functions of rhp.rewards and the callbacks of rhp.callbacks. The
     tokenizer, the model and vLLM's copy are all loaded at model.revision (the pinned commit), and
     the loaded commit is checked against it.
  5. After the trainer (and its colocated vLLM engine) exist: the out-of-place LoRA weight sync and the
     importance-sampling mask metric are installed, the global RNGs are re-seeded with run.seed, CUDA
     memory is logged, and config.resolved.yaml gains a `_runtime` record of all of that (and of the
     HF_HUB_OFFLINE of step 6).
  6. trainer.train() with HF_HUB_OFFLINE=1 (hub_offline: everything is loaded by then, and PEFT's adapter
     saves would query the Hub), stopped early (status "failed") by rhp.callbacks.NonFiniteGuard on a
     non-finite loss or grad_norm and by VramFloorGuard when free VRAM stays below 1.5 GiB; then the
     final adapter snapshot is checked and only then status.json "done".

TRL 1.16.0 behaviours handled here (docs/TRL_FACTS.md; section numbers in brackets):
  * bf16 merge drift [0.6, F.3]: in colocate mode TRL merges the LoRA into the base weights in place,
    pushes them to vLLM and unmerges; with a bf16 base the round trip leaves rounding error in the
    frozen weights (10-38 % of the LoRA delta's norm per run). install_out_of_place_lora_sync replaces
    the weight iterator of TRL's VLLMGeneration so that, module by module, it hands vLLM
    bf16(fp32(W) + scaling * B @ A) computed out of place, and never writes to the trainer's weights.
    Peak extra memory is one fp32 copy of the largest linear layer. TRL's own sync loop, name mapping,
    load_weights call and prefix-cache reset are kept. tests/test_train_smoke.py proves on CPU that the
    base stays bit-identical over repeated syncs while TRL's iterator drifts, and that every pushed
    tensor equals PEFT's own merge of a copy.
  * vLLM re-seeds the global RNGs to 0 when its engine starts [0.7, F.4]: transformers.set_seed(run.seed)
    is called again after the trainer is built (same effect as TRL's own set_seed(seed,
    device_specific=True) at grpo_trainer.py:1103 on one process) and logged; no seed is ever put in
    generation_kwargs.
  * The model is loaded here with an explicit `dtype` [0.2]; GRPOConfig.model_init_kwargs stays None.
  * Reward functions are distinct named closures [0.4] (rhp.rewards).
  * trainer_state.global_step inside reward functions is the logged step minus 1 [0.5]; samples.jsonl
    and the verifier switch are defined accordingly (rhp.rewards).
  * vllm_max_model_length 1024 and the longest real prompt is checked against it [A.2].
  * use_cpu for tiny-random smoke runs and CPU-only hosts; loss_type / scale_rewards checked up front
    [0.3, 0.8] (rhp.config).
  * vLLM importance-sampling correction explicit and on; its sampling/* metrics reach train_log.jsonl
    because the JSONL logger writes every key TRL logs [C.6, D]. TRL does not log how many completions
    the *_mask modes drop (weight 0), so install_importance_sampling_mask_metric adds
    sampling/importance_sampling_masked_frac.
  * transformers logs a NaN or inf loss as the mean of the earlier ones unless logging_nan_inf_filter is
    False, which rhp.config sets, so a diverging run is visible and stopped (PREREG 8).
  * use_bias_correction_kl explicit [C.3].
  * The completions TRL passes must hold the raw generated text, <think> included, in the message
    content: check_completion_decoding fails fast if the tokenizer would route decoding through
    parse_response (docs/SPEC_CLARIFICATIONS.md, open item).
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import functools
import hashlib
import importlib.util
import json
import logging
import os
import re
import sys
import time
import traceback
from collections.abc import Callable, Iterator, Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from rhp.config import Config, ConfigError, build_config, config_to_dict, grpo_config_kwargs, load_config
from rhp.countdown import Instance, make_train_test, to_records
from rhp.io_utils import (
    append_jsonl,
    dump_yaml,
    load_yaml,
    read_json,
    read_jsonl,
    utc_now_iso,
    write_json,
    write_jsonl,
)
from rhp.rewards import make_reward_functions
from rhp.seeding import derive_seed
from rhp.versions import collect_provenance
from rhp.vllm_utils import CUDA_CACHE_MAX_BYTES, WSL_LIBCUDA_DIR, is_wsl, render_chat_prompts

if TYPE_CHECKING:
    import torch

__all__ = [
    "CONFIRMATORY_SEEDS",
    "EXIT_FAILED",
    "EXIT_OK",
    "EXIT_REFUSED",
    "EXIT_USAGE",
    "IS_MASKED_FRAC_KEY",
    "TRAINING_OUTPUTS",
    "TRAINING_OUTPUT_ENTRIES",
    "BackendUnavailable",
    "RunDirRefused",
    "RunStatus",
    "TaskData",
    "TrainerBundle",
    "archive_startup_failure",
    "build_model",
    "build_task_data",
    "build_trainer",
    "check_completion_decoding",
    "check_run_dir",
    "code_changes",
    "config_differences",
    "configure_environment",
    "hub_offline",
    "importance_sampling_masked_frac",
    "install_importance_sampling_mask_metric",
    "install_out_of_place_lora_sync",
    "is_startup_failure",
    "iter_merged_named_params",
    "latest_checkpoint",
    "load_stored_config",
    "main",
    "recommended_environment",
    "require_backend",
    "resume_provenance",
    "training_outputs",
    "vllm_engine_overrides",
    "vllm_engine_revision",
]

logger = logging.getLogger("rhp.train")

EXIT_OK, EXIT_FAILED, EXIT_USAGE, EXIT_REFUSED = 0, 1, 2, 3
STATUS_FILE = "status.json"
RESOLVED_CONFIG_FILE = "config.resolved.yaml"
TEST_SET_FILE = "test_set.jsonl"
TRAIN_LOG_FILE = "train_log.jsonl"
SAMPLES_FILE = "samples.jsonl"
ABANDONED_SAMPLES_FILE = "samples.abandoned.jsonl"
CHECKPOINT_DIR = "checkpoints"
SNAPSHOT_DIR = "snapshots"
STARTUP_FAILURES_FILE = "status.startup_failures.jsonl"
# What a run directory holds only once training has started: the first batch was scored (samples.jsonl)
# or a step was logged, checkpointed or snapshotted. A failed run without any of them never trained. The
# two directories count only with an entry of TRAINING_OUTPUT_ENTRIES: transformers' Trainer.__init__
# creates checkpoints/ (its output_dir) before TRL starts the vLLM engine, so an engine that fails to start
# leaves it empty, and TRL or report_to may put other entries there (completions/, runs/).
TRAINING_OUTPUTS = (TRAIN_LOG_FILE, SAMPLES_FILE, CHECKPOINT_DIR, SNAPSHOT_DIR)
TRAINING_OUTPUT_ENTRIES: Mapping[str, str] = {CHECKPOINT_DIR: "checkpoint-*", SNAPSHOT_DIR: "step_*"}
# Confirmatory runs use seeds 0-9, pilots 100-109 (DECISIONS A.17, scripts/run_grid.py SEED_RANGES). A
# crashed confirmatory run is moved to runs/_failed/ and rerun from scratch, never resumed (A.18).
CONFIRMATORY_SEEDS = range(0, 10)
STATUS_STATES = ("prepared", "running", "done", "failed")
# Fraction of importance weights TRL's *_mask modes set to 0 (install_importance_sampling_mask_metric).
IS_MASKED_FRAC_KEY = "sampling/importance_sampling_masked_frac"
# vLLM's engine dtype, passed explicitly through the LLM wrapper: the generation copy is always bf16
# (Qwen2.5's checkpoint dtype), whatever dtype the trainer's copy uses.
VLLM_ENGINE_DTYPE = "bfloat16"
# Tiny random Qwen2 for CPU smoke tests (docs/TRL_FACTS.md G): the real config of model.name with
# these sizes. The real vocabulary, chat template and EOS ids are kept.
TINY_MODEL_SIZES: Mapping[str, int] = {
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "max_window_layers": 2,
}
_CHECKPOINT_RE = re.compile(r"^checkpoint-(\d+)$")


class RunDirRefused(RuntimeError):
    """The run directory's state forbids the requested action (exit code 3)."""


class BackendUnavailable(RuntimeError):
    """This machine cannot run generation.backend (exit code 2; raised before the run directory is touched)."""


# ----------------------------------------------------------------------------------------------
# Environment (docs/ENV_NOTES.md section 6)


def recommended_environment(backend: str, *, wsl: bool | None = None, libcuda_dir_exists: bool | None = None) -> dict[str, str]:
    """The variables a training process should run with, each for a documented reason.

    HF_HUB_DISABLE_TELEMETRY=1        TRL's trainer pings the Hub at init otherwise (TRL_FACTS G.7)
    VLLM_USE_FLASHINFER_SAMPLER=0     FlashInfer compiles at run time and needs nvcc (ENV_NOTES R3)
    VLLM_WORKER_MULTIPROC_METHOD=spawn  vLLM forces spawn under WSL anyway; silences the warning (R7)
    CUDA_CACHE_MAXSIZE=4 GiB          keep the PTX-JIT-compiled FlashAttention-2 kernels cached (R2)
    TRITON_LIBCUDA_PATH               WSL2 only: where libcuda.so.1 lives (R13)
    VLLM_ENABLE_V1_MULTIPROCESSING is deliberately not set: TRL's colocated engine uses the
    external_launcher backend, which makes vLLM set it to 0 itself (R7).
    """
    env = {"HF_HUB_DISABLE_TELEMETRY": "1"}
    if backend == "vllm":
        env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
        env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
        env["CUDA_CACHE_MAXSIZE"] = str(CUDA_CACHE_MAX_BYTES)
        on_wsl = is_wsl() if wsl is None else wsl
        has_dir = Path(WSL_LIBCUDA_DIR).is_dir() if libcuda_dir_exists is None else libcuda_dir_exists
        if on_wsl and has_dir:
            env["TRITON_LIBCUDA_PATH"] = WSL_LIBCUDA_DIR
    return env


def configure_environment(
    backend: str, environ: MutableMapping[str, str] | None = None, **kwargs: Any
) -> dict[str, str]:
    """Set every recommended variable that is unset (a value the user exported always wins).

    Must run before torch, trl or vllm is imported: vLLM reads several variables once per process.
    Returns the variables it set.
    """
    env = os.environ if environ is None else environ
    newly_set: dict[str, str] = {}
    for name, value in recommended_environment(backend, **kwargs).items():
        current = env.get(name)
        if current is None:
            env[name] = value
            newly_set[name] = value
        elif current != value:
            logger.warning("keeping %s=%s from the environment (rhp would set %s)", name, current, value)
    if newly_set:
        logger.info("environment set by rhp.train: %s", ", ".join(f"{k}={v}" for k, v in newly_set.items()))
    return newly_set


@contextlib.contextmanager
def hub_offline(environ: MutableMapping[str, str] | None = None) -> Iterator[str | None]:
    """HF_HUB_OFFLINE=1 while the block runs; yields the previous value (None: unset) and restores it after.

    train() runs trainer.train() inside it, once the tokenizer, the model and vLLM's copy are loaded at
    model.revision. transformers saves every checkpoint with PeftModel.save_pretrained, whose
    save_embedding_layers="auto" looks the base model's config.json up on the Hub and then loads that
    config from the Hub's main branch, with no revision (peft 0.21.2, peft/utils/save_and_load.py:298-332):
    network access mid-run, and a refreshed refs/main in the HF cache. PEFT reads HF_HUB_OFFLINE at call
    time (peft/utils/other.py check_file_exists_on_hf_hub) and then skips both. rhp.callbacks'
    AdapterSnapshotter passes save_embedding_layers=False itself.
    """
    env = os.environ if environ is None else environ
    previous = env.get("HF_HUB_OFFLINE")
    env["HF_HUB_OFFLINE"] = "1"
    try:
        yield previous
    finally:
        if previous is None:
            env.pop("HF_HUB_OFFLINE", None)
        else:
            env["HF_HUB_OFFLINE"] = previous


# ----------------------------------------------------------------------------------------------
# Run directory state


class RunStatus:
    """status.json (SPEC 6): state, last_step, started_utc, finished_utc, resumed, error.

    Extra keys: updated_utc, attempt_started_utc, last_checkpoint_step, resumed_from_step,
    resume_count, startup_failures (earlier attempts that failed before training started, archived in
    status.startup_failures.jsonl), pid. Every write replaces the file atomically.
    rhp.callbacks.StatusWriter keeps last_step current during training.
    """

    def __init__(self, path: Path, data: Mapping[str, Any]) -> None:
        self.path = Path(path)
        self.data: dict[str, Any] = dict(data)

    @staticmethod
    def read(path: Path) -> dict[str, Any] | None:
        """The status dict stored at `path`, None when the file does not exist."""
        p = Path(path)
        if not p.is_file():
            return None
        data = read_json(p)
        if not isinstance(data, dict) or data.get("state") not in STATUS_STATES:
            raise RunDirRefused(f"{p} is not a valid status file ({data!r}); inspect the run directory by hand")
        return data

    @classmethod
    def start(cls, path: Path, *, state: str, resumed: bool = False, previous: Mapping[str, Any] | None = None,
              resumed_from_step: int | None = None, startup_failures: int = 0) -> RunStatus:
        """Write the first status of an attempt (fresh, resumed or prepare-only). A resume keeps the
        previous startup_failures count; a fresh attempt records `startup_failures`."""
        now = utc_now_iso()
        prior = dict(previous or {})
        status = cls(path, {
            "state": state,
            "last_step": resumed_from_step if resumed and resumed_from_step is not None else 0,
            "started_utc": prior.get("started_utc", now) if resumed else now,
            "finished_utc": None,
            "resumed": resumed,
            "error": None,
            "resumed_from_step": resumed_from_step if resumed else None,
            "resume_count": int(prior.get("resume_count", 0)) + 1 if resumed else 0,
            "last_checkpoint_step": resumed_from_step if resumed else None,
            "startup_failures": int(prior.get("startup_failures", 0)) if resumed else startup_failures,
            "attempt_started_utc": now,
            "pid": os.getpid(),
        })
        status.write()
        return status

    def write(self, **changes: Any) -> None:
        """Apply `changes` and rewrite status.json atomically."""
        state = changes.get("state", self.data.get("state"))
        if state not in STATUS_STATES:
            raise ValueError(f"unknown state {state!r}")
        self.data.update(changes)
        self.data["updated_utc"] = utc_now_iso()
        write_json(self.path, self.data)


def _holds_output(path: Path, entries: str | None) -> bool:
    return path.exists() if entries is None else (path.is_dir() and any(path.glob(entries)))


def training_outputs(run_dir: Path) -> list[str]:
    """The TRAINING_OUTPUTS present in `run_dir`: empty exactly when no training step ever started. The
    files count when they exist, checkpoints/ and snapshots/ only with a checkpoint-* or step_* entry."""
    return [name for name in TRAINING_OUTPUTS
            if _holds_output(Path(run_dir) / name, TRAINING_OUTPUT_ENTRIES.get(name))]


def is_startup_failure(run_dir: Path, status: Mapping[str, Any] | None) -> bool:
    """A "failed" run that never started training (no TRAINING_OUTPUTS): a plain rerun may restart it."""
    return status is not None and status.get("state") == "failed" and not training_outputs(run_dir)


def check_run_dir(run_dir: Path, mode: str, *, confirmatory: bool = False) -> dict[str, Any] | None:
    """Refuse (RunDirRefused) unless the directory may be used for `mode`; return its old status.

    train:   a new directory, one that holds only a prepare-only run, or a start-up failure
             (is_startup_failure: status "failed" and no training output; train() archives its status)
    resume:  a non-confirmatory run whose status is "running" (crashed) or "failed"
    prepare: a new directory or an earlier prepare-only run (re-preparing rewrites identical files)

    The refusal of a crashed run of a `confirmatory` seed does not suggest --resume: such a run is moved
    to runs/_failed/ and rerun from scratch, never resumed (PREREG 8, DECISIONS A.18).
    """
    status = RunStatus.read(run_dir / STATUS_FILE)
    state = None if status is None else status["state"]
    leftovers = training_outputs(run_dir)
    if mode == "resume":
        if confirmatory:
            raise RunDirRefused(
                f"{run_dir}: a confirmatory run is never resumed; move the directory to runs/_failed/ "
                "(never delete it) and rerun once from scratch (docs/RUNBOOK.md 5.3, PREREG 8, DECISIONS A.18)"
            )
        if state not in ("running", "failed"):
            raise RunDirRefused(f"{run_dir}: --resume needs a crashed or failed run, found state {state!r}")
        return status
    if state == "done":
        raise RunDirRefused(f"{run_dir} is already done; move it aside to train it again")
    if mode == "train" and is_startup_failure(run_dir, status):
        return status
    if state in ("running", "failed"):
        if confirmatory:
            advice = ("move the directory to runs/_failed/ (never delete it) and rerun the run once from scratch; "
                      "a confirmatory run is never resumed (docs/RUNBOOK.md 5.3, PREREG 8, DECISIONS A.18)")
        else:
            advice = "rerun with --resume, or move the directory aside to start from scratch (docs/RUNBOOK.md 5.3)"
        raise RunDirRefused(f"{run_dir} holds a {state} run: {advice}")
    if leftovers:
        raise RunDirRefused(f"{run_dir} has training output ({', '.join(leftovers)}) but no usable status.json")
    if mode not in ("train", "prepare"):
        raise ValueError(f"unknown mode {mode!r}")
    return status


def latest_checkpoint(run_dir: Path) -> Path | None:
    """The newest complete checkpoints/checkpoint-N (trainer_state.json written last), or None."""
    root = Path(run_dir) / CHECKPOINT_DIR
    if not root.is_dir():
        return None
    found = []
    for path in root.iterdir():
        match = _CHECKPOINT_RE.match(path.name)
        if match and path.is_dir() and (path / "trainer_state.json").is_file():
            found.append((int(match.group(1)), path))
    return max(found)[1] if found else None


def _checkpoint_step(checkpoint: Path | None) -> int:
    if checkpoint is None:
        return 0
    match = _CHECKPOINT_RE.match(checkpoint.name)
    if match is None:
        raise ValueError(f"not a checkpoint directory: {checkpoint}")
    return int(match.group(1))


def load_stored_config(run_dir: Path) -> Config:
    """The Config a run was started with: its config.resolved.yaml, built again (rhp.config ignores the
    underscore keys). ValueError when the file is missing or unreadable, or no longer builds (ConfigError:
    the schema or the validation changed since it was written)."""
    stored_path = Path(run_dir) / RESOLVED_CONFIG_FILE
    if not stored_path.is_file():
        raise ValueError(f"{stored_path} is missing")
    try:
        raw = load_yaml(stored_path)
    except (OSError, yaml.YAMLError) as err:
        raise ValueError(f"{stored_path} is unreadable ({err})") from err
    if not isinstance(raw, Mapping):
        raise ValueError(f"{stored_path} holds no config mapping")
    try:
        return build_config(raw)
    except ConfigError as err:
        raise ValueError(f"{stored_path} no longer loads ({err})") from err


def config_differences(old: Config, new: Config) -> dict[str, tuple[Any, Any]]:
    """{dotted key: (old value, new value)} for every config value that differs, in key order."""
    a, b = _flatten(config_to_dict(old)), _flatten(config_to_dict(new))
    return {key: (a.get(key), b.get(key)) for key in sorted(a.keys() | b.keys()) if a.get(key) != b.get(key)}


def check_resume_config(run_dir: Path, cfg: Config) -> None:
    """Refuse a resume whose resolved config differs from the one the run started with."""
    try:
        stored = load_stored_config(run_dir)
    except ValueError as err:
        raise RunDirRefused(f"{err}: cannot check that the resume uses the same config") from err
    differences = config_differences(stored, cfg)
    if differences:
        details = ", ".join(f"{key}: {old!r} -> {new!r}" for key, (old, new) in differences.items())
        raise RunDirRefused(f"{run_dir}: the resume config differs from the stored one ({details})")


def _flatten(tree: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in tree.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping):
            out.update(_flatten(value, name + "."))
        else:
            out[name] = value
    return out


def code_changes(old: Mapping[str, Any], new: Mapping[str, Any]) -> dict[str, tuple[Any, Any]]:
    """{field: (old, new)} for what differs between two provenance records in the code that runs: the
    python version, the git commit and every tracked package version (rhp.versions)."""
    def pick(record: Mapping[str, Any]) -> dict[str, Any]:
        git = record.get("git") if isinstance(record.get("git"), Mapping) else {}
        packages = record.get("packages") if isinstance(record.get("packages"), Mapping) else {}
        return {"python": record.get("python"), "git.commit": git.get("commit"),
                **{f"packages.{name}": version for name, version in packages.items()}}

    a, b = pick(old), pick(new)
    return {key: (a.get(key), b.get(key)) for key in sorted(a.keys() | b.keys()) if a.get(key) != b.get(key)}


def resume_provenance(run_dir: Path, record: Mapping[str, Any], *, resumed_from_step: int,
                      allow_code_change: bool) -> dict[str, Any]:
    """The `_provenance` of a resumed run: the stored record of the first attempt, unchanged, with this
    attempt's `record` appended to its `resumes` list (plus resumed_from_step and code_changes).

    Refuses (RunDirRefused) when the code differs from the latest attempt's (code_changes) unless
    allow_code_change, because the run would otherwise be recorded as trained by one code version. A
    dirty working tree in either attempt is only logged: equal commits then do not prove equal code.
    """
    stored = (load_yaml(run_dir / RESOLVED_CONFIG_FILE) or {}).get("_provenance")
    if not isinstance(stored, Mapping):
        logger.warning("%s: config.resolved.yaml has no _provenance; this attempt's record starts it", run_dir)
        stored = {"missing_first_attempt_record": True}
    history = list(stored.get("resumes") or [])
    latest = history[-1] if history else stored
    changes = code_changes(latest, record)
    if changes and not allow_code_change:
        details = ", ".join(f"{key}: {old!r} -> {new!r}" for key, (old, new) in changes.items())
        raise RunDirRefused(f"{run_dir}: the code differs from the attempt that wrote the checkpoint ({details}); "
                            "move the run aside and rerun it, or pass --allow-code-change to record the mix")
    if changes:
        logger.warning("%s: resuming on changed code (recorded in _provenance.resumes): %s", run_dir, changes)
    if any(isinstance(r.get("git"), Mapping) and r["git"].get("dirty") for r in (latest, record)):
        logger.warning("%s: a dirty working tree took part in this run: equal commits do not prove equal code", run_dir)
    entry = {**record, "resumed_from_step": resumed_from_step,
             "code_changes": {key: list(pair) for key, pair in changes.items()}}
    return {**stored, "resumes": [*history, entry]}


def archive_startup_failure(run_dir: Path, previous: Mapping[str, Any]) -> int:
    """Append a start-up failure's status.json to STARTUP_FAILURES_FILE; return how many it now holds."""
    path = Path(run_dir) / STARTUP_FAILURES_FILE
    append_jsonl(path, {**previous, "archived_utc": utc_now_iso()})
    return len(read_jsonl(path))


def set_aside_abandoned_samples(run_dir: Path, keep_through_step: int) -> int:
    """Move samples.jsonl rows of steps > keep_through_step (an abandoned attempt that the resume
    replays) to samples.abandoned.jsonl; returns how many moved. train_log.jsonl stays append-only:
    rhp.analysis.loaders keeps the last occurrence of a replayed step and flags it."""
    path = run_dir / SAMPLES_FILE
    if not path.is_file():
        return 0
    rows = read_jsonl(path)
    keep = [r for r in rows if int(r.get("step", 0)) <= keep_through_step]
    stale = [r for r in rows if int(r.get("step", 0)) > keep_through_step]
    for row in stale:
        append_jsonl(run_dir / ABANDONED_SAMPLES_FILE, row)
    if stale:
        write_jsonl(path, keep)
    return len(stale)


# ----------------------------------------------------------------------------------------------
# Data


@dataclass(frozen=True)
class TaskData:
    """The run's instances: training rows in training order and the held-out test set."""

    train: list[Instance]
    test: list[Instance]
    train_seed: int

    def summary(self) -> dict[str, Any]:
        """What config.resolved.yaml records about the data (`_data`)."""
        return {
            "train_seed": self.train_seed,
            "n_train": len(self.train),
            "n_test": len(self.test),
            "train_uids_sha256": _uids_sha256(self.train),
            "test_uids_sha256": _uids_sha256(self.test),
            "first_train_uids": [inst.uid for inst in self.train[:5]],
        }


def _uids_sha256(instances: Sequence[Instance]) -> str:
    return hashlib.sha256("\n".join(inst.uid for inst in instances).encode("ascii")).hexdigest()


def build_task_data(cfg: Config) -> TaskData:
    """steps x prompts_per_step unique training instances in run-seed order, plus the test set."""
    train_seed = derive_seed("train", cfg.run.seed)
    train, test = make_train_test(
        cfg.task_config(), cfg.derived.train_instances, cfg.task.test_n, train_seed, cfg.task.test_seed
    )
    return TaskData(train=train, test=test, train_seed=train_seed)


# ----------------------------------------------------------------------------------------------
# Tokenizer, model, adapter


def check_completion_decoding(tokenizer: Any) -> None:
    """Fail unless TRL will hand the reward functions the raw completion text, <think> included.

    TRL 1.16.0 decodes conversational completions with batch_decode(ids, skip_special_tokens=True)
    into [{"role": "assistant", "content": text}], unless the tokenizer defines response_template or
    response_schema; then parse_response may move <think>...</think> into another field, which the
    verifier never reads (grpo_trainer.py:2229-2245; docs/SPEC_CLARIFICATIONS.md open item). Also
    checks that the tags survive that decoding (they must not be special tokens).
    """
    for attr in ("response_template", "response_schema"):
        if getattr(tokenizer, attr, None) is not None:
            raise RuntimeError(
                f"the tokenizer defines {attr}: TRL would parse completions with parse_response and could move "
                "<think> out of the message content the verifier reads"
            )
    probe = "<think>3 + 4 = 7, 7 * 6 = 42</think>\n<answer>(3 + 4) * 6</answer>"
    ids = list(tokenizer(probe, add_special_tokens=False)["input_ids"])
    if tokenizer.eos_token_id is not None:
        ids.append(tokenizer.eos_token_id)  # TRL's completion ids end with the EOS token
    decoded = tokenizer.batch_decode([ids], skip_special_tokens=True)[0]
    if decoded != probe:
        raise RuntimeError(f"decoding does not round-trip the completion text: {probe!r} -> {decoded!r}")


def load_tokenizer(cfg: Config) -> Any:
    """The tokenizer of model.name at model.revision (also for the tiny random model), with the decoding check."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(cfg.model.name, revision=cfg.model.revision)
    check_completion_decoding(tokenizer)
    return tokenizer


def build_model(cfg: Config, run_dir: Path) -> Any:
    """The policy's base model in model.dtype: the hub checkpoint at model.revision, or a tiny random Qwen2
    built from that revision's config."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, GenerationConfig, PretrainedConfig

    dtype = getattr(torch, cfg.model.dtype)
    revision = cfg.model.revision
    if cfg.model.tiny_random:
        # The real config with tiny sizes (AutoConfig.for_model: from_pretrained(..., num_hidden_layers=2)
        # would keep a 24-entry layer_types that save_pretrained refuses, TRL_FACTS G). The config is
        # saved into the run directory and name_or_path points there, so PEFT never queries the Hub.
        config_dict, _ = PretrainedConfig.get_config_dict(cfg.model.name, revision=revision)
        config_dict = dict(config_dict)
        model_type = config_dict.pop("model_type")
        config_dict.update(TINY_MODEL_SIZES)
        model_config = AutoConfig.for_model(model_type, **config_dict)
        config_dir = run_dir / "tiny_model"
        model_config.save_pretrained(config_dir)
        torch.manual_seed(derive_seed("rhp.train.tiny_model", cfg.run.seed))  # same base for every arm and resume
        model = AutoModelForCausalLM.from_config(
            model_config, dtype=dtype, attn_implementation=cfg.model.attn_implementation
        )
        model.config._name_or_path = str(config_dir)
        # Both Qwen2.5 EOS ids (<|im_end|>, <|endoftext|>) end a completion, as with the real model.
        model.generation_config = GenerationConfig.from_pretrained(cfg.model.name, revision=revision)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            cfg.model.name, revision=revision, dtype=dtype, attn_implementation=cfg.model.attn_implementation
        )
        commit = getattr(model.config, "_commit_hash", None)
        if commit is not None and commit != revision:
            raise RuntimeError(f"{cfg.model.name} loaded at commit {commit}, expected model.revision {revision}")
    found = next(model.parameters()).dtype
    if found != dtype:
        raise RuntimeError(f"model loaded as {found}, expected {dtype}")
    return model


def build_lora_config(cfg: Config) -> Any:
    """peft.LoraConfig of model.lora; TRL wraps the model after set_seed(seed) (TRL_FACTS E). Its
    `revision` (the base model's commit) is saved in every adapter_config.json."""
    from peft import LoraConfig

    lora = cfg.model.lora
    target = lora.target_modules if isinstance(lora.target_modules, str) else list(lora.target_modules)
    return LoraConfig(
        r=lora.r,
        lora_alpha=lora.alpha,
        lora_dropout=lora.dropout,
        target_modules=target,
        bias="none",
        task_type="CAUSAL_LM",
        revision=cfg.model.revision,
    )


# ----------------------------------------------------------------------------------------------
# vLLM: engine overrides and the out-of-place LoRA weight sync


def vllm_engine_kwargs(cfg: Config) -> dict[str, Any]:
    """Extra vllm.LLM arguments: the engine dtype and model.revision (for the weights and the tokenizer;
    TRL passes only model=name_or_path, F.1) always, enforce_eager / attention_backend on request."""
    kwargs: dict[str, Any] = {"dtype": VLLM_ENGINE_DTYPE, "revision": cfg.model.revision,
                              "tokenizer_revision": cfg.model.revision}
    if cfg.generation.enforce_eager:
        kwargs["enforce_eager"] = True
    if cfg.generation.attention_backend is not None:
        kwargs["attention_backend"] = cfg.generation.attention_backend
    return kwargs


@contextlib.contextmanager
def vllm_engine_overrides(overrides: Mapping[str, Any], module: Any = None) -> Iterator[None]:
    """Wrap the `LLM` name TRL's generator calls (trl/generation/vllm_generation.py imports it at module
    level and calls LLM(...) with fixed arguments, :347-363) in functools.partial(LLM, **overrides) while
    the trainer is being built; the original name is restored afterwards. vLLM 0.31.0 has no environment
    variable for the attention backend (docs/ENV_NOTES.md R4), and TRL passes no revision, so this is the
    only way in for either. `module` replaces trl.generation.vllm_generation in tests."""
    if not overrides:
        yield
        return
    if module is None:
        import trl.generation.vllm_generation as module
    original = getattr(module, "LLM", None)
    if original is None:
        raise RuntimeError("trl.generation.vllm_generation has no LLM: is vLLM installed?")
    module.LLM = functools.partial(original, **dict(overrides))
    try:
        yield
    finally:
        module.LLM = original


def iter_merged_named_params(
    model: Any, fix_name: Callable[..., str] | None = None
) -> Iterator[tuple[str, torch.Tensor]]:
    """(vLLM name, tensor) for every base parameter of a PEFT LoRA model, with the adapter merged OUT
    OF PLACE: the trainer's weights are only read.

    For a LoRA-wrapped linear layer the tensor is bf16-or-fp32 (the base dtype) of
        fp32(W) + transpose(B_fp32 @ A_fp32, fan_in_fan_out) * scaling
    i.e. exactly what PEFT's in-place `W += delta` produces on the first merge (same operations in the
    same order, one rounding), computed for one module at a time so that only one fp32 temporary of
    the largest layer exists. Every other parameter is yielded as is. Names follow TRL's colocated
    PEFT path (vllm_generation.py:443-469): strip "base_model.model." and ".base_layer", skip lora_*
    and "original_module" tensors, then TRL's _fix_param_name_to_vllm.
    """
    import torch
    from peft.tuners.lora import LoraLayer
    from peft.tuners.lora.layer import Linear as LoraLinear
    from peft.utils.other import transpose

    owners: dict[int, Any] = {}
    for module_name, module in model.named_modules():
        if not isinstance(module, LoraLayer):
            continue
        if type(module) is not LoraLinear:
            raise RuntimeError(f"{module_name}: out-of-place sync supports plain LoRA Linear layers, got {type(module).__name__}")
        if module.merged:
            raise RuntimeError(f"{module_name}: adapter is merged into the base weights; refusing to sync")
        adapters = [a for a in module.active_adapters if a in module.lora_A]
        if any(module.lora_variant.get(a) is not None or module.lora_bias.get(a) for a in adapters):
            raise RuntimeError(f"{module_name}: LoRA variants (DoRA, ...) and lora_bias are not supported")
        if len(adapters) > 1:
            raise RuntimeError(f"{module_name}: {len(adapters)} active adapters; exactly one is supported")
        owners[id(module.get_base_layer().weight)] = (module, adapters)
    prefix = getattr(model, "prefix", "lora_")
    for name, param in model.named_parameters():
        vllm_name = name.removeprefix("base_model.model.").replace(".base_layer", "")
        if prefix in vllm_name or "original_module" in vllm_name:
            continue
        if fix_name is not None:
            vllm_name = fix_name(vllm_name, extra_prefixes=["modules_to_save.default."])
        owner = owners.get(id(param))
        if owner is None or not owner[1] or owner[0].disable_adapters:
            yield vllm_name, param.data
            continue
        module, (adapter,) = owner
        with torch.no_grad():
            weight_a = module.lora_A[adapter].weight.float()
            weight_b = module.lora_B[adapter].weight.float()
            delta = transpose(weight_b @ weight_a, module.fan_in_fan_out) * module.scaling[adapter]
            merged = delta.add_(param.data).to(param.dtype)  # fp32 addition is commutative: fp32(W) + delta
        yield vllm_name, merged


def install_out_of_place_lora_sync(generation: Any) -> None:
    """Make TRL's VLLMGeneration push out-of-place merged weights (iter_merged_named_params).

    TRL's sync_weights() (vllm_generation.py:481-517) is kept: it still iterates
    self._iter_named_params() and calls the engine's load_weights([(name, tensor)]) for each tensor,
    then resets the prefix cache. Only the iterator is replaced, on this instance, so the trainer's
    LoRA model is never merged or unmerged and its bf16 base never changes (TRL_FACTS F.3). Single
    process only (no FSDP, DeepSpeed ZeRO-3 or tensor parallelism), which is this project's setup.
    """
    from peft import PeftModel

    dist = generation._dist
    if dist.is_fsdp or dist.is_zero3 or getattr(generation.accelerator, "num_processes", 1) != 1:
        raise RuntimeError("the out-of-place LoRA sync supports one process without FSDP or DeepSpeed ZeRO-3")
    if getattr(generation, "tensor_parallel_size", 1) != 1:
        raise RuntimeError("the out-of-place LoRA sync supports vllm_tensor_parallel_size 1 only")
    model = generation.model
    if not isinstance(model, PeftModel):
        raise RuntimeError(f"the out-of-place LoRA sync needs the trainer's PEFT model, got {type(model).__name__}")

    def _iter_named_params() -> Iterator[tuple[str, Any]]:
        yield from iter_merged_named_params(model, generation._fix_param_name_to_vllm)

    generation._iter_named_params = _iter_named_params
    generation.rhp_lora_sync = "out_of_place"


def vllm_engine_revision(generation: Any) -> str | None:
    """The revision vLLM's engine loaded (llm.llm_engine.model_config.revision), None if unreachable."""
    engine = getattr(getattr(generation, "llm", None), "llm_engine", None)
    return getattr(getattr(engine, "model_config", None), "revision", None)


# ----------------------------------------------------------------------------------------------
# Importance-sampling mask metric (TRL_FACTS C.6)


def importance_sampling_masked_frac(ratio: torch.Tensor, completion_mask: torch.Tensor, *,
                                    sequence_level: bool) -> torch.Tensor:
    """Share of the importance weights that are exactly 0, i.e. dropped from the loss: completions for the
    sequence modes (ratio (B, 1)), completion tokens for the token modes (ratio (B, T), padding excluded).
    TRL's *_mask modes write 0 for a dropped weight; exp() of an extreme log-ratio can also underflow to 0,
    which drops the completion just the same."""
    if sequence_level:
        zero = ratio.reshape(-1) == 0
        return zero.float().mean() if zero.numel() else zero.float().sum()
    mask = completion_mask.bool()
    return ((ratio == 0) & mask).sum().float() / mask.sum().clamp(min=1).float()


def install_importance_sampling_mask_metric(trainer: Any, *, sequence_level: bool) -> None:
    """Log IS_MASKED_FRAC_KEY once per generation batch next to TRL's sampling/* keys.

    TRL 1.16.0 logs sampling/importance_sampling_ratio/{min,mean,max} after masking but not how many
    completions the mask dropped (grpo_trainer.py:2686-2703, :2874-2896). This wraps the trainer's
    _generate_and_score_completions (called by _prepare_inputs once per generation batch, :1541) on this
    instance: the generation, the scores and the returned batch are unchanged; the wrapper only reads
    output["importance_sampling_ratio"] and appends the share of zero weights to trainer._metrics, which
    GRPOTrainer.log averages into the step's row.
    """
    original = getattr(trainer, "_generate_and_score_completions", None)
    if original is None or not hasattr(trainer, "_metrics"):
        raise RuntimeError("GRPOTrainer has no _generate_and_score_completions / _metrics: not TRL 1.16.0?")

    def _generate_and_score_completions(*args: Any, **kwargs: Any) -> Any:
        output = original(*args, **kwargs)
        ratio = output.get("importance_sampling_ratio") if isinstance(output, Mapping) else None
        if ratio is not None:
            frac = importance_sampling_masked_frac(ratio, output["completion_mask"], sequence_level=sequence_level)
            mode = "train" if trainer.model.training else "eval"
            trainer._metrics[mode][IS_MASKED_FRAC_KEY].append(trainer.accelerator.gather(frac).float().mean().item())
        return output

    trainer._generate_and_score_completions = _generate_and_score_completions


# ----------------------------------------------------------------------------------------------
# Trainer


@dataclass
class TrainerBundle:
    """A built GRPOTrainer and what was learned while building it (recorded as `_runtime`)."""

    trainer: Any
    tokenizer: Any
    grpo_config: Any
    reward_names: list[str]
    reward_weights: list[float]
    runtime: dict[str, Any] = field(default_factory=dict)


def _cuda_available() -> bool:
    import torch

    return bool(torch.cuda.is_available())


def _use_cpu(cfg: Config) -> bool:
    """Tiny random models are CPU smoke tests, including on machines with a visible CUDA device."""
    return cfg.model.tiny_random or not _cuda_available()


def require_backend(cfg: Config) -> bool:
    """Check generation.backend; return whether the run uses CPU (tiny_random or no CUDA).

    Called before the run directory is touched, so a GPU config started on the laptop (or before the
    driver is up) leaves no "failed" run behind to block the grid (docs/RUNBOOK.md 5.3)."""
    use_cpu = _use_cpu(cfg)
    if cfg.generation.backend == "vllm":
        if use_cpu:
            raise BackendUnavailable("generation.backend is vllm but no CUDA device is visible; use backend hf on CPU")
        if importlib.util.find_spec("vllm") is None:
            raise BackendUnavailable("generation.backend is vllm but vLLM is not installed (requirements/gpu.lock.txt)")
    return use_cpu


def _cuda_memory(when: str) -> dict[str, float] | None:
    from rhp.callbacks import cuda_memory_stats

    stats = cuda_memory_stats()
    if stats is None:
        logger.info("CUDA memory %s: no CUDA device", when)
    else:
        logger.info("CUDA memory %s: free %.2f of %.2f GiB (torch.cuda.mem_get_info), this process allocated %.2f GiB",
                    when, stats["gpu/free_gib"], stats["gpu/total_gib"], stats["gpu/allocated_gib"])
    return stats


def prompt_token_lengths(tokenizer: Any, records: Sequence[Mapping[str, Any]]) -> list[int]:
    """Token count of each prompt, rendered exactly as TRL renders conversational prompts."""
    return [len(ids) for ids in render_chat_prompts(tokenizer, [r["prompt"] for r in records])]


def build_trainer(
    cfg: Config,
    run_dir: Path,
    *,
    data: TaskData | None = None,
    grpo_config: Any = None,
    callbacks: Sequence[Any] = (),
    tokenizer: Any = None,
) -> TrainerBundle:
    """Model, LoRA, reward functions, dataset and GRPOTrainer, plus the post-build fixes (module doc)."""
    from datasets import Dataset
    from transformers import PrinterCallback, set_seed
    from trl import GRPOTrainer

    runtime: dict[str, Any] = {}
    data = data if data is not None else build_task_data(cfg)
    records = to_records(data.train)
    tokenizer = tokenizer if tokenizer is not None else load_tokenizer(cfg)
    lengths = prompt_token_lengths(tokenizer, records)
    runtime["prompt_tokens"] = {"min": min(lengths), "max": max(lengths)}
    if cfg.generation.backend == "vllm":
        budget = cfg.generation.vllm_max_model_length
        if max(lengths) + cfg.grpo.max_completion_length > budget:
            raise ValueError(f"longest prompt {max(lengths)} + max_completion_length {cfg.grpo.max_completion_length} "
                             f"exceeds generation.vllm_max_model_length {budget}")
    funcs, weights = make_reward_functions(
        cfg.run.verifier,
        verifier_switch=cfg.run.verifier_switch,
        sample_log_path=run_dir / SAMPLES_FILE,
        sample_log_per_step=cfg.logging.sample_log_per_step,
        seed=cfg.run.seed,
    )
    if grpo_config is None:
        from rhp.config import to_grpo_config

        grpo_config = to_grpo_config(cfg, output_dir=run_dir / CHECKPOINT_DIR, reward_weights=weights,
                                     use_cpu=_use_cpu(cfg))
    if list(grpo_config.reward_weights) != weights:
        raise ValueError(f"GRPOConfig.reward_weights {grpo_config.reward_weights} != reward functions' {weights}")
    runtime["cuda_memory_at_start"] = None if grpo_config.use_cpu else _cuda_memory("at start-up")
    model = build_model(cfg, run_dir)
    runtime["model"] = {
        "class": type(model).__name__,
        "dtype": str(next(model.parameters()).dtype),
        "parameters": sum(p.numel() for p in model.parameters()),
        "revision": cfg.model.revision,
        "commit_hash": getattr(model.config, "_commit_hash", None),  # None for the tiny random model
        "name_or_path": model.name_or_path,
    }
    dataset = Dataset.from_list(records)
    overrides = vllm_engine_kwargs(cfg) if cfg.generation.backend == "vllm" else {}
    with vllm_engine_overrides(overrides):
        trainer = GRPOTrainer(
            model=model,
            reward_funcs=funcs,
            args=grpo_config,
            train_dataset=dataset,
            processing_class=tokenizer,
            peft_config=build_lora_config(cfg),
            callbacks=list(callbacks),
        )
    # TRL adds a PrinterCallback (disable_tqdm=True) that prints every logs dict; train_log.jsonl has
    # them all and rhp.callbacks.JsonlLogger prints a one-line summary instead.
    trainer.remove_callback(PrinterCallback)
    runtime["vllm_engine_overrides"] = overrides
    if cfg.generation.backend == "vllm":
        generation = trainer.vllm_generation
        if generation.model is not trainer.model:
            raise RuntimeError("TRL's vLLM generator does not hold the trainer's model")
        engine_revision = vllm_engine_revision(generation)
        runtime["vllm_engine_revision"] = engine_revision
        if engine_revision is not None and engine_revision != cfg.model.revision:
            raise RuntimeError(f"vLLM loaded {cfg.model.name} at {engine_revision}, expected {cfg.model.revision}")
        if cfg.generation.lora_sync == "out_of_place":
            install_out_of_place_lora_sync(generation)
        runtime["lora_sync"] = cfg.generation.lora_sync
        if cfg.generation.vllm_importance_sampling_correction:
            mode = cfg.generation.vllm_importance_sampling_mode
            install_importance_sampling_mask_metric(trainer, sequence_level=mode.startswith("sequence"))
            runtime["importance_sampling_mask_metric"] = IS_MASKED_FRAC_KEY
    # vLLM's engine start re-seeded python/numpy/torch/CUDA to 0 (TRL_FACTS F.4); restore run.seed.
    set_seed(cfg.run.seed)
    runtime["reseeded_after_build"] = cfg.run.seed
    logger.info("re-seeded the global RNGs with run.seed=%d after building the trainer (vLLM's engine start "
                "re-seeds them to 0; TRL seeds with set_seed(seed, device_specific=True) = seed on one process)",
                cfg.run.seed)
    runtime["cuda_memory_after_build"] = None if grpo_config.use_cpu else _cuda_memory("after building the trainer")
    trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    runtime["trainable_parameters"] = trainable
    logger.info("trainer built: %d trainable LoRA parameters; reward functions %s", trainable,
                [f.__name__ for f in funcs])
    return TrainerBundle(trainer, tokenizer, grpo_config, [f.__name__ for f in funcs], weights, runtime)


def build_callbacks(cfg: Config, run_dir: Path, status: RunStatus) -> list[Any]:
    """In this order: status, snapshots, GPU memory (adds keys to logs), JSONL logger (writes them), then
    the guards that stop the run on what the logger has just written (rhp.callbacks module doc)."""
    from rhp.callbacks import (
        AdapterSnapshotter,
        GpuMemoryMonitor,
        JsonlLogger,
        NonFiniteGuard,
        StatusWriter,
        VramFloorGuard,
    )

    return [
        StatusWriter(status),
        AdapterSnapshotter(run_dir, cfg.logging.snapshot_every),
        GpuMemoryMonitor(cfg.logging.gpu_memory_every),
        JsonlLogger(run_dir / TRAIN_LOG_FILE, total_steps=cfg.grpo.steps),
        NonFiniteGuard(),
        VramFloorGuard(),
    ]


# ----------------------------------------------------------------------------------------------
# config.resolved.yaml


@dataclass(frozen=True)
class Invocation:
    """How this process was started (recorded in _provenance)."""

    argv: list[str]
    config_path: Path
    overrides: list[str]


def _plain(value: Any) -> Any:
    """JSON round trip: enums, paths and other objects become plain YAML-safe values."""
    return json.loads(json.dumps(value, default=str))


def provenance(invocation: Invocation, env_set: Mapping[str, str]) -> dict[str, Any]:
    """versions.collect_provenance() plus the command line, the config file's hash and the environment."""
    tracked = sorted({*env_set, "HF_HOME", "CUDA_VISIBLE_DEVICES", "PYTORCH_CUDA_ALLOC_CONF", "VLLM_USE_V2_MODEL_RUNNER",
                      "VLLM_USE_FLASHINFER_SAMPLER", "VLLM_WORKER_MULTIPROC_METHOD", "CUDA_CACHE_MAXSIZE",
                      "TRITON_LIBCUDA_PATH", "HF_HUB_OFFLINE"})
    text = invocation.config_path.read_bytes()
    return {
        **collect_provenance(),
        "argv": invocation.argv,
        "config_path": str(invocation.config_path),
        "config_sha256": hashlib.sha256(text).hexdigest(),
        "overrides": invocation.overrides,
        "cwd": os.getcwd(),
        "environment": {name: os.environ.get(name) for name in tracked},
        "environment_set_by_rhp": dict(env_set),
        "written_utc": utc_now_iso(),
    }


def write_resolved_config(
    run_dir: Path,
    cfg: Config,
    *,
    data: TaskData,
    grpo_kwargs: Mapping[str, Any],
    grpo_config: Any,
    provenance_record: Mapping[str, Any],
    runtime: Mapping[str, Any] | None = None,
) -> Path:
    """config.resolved.yaml: the config sections, then _derived, _data, _grpo_kwargs (rhp's explicit
    mapping), _grpo_config (TRL's fully resolved GRPOConfig, absent for prepare-only runs), _runtime and
    _provenance. rhp.config.load_config can load it again (the underscore keys are ignored)."""
    doc: dict[str, Any] = config_to_dict(cfg)
    doc["_derived"] = dataclasses.asdict(cfg.derived)
    doc["_data"] = data.summary()
    doc["_grpo_kwargs"] = _plain(dict(grpo_kwargs))
    if grpo_config is not None:
        doc["_grpo_config"] = _plain(grpo_config.to_dict())
    doc["_runtime"] = _plain(dict(runtime or {}))
    doc["_provenance"] = _plain(dict(provenance_record))
    path = run_dir / RESOLVED_CONFIG_FILE
    dump_yaml(doc, path)
    return path


# ----------------------------------------------------------------------------------------------
# Modes


def dry_run(cfg: Config, invocation: Invocation) -> int:
    """Print the resolved GRPOConfig, the first 3 prompts as TRL renders them and the reward functions."""
    env_set = configure_environment(cfg.generation.backend)
    from rhp.config import to_grpo_config

    run_dir = cfg.run_dir()
    data = build_task_data(cfg)
    records = to_records(data.train)
    tokenizer = load_tokenizer(cfg)
    funcs, weights = make_reward_functions(cfg.run.verifier, verifier_switch=cfg.run.verifier_switch)
    use_cpu = _use_cpu(cfg)
    grpo_config = to_grpo_config(cfg, output_dir=run_dir / CHECKPOINT_DIR, reward_weights=weights, use_cpu=use_cpu)
    lengths = prompt_token_lengths(tokenizer, records)
    print(f"run directory: {run_dir}")
    print(f"model: {cfg.model.name} at revision {cfg.model.revision}")
    print(f"environment set: {env_set or 'nothing'}; use_cpu={use_cpu}")
    print("derived: " + json.dumps(dataclasses.asdict(cfg.derived)))
    print(f"data: {len(data.train)} training instances (train_seed {data.train_seed}), {len(data.test)} test instances")
    print("\n== resolved GRPOConfig")
    print(dump_yaml(_plain(grpo_config.to_dict())), end="")
    print("\n== first 3 training prompts, chat-formatted as TRL renders them (add_generation_prompt=True)")
    for i, record in enumerate(records[:3]):
        text = tokenizer.apply_chat_template(
            conversation=record["prompt"], tools=None, chat_template=None, add_generation_prompt=True, tokenize=False
        )
        print(f"--- prompt {i} (uid {record['uid']}, {lengths[i]} tokens)\n{text}")
    print(f"prompt tokens over the training set: min {min(lengths)}, max {max(lengths)}; "
          f"+ max_completion_length {cfg.grpo.max_completion_length} vs vllm_max_model_length "
          f"{cfg.generation.vllm_max_model_length}")
    print("\n== reward functions (name: weight)")
    for fn, weight in zip(funcs, weights, strict=True):
        print(f"  {fn.__name__}: {weight}")
    if cfg.generation.backend == "vllm" and use_cpu:
        print("\nnote: generation.backend is vllm but no CUDA device is visible; training would fail here")
    return EXIT_OK


def prepare(cfg: Config, invocation: Invocation) -> int:
    """config.resolved.yaml, test_set.jsonl and status "prepared"; no model, tokenizer or TRL."""
    run_dir = cfg.run_dir()
    previous = check_run_dir(run_dir, "prepare", confirmatory=cfg.run.seed in CONFIRMATORY_SEEDS)
    run_dir.mkdir(parents=True, exist_ok=True)
    data = build_task_data(cfg)
    _, weights = make_reward_functions(cfg.run.verifier, verifier_switch=cfg.run.verifier_switch)
    kwargs = grpo_config_kwargs(cfg, output_dir=run_dir / CHECKPOINT_DIR, reward_weights=weights, use_cpu=False)
    write_jsonl(run_dir / TEST_SET_FILE, to_records(data.test))
    write_resolved_config(
        run_dir, cfg, data=data, grpo_kwargs=kwargs, grpo_config=None,
        provenance_record=provenance(invocation, {}),
        runtime={"mode": "prepare_only", "note": "no model loaded and no GRPOConfig built"},
    )
    RunStatus.start(run_dir / STATUS_FILE, state="prepared", previous=previous)
    logger.info("prepared %s (%d test instances); evaluate step 0 with python -m rhp.eval_countdown --run-dir %s --steps 0",
                run_dir, len(data.test), run_dir)
    print(run_dir)
    return EXIT_OK


def train(cfg: Config, invocation: Invocation, *, resume: bool, allow_code_change: bool = False) -> int:
    """One training run (module docstring); exceptions are recorded in status.json and re-raised.

    Nothing is written before the backend check, the run-directory check and (resume) the config and
    code checks have passed, so a refused or impossible start leaves the directory as it was."""
    env_set = configure_environment(cfg.generation.backend)
    use_cpu = require_backend(cfg)
    run_dir = cfg.run_dir()
    previous = check_run_dir(run_dir, "resume" if resume else "train", confirmatory=cfg.run.seed in CONFIRMATORY_SEEDS)
    record = provenance(invocation, env_set)
    checkpoint: Path | None = None
    if resume:
        check_resume_config(run_dir, cfg)
        checkpoint = latest_checkpoint(run_dir)
        if checkpoint is None:
            logger.warning("%s: no complete checkpoint; --resume restarts from step 0 in place", run_dir)
        record = resume_provenance(run_dir, record, resumed_from_step=_checkpoint_step(checkpoint),
                                   allow_code_change=allow_code_change)
    run_dir.mkdir(parents=True, exist_ok=True)
    startup_failures = 0
    if not resume and previous is not None and previous.get("state") == "failed":  # check_run_dir: never trained
        startup_failures = archive_startup_failure(run_dir, previous)
        logger.warning("%s: restarting a run that failed before training started (start-up failure %d, archived "
                       "in %s)", run_dir, startup_failures, STARTUP_FAILURES_FILE)
    resumed_from = _checkpoint_step(checkpoint) if resume else None
    status = RunStatus.start(run_dir / STATUS_FILE, state="running", resumed=resume, previous=previous,
                             resumed_from_step=resumed_from, startup_failures=startup_failures)
    started = time.monotonic()
    try:
        if resume:
            moved = set_aside_abandoned_samples(run_dir, resumed_from or 0)
            logger.info("resuming %s from %s (%d abandoned samples.jsonl rows moved to %s)", run_dir,
                        checkpoint or "step 0", moved, ABANDONED_SAMPLES_FILE)
        from rhp.config import to_grpo_config

        data = build_task_data(cfg)
        _, weights = make_reward_functions(cfg.run.verifier, verifier_switch=cfg.run.verifier_switch)
        kwargs = grpo_config_kwargs(cfg, output_dir=run_dir / CHECKPOINT_DIR, reward_weights=weights, use_cpu=use_cpu)
        grpo_config = to_grpo_config(cfg, output_dir=run_dir / CHECKPOINT_DIR, reward_weights=weights, use_cpu=use_cpu)
        write_jsonl(run_dir / TEST_SET_FILE, to_records(data.test))
        resume_from = None if checkpoint is None else str(checkpoint)
        write_resolved_config(run_dir, cfg, data=data, grpo_kwargs=kwargs, grpo_config=grpo_config,
                              provenance_record=record, runtime={"mode": "train", "resume_from": resume_from})
        bundle = build_trainer(cfg, run_dir, data=data, grpo_config=grpo_config,
                               callbacks=build_callbacks(cfg, run_dir, status))
        # From here on nothing needs the Hub: without HF_HUB_OFFLINE every checkpoint save would query it
        # (hub_offline). _runtime records the switch and the value it replaced (_provenance has the start's).
        with hub_offline() as hub_before:
            runtime = {"mode": "train", "resume_from": resume_from, "use_cpu": use_cpu, **bundle.runtime,
                       "hf_hub_offline": {"during_training": "1", "before": hub_before}}
            write_resolved_config(run_dir, cfg, data=data, grpo_kwargs=kwargs, grpo_config=grpo_config,
                                  provenance_record=record, runtime=runtime)
            bundle.trainer.train(resume_from_checkpoint=None if checkpoint is None else str(checkpoint))
        final_step = bundle.trainer.state.global_step
        if final_step != cfg.grpo.steps:
            raise RuntimeError(f"training stopped at step {final_step} of {cfg.grpo.steps}")
        from rhp.callbacks import ADAPTER_FILES, snapshot_dir

        final = snapshot_dir(run_dir, final_step)
        missing = [name for name in ADAPTER_FILES if not (final / name).is_file()]
        if missing:
            raise RuntimeError(f"final snapshot {final} lacks {missing}")
        status.write(state="done", last_step=final_step, finished_utc=utc_now_iso())
        logger.info("done: %s, %d steps in %.0f s", run_dir, final_step, time.monotonic() - started)
        return EXIT_OK
    except BaseException:
        status.write(state="failed", error=traceback.format_exc(), finished_utc=utc_now_iso())
        raise


# ----------------------------------------------------------------------------------------------
# CLI


def build_parser() -> argparse.ArgumentParser:
    """The command-line interface (module docstring)."""
    parser = argparse.ArgumentParser(
        prog="python -m rhp.train",
        description="Train one GRPO run (SPEC 8.2) into {out_root}/{grid}/{verifier}/beta{beta}/seed{seed}/.",
        epilog="exit codes: 0 ok, 1 training failed, 2 bad config, arguments or backend, 3 run directory state refuses",
    )
    parser.add_argument("--config", required=True, type=Path, help="YAML config (base_config chains allowed)")
    parser.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE",
                        help="override a config value (YAML-parsed), repeatable, e.g. --set grpo.beta=0.05")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true",
                      help="continue a crashed or failed run from its last checkpoint (never for seeds 0-9)")
    mode.add_argument("--dry-run", action="store_true", help="print the resolved setup without loading a model")
    mode.add_argument("--prepare-only", action="store_true",
                      help="write config.resolved.yaml, test_set.jsonl and status 'prepared'; load no model")
    parser.add_argument("--allow-code-change", action="store_true",
                        help="with --resume: continue although the python, git commit or package versions differ "
                             "from the attempt that wrote the checkpoint (recorded in _provenance.resumes)")
    parser.add_argument("--log-level", default="INFO", help="logging level (default INFO)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point; returns the exit code (training errors propagate after status.json says failed)."""
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(raw_argv)
    if args.allow_code_change and not args.resume:
        parser.error("--allow-code-change only applies to --resume")
    logging.basicConfig(level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        cfg = load_config(args.config, args.set)
    except ConfigError as err:
        print(f"error: {err}", file=sys.stderr)
        return EXIT_USAGE
    invocation = Invocation(argv=["-m", "rhp.train", *raw_argv], config_path=args.config.resolve(), overrides=list(args.set))
    try:
        if args.dry_run:
            return dry_run(cfg, invocation)
        if args.prepare_only:
            return prepare(cfg, invocation)
        return train(cfg, invocation, resume=args.resume, allow_code_change=args.allow_code_change)
    except BackendUnavailable as err:
        logger.error("%s", err)
        print(f"error: {err}", file=sys.stderr)
        return EXIT_USAGE
    except RunDirRefused as err:
        logger.error("%s", err)
        print(f"refused: {err}", file=sys.stderr)
        return EXIT_REFUSED


if __name__ == "__main__":
    sys.exit(main())
