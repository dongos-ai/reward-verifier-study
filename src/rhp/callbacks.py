"""TrainerCallbacks used by rhp.train (SPEC 6, 8.2).

  StatusWriter        keeps status.json's last_step / last_checkpoint_step current during training
                      (the file itself is rhp.train.RunStatus)
  GpuMemoryMonitor    adds gpu/* memory keys to the step's log row every N steps (no-op without CUDA)
  JsonlLogger         every TRL log event -> one train_log.jsonl row (+ step, epoch, wall_time_s)
  NonFiniteGuard      stops training when a step's loss or grad_norm is NaN or infinite (PREREG 8)
  VramFloorGuard      stops training when the logged free VRAM stays below the 1.5 GiB floor (R9)
  AdapterSnapshotter  snapshots/step_NNNN/ (PEFT adapter only) every N steps and at the end
  GlobalStepTracker   a step source for the reward functions, should TRL stop passing trainer_state

Callback order matters in on_log: GpuMemoryMonitor adds keys to the `logs` dict, so it must be
registered before JsonlLogger, and the guards read the row JsonlLogger has just written, so they
come after it (rhp.train.build_callbacks does both). HF's CallbackHandler calls callbacks in
registration order (transformers/trainer_callback.py). A guard stops a run by raising TrainingHalted
from on_log: transformers calls on_log after the step's optimizer update and on_step_end, and before
the step's checkpoint, so no checkpoint holds the bad state, and rhp.train records status "failed"
with the traceback.

Like rhp.train, this module exists to plug into the HF Trainer, so it imports transformers at import
time; the light modules (rewards, config) never import it.
"""
from __future__ import annotations

import logging
import math
import os
import shutil
import time
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any, Protocol

from transformers import TrainerCallback

from rhp.io_utils import append_jsonl

__all__ = [
    "ADAPTER_FILES",
    "MIN_FREE_VRAM_GIB",
    "AdapterSnapshotter",
    "GlobalStepTracker",
    "GpuMemoryMonitor",
    "JsonlLogger",
    "NonFiniteGuard",
    "StatusWriter",
    "TrainingHalted",
    "VramFloorGuard",
    "cuda_memory_stats",
    "snapshot_dir",
]

logger = logging.getLogger(__name__)

ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
# Device-level free VRAM no GPU job may go below (docs/ENV_NOTES.md R8, R9; scripts/preflight.py
# MIN_FREE_VRAM_GIB guards its child processes with the same floor).
MIN_FREE_VRAM_GIB = 1.5
# Keys shown in the one-line per-step summary of stdout.log (when present in the log row).
_CONSOLE_KEYS = (
    ("reward", "reward"),
    ("rewards/gold/mean", "gold"),
    ("rewards/hit/mean", "hit"),
    ("rewards/x_foreign/mean", "x_foreign"),
    ("rewards/x_reuse/mean", "x_reuse"),
    ("rewards/x_omission/mean", "x_omission"),
    ("frac_reward_zero_std", "zero_std"),
    ("completions/mean_length", "len"),
    ("completions/clipped_ratio", "clipped"),
    ("kl", "kl"),
    ("grad_norm", "grad_norm"),
    ("step_time", "s"),
)


class StatusSink(Protocol):
    """What StatusWriter needs from rhp.train.RunStatus: an atomic `write(**changes)`."""

    def write(self, **changes: Any) -> None: ...


class StatusWriter(TrainerCallback):
    """Keeps last_step (every optimizer step) and last_checkpoint_step (every save) current."""

    def __init__(self, status: StatusSink) -> None:
        self.status = status

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        self.status.write(last_step=state.global_step)

    def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        self.status.write(last_step=state.global_step, last_checkpoint_step=state.global_step)


def cuda_memory_stats() -> dict[str, float] | None:
    """Device memory in GiB: device-level free/total (mem_get_info sees every process, the desktop
    included) and this process's allocator counters; the max_* values are peaks since the last
    torch.cuda.reset_peak_memory_stats(). None without CUDA. NVML is not needed: mem_get_info is
    already device-level, and NVML's per-process data does not exist under WSL2 (ENV_NOTES R8)."""
    import torch

    if not torch.cuda.is_available():
        return None
    gib = float(2**30)
    free, total = torch.cuda.mem_get_info()
    return {
        "gpu/free_gib": free / gib,
        "gpu/total_gib": total / gib,
        "gpu/allocated_gib": torch.cuda.memory_allocated() / gib,
        "gpu/reserved_gib": torch.cuda.memory_reserved() / gib,
        "gpu/max_allocated_gib": torch.cuda.max_memory_allocated() / gib,
        "gpu/max_reserved_gib": torch.cuda.max_memory_reserved() / gib,
    }


def _reset_cuda_peaks() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


class GpuMemoryMonitor(TrainerCallback):
    """Adds gpu/* keys (cuda_memory_stats) to the log row of every `every`-th optimizer step.

    The max_* keys are window peaks: the counters are reset after each report, so a row's peak covers
    the steps since the previous report (generation, scoring and the update). vLLM's colocated KV
    cache is allocated through torch, so it is included. Must be registered before JsonlLogger.
    `probe` and `reset` replace the CUDA queries in tests; CPU runs and hosts without CUDA do nothing.
    """

    def __init__(self, every: int, *, probe: Callable[[], dict[str, float] | None] = cuda_memory_stats,
                 reset: Callable[[], None] = _reset_cuda_peaks) -> None:
        if every < 1:
            raise ValueError(f"every must be >= 1, got {every}")
        self.every = every
        self._probe = probe
        self._reset = reset
        self.enabled = True

    def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        self.enabled = not bool(getattr(args, "use_cpu", False))
        if not self.enabled:
            logger.info("CPU training: GPU memory logging is off")
            return
        stats = self._probe()
        if stats is None:
            self.enabled = False
            logger.info("no CUDA device: GPU memory logging is off")
            return
        logger.info("GPU memory at train start: %s", ", ".join(f"{k}={v:.2f}" for k, v in stats.items()))
        self._reset()

    def on_log(self, args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **kwargs: Any) -> None:
        if (not self.enabled or getattr(args, "use_cpu", False) or logs is None or "loss" not in logs
                or state.global_step % self.every):
            return
        stats = self._probe()
        if stats is None:
            return
        logs.update(stats)
        self._reset()


def _jsonable(value: Any) -> Any:
    """Plain JSON value of a logged item (torch / numpy scalars become Python numbers)."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    item = getattr(value, "item", None)
    if callable(item):
        return item()
    return str(value)


class JsonlLogger(TrainerCallback):
    """One train_log.jsonl row per TRL log event: every entry of TRL's `logs` dict, keys exactly as
    TRL emits them (docs/TRL_FACTS.md D), plus "step" (state.global_step), "epoch" and "wall_time_s"
    (seconds since this process started training; a resumed run restarts the clock). Non-finite
    values are kept (json writes NaN), because a NaN loss is information. Each row is flushed on its
    own, so a crash loses at most the line in flight. Step rows also get a one-line summary in the log.
    """

    def __init__(self, path: Path, *, total_steps: int | None = None) -> None:
        self.path = Path(path)
        self.total_steps = total_steps
        self._t0 = time.monotonic()

    def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        self._t0 = time.monotonic()

    def on_log(self, args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **kwargs: Any) -> None:
        if logs is None:
            return
        row = {str(k): _jsonable(v) for k, v in logs.items()}
        row["step"] = state.global_step
        row["epoch"] = _jsonable(state.epoch)
        row["wall_time_s"] = round(time.monotonic() - self._t0, 3)
        append_jsonl(self.path, row)
        if "loss" in logs:
            logger.info("%s", self.summary(row))

    def summary(self, row: Mapping[str, Any]) -> str:
        """`step 12/300 | reward 0.231 | gold 0.120 | ...` from a step row."""
        total = f"/{self.total_steps}" if self.total_steps else ""
        parts = [f"step {row['step']}{total}"]
        for key, label in _CONSOLE_KEYS:
            value = row.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                parts.append(f"{label} {value:.4g}" if math.isfinite(value) else f"{label} {value}")
        return " | ".join(parts)


class TrainingHalted(RuntimeError):
    """A guard callback stopped training; the message says why (rhp.train stores it in status.json)."""


def _number(value: Any) -> float | None:
    """A logged value as a float when it is a real number (torch / numpy scalars included), else None."""
    value = _jsonable(value)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


class NonFiniteGuard(TrainerCallback):
    """Raises TrainingHalted when a step row's loss or grad_norm is NaN or infinite.

    PREREG section 8 treats a non-finite loss or gradient norm as a crash. By the time it is logged the
    update has already written it into the adapter, so every later step would train on garbage while the
    run could still end "done". Needs GRPOConfig.logging_nan_inf_filter=False (rhp.config sets it):
    with transformers' default a non-finite micro-batch loss is logged as the mean of the earlier ones.
    Register after JsonlLogger, so that the offending row is in train_log.jsonl.
    """

    KEYS = ("loss", "grad_norm")

    def on_log(self, args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **kwargs: Any) -> None:
        if not logs or "loss" not in logs:
            return
        bad = {key: number for key in self.KEYS
               if (number := _number(logs.get(key))) is not None and not math.isfinite(number)}
        if bad:
            details = ", ".join(f"{key} {value}" for key, value in bad.items())
            raise TrainingHalted(f"step {state.global_step}: non-finite {details}; a non-finite loss or gradient "
                                 "norm is a crash (PREREG section 8)")


class VramFloorGuard(TrainerCallback):
    """Raises TrainingHalted when the logged free VRAM (gpu/free_gib, from GpuMemoryMonitor) is below
    `floor_gib` in `patience` consecutive step rows that carry it.

    Exhausting VRAM under WSL2 has been reported to crash the Windows host (ENV_NOTES R9); scripts/
    preflight.py guards only its own child processes, so this is the guard of every grid run. The value
    is device-level (torch.cuda.mem_get_info: other processes and the desktop included) and is read after
    the step, while PyTorch's caching allocator still holds what the step reserved. Two readings by
    default, so that one transient dip caused by another process does not end a run. Rows without the
    key (no CUDA, or between logging.gpu_memory_every reports) neither count nor reset the streak.
    Register after JsonlLogger.
    """

    def __init__(self, floor_gib: float = MIN_FREE_VRAM_GIB, *, patience: int = 2) -> None:
        if not floor_gib > 0:
            raise ValueError(f"floor_gib must be > 0, got {floor_gib}")
        if patience < 1:
            raise ValueError(f"patience must be >= 1, got {patience}")
        self.floor_gib = floor_gib
        self.patience = patience
        self.low_streak = 0

    def on_log(self, args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **kwargs: Any) -> None:
        if not logs or "loss" not in logs:
            return
        free = _number(logs.get("gpu/free_gib"))
        if free is None:
            return
        self.low_streak = self.low_streak + 1 if free < self.floor_gib else 0
        if self.low_streak >= self.patience:
            raise TrainingHalted(
                f"step {state.global_step}: free VRAM {free:.2f} GiB, below the {self.floor_gib} GiB floor in "
                f"{self.low_streak} consecutive readings; exhausting VRAM under WSL2 can crash the Windows host "
                "(ENV_NOTES R9). Close other GPU programs, or lower grpo.micro_batch_size or "
                "generation.vllm_gpu_memory_utilization (docs/RUNBOOK.md 3.2)"
            )


def snapshot_dir(run_dir: Path, step: int) -> Path:
    """snapshots/step_NNNN (SPEC 6)."""
    return Path(run_dir) / "snapshots" / f"step_{step:04d}"


class AdapterSnapshotter(TrainerCallback):
    """PEFT adapter snapshots (adapter_config.json + adapter_model.safetensors, no base weights) at
    every multiple of `every`, at each step in `extra_steps` and at the end of training.

    Each snapshot is written to a temporary directory and moved into place, so a snapshot directory
    is either complete or absent (rhp.eval_countdown also skips incomplete ones). A snapshot that
    already exists is replaced: after a resume from checkpoint N, snapshots of steps > N belong to
    the abandoned attempt and are superseded by the replayed ones.
    """

    def __init__(self, run_dir: Path, every: int, *, extra_steps: Iterable[int] = ()) -> None:
        if every < 1:
            raise ValueError(f"every must be >= 1, got {every}")
        self.run_dir = Path(run_dir)
        self.every = every
        self.extra_steps = frozenset(extra_steps)
        self.saved: list[int] = []

    def on_step_end(self, args: Any, state: Any, control: Any, model: Any = None, **kwargs: Any) -> None:
        step = state.global_step
        if step % self.every == 0 or step in self.extra_steps:
            self.save(model, step)

    def on_train_end(self, args: Any, state: Any, control: Any, model: Any = None, **kwargs: Any) -> None:
        if state.global_step not in self.saved:
            self.save(model, state.global_step)

    def save(self, model: Any, step: int) -> Path:
        """Write snapshots/step_NNNN for `model` (a peft.PeftModel) and return its path."""
        if model is None or not hasattr(model, "peft_config"):
            raise TypeError(f"snapshots need the PEFT model, got {type(model).__name__}")
        target = snapshot_dir(self.run_dir, step)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.parent / f".{target.name}.tmp-{os.getpid()}"
        if tmp.exists():
            shutil.rmtree(tmp)
        # No copies of the base embedding layers: rhp never resizes the vocabulary, so the base model at
        # model.revision has the run's embeddings, and all-linear leaves lm_head and embed_tokens out of the
        # adapter. PEFT's default "auto" would look the base model's config.json up on the Hub and load its
        # config from the main branch, with no revision, at every snapshot (peft/utils/save_and_load.py:298-332;
        # rhp.train.hub_offline).
        model.save_pretrained(str(tmp), save_embedding_layers=False)
        missing = [name for name in ADAPTER_FILES if not (tmp / name).is_file()]
        full_weights = sorted(p.name for p in tmp.glob("model*.safetensors"))
        if missing or full_weights:
            shutil.rmtree(tmp)
            raise RuntimeError(f"adapter snapshot for step {step} lacks {missing} or holds base weights {full_weights}")
        if target.exists():  # a resumed run replays this step: keep only the new adapter
            stale = target.parent / f".{target.name}.stale-{os.getpid()}"
            os.replace(target, stale)
            os.replace(tmp, target)
            shutil.rmtree(stale)
        else:
            os.replace(tmp, target)
        self.saved.append(step)
        logger.info("saved adapter snapshot %s", target)
        return target


class GlobalStepTracker(TrainerCallback):
    """trainer_state.global_step as seen by the trainer loop, as a callable step source.

    TRL 1.16.0 passes `trainer_state` to reward functions, which rhp.rewards uses by default; this
    tracker is the documented fallback (SPEC 8.2) and a cross-check in the tests. HF's loop calls
    on_step_begin before the first micro-batch of each optimizer step, and TRL generates and scores
    inside that first micro-batch, so at scoring time the tracker holds the same value as
    trainer_state.global_step. on_train_begin covers a resumed run (global_step = checkpoint step).
    """

    def __init__(self) -> None:
        self.global_step = 0

    def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        self.global_step = state.global_step

    def on_step_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        self.global_step = state.global_step

    def __call__(self) -> int:
        return self.global_step
