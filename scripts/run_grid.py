#!/usr/bin/env python3
"""Run a grid of rhp runs one after the other on the GPU (SPEC 8.2).

    python scripts/run_grid.py configs/grids/main.yaml [--dry-run] [--only AXIS=VALUE[,VALUE]] [--max-runs N]
        [--continue-on-error] [--resume] [--eval] [--eval-args "ARGS"] [--set SECTION.KEY=VALUE] [--accept-drift]
        [--no-gpu-lock]

Grid file (configs/grids/*.yaml):

    grid: main                      # name; runs go below {run.out_root}/{grid}/, index at {run.out_root}/{grid}/index.json
    role: confirmatory              # confirmatory (every seed in 0-9) | pilot (every seed in 100-109), enforced (SPEC 7)
    base_config: configs/base.yaml  # resolved next to the grid file first, then under the repository root
    mode: train                     # train | calib (step-0 evaluation of the untrained base model, no training)
    order: seed-major               # seed-major (seeds outermost: stopping early leaves complete seeds) | declared
    axes:                           # expanded in the declared order; the first axis is the outermost loop
      verifier: [gold, leaky, patched]
      seed: [0, 1, 2, 3, 4]
    overrides: {grpo.steps: 300}    # applied to every run (dotted config keys)
    eval_args: [--gpu-memory-utilization, "0.60"]   # extra rhp.eval_countdown arguments (calib mode, --eval)

Axis names: verifier (run.verifier), seed (run.seed), beta (grpo.beta), lr / learning_rate
(grpo.learning_rate), model (model.name), or any dotted config key. Values are a list, or a mapping
from a label to a value or to a mapping of dotted overrides (named settings such as task A / B).
verifier, seed and beta already name the run directory (SPEC 6). Any other axis makes each run a
variant of the grid: its run.grid becomes "{grid}-{labels}" and its run.out_root "{out_root}/{grid}",
e.g. runs/pilot_lr/pilot_lr-lr1e-4/gold/beta0/seed100/. The last four path components then still
match the config, so rhp.analysis treats every variant as its own arm, and every run stays below
runs/{grid}/ where make status / eval-all and the RUNBOOK snippets look.

Each run is resolved with rhp.config exactly as the subprocess will resolve it (the same base config
and the same --set strings), so the printed run directories are the real ones.

train mode: `python -m rhp.train --config BASE --set k=v ...` per run, output appended to the run's
stdout.log. A run whose status.json says "done" is skipped. A "failed" run that never started
training (rhp.train.training_outputs: no train_log.jsonl or samples.jsonl, no checkpoints/checkpoint-N
and no snapshots/step_NNNN; the engine did not start, say) is trained like a new one; rhp.train
archives its old status (a start-up failure). Any other "running" (crashed) or "failed" run is
reported as blocked and never touched. In a confirmatory grid it is moved to runs/_failed/ and rerun
once from scratch, never resumed, so --resume is refused there (docs/RUNBOOK.md 5.3, PREREG 8,
DECISIONS A.18); in a pilot grid --resume continues it (rhp.train --resume), or it is moved aside.
--eval runs `python -m rhp.eval_countdown --run-dir DIR` on every done run afterwards.
calib mode: `python -m rhp.train ... --prepare-only` (config.resolved.yaml, test_set.jsonl; no model),
then `python -m rhp.eval_countdown --run-dir DIR --steps 0 --step0-n-samples K` with K =
eval.step0_n_samples. A run is done when eval/step_0000.json exists.

Config drift: before anything runs, every done run of the grid, selected or not (--eval touches the
selected ones), is compared with the grid's current expansion the way rhp.train compares a resume: its
config.resolved.yaml is built again and compared key by key; a stored config that is missing or no
longer builds counts as a difference. A difference in SPEED_ONLY_KEYS (grpo.micro_batch_size,
generation.vllm_gpu_memory_utilization) is printed as a warning: PREREG 8 lets a grid continue after
such a change, as a logged deviation. Any other difference blocks the run, and the grid then starts
nothing (exit 1): a grid never mixes configurations, a change that can alter the numerics restarts the
whole grid (PREREG 8, docs/RUNBOOK.md 5.3). --accept-drift continues anyway, with a warning per run.

Locks: {out_root}/.run_grid.lock (two grids never run at once, on every OS) and, on Linux, the
Makefile's GPU lock {out_root}/.gpu.lock (fcntl.flock, the same lock flock(1) takes): when make started
this script under `flock runs/.gpu.lock`, the lock's file descriptor was inherited and is already
ours; otherwise run_grid takes it, so a grid started by hand never shares the GPU with a make target.
A held lock ends the script at once with exit code 75, like the Makefile's flock. Every command gets
the descriptors of both locks (POSIX pass_fds), so they stay held while a training process lives, even
when run_grid itself is killed. SIGTERM and SIGHUP stop the running command first (SIGTERM, SIGKILL
after CHILD_STOP_GRACE_S), then run_grid releases the locks and exits with 128 + the signal number.

Exit codes: 0 every attempted run succeeded and none was blocked; 1 a run failed or was blocked;
2 bad grid file or arguments; 75 a lock is held by another job; 128 + N stopped by signal N (143 for
SIGTERM, 129 for SIGHUP).
"""
from __future__ import annotations

import argparse
import contextlib
import itertools
import json
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from rhp.config import Config, ConfigError, load_config, load_raw_config
from rhp.io_utils import read_json, utc_now_iso, write_json
# light: rhp.train imports torch, TRL and vLLM only inside functions
from rhp.train import config_differences, load_stored_config, training_outputs

REPO_ROOT = Path(__file__).resolve().parents[1]
EXIT_OK, EXIT_FAILED, EXIT_USAGE, EXIT_LOCKED = 0, 1, 2, 75
AXIS_ALIASES = {
    "verifier": "run.verifier",
    "seed": "run.seed",
    "beta": "grpo.beta",
    "lr": "grpo.learning_rate",
    "learning_rate": "grpo.learning_rate",
    "model": "model.name",
}
IDENTITY_KEYS = frozenset({"run.verifier", "run.seed", "grpo.beta"})  # already part of the run directory
GRID_KEYS = ("grid", "role", "base_config", "mode", "order", "axes", "overrides", "eval_args")
SEED_RANGES = {"confirmatory": range(0, 10), "pilot": range(100, 110)}
# Config keys in which a done run may differ from the grid's current expansion: they change speed and
# memory, not the update, and PREREG 8 lets a grid continue after such a change (a logged deviation).
SPEED_ONLY_KEYS = frozenset({"grpo.micro_batch_size", "generation.vllm_gpu_memory_utilization"})
# SIGTERM and SIGHUP stop the grid; the running command gets this long to exit after SIGTERM, then SIGKILL.
STOP_SIGNALS = tuple(getattr(signal, name) for name in ("SIGTERM", "SIGHUP") if hasattr(signal, name))
CHILD_STOP_GRACE_S = 60.0
_LABEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]*$")
_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)+$")


class GridError(ValueError):
    """The grid file or the command line is invalid."""


class LockHeld(RuntimeError):
    """Another job holds a lock this grid needs."""


class GridTerminated(BaseException):
    """run_grid received SIGTERM or SIGHUP (raised by the handler of terminate_on_signals). A BaseException,
    like KeyboardInterrupt, so that no `except Exception` on the way swallows it."""

    def __init__(self, signum: int) -> None:
        self.signum = signum
        super().__init__(f"received {signal.Signals(signum).name}")


# ----------------------------------------------------------------------------------------------
# Grid files


@dataclass(frozen=True)
class AxisValue:
    """One value of an axis: its label (used in names and by --only) and the overrides it sets."""

    label: str
    overrides: dict[str, Any]
    value: Any  # the value as written (a scalar for list axes, the setting for named ones)


@dataclass(frozen=True)
class Axis:
    """A grid axis; `identity` axes only touch keys that already name the run directory."""

    name: str
    values: tuple[AxisValue, ...]

    @property
    def identity(self) -> bool:
        return all(set(v.overrides) <= IDENTITY_KEYS for v in self.values)


@dataclass(frozen=True)
class GridSpec:
    """A parsed grid file."""

    path: Path
    name: str
    role: str
    base_config: Path
    mode: str
    order: str
    axes: tuple[Axis, ...]
    overrides: dict[str, Any]
    eval_args: tuple[str, ...]


def _format_value(value: Any) -> str:
    return f"{value:g}" if isinstance(value, float) else str(value)


def _check_key(key: str, where: str) -> str:
    if not isinstance(key, str) or not _KEY_RE.match(key):
        raise GridError(f"{where}: {key!r} is not a dotted config key such as grpo.beta")
    return key


def _parse_axis(name: str, spec: Any, where: str) -> Axis:
    key = AXIS_ALIASES.get(name, name)
    values: list[AxisValue] = []
    if isinstance(spec, list):
        _check_key(key, f"{where}.axes.{name}")
        for value in spec:
            if isinstance(value, (dict, list)):
                raise GridError(f"{where}.axes.{name}: list values must be scalars; use a mapping for named settings")
            label = _format_value(value) if key in IDENTITY_KEYS else f"{name}{_format_value(value)}"
            values.append(AxisValue(label, {key: value}, value))
    elif isinstance(spec, Mapping):
        for label, setting in spec.items():
            label = str(label)
            if isinstance(setting, Mapping):
                overrides = {_check_key(k, f"{where}.axes.{name}.{label}"): v for k, v in setting.items()}
            else:
                overrides = {_check_key(key, f"{where}.axes.{name}"): setting}
            values.append(AxisValue(label, overrides, setting))
    else:
        raise GridError(f"{where}.axes.{name}: expected a list of values or a mapping of named settings")
    if not values:
        raise GridError(f"{where}.axes.{name}: no values")
    labels = [v.label for v in values]
    bad = [label for label in labels if not _LABEL_RE.match(label)]
    if bad:
        raise GridError(f"{where}.axes.{name}: labels {bad} must be letters, digits, '.', '_', '+' or '-'")
    if len(set(labels)) != len(labels):
        raise GridError(f"{where}.axes.{name}: duplicate labels {labels}")
    return Axis(name, tuple(values))


def _resolve_path(ref: str, declaring_file: Path) -> Path:
    path = Path(ref)
    candidates = [path] if path.is_absolute() else [declaring_file.parent / path, REPO_ROOT / path]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise GridError(f"{declaring_file}: base_config {ref!r} not found (tried {', '.join(map(str, candidates))})")


def load_grid(path: str | Path) -> GridSpec:
    """Parse and check a grid file (module docstring)."""
    file = Path(path).resolve()
    if not file.is_file():
        raise GridError(f"grid file {file} does not exist")
    with open(file, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise GridError(f"{file}: the top level must be a mapping")
    unknown = sorted(set(data) - set(GRID_KEYS))
    if unknown:
        raise GridError(f"{file}: unknown keys {unknown} (allowed: {', '.join(GRID_KEYS)})")
    for required in ("grid", "role", "base_config", "axes"):
        if required not in data:
            raise GridError(f"{file}: '{required}' is required")
    name = data["grid"]
    if not isinstance(name, str) or not _LABEL_RE.match(name):
        raise GridError(f"{file}: grid name {name!r} must be letters, digits, '.', '_', '+' or '-'")
    role = data["role"]
    if role not in SEED_RANGES:
        raise GridError(f"{file}: role must be one of {sorted(SEED_RANGES)}, got {role!r}")
    mode = data.get("mode", "train")
    if mode not in ("train", "calib"):
        raise GridError(f"{file}: mode must be train or calib, got {mode!r}")
    order = data.get("order", "seed-major")
    if order not in ("seed-major", "declared"):
        raise GridError(f"{file}: order must be seed-major or declared, got {order!r}")
    axes_spec = data["axes"]
    if not isinstance(axes_spec, Mapping) or not axes_spec:
        raise GridError(f"{file}: axes must be a non-empty mapping")
    axes = tuple(_parse_axis(str(n), s, str(file)) for n, s in axes_spec.items())
    touched: dict[str, str] = {}
    for axis in axes:
        for key in {k for v in axis.values for k in v.overrides}:
            if key in touched:
                raise GridError(f"{file}: axes {touched[key]} and {axis.name} both set {key}")
            touched[key] = axis.name
    overrides = data.get("overrides") or {}
    if not isinstance(overrides, Mapping):
        raise GridError(f"{file}: overrides must be a mapping of dotted keys")
    for key in overrides:
        _check_key(key, f"{file}.overrides")
        if key in touched:
            raise GridError(f"{file}: overrides.{key} is also set by axis {touched[key]}")
    eval_args = data.get("eval_args") or []
    if not isinstance(eval_args, list) or not all(isinstance(a, (str, int, float)) for a in eval_args):
        raise GridError(f"{file}: eval_args must be a list of command-line words")
    return GridSpec(
        path=file,
        name=name,
        role=role,
        base_config=_resolve_path(str(data["base_config"]), file),
        mode=mode,
        order=order,
        axes=axes,
        overrides=dict(overrides),
        eval_args=tuple(str(a) for a in eval_args),
    )


# ----------------------------------------------------------------------------------------------
# Expansion


def yaml_scalar(value: Any) -> str:
    """A value as YAML flow text that rhp.config.parse_override reads back identically."""
    text = yaml.safe_dump([value], default_flow_style=True, width=10**9).strip()
    return text[1:-1]


@dataclass
class PlannedRun:
    """One run of the grid, resolved."""

    index: int
    labels: dict[str, str]  # axis name -> label
    overrides: dict[str, Any]  # every dotted override passed with --set
    config: Config
    run_dir: Path
    set_args: list[str] = field(default_factory=list)
    state: str = "new"  # new | prepared | running | failed | done (calib: done = step-0 eval exists)
    outcome: dict[str, Any] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return ", ".join(f"{k}={v}" for k, v in self.labels.items())


def ordered_axes(spec: GridSpec) -> list[Axis]:
    """Axes in loop order (outermost first): seed first for seed-major, otherwise as declared."""
    axes = list(spec.axes)
    if spec.order == "seed-major":
        seeds = [a for a in axes if set(k for v in a.values for k in v.overrides) == {"run.seed"}]
        axes = seeds + [a for a in axes if a not in seeds]
    return axes


def _base_out_root(spec: GridSpec, extra: Mapping[str, Any]) -> str:
    raw = load_raw_config(spec.base_config)
    for key, value in {**spec.overrides, **extra}.items():
        if key == "run.out_root":
            return str(value)
    return str((raw.get("run") or {}).get("out_root", "runs"))


def expand(spec: GridSpec, extra_overrides: Mapping[str, Any] | None = None) -> list[PlannedRun]:
    """Every run of the grid in execution order, each resolved with rhp.config."""
    extra = dict(extra_overrides or {})
    out_root = _base_out_root(spec, extra)
    variant_axes = [a.name for a in spec.axes if not a.identity]
    axes = ordered_axes(spec)
    runs: list[PlannedRun] = []
    for index, combo in enumerate(itertools.product(*(a.values for a in axes))):
        by_axis = dict(zip((a.name for a in axes), combo, strict=True))
        labels = {a.name: by_axis[a.name].label for a in spec.axes}  # declared order in names
        overrides: dict[str, Any] = {**spec.overrides, **extra}
        for value in combo:
            overrides.update(value.overrides)
        if variant_axes:
            variant = "-".join(labels[name] for name in variant_axes)
            overrides["run.grid"] = f"{spec.name}-{variant}"
            overrides["run.out_root"] = (Path(out_root) / spec.name).as_posix()
        else:
            overrides["run.grid"] = spec.name
        set_args = [f"{key}={yaml_scalar(value)}" for key, value in overrides.items()]
        try:
            config = load_config(spec.base_config, set_args)
        except ConfigError as err:
            raise GridError(f"run {labels}: {err}") from err
        runs.append(PlannedRun(index, labels, overrides, config, config.run_dir(), set_args))
    dirs = [r.run_dir for r in runs]
    if len(set(dirs)) != len(dirs):
        raise GridError(f"{spec.path}: two runs share a run directory; add a distinguishing axis")
    allowed = SEED_RANGES[spec.role]
    bad = sorted({r.config.run.seed for r in runs if r.config.run.seed not in allowed})
    if bad:
        raise GridError(f"{spec.path}: role {spec.role} allows seeds {allowed.start}-{allowed.stop - 1}, got {bad} "
                        "(pilot and confirmatory seeds never mix, SPEC 7)")
    return runs


def _matches(text: str, value: AxisValue) -> bool:
    """An --only value selects an axis value by its label, its scalar value as written, or numerically."""
    if text == value.label or (not isinstance(value.value, Mapping) and text == str(value.value)):
        return True
    try:
        return isinstance(value.value, (int, float)) and not isinstance(value.value, bool) and float(text) == float(value.value)
    except ValueError:
        return False


def apply_only(spec: GridSpec, runs: list[PlannedRun], only: Sequence[str]) -> list[PlannedRun]:
    """Keep the runs matching every --only AXIS=V1[,V2] filter (values: label or number)."""
    axes = {a.name: a for a in spec.axes}
    selected = runs
    for item in only:
        if "=" not in item:
            raise GridError(f"--only expects AXIS=VALUE, got {item!r}")
        name, text = item.split("=", 1)
        if name not in axes:
            raise GridError(f"--only {item!r}: the grid has no axis {name!r} (axes: {', '.join(axes)})")
        wanted = [t.strip() for t in text.split(",") if t.strip()]
        keep_labels = {v.label for v in axes[name].values if any(_matches(t, v) for t in wanted)}
        if not keep_labels:
            labels = [v.label for v in axes[name].values]
            raise GridError(f"--only {item!r} matches no value of axis {name} ({labels})")
        selected = [r for r in selected if r.labels[name] in keep_labels]
    return selected


def refresh_state(run: PlannedRun, mode: str) -> str:
    """The run's state from its directory (see PlannedRun.state)."""
    status_path = run.run_dir / "status.json"
    state = "new"
    if status_path.is_file():
        try:
            state = str(read_json(status_path).get("state", "new"))
        except ValueError:
            state = "unreadable"
    if mode == "calib" and state in ("new", "prepared") and (run.run_dir / "eval" / "step_0000.json").is_file():
        state = "done"
    run.state = state
    return state


# ----------------------------------------------------------------------------------------------
# Locks


def _inherited_descriptor(path: Path) -> int | None:
    """The number of an open descriptor of `path` in this process (Linux /proc), e.g. inherited from
    `flock path command`, which keeps the locked descriptor open in the command it runs; None if none."""
    proc = Path("/proc/self/fd")
    if not proc.is_dir():
        return None
    target = str(path.resolve())
    for fd in proc.iterdir():
        try:
            if os.readlink(fd) == target:
                return int(fd.name)
        except OSError:
            continue
    return None


class FileLock:
    """An exclusive, non-blocking lock on a file: fcntl.flock on POSIX (the lock flock(1) takes),
    msvcrt.locking of one byte far past the content on Windows. Released when the process exits."""

    _WINDOWS_OFFSET = 2**30

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._fh: Any = None

    def acquire(self, owner: Mapping[str, Any]) -> None:
        """Take the lock or raise LockHeld naming the current holder."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(self.path, "a+", encoding="utf-8")  # noqa: SIM115 (held for the lock's lifetime)
        try:
            if os.name == "nt":
                import msvcrt

                fh.seek(self._WINDOWS_OFFSET)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as err:
            fh.close()
            holder = self.path.read_text(encoding="utf-8", errors="replace").strip() or "unknown"
            raise LockHeld(f"{self.path} is held by another job ({holder})") from err
        fh.seek(0)
        fh.truncate()
        fh.write(json.dumps(dict(owner)) + "\n")
        fh.flush()
        self._fh = fh

    def release(self) -> None:
        """Release the lock (closing the file releases it on every OS, unless a child still holds a copy
        of the POSIX descriptor)."""
        if self._fh is None:
            return
        if os.name == "nt":
            import msvcrt

            self._fh.seek(self._WINDOWS_OFFSET)
            msvcrt.locking(self._fh.fileno(), msvcrt.LK_UNLCK, 1)
        self._fh.close()
        self._fh = None

    def fileno(self) -> int:
        """The descriptor that holds the lock."""
        if self._fh is None:
            raise RuntimeError(f"{self.path} is not held")
        return self._fh.fileno()


@dataclass
class HeldLocks:
    """What grid_locks holds: one line per lock for the log, and (POSIX) the descriptors every command
    gets, so that a flock stays held for as long as a training process lives, even after run_grid died."""

    notes: list[str] = field(default_factory=list)
    fds: list[int] = field(default_factory=list)


@contextlib.contextmanager
def grid_locks(out_root: Path, owner: Mapping[str, Any], *, gpu_lock: bool) -> Iterator[HeldLocks]:
    """Hold {out_root}/.run_grid.lock and (POSIX) {out_root}/.gpu.lock for the grid's lifetime."""
    held: list[FileLock] = []
    locks = HeldLocks()
    try:
        grid_lock = FileLock(out_root / ".run_grid.lock")
        grid_lock.acquire(owner)
        held.append(grid_lock)
        locks.notes.append(f"holding {grid_lock.path}")
        if gpu_lock and os.name != "nt":
            path = out_root / ".gpu.lock"
            inherited = _inherited_descriptor(path)
            if inherited is not None:
                locks.fds.append(inherited)
                locks.notes.append(f"{path} is held for this grid by the parent (make's flock)")
            else:
                lock = FileLock(path)
                lock.acquire(owner)
                held.append(lock)
                locks.notes.append(f"holding {path}")
        if os.name != "nt":  # an msvcrt lock belongs to this process: nothing a child could keep
            locks.fds.extend(lock.fileno() for lock in held)
        yield locks
    finally:
        for lock in reversed(held):
            lock.release()


@contextlib.contextmanager
def terminate_on_signals() -> Iterator[None]:
    """While the grid runs, SIGTERM and SIGHUP raise GridTerminated in the main thread (as Ctrl-C raises
    KeyboardInterrupt): run_logged then stops the running command, and the locks are released only after
    it exited. Later signals are ignored, so that nothing interrupts that cleanup. The previous handlers
    are restored on exit."""
    def handler(signum: int, frame: Any) -> None:
        for sig in STOP_SIGNALS:
            signal.signal(sig, signal.SIG_IGN)
        raise GridTerminated(signum)

    previous = {sig: signal.signal(sig, handler) for sig in STOP_SIGNALS}
    try:
        yield
    finally:
        for sig, old in previous.items():
            signal.signal(sig, old)


# ----------------------------------------------------------------------------------------------
# Execution


def stop_child(proc: subprocess.Popen, grace_s: float = CHILD_STOP_GRACE_S) -> int:
    """SIGTERM `proc`, give it grace_s seconds to exit, then SIGKILL; reaps it and returns its exit code."""
    proc.terminate()
    try:
        return proc.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        pass
    except BaseException:  # a second Ctrl-C while waiting: no more grace
        proc.kill()
        proc.wait()
        raise
    proc.kill()
    return proc.wait()


def run_logged(cmd: Sequence[str], log_path: Path, *, pass_fds: Sequence[int] = ()) -> int:
    """Run a command with stdout and stderr appended to log_path; return its exit code.

    `pass_fds` stay open in the command (grid_locks: the lock descriptors). When the wait is interrupted
    (GridTerminated, Ctrl-C), the command is stopped and reaped (stop_child) before the exception goes on."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    with open(log_path, "ab") as fh:
        fh.write(f"\n=== {utc_now_iso()} {shlex.join(cmd)}\n".encode())
        fh.flush()
        proc = subprocess.Popen(list(cmd), stdout=fh, stderr=subprocess.STDOUT, env=env, pass_fds=tuple(pass_fds))
        try:
            code = proc.wait()
        except BaseException as err:
            code = stop_child(proc)
            why = str(err) or type(err).__name__
            fh.write(f"=== {utc_now_iso()} stopped by run_grid ({why}), exit code {code}\n".encode())
            raise
        fh.write(f"=== {utc_now_iso()} exit code {code}\n".encode())
    return code


def train_command(spec: GridSpec, run: PlannedRun, *, python: str, resume: bool = False,
                  prepare_only: bool = False) -> list[str]:
    """`python -m rhp.train --config BASE --set ...` for one run."""
    cmd = [python, "-m", "rhp.train", "--config", str(spec.base_config)]
    for arg in run.set_args:
        cmd += ["--set", arg]
    if resume:
        cmd.append("--resume")
    if prepare_only:
        cmd.append("--prepare-only")
    return cmd


def eval_command(run: PlannedRun, *, python: str, extra: Sequence[str], step0_only: bool) -> list[str]:
    """`python -m rhp.eval_countdown --run-dir DIR ...` (step 0 only in calib mode)."""
    cmd = [python, "-m", "rhp.eval_countdown", "--run-dir", str(run.run_dir)]
    if step0_only:
        cmd += ["--steps", "0", "--step0-n-samples", str(run.config.eval.step0_n_samples)]
    return cmd + list(extra)


def write_index(spec: GridSpec, index_path: Path, runs: Sequence[PlannedRun], started_utc: str) -> None:
    """{out_root}/{grid}/index.json: every planned run, its overrides, state and outcome."""
    write_json(index_path, {
        "grid": spec.name,
        "grid_file": str(spec.path),
        "role": spec.role,
        "mode": spec.mode,
        "order": spec.order,
        "base_config": str(spec.base_config),
        "started_utc": started_utc,
        "updated_utc": utc_now_iso(),
        "runs": [
            {
                "index": r.index,
                "labels": r.labels,
                "run_dir": r.run_dir.as_posix(),
                "overrides": r.overrides,
                "state": r.state,
                **r.outcome,
            }
            for r in runs
        ],
    })


def plan_action(spec: GridSpec, run: PlannedRun, args: argparse.Namespace) -> tuple[str, list[list[str]]]:
    """What the grid does with a run in its current state: (action, commands run in order).

    action: skip (done), blocked (crashed, failed or unreadable without --resume; never touched),
    train (also a start-up failure: "failed" without training output), resume, calib (prepare-only +
    step-0 eval) or eval (a done run with --eval).
    """
    state = refresh_state(run, spec.mode)
    eval_extra = [*spec.eval_args, *shlex.split(args.eval_args or "")]
    final_eval = [eval_command(run, python=args.python, extra=eval_extra, step0_only=False)] if args.eval else []
    if spec.mode == "calib":
        if state == "done":
            return "skip", []
        if state in ("new", "prepared"):
            return "calib", [train_command(spec, run, python=args.python, prepare_only=True),
                             eval_command(run, python=args.python, extra=eval_extra, step0_only=True)]
        return "blocked", []
    if state == "done":
        return ("eval", final_eval) if final_eval else ("skip", [])
    if state in ("new", "prepared") or (state == "failed" and not training_outputs(run.run_dir)):
        return "train", [train_command(spec, run, python=args.python), *final_eval]
    if state in ("running", "failed") and args.resume:
        return "resume", [train_command(spec, run, python=args.python, resume=True), *final_eval]
    return "blocked", []


def blocked_advice(spec: GridSpec) -> str:
    """What to do with a run the grid will not touch (docs/RUNBOOK.md 5.3); never --resume in a
    confirmatory grid (PREREG 8, DECISIONS A.18)."""
    if spec.role == "confirmatory":
        return ("a crash: move the directory to runs/_failed/ (never delete it), then start the grid again to "
                "rerun it once from scratch (docs/RUNBOOK.md 5.3, PREREG 8, DECISIONS A.18)")
    if spec.mode == "calib":
        return "move the directory aside (docs/RUNBOOK.md 5.3)"
    return "move the directory aside, or pass --resume (docs/RUNBOOK.md 5.3)"


def _describe(differences: Mapping[str, tuple[Any, Any]]) -> str:
    return ", ".join(f"{key}: {old!r} -> {new!r}" for key, (old, new) in differences.items())


def check_config_drift(spec: GridSpec, runs: Sequence[PlannedRun], args: argparse.Namespace) -> list[PlannedRun]:
    """Compare every done run of the grid with its current expansion (module docstring, Config drift);
    print what differs and return the runs it blocks, each with its outcome saying why."""
    blocked: list[PlannedRun] = []
    for run in runs:
        if refresh_state(run, spec.mode) != "done":
            continue
        where = f"{run.run_dir.as_posix()} ({run.name})"
        try:
            differences = config_differences(load_stored_config(run.run_dir), run.config)
        except ValueError as err:  # missing, unreadable or no longer valid: it cannot be shown to match
            drift = str(err)
        else:
            speed = {key: pair for key, pair in differences.items() if key in SPEED_ONLY_KEYS}
            if speed:
                print(f"warning: {where} was trained with other speed-only settings ({_describe(speed)}): allowed "
                      "as a logged deviation (PREREG 8); record it in PREREG section 9", flush=True)
            drift = _describe({key: pair for key, pair in differences.items() if key not in SPEED_ONLY_KEYS})
        if not drift:
            continue
        if args.accept_drift:
            print(f"WARNING: {where} was trained with another config than the grid now gives ({drift}); going on "
                  "because of --accept-drift: the grid mixes configurations, a deviation to record in PREREG "
                  "section 9", flush=True)
            continue
        run.outcome = {"result": "blocked", "reason": f"config drift: {drift}"}
        print(f"{where}: BLOCKED, done with another config than the grid now gives ({drift})", flush=True)
        blocked.append(run)
    return blocked


def execute(spec: GridSpec, runs: list[PlannedRun], selected: list[PlannedRun], args: argparse.Namespace,
            index_path: Path, *, lock_fds: Sequence[int] = ()) -> int:
    """Run the selected runs in order, each command holding `lock_fds` (grid_locks); returns the exit code.
    A config drift (check_config_drift) stops the grid before anything runs."""
    started_utc = utc_now_iso()
    failures = blocked = started = 0
    drifted = check_config_drift(spec, runs, args)
    write_index(spec, index_path, runs, started_utc)
    if drifted:
        print(f"grid {spec.name}: {len(drifted)} done run(s) differ from the grid's current expansion; nothing was "
              "started. A grid never mixes configurations (PREREG 8): undo the change, or restart the whole grid "
              f"(move {index_path.parent.as_posix()} to runs/_failed/), or pass --accept-drift (a deviation); "
              f"index {index_path.as_posix()}", flush=True)
        return EXIT_FAILED
    for position, run in enumerate(selected, 1):
        action, commands = plan_action(spec, run, args)
        tag = f"[{position}/{len(selected)}] {run.run_dir.as_posix()} ({run.name})"
        if action == "skip":
            print(f"{tag}: done, skipped", flush=True)
            continue
        if action == "blocked":
            blocked += 1
            advice = blocked_advice(spec)
            run.outcome = {"result": "blocked", "reason": f"state {run.state}: {advice}"}
            print(f"{tag}: BLOCKED, state {run.state} ({advice})", flush=True)
            write_index(spec, index_path, runs, started_utc)
            continue
        if action != "eval":
            if args.max_runs is not None and started >= args.max_runs:
                print(f"{tag}: not started (--max-runs {args.max_runs} reached)", flush=True)
                continue
            started += 1
        log = run.run_dir / "stdout.log"
        print(f"{tag}: {action}; log {log.as_posix()}", flush=True)
        t0 = time.monotonic()
        run.outcome = {"result": "running", "action": action, "started_utc": utc_now_iso(),
                       "commands": [shlex.join(c) for c in commands]}
        write_index(spec, index_path, runs, started_utc)
        code = 0
        try:
            for cmd in commands:
                code = run_logged(cmd, log, pass_fds=lock_fds)
                if code != 0:
                    break
        except (GridTerminated, KeyboardInterrupt) as err:  # run_logged has stopped the command
            refresh_state(run, spec.mode)
            run.outcome.update(result="terminated", reason=str(err) or type(err).__name__, finished_utc=utc_now_iso(),
                               duration_s=round(time.monotonic() - t0, 1))
            print(f"{tag}: TERMINATED ({run.outcome['reason']}), state {run.state}", flush=True)
            write_index(spec, index_path, runs, started_utc)
            raise
        refresh_state(run, spec.mode)
        run.outcome.update(returncode=code, finished_utc=utc_now_iso(), duration_s=round(time.monotonic() - t0, 1),
                           result="ok" if code == 0 else "failed")
        print(f"{tag}: {'ok' if code == 0 else f'FAILED (exit {code})'} after {run.outcome['duration_s']:.0f} s, "
              f"state {run.state}", flush=True)
        write_index(spec, index_path, runs, started_utc)
        if code != 0:
            failures += 1
            if not args.continue_on_error:
                print("stopping (pass --continue-on-error to go on with the next run)", flush=True)
                return EXIT_FAILED
    print(f"grid {spec.name}: {started} started, {failures} failed, {blocked} blocked; index {index_path.as_posix()}",
          flush=True)
    return EXIT_FAILED if failures or blocked else EXIT_OK


def print_plan(spec: GridSpec, runs: Sequence[PlannedRun], selected: Sequence[PlannedRun],
               args: argparse.Namespace) -> None:
    """The --dry-run listing: every selected run with its state, action and exact commands, after what
    check_config_drift reports (a drift-blocked run is listed as blocked)."""
    print(f"grid {spec.name} ({spec.mode}, {spec.order}, role {spec.role}): {len(runs)} runs, {len(selected)} selected")
    drifted = {run.index for run in check_config_drift(spec, runs, args)}
    for run in selected:
        action, commands = ("blocked", []) if run.index in drifted else plan_action(spec, run, args)
        print(f"{run.index:3d} {run.state:<9} {action:<7} {run.run_dir.as_posix()}  [{run.name}]")
        for cmd in commands:
            print(f"      {shlex.join(cmd)}")
    if drifted:
        print(f"config drift: the grid would start nothing ({len(drifted)} done run(s) differ; --accept-drift)")


def _parse_sets(items: Sequence[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in items:
        if "=" not in item:
            raise GridError(f"--set expects SECTION.KEY=VALUE, got {item!r}")
        key, text = item.split("=", 1)
        out[_check_key(key.strip(), "--set")] = yaml.safe_load(text) if text.strip() else ""
    return out


def build_parser() -> argparse.ArgumentParser:
    """The command-line interface (module docstring)."""
    parser = argparse.ArgumentParser(
        prog="python scripts/run_grid.py",
        description="Run the runs of a grid file sequentially (SPEC 8.2).",
        epilog="exit codes: 0 ok, 1 a run failed or was blocked, 2 bad grid or arguments, 75 lock held, "
               "128+N stopped by signal N",
    )
    parser.add_argument("grid", type=Path, help="grid file, e.g. configs/grids/main.yaml")
    parser.add_argument("--dry-run", action="store_true", help="list the runs and their commands; run nothing")
    parser.add_argument("--only", action="append", default=[], metavar="AXIS=VALUE[,VALUE]",
                        help="run only matching runs (label or number), repeatable, e.g. --only beta=0.05")
    parser.add_argument("--max-runs", type=int, help="start at most N runs (skipped runs do not count)")
    parser.add_argument("--continue-on-error", action="store_true", help="go on with the next run after a failure")
    parser.add_argument("--resume", action="store_true",
                        help="resume crashed or failed runs instead of blocking on them (pilot grids only)")
    parser.add_argument("--eval", action="store_true", help="run rhp.eval_countdown on every done run (train mode)")
    parser.add_argument("--eval-args", default="",
                        help="extra rhp.eval_countdown arguments as one string; use the = form, e.g. --eval-args='--force'")
    parser.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE",
                        help="override for every run (not an axis key), repeatable")
    parser.add_argument("--accept-drift", action="store_true",
                        help="go on although a done run was trained with another config than the grid now gives "
                             "(a deviation, PREREG 8)")
    parser.add_argument("--no-gpu-lock", action="store_true", help="do not take the Makefile's GPU lock (tests only)")
    parser.add_argument("--python", default=sys.executable, help=argparse.SUPPRESS)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point; returns the exit code."""
    args = build_parser().parse_args(argv)
    if args.max_runs is not None and args.max_runs < 1:
        print("error: --max-runs must be >= 1", file=sys.stderr)
        return EXIT_USAGE
    try:
        spec = load_grid(args.grid)
        if args.resume and spec.role == "confirmatory":
            raise GridError(f"--resume: {spec.name} is a confirmatory grid, whose crashed runs are rerun once from "
                            "scratch, never resumed (PREREG 8, DECISIONS A.18): move the run directory to "
                            "runs/_failed/ and start the grid again (docs/RUNBOOK.md 5.3)")
        extra = _parse_sets(args.set)
        axis_keys = {k for a in spec.axes for v in a.values for k in v.overrides}
        clash = sorted(set(extra) & axis_keys)
        if clash:
            raise GridError(f"--set {clash} would override an axis of the grid")
        runs = expand(spec, extra)
        selected = apply_only(spec, runs, args.only)
    except (GridError, ConfigError) as err:
        print(f"error: {err}", file=sys.stderr)
        return EXIT_USAGE
    if args.dry_run:
        print_plan(spec, runs, selected, args)
        return EXIT_OK
    out_root = Path(_base_out_root(spec, extra))
    owner = {"grid": spec.name, "grid_file": str(spec.path), "pid": os.getpid(), "host": socket.gethostname(),
             "since": utc_now_iso()}
    try:
        with terminate_on_signals(), grid_locks(out_root, owner, gpu_lock=not args.no_gpu_lock) as locks:
            for note in locks.notes:
                print(note, flush=True)
            return execute(spec, runs, selected, args, out_root / spec.name / "index.json", lock_fds=locks.fds)
    except LockHeld as err:
        print(f"error: {err}", file=sys.stderr)
        return EXIT_LOCKED
    except GridTerminated as err:
        print(f"run_grid {err}: the running command was stopped and the locks released; a training run it "
              "interrupted is a crash (docs/RUNBOOK.md 5.3)", file=sys.stderr, flush=True)
        return 128 + err.signum


if __name__ == "__main__":
    sys.exit(main())
