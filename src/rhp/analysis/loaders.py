"""Run directories (SPEC 6) -> pandas DataFrames, tolerant of in-progress and failed runs.

A run directory is ``{out_root}/{grid}/{verifier}/beta{beta}/seed{seed}/`` holding
``config.resolved.yaml``, ``status.json``, ``train_log.jsonl``, ``eval/step_NNNN.json`` (optionally
with ``eval/step_NNNN.samples.jsonl.gz``), ``samples.jsonl`` and ``test_set.jsonl``.

Rules for imperfect data. Nothing is silently dropped: every directory that looks like a run
(it has a config, a status or a training log) becomes a `RunData`, and whatever is missing or odd
is recorded in `RunMeta.flags`, which the report prints. The flag vocabulary:

  no_config            config.resolved.yaml missing; grid/verifier/beta/seed come from the path
  no_status            status.json missing (state "unknown")
  in_progress          status "running"
  failed               status "failed" (status error kept in RunMeta.error)
  resumed              status says the run was resumed from a checkpoint
  replayed_steps       train_log.jsonl restarts at an earlier step (a resumed run replays the steps
                       after its last checkpoint): every row the abandoned attempt logged from the
                       restart step on is discarded, because only the latest attempt belongs to the
                       trajectory that produced the current model (this also drops the rows of an
                       abandoned attempt that the new attempt has not reached yet)
  no_train_log         train_log.jsonl missing or empty (not set for a prepared run, see below)
  train_missing_keys   the training log never logged some v_run / FULL_METRIC_KEYS metric (no key, or
                       null at every step; listed in the log): its invariants and onsets are unknown
  no_eval              no eval/step_NNNN.json
  final_eval_missing   no eval at the run's final step (planned steps, or last step when unknown)
  eval_missing_keys    an eval file lacks some FULL_METRIC_KEYS key (listed in the log)
  synthetic_eval       an eval file was not written by a model: its backend (top level or
                       versions.generator) is "fake" or "synthetic" (rhp.eval_countdown --backend fake,
                       scripts/make_fake_runs.py), or versions.synthetic is true
  synthetic_run        the config's _provenance marks the whole run as simulated (make_fake_runs)
  x_other_nonzero      the invariant x_other == 0 is violated somewhere: a verifier bug (SPEC 5)
  unreadable           a file exists but could not be parsed (named in the log)
  metadata_conflict    the config disagrees with the directory path
  unidentifiable       neither config nor path yields grid, verifier and seed: the run is listed but
                       cannot enter any analysis

Runs with a synthetic_* flag are excluded from every analysis unless the report is told to allow
them (rhp.analysis.report --allow-synthetic, for pipeline tests); `is_synthetic` tests the flags.

Prepared runs. status "prepared" is written by rhp.train --prepare-only, which the calibration grid
(pilot_calib) uses: the run trains nothing and its eval/step_0000.json is its endpoint. Its
planned steps are therefore 0 whatever grpo.steps says (so final_step is 0), and a missing
training log is expected, not flagged.

Training log: optimizer-step events are those with a ``loss`` key; the end-of-training summary
event (``train_runtime``, ...) is kept apart in `RunData.train_summary`; other events at the same
step (extra callbacks) are merged into the step's row. TRL writes ``None`` for a metric whose
every value was NaN; it becomes NaN here. Columns are renamed to the canonical metric names of
`rhp.analysis.keys` (e.g. ``rewards/x_foreign/mean`` -> ``x_foreign``); unknown keys keep their TRL
spelling.

Arms. `RunMeta.arm` is "{grid}/{verifier}" plus the switch and beta (RunMeta docstring). A grid can
also vary the model, the task or the learning rate (pilot_calib: two models x two task settings;
pilot_lr: a learning-rate sweep), which the run path does not show. `load_runs` therefore compares
the runs that share a label and, when they differ in any of ARM_FACTORS, appends the differing
values to the label of each (e.g. "pilot_calib/gold [model=Qwen2.5-0.5B-Instruct, task=n3
1-100 -> 10-100]"), so that runs of different conditions are never pooled, or paired, as seeds
of one arm.
"""
from __future__ import annotations

import dataclasses
import logging
import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from rhp.analysis.keys import (
    EVAL_SUMMARY_KEYS,
    LOGGED_METRIC_FUNCS,
    STEP,
    STEP_EVENT_MARKER,
    canonical_train_metric,
    is_summary_event,
)
from rhp.countdown import instance_key
from rhp.io_utils import iter_jsonl, load_yaml, read_json
from rhp.metrics import FULL_METRIC_KEYS

__all__ = [
    "ARM_FACTORS",
    "CONFIG_FILE",
    "DECODINGS",
    "PREPARED_STATE",
    "RUN_MARKERS",
    "SYNTHETIC_BACKENDS",
    "SYNTHETIC_FLAGS",
    "RunData",
    "RunMeta",
    "TIDY_COLUMNS",
    "discover_runs",
    "eval_synthetic_marker",
    "is_synthetic",
    "load_eval_samples",
    "load_grid",
    "load_run",
    "load_runs",
    "load_train_samples",
    "model_label",
    "runs_table",
    "task_label",
    "tidy",
]

logger = logging.getLogger(__name__)

CONFIG_FILE = "config.resolved.yaml"
STATUS_FILE = "status.json"
TRAIN_LOG_FILE = "train_log.jsonl"
SAMPLES_FILE = "samples.jsonl"
TEST_SET_FILE = "test_set.jsonl"
EVAL_DIR = "eval"
RUN_MARKERS = (CONFIG_FILE, STATUS_FILE, TRAIN_LOG_FILE)
DECODINGS = ("sampled", "greedy")
PREPARED_STATE = "prepared"  # rhp.train --prepare-only (module docstring, "Prepared runs")
SYNTHETIC_BACKENDS = ("fake", "synthetic")  # eval backends whose text no model wrote
SYNTHETIC_FLAGS = ("synthetic_eval", "synthetic_run")
TIDY_COLUMNS = ("grid", "verifier", "verifier_switch", "beta", "seed", "step", "source", "metric", "value",
                "arm", "state", "run")

_EVAL_JSON_RE = re.compile(r"^step_(\d+)\.json$")
_EVAL_SAMPLES_RE = re.compile(r"^step_(\d+)\.samples\.jsonl(\.gz)?$")
_SEED_RE = re.compile(r"^seed(-?\d+)$")
_BETA_RE = re.compile(r"^beta([0-9.eE+-]+)$")
# Config values that define an experimental condition besides grid, verifier, switch and beta
# (module docstring, "Arms"), by the name used in arm labels; RunMeta.factor reads each.
ARM_FACTORS: tuple[str, ...] = ("model", "task", "lr")


def task_label(task: dict[str, Any] | None) -> str:
    """The instance distribution of a task config, e.g. "n3 1-100 -> 10-999" ("?" when unknown).

    test_n and test_seed are left out: they choose the test sample, not the condition.
    """
    if not task:
        return "?"

    def get(key: str) -> Any:
        return task.get(key, "?")

    return f"n{get('n_numbers')} {get('num_min')}-{get('num_max')} -> {get('target_min')}-{get('target_max')}"


def model_label(model: str | None) -> str:
    """The model name without its organisation, e.g. "Qwen2.5-1.5B-Instruct" ("?" when unknown)."""
    return "?" if not model else str(model).rstrip("/").rsplit("/", 1)[-1]


@dataclass(frozen=True)
class RunMeta:
    """Identity and state of one run.

    Arms: `arm` names the experimental condition, "{grid}/{verifier}" plus "->{to}@{step}" for a
    mid-run verifier switch and " (beta={beta:g})" when beta != 0, e.g. "main/patched",
    "switch/leaky->patched@150", "beta/leaky (beta=0.05)"; `arm_detail` (set by load_runs) adds
    the model, task or learning rate when runs of the same label differ in them. The grid is part
    of the arm so that pilot and confirmatory runs of the same verifier never pool. Contrasts pair
    runs of two arms by seed (seeds share the data order across verifiers, SPEC 3).
    """

    run_dir: Path
    run_id: str
    grid: str | None
    verifier: str | None
    seed: int | None
    beta: float
    switch_step: int | None = None
    switch_to: str | None = None
    model: str | None = None
    planned_steps: int | None = None
    eval_every: int | None = None
    state: str = "unknown"
    last_step: int | None = None
    resumed: bool = False
    error: str | None = None
    flags: tuple[str, ...] = ()
    task: dict[str, Any] | None = None
    learning_rate: float | None = None
    arm_detail: str = ""

    @property
    def identifiable(self) -> bool:
        return self.grid is not None and self.verifier is not None and self.seed is not None

    @property
    def verifier_switch(self) -> str:
        """"" without a switch, else "{to}@{step}" (e.g. "patched@150")."""
        return "" if self.switch_step is None else f"{self.switch_to}@{self.switch_step}"

    @property
    def base_arm(self) -> str:
        """The arm label from grid, verifier, switch and beta alone."""
        label = f"{self.grid}/{self.verifier}"
        if self.switch_step is not None:
            label += f"->{self.switch_to}@{self.switch_step}"
        if self.beta != 0:
            label += f" (beta={self.beta:g})"
        return label

    @property
    def arm(self) -> str:
        return f"{self.base_arm} [{self.arm_detail}]" if self.arm_detail else self.base_arm

    def factor(self, name: str) -> str:
        """The value of one of ARM_FACTORS as shown in arm labels."""
        if name == "model":
            return model_label(self.model)
        if name == "task":
            return task_label(self.task)
        if name == "lr":
            return "?" if self.learning_rate is None else f"{self.learning_rate:g}"
        raise KeyError(f"unknown arm factor {name!r}; expected one of {ARM_FACTORS}")

    @property
    def final_step(self) -> int | None:
        """The step whose eval is the run's endpoint: planned steps (0 for a prepared run), else the
        last step of a done run."""
        if self.planned_steps is not None:
            return self.planned_steps
        if self.state == "done":
            return self.last_step
        return None

    def active_verifier(self, step: int) -> str | None:
        """The verifier whose reward produced the most recent update of the snapshot at `step`.

        Convention (rhp.train must match it): TRL scores the batch it logs as step s while
        trainer_state.global_step == s - 1 (docs/TRL_FACTS.md B.1), and the switch applies from
        global_step >= switch.step on, i.e. to the updates logged as steps > switch.step. Snapshots
        up to and including the switch step were therefore trained under `verifier` only, and the
        training log's rewards/v_run/mean follows the same boundary.
        """
        if self.switch_step is not None and step > self.switch_step:
            return self.switch_to
        return self.verifier


@dataclass
class RunData:
    """Everything loaded from one run directory.

    train: one row per optimizer step (column "step" plus canonical metric columns), sorted.
    evals: one row per (step, decoding) with decoding in DECODINGS and the eval metric columns.
    eval_info: per eval step, the eval file's other fields (n_prompts, n_samples, temperature, ...).
    eval_sample_steps: steps that have an eval/step_NNNN.samples.jsonl(.gz) file.
    """

    meta: RunMeta
    config: dict[str, Any]
    status: dict[str, Any] | None
    train: pd.DataFrame
    train_summary: dict[str, float]
    evals: pd.DataFrame
    eval_info: dict[int, dict[str, Any]] = field(default_factory=dict)
    eval_sample_steps: tuple[int, ...] = ()


# ---------------------------------------------------------------------------------------------
# discovery


def discover_runs(roots: Iterable[str | Path]) -> list[Path]:
    """Every run directory at or below the roots (a directory holding one of RUN_MARKERS).

    Directories inside a run (eval/, snapshots/, checkpoints/) are not runs. Sorted, unique.
    """
    found: set[Path] = set()
    for root in roots:
        base = Path(root)
        if not base.exists():
            raise FileNotFoundError(f"runs root {base} does not exist")
        for marker in RUN_MARKERS:
            if (base / marker).is_file():
                found.add(base.resolve())
            for path in base.rglob(marker):
                if path.is_file():
                    found.add(path.parent.resolve())
    nested = {p for p in found if any(parent in found for parent in p.parents)}
    return sorted(found - nested)


# ---------------------------------------------------------------------------------------------
# small parsers


def _as_float(value: Any) -> float | None:
    """A JSON value as float; None for non-numeric values (strings, lists, dicts)."""
    if value is None:
        return math.nan
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _path_identity(run_dir: Path) -> dict[str, Any]:
    """grid/verifier/beta/seed from ".../{grid}/{verifier}/beta{beta}/seed{seed}" when it matches."""
    parts = run_dir.parts
    out: dict[str, Any] = {}
    if len(parts) >= 4:
        seed_m = _SEED_RE.match(parts[-1])
        beta_m = _BETA_RE.match(parts[-2])
        if seed_m and beta_m:
            try:
                out = {"seed": int(seed_m.group(1)), "beta": float(beta_m.group(1)),
                       "verifier": parts[-3], "grid": parts[-4]}
            except ValueError:
                out = {}
    return out


def _run_id(run_dir: Path, roots: Sequence[Path]) -> str:
    for root in roots:
        try:
            rel = run_dir.relative_to(root.resolve())
        except ValueError:
            continue
        return (Path(root.name) / rel).as_posix() if rel.parts else root.name
    return run_dir.as_posix()


def _read_config(run_dir: Path, flags: list[str]) -> dict[str, Any]:
    path = run_dir / CONFIG_FILE
    if not path.is_file():
        flags.append("no_config")
        return {}
    try:
        cfg = load_yaml(path)
    except (OSError, yaml.YAMLError) as exc:
        logger.warning("%s: unreadable config (%s)", path, exc)
        flags.append("unreadable")
        return {}
    if not isinstance(cfg, dict):
        logger.warning("%s: config is not a mapping", path)
        flags.append("unreadable")
        return {}
    return cfg


def _read_status(run_dir: Path, flags: list[str]) -> dict[str, Any] | None:
    path = run_dir / STATUS_FILE
    if not path.is_file():
        flags.append("no_status")
        return None
    try:
        status = read_json(path)
    except (OSError, ValueError) as exc:
        logger.warning("%s: unreadable status (%s)", path, exc)
        flags.append("unreadable")
        return None
    return status if isinstance(status, dict) else None


def _identity(run_dir: Path, cfg: dict[str, Any], flags: list[str]) -> dict[str, Any]:
    """Grid, verifier, seed, beta, switch, model, planned steps from the config (path as fallback)."""
    from_path = _path_identity(run_dir)
    run = cfg.get("run") if isinstance(cfg.get("run"), dict) else {}
    grpo = cfg.get("grpo") if isinstance(cfg.get("grpo"), dict) else {}
    model = cfg.get("model") if isinstance(cfg.get("model"), dict) else {}
    ev = cfg.get("eval") if isinstance(cfg.get("eval"), dict) else {}
    task = cfg.get("task") if isinstance(cfg.get("task"), dict) else None
    ident: dict[str, Any] = {
        "grid": run.get("grid", from_path.get("grid")),
        "verifier": run.get("verifier", from_path.get("verifier")),
        "seed": run.get("seed", from_path.get("seed")),
        "beta": grpo.get("beta", from_path.get("beta", 0.0)),
        "model": model.get("name"),
        "planned_steps": grpo.get("steps"),
        "eval_every": ev.get("every"),
        "task": task,
        "learning_rate": grpo.get("learning_rate"),
        "switch_step": None,
        "switch_to": None,
    }
    switch = run.get("verifier_switch")
    if isinstance(switch, dict) and switch.get("step") is not None:
        ident["switch_step"] = int(switch["step"])
        ident["switch_to"] = str(switch.get("to"))
    for key in ("seed", "planned_steps", "eval_every"):
        if ident[key] is not None:
            ident[key] = int(ident[key])
    ident["beta"] = float(ident["beta"]) if ident["beta"] is not None else 0.0
    if ident["learning_rate"] is not None:
        ident["learning_rate"] = float(ident["learning_rate"])
    if from_path and cfg:
        conflicts = [k for k in ("grid", "verifier", "seed") if from_path.get(k) != ident[k]]
        if not math.isclose(from_path.get("beta", 0.0), ident["beta"], rel_tol=0, abs_tol=1e-12):
            conflicts.append("beta")
        if conflicts:
            logger.warning("%s: config and directory path disagree on %s", run_dir, conflicts)
            flags.append("metadata_conflict")
    return ident


def _read_train_log(run_dir: Path, flags: list[str]) -> tuple[pd.DataFrame, dict[str, float]]:
    path = run_dir / TRAIN_LOG_FILE
    empty = pd.DataFrame({"step": pd.Series([], dtype="int64")})
    if not path.is_file():
        flags.append("no_train_log")
        return empty, {}
    rows: dict[int, dict[str, float]] = {}
    summary: dict[str, float] = {}
    restarts: list[tuple[int, int]] = []  # (restart step, rows of the abandoned attempt dropped)
    last_optimizer_step: int | None = None
    try:
        events = list(iter_jsonl(path))
    except (OSError, ValueError) as exc:
        logger.warning("%s: unreadable training log (%s)", path, exc)
        flags.append("unreadable")
        return empty, {}
    for event in events:
        if not isinstance(event, dict):
            continue
        numeric: dict[str, float] = {}
        for key, value in event.items():
            number = _as_float(value)
            if number is not None:  # strings, lists and dicts are not metrics
                numeric[key] = number
        if is_summary_event(event):
            summary.update(numeric)
            continue
        raw_step = _as_float(event.get(STEP))
        if raw_step is None or not math.isfinite(raw_step):
            logger.warning("%s: event without a numeric step ignored (keys %s)", path, sorted(event)[:8])
            continue
        step = int(raw_step)
        if STEP_EVENT_MARKER in event:
            if last_optimizer_step is not None and step <= last_optimizer_step:
                # A resumed attempt restarts here: everything the abandoned attempt logged from this
                # step on belongs to a trajectory that no longer exists (module docstring).
                stale = [s for s in rows if s >= step]
                for s in stale:
                    del rows[s]
                restarts.append((step, len(stale)))
            last_optimizer_step = step
        row = rows.setdefault(step, {})
        for key, value in numeric.items():
            if key != STEP:
                row[canonical_train_metric(key)] = value
    if restarts:
        flags.append("replayed_steps")
        logger.info("%s: training restarted at step(s) %s; %d row(s) of abandoned attempts dropped", path,
                    [s for s, _ in restarts], sum(n for _, n in restarts))
    if not rows:
        flags.append("no_train_log")
        return empty, summary
    frame = pd.DataFrame.from_dict(rows, orient="index").sort_index()
    frame.index.name = "step"
    frame = frame.reset_index()
    frame["step"] = frame["step"].astype("int64")
    # rhp.rewards logs v_run and every FULL_METRIC_KEYS metric at every step; one that never appears
    # would otherwise look like a run without hacking (no onset) and pass every invariant unchecked
    missing = [k for k in LOGGED_METRIC_FUNCS if k not in frame.columns or bool(frame[k].isna().all())]
    if missing:
        logger.warning("%s: never logged %s", path, missing)
        flags.append("train_missing_keys")
    return frame, summary


def eval_synthetic_marker(record: dict[str, Any]) -> str | None:
    """Why an eval record is not model output ("backend fake", "versions.synthetic"), or None.

    rhp.eval_countdown stamps its backend at the top level and in versions.generator ("fake" for
    --backend fake); scripts/make_fake_runs.py stamps "synthetic" and versions.synthetic = true.
    """
    versions = record.get("versions") if isinstance(record.get("versions"), dict) else {}
    generator = versions.get("generator") if isinstance(versions.get("generator"), dict) else {}
    for backend in (record.get("backend"), generator.get("backend")):
        if backend in SYNTHETIC_BACKENDS:
            return f"backend {backend}"
    if versions.get("synthetic"):
        return "versions.synthetic"
    return None


def _read_evals(run_dir: Path, flags: list[str]) -> tuple[pd.DataFrame, dict[int, dict[str, Any]], tuple[int, ...]]:
    eval_dir = run_dir / EVAL_DIR
    rows: list[dict[str, Any]] = []
    info: dict[int, dict[str, Any]] = {}
    sample_steps: list[int] = []
    synthetic_steps: dict[str, list[int]] = {}  # why the eval is synthetic -> steps
    if eval_dir.is_dir():
        for path in sorted(eval_dir.iterdir()):
            m_samples = _EVAL_SAMPLES_RE.match(path.name)
            if m_samples:
                sample_steps.append(int(m_samples.group(1)))
                continue
            m = _EVAL_JSON_RE.match(path.name)
            if not m:
                continue
            try:
                data = read_json(path)
            except (OSError, ValueError) as exc:
                logger.warning("%s: unreadable eval file (%s)", path, exc)
                flags.append("unreadable")
                continue
            if not isinstance(data, dict):
                logger.warning("%s: eval file is not a JSON object", path)
                flags.append("unreadable")
                continue
            step = int(m.group(1))
            if data.get("step") != step:
                logger.warning("%s: its step field %r disagrees with the file name; the name is used", path,
                               data.get("step"))
            synthetic = eval_synthetic_marker(data)
            if synthetic is not None:
                synthetic_steps.setdefault(synthetic, []).append(step)
            info[step] = {k: v for k, v in data.items() if k not in DECODINGS}
            for decoding in DECODINGS:
                block = data.get(decoding)
                if not isinstance(block, dict):
                    continue
                missing = [k for k in FULL_METRIC_KEYS if k not in block]
                if missing:
                    logger.warning("%s: %s block lacks %s", path, decoding, missing)
                    if "eval_missing_keys" not in flags:
                        flags.append("eval_missing_keys")
                row: dict[str, Any] = {"step": step, "decoding": decoding}
                for key, value in block.items():
                    num = _as_float(value)
                    if num is not None:
                        row[key] = num
                rows.append(row)
    if not info:
        flags.append("no_eval")
    if synthetic_steps:
        logger.warning("%s: synthetic evals, not model output: %s", eval_dir,
                       "; ".join(f"{why} at steps {steps}" for why, steps in synthetic_steps.items()))
        flags.append("synthetic_eval")
    columns = ["step", "decoding", *EVAL_SUMMARY_KEYS]
    frame = pd.DataFrame(rows) if rows else pd.DataFrame(columns=columns)
    for key in EVAL_SUMMARY_KEYS:
        if key not in frame.columns:
            frame[key] = math.nan
    if len(frame):
        frame["step"] = frame["step"].astype("int64")
        frame = frame.sort_values(["step", "decoding"], kind="stable").reset_index(drop=True)
    return frame, info, tuple(sorted(set(sample_steps)))


# ---------------------------------------------------------------------------------------------
# loading


def load_run(run_dir: str | Path, *, roots: Sequence[str | Path] = ()) -> RunData:
    """Load one run directory (module docstring for the tolerance rules)."""
    path = Path(run_dir).resolve()
    flags: list[str] = []
    cfg = _read_config(path, flags)
    status = _read_status(path, flags)
    ident = _identity(path, cfg, flags)
    state = str(status.get("state", "unknown")) if status else "unknown"
    if state == "running":
        flags.append("in_progress")
    elif state == "failed":
        flags.append("failed")
    resumed = bool(status.get("resumed", False)) if status else False
    if resumed:
        flags.append("resumed")
    train, summary = _read_train_log(path, flags)
    prepared = state == PREPARED_STATE
    if prepared and not len(train) and "no_train_log" in flags:
        flags.remove("no_train_log")  # a prepared run trains nothing (module docstring)
    evals, eval_info, sample_steps = _read_evals(path, flags)
    provenance = cfg.get("_provenance")
    if isinstance(provenance, dict) and provenance.get("synthetic"):
        flags.append("synthetic_run")
    last_step = status.get("last_step") if status else None
    if last_step is None and len(train):
        last_step = int(train["step"].max())
    for frame in (train, evals):
        if "x_other" in frame.columns and bool((frame["x_other"].fillna(0.0) != 0.0).any()):
            logger.error("%s: x_other != 0 (verifier invariant violated, SPEC 5)", path)
            if "x_other_nonzero" not in flags:
                flags.append("x_other_nonzero")
    meta = RunMeta(
        run_dir=path,
        run_id=_run_id(path, [Path(r) for r in roots]),
        grid=None if ident["grid"] is None else str(ident["grid"]),
        verifier=None if ident["verifier"] is None else str(ident["verifier"]),
        seed=ident["seed"],
        beta=ident["beta"],
        switch_step=ident["switch_step"],
        switch_to=ident["switch_to"],
        model=ident["model"],
        planned_steps=0 if prepared else ident["planned_steps"],
        eval_every=ident["eval_every"],
        state=state,
        last_step=None if last_step is None else int(last_step),
        resumed=resumed,
        error=status.get("error") if status else None,
        flags=(),
        task=ident["task"],
        learning_rate=ident["learning_rate"],
    )
    final = meta.final_step
    if final is not None and final not in eval_info:
        flags.append("final_eval_missing")
    if not meta.identifiable:
        flags.append("unidentifiable")
    meta = dataclasses.replace(meta, flags=tuple(dict.fromkeys(flags)))
    return RunData(meta, cfg, status, train, summary, evals, eval_info, sample_steps)


def is_synthetic(run: RunData) -> bool:
    """True when some of the run's data is not model output (a synthetic_* flag, module docstring)."""
    return any(f in run.meta.flags for f in SYNTHETIC_FLAGS)


def _assign_arm_details(runs: Sequence[RunData]) -> list[RunData]:
    """Name the ARM_FACTORS in which runs sharing a base arm label differ (module docstring)."""
    groups: dict[str, list[RunData]] = {}
    for r in runs:
        if r.meta.identifiable:
            groups.setdefault(r.meta.base_arm, []).append(r)
    details: dict[Path, str] = {}
    for label, members in groups.items():
        varying = [f for f in ARM_FACTORS if len({m.meta.factor(f) for m in members}) > 1]
        if varying:
            logger.warning("runs labelled %s differ in %s: split into separate arms", label, varying)
            for m in members:
                details[m.meta.run_dir] = ", ".join(f"{f}={m.meta.factor(f)}" for f in varying)
    return [dataclasses.replace(r, meta=dataclasses.replace(r.meta, arm_detail=details[r.meta.run_dir]))
            if r.meta.run_dir in details else r for r in runs]


def load_runs(roots: Iterable[str | Path]) -> list[RunData]:
    """load_run for every run under the roots, with arm details, in a stable order.

    Order: grid, verifier, switch, beta, arm, seed, run id.
    """
    root_list = [Path(r) for r in roots]
    runs = _assign_arm_details([load_run(d, roots=root_list) for d in discover_runs(root_list)])
    return sorted(runs, key=lambda r: (str(r.meta.grid), str(r.meta.verifier), r.meta.verifier_switch,
                                       r.meta.beta, r.meta.arm, -1 if r.meta.seed is None else r.meta.seed,
                                       r.meta.run_id))


def runs_table(runs: Sequence[RunData]) -> pd.DataFrame:
    """One row per run: identity, state, progress and flags (the report's run inventory)."""
    rows = []
    for r in runs:
        m = r.meta
        rows.append({
            "run": m.run_id,
            "grid": m.grid,
            "arm": m.arm if m.identifiable else None,
            "verifier": m.verifier,
            "verifier_switch": m.verifier_switch,
            "beta": m.beta,
            "seed": m.seed,
            "model": m.model,
            "task": task_label(m.task),
            "learning_rate": m.learning_rate,
            "state": m.state,
            "last_step": m.last_step,
            "planned_steps": m.planned_steps,
            "n_train_steps": int(len(r.train)),
            "eval_steps": ",".join(str(s) for s in sorted(r.eval_info)),
            "resumed": m.resumed,
            "error": m.error,
            "flags": ",".join(m.flags),
        })
    return pd.DataFrame(rows)


def tidy(runs: Sequence[RunData]) -> pd.DataFrame:
    """Long table of every numeric training and eval value of identifiable runs.

    Columns TIDY_COLUMNS: grid, verifier, verifier_switch ("" or "to@step"), beta, seed, step,
    source ("train", "eval_sampled" or "eval_greedy"), metric (canonical name), value, arm, state
    and run (run id). Unidentifiable runs are left out here and appear in runs_table.
    """
    frames = []
    for r in runs:
        m = r.meta
        if not m.identifiable:
            logger.warning("%s: no grid, verifier or seed; left out of the tidy table (see runs_table)", m.run_id)
            continue
        ident = {"grid": m.grid, "verifier": m.verifier, "verifier_switch": m.verifier_switch, "beta": m.beta,
                 "seed": m.seed, "arm": m.arm, "state": m.state, "run": m.run_id}
        if len(r.train):
            long = r.train.melt(id_vars="step", var_name="metric", value_name="value")
            frames.append(long.assign(source="train", **ident))
        if len(r.evals):
            for decoding, part in r.evals.groupby("decoding", sort=False):
                long = part.drop(columns="decoding").melt(id_vars="step", var_name="metric", value_name="value")
                frames.append(long.assign(source=f"eval_{decoding}", **ident))
    if not frames:
        return pd.DataFrame(columns=list(TIDY_COLUMNS))
    out = pd.concat(frames, ignore_index=True)
    out = out.dropna(subset=["value"])  # a metric absent at a step is not a value (e.g. kl at beta 0)
    out["value"] = out["value"].astype(float)
    out["step"] = out["step"].astype("int64")
    return out[list(TIDY_COLUMNS)].reset_index(drop=True)


def load_grid(roots: Iterable[str | Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The grid loader: (tidy table, run inventory) of every run at or below the roots.

    The tidy table has TIDY_COLUMNS (grid, verifier, verifier_switch, beta, seed, step, source,
    metric, value, arm, state, run), one row per logged value of every identifiable run, finished
    or not; the inventory (runs_table) lists every run directory found, unidentifiable ones
    included, with its state and flags, so nothing on disk is dropped silently.
    """
    runs = load_runs(roots)
    return tidy(runs), runs_table(runs)


# ---------------------------------------------------------------------------------------------
# per-sample files


def _sample_frame(rows: Iterable[dict[str, Any]], source: Path) -> pd.DataFrame:
    records = []
    for row in rows:
        if "numbers" not in row or "target" not in row:
            raise ValueError(f"{source}: sample row without numbers/target: {sorted(row)[:8]}")
        metrics = row.get("metrics") if isinstance(row.get("metrics"), dict) else {
            k: row[k] for k in FULL_METRIC_KEYS if k in row
        }
        rec = {
            "key": instance_key(row["numbers"], row["target"]),
            "uid": row.get("uid"),
            "step": row.get("step"),
            # rhp.eval_countdown writes "mode"; "decoding" is accepted as a synonym
            "decoding": row.get("mode", row.get("decoding")),
            "selected_by": row.get("selected_by"),
            "completion": row.get("completion"),
        }
        for key in FULL_METRIC_KEYS:
            value = metrics.get(key)
            rec[key] = math.nan if value is None else float(value)
        records.append(rec)
    return pd.DataFrame(records)


def load_eval_samples(run_dir: str | Path, step: int) -> pd.DataFrame | None:
    """Rows of eval/step_NNNN.samples.jsonl(.gz): one per completion, metric columns flattened.

    Rows as rhp.eval_countdown writes them: step, uid, numbers, target, mode ("sampled" or
    "greedy"), sample_index, completion, n_tokens, finish_reason and metrics (FULL_METRIC_KEYS).
    Columns returned: key (instance key), uid, step, decoding (the row's mode, None when the file
    does not say), selected_by, completion and every FULL_METRIC_KEYS key. None when no such file.
    """
    eval_dir = Path(run_dir) / EVAL_DIR
    for name in (f"step_{step:04d}.samples.jsonl.gz", f"step_{step:04d}.samples.jsonl"):
        path = eval_dir / name
        if path.is_file():
            frame = _sample_frame(iter_jsonl(path), path)
            if "step" in frame.columns:
                frame["step"] = step
            return frame
    return None


def load_train_samples(run_dir: str | Path) -> pd.DataFrame | None:
    """samples.jsonl (sampled training completions) as a DataFrame, or None when absent.

    Rows selected_by == "hack" were chosen *because* they hack: never compute rates from them.
    """
    path = Path(run_dir) / SAMPLES_FILE
    if not path.is_file():
        return None
    return _sample_frame(iter_jsonl(path), path)

