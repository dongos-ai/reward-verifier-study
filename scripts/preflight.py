#!/usr/bin/env python3
"""Preflight checks for the rhp GPU box (SPEC 8.5): is this machine ready to run the experiments?

Stages, in order. Every check prints PASS, WARN, FAIL or SKIP, and every non-PASS carries a remedy.

  env          Python and the installed packages against the lock file, the editable rhp install, the model
               revisions pinned in docs/PREREG.md 5.1 (every place in the repository that pins one must pin
               the same commit) and whether each pinned snapshot is already in the Hugging Face cache, the
               environment variables of docs/ENV_NOTES.md section 6, where the Hugging Face cache lives, and
               a C compiler for Triton.
  system       WSL2 (not WSL1) or native Linux, the repository on the Linux filesystem (never /mnt/c),
               the OS release, the GPU paravirtualisation device and libcuda under WSL, memory and swap
               visible to Linux, free disk (under WSL also the Windows drive that holds the virtual disk).
  gpu          nvidia-smi, the driver's CUDA version against the lock's CUDA runtime, torch CUDA, compute
               capability 12.0 with sm_120 kernels, VRAM held by other processes, bf16.
  vllm         a tiny greedy generation with Qwen/Qwen2.5-0.5B-Instruct at its pinned revision, started
               twice in fresh processes: the first start JIT-compiles FlashAttention-2 from PTX (ENV_NOTES
               R2), the second should reuse that cache; both must produce the same text.
  train-smoke  (--train-smoke) a few GRPO steps with colocated vLLM through
               `python -m rhp.train --config configs/smoke_gpu.yaml` (0.5B model).
  sleep-mode   (--sleep-mode-check) the same smoke run twice, with vLLM sleep mode off and on (ENV_NOTES
               R5). With it on, TRL puts the engine to sleep (level 2: the weights are discarded) after
               every generation and wakes it, re-pushes the weights and rebuilds the KV cache before the
               next one, so every step is a sleep -> wake -> generate cycle. Same seed and data, so the
               first step's samples must be identical and the per-step rates must agree.
  burn-in      (--burn-in N) the same for N steps, to surface Triton crashes on consumer Blackwell (R12).
               With --train-config configs/base.yaml and --set overrides it is also the throughput and
               memory profiler of docs/RUNBOOK.md week 2 (seconds per step, peak VRAM).

Every GPU job runs in a child process; this process never initialises CUDA, so it holds no VRAM. While a
child runs, this process polls the device-level free VRAM (NVML, else nvidia-smi) once per second and stops
the child when free VRAM falls below --min-free-vram-gib (default 1.5): driving VRAM to zero under WSL2
can take the Windows host down (ENV_NOTES R9). The poll is a best-effort guard, not a guarantee.

CPU-safe: without an NVIDIA GPU the GPU stages are skipped with a message (or fail with --require-gpu).
Exit codes: 0 no FAIL (WARN allowed), 1 at least one FAIL, 2 bad arguments.

Usage (from the repository root, after `source scripts/env.sh`):
    python scripts/preflight.py                                  # env, system, gpu, vllm
    python scripts/preflight.py --only env,system,gpu            # no vLLM start (fast)
    python scripts/preflight.py --require-gpu --train-smoke --json reports/preflight/preflight-gpu.json
    python scripts/preflight.py --require-gpu --only gpu,burn-in --burn-in 50
    python scripts/preflight.py --require-gpu --only burn-in --burn-in 20 \\
        --train-config configs/base.yaml --set grpo.micro_batch_size=4   # profiling (docs/RUNBOOK.md week 2)
    python scripts/preflight.py --require-gpu --only gpu,sleep-mode --json reports/preflight/sleep-mode.json
`--only` overrides --skip-vllm / --train-smoke / --sleep-mode-check; `--burn-in N` also sets the burn-in length.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import textwrap
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import unquote, urlparse

REPO_ROOT = Path(__file__).resolve().parents[1]

STAGES = ("env", "system", "gpu", "vllm", "train-smoke", "sleep-mode", "burn-in")
DEFAULT_STAGES = ("env", "system", "gpu", "vllm")
GPU_STAGES = frozenset({"gpu", "vllm", "train-smoke", "sleep-mode", "burn-in"})

# --------------------------------------------------------------------------------------------------
# Expectations and thresholds. ENV_NOTES = docs/ENV_NOTES.md (section numbers and risk ids R1-R18).
# --------------------------------------------------------------------------------------------------
LOCK_PYTHON = {  # the Python each lock was compiled for (ENV_NOTES section 1)
    "gpu.lock.txt": (3, 12),
    "gpu.fallback.lock.txt": (3, 12),
    "gpu.cu129.lock.txt": (3, 12),
    "dev-cpu.txt": (3, 14),
}
LOCK_CUDA = {  # CUDA runtime of the torch build each GPU lock installs (ENV_NOTES 3.1, 3.5)
    "gpu.lock.txt": "13.0",
    "gpu.fallback.lock.txt": "13.0",
    "gpu.cu129.lock.txt": "12.9",
}
MIN_WINDOWS_DRIVER = {"13.0": "580.88", "12.9": "576.02"}  # first Windows driver of R580 / R575 (ENV_NOTES 3.4, 3.5)
KEY_PACKAGES = frozenset(  # a different version here changes the numerics or the GPU code path: FAIL, not WARN
    {
        "torch", "vllm", "trl", "transformers", "peft", "accelerate", "datasets", "triton",
        "flashinfer-python", "numpy", "tokenizers", "safetensors", "xgrammar",
    }
)
EXPECTED_ENV = {  # ENV_NOTES section 6, written to scripts/env.sh by scripts/setup_wsl.sh
    "VLLM_USE_FLASHINFER_SAMPLER": "0",  # R3
    "VLLM_WORKER_MULTIPROC_METHOD": "spawn",  # R7
    "CUDA_CACHE_MAXSIZE": "4294967296",  # R2
    "HF_HUB_DISABLE_TELEMETRY": "1",
}
EXPECTED_WSL_ENV = {"TRITON_LIBCUDA_PATH": "/usr/lib/wsl/lib"}  # R13
WSL_LIBCUDA = Path("/usr/lib/wsl/lib/libcuda.so.1")
MIN_FREE_VRAM_GIB = 1.5  # never let a job take the device below this (R8, R9)
OTHER_VRAM_PASS_GIB = 2.0  # VRAM held by other processes (Windows desktop, browsers) at idle
OTHER_VRAM_FAIL_GIB = 4.0  # beyond this the planned budget (vLLM 0.30 x total + trainer) no longer fits
EXPECTED_TOTAL_VRAM_GIB = 15.0  # an RTX 5070 Ti reports about 15.9 GiB; the budgets assume 16 GB
# WSL memory. .wslconfig memory=N GB shows up as about N - 0.4 GiB of MemTotal (16GB -> 15.6, 15GB -> 14.6).
# scripts/windows_host_setup.ps1 -Apply recommends max(RAM/2, min(RAM - 6, 12)) GB, and these bands match its
# host-RAM verdict under that recommendation (tests/test_repo_hygiene.py checks it): a host with >= 30 GB gets
# >= 15 GB (PASS), a 15-29 GB host 9-14 GB (WARN: workable but tight), a smaller host <= 8 GB (FAIL).
WSL_MEM_PASS_GIB = 14.0
WSL_MEM_FAIL_GIB = 8.0  # two bf16 copies of the 1.5B weights (trainer + vLLM, ~3.1 GB each) plus torch, vLLM
#                         and Python at load time (ESTIMATE; swap absorbs short spikes)
# Disk, ESTIMATES until measured (docs/RUNBOOK.md 1.2). Run outputs: pilots ~20 GB, main ~42, switch ~14, beta ~34,
# ladder ~14 (a 300-step 1.5B run ~2.8 GB: 12 fp32 LoRA snapshots of ~150 MB + 2 resume checkpoints of ~0.45 GB).
# The environment (.venv + uv cache ~25 GB, HF cache ~5 GB) is installed before preflight runs. The WSL swap file
# (swap.vhdx, also on C:) can grow to the 16 GB of swap=16GB. Rule (RUNBOOK 1.2): free space >= the run outputs
# still to be written + the swap reserve + a 20 GB margin.
DISK_OUTPUTS_GB = 124.0  # every grid, optional ones included
DISK_CORE_GB = 62.0  # pilots + main grid
DISK_CORE_PRUNED_GB = 45.0  # pilots + main grid with the checkpoints/ of finished runs deleted
DISK_SWAP_GB = 16.0
DISK_MARGIN_GB = 20.0
DISK_PASS_GB = DISK_OUTPUTS_GB + DISK_SWAP_GB + DISK_MARGIN_GB  # 160: the whole plan, from the first preflight
DISK_FAIL_GB = DISK_CORE_PRUNED_GB + DISK_SWAP_GB  # 61: below this not even the pruned core fits, without margin
DISK_ENV_GB = 30.0  # what scripts/windows_host_setup.ps1 adds to these thresholds: it runs before setup
# Model revisions pinned in docs/PREREG.md 5.1. rhp.train and rhp.eval_countdown load rhp.config.PINNED_REVISIONS
# (validate() refuses any other commit), the GSM8K gate (rhp.eval_gsm8k) loads configs/baselines.yaml
# models.*.revision, `make gsm8k-ref` the Makefile's REVISION, and the vllm stage loads these; the env stage FAILs
# when any of the four pins another commit. No run loads the Hub's `main`, so a `main` that has moved on (refs/main
# in the Hugging Face cache) is only a note, never a FAIL.
PINNED_MODEL_REVISIONS = {
    "Qwen/Qwen2.5-0.5B-Instruct": "7ae557604adf67be50417f59c2c2f167def9a775",
    "Qwen/Qwen2.5-1.5B-Instruct": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
}
PIN_SOURCES = ("rhp.config.PINNED_REVISIONS", "scripts/preflight.py PINNED_MODEL_REVISIONS",
               "configs/baselines.yaml models.*.revision", "Makefile REVISION")
HF_TRUE_VALUES = frozenset({"1", "ON", "YES", "TRUE"})  # how huggingface_hub reads HF_HUB_OFFLINE (constants._is_true)
BF16_MAX_REL_ERR = 2e-2  # 256x256 matmul, bf16 inputs vs fp32 reference: the typical error is about 3e-3
JIT_SLOW_FIRST_START_S = 120.0  # a first vLLM start above this suggests the FA2 PTX JIT ran (R2)
JIT_REUSE_RATIO = 0.8  # a second start slower than this fraction of the first means the JIT cache was not reused
STALL_RATIO = 3.0  # a training step slower than this multiple of the median step is a stall
PROBE_FAIL_BLOCKS_GPU_WORK = frozenset({"driver", "torch-cuda", "cuda-runtime", "compute-capability", "bf16"})
# sleep-mode stage (R5): the per-step rates compared between the runs with sleep mode off and on, and how far
# they may differ. After the first update the two runs can drift apart (GPU training is not bit-deterministic),
# so steps after the first are compared with a tolerance of about 4 standard errors of a difference of two
# rates over the 64 completions of a smoke step; an engine that wakes with broken weights produces no valid
# answers, which moves fmt_ok by far more than that.
SLEEP_RATE_KEYS = ("rewards/fmt_ok/mean", "rewards/parse_ok/mean", "rewards/hit/mean", "rewards/v_run/mean")
SLEEP_RATE_TOLERANCE = 0.2
SLEEP_MIN_STEPS = 2  # at least two sleep -> wake -> generate cycles (ENV_NOTES R5)

GPU_MARKER = "PREFLIGHT_GPU_RESULT "
VLLM_MARKER = "PREFLIGHT_VLLM_RESULT "
APT_LINE = "sudo apt-get update && sudo apt-get install -y build-essential python3-venv git curl ca-certificates tmux"
SETUP_DOC = "docs/MAIN_PC_SETUP.md"


# --------------------------------------------------------------------------------------------------
# Result type
# --------------------------------------------------------------------------------------------------
class Status(str, Enum):
    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"
    SKIP = "SKIP"


@dataclass
class Check:
    """One line of the report. Every non-PASS result must say what to do about it."""

    stage: str
    name: str
    status: Status
    detail: str
    remedy: str = ""
    data: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.status is not Status.PASS and not self.remedy.strip():
            raise ValueError(f"{self.stage}/{self.name}: a {self.status.value} check needs a remedy")

    def to_json(self) -> dict[str, Any]:
        out = asdict(self)
        out["status"] = self.status.value
        return out


# --------------------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------------------
def version_tuple(text: str) -> tuple[int, ...]:
    """'580.65.06' -> (580, 65, 6); '13.0' -> (13, 0). Non-numeric parts are ignored."""
    return tuple(int(part) for part in re.findall(r"\d+", text))


def version_at_least(have: str, need: str) -> bool:
    """Numeric dotted-version comparison; missing components count as 0 ('13' >= '13.0')."""
    h, n = version_tuple(have), version_tuple(need)
    width = max(len(h), len(n))
    return h + (0,) * (width - len(h)) >= n + (0,) * (width - len(n))


def canonical_name(name: str) -> str:
    """PEP 503 normalised distribution name ('Flashinfer_Python' -> 'flashinfer-python')."""
    return re.sub(r"[-_.]+", "-", name).lower()


def gib(n_bytes: float) -> float:
    return n_bytes / 2**30


def tail(text: str, n_lines: int = 15) -> str:
    return "\n".join(text.strip().splitlines()[-n_lines:])


def module_exists(name: str) -> bool:
    """importlib.util.find_spec without the ModuleNotFoundError it raises when a parent package is missing."""
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


def read_text(path: str | Path) -> str:
    """File contents, or '' when it cannot be read (absent /proc files on a non-Linux machine)."""
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


# --------------------------------------------------------------------------------------------------
# env stage: lock file, packages, Python, environment variables
# --------------------------------------------------------------------------------------------------
_PIN = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:\[[^\]]*\])?\s*==\s*([^\s;]+)")
_URL_PIN = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:\[[^\]]*\])?\s*@\s*(\S+)")


def wheel_version_from_url(url: str) -> str | None:
    """Version from a wheel URL: '.../vllm-0.31.0%2Bcu129-cp38-abi3-manylinux_2_28_x86_64.whl' -> '0.31.0+cu129'."""
    filename = unquote(Path(urlparse(url).path).name)
    if not filename.endswith(".whl"):
        return None
    parts = filename[: -len(".whl")].split("-")
    return parts[1] if len(parts) >= 5 else None  # name-version[-build]-python-abi-platform


def parse_lock(text: str) -> dict[str, str | None]:
    """Pinned versions of a uv/pip lock: canonical name -> version (None for a URL pin without a version).

    Comments, blank lines and option lines (`-r`, `--index-url`) are skipped. Any other line that is not
    `name==version` or `name @ url` raises ValueError: a lock this script cannot read must not pass.
    """
    pins: dict[str, str | None] = {}
    for raw in text.splitlines():
        line = re.split(r"\s+#|^#", raw, maxsplit=1)[0].strip()
        if not line or line.startswith("-"):
            continue
        match = _PIN.match(line)
        if match:
            pins[canonical_name(match.group(1))] = match.group(2)
            continue
        match = _URL_PIN.match(line)
        if match:
            pins[canonical_name(match.group(1))] = wheel_version_from_url(match.group(2))
            continue
        raise ValueError(f"unrecognised lock line: {raw!r}")
    return pins


def installed_versions() -> dict[str, str]:
    """Canonical name -> version of every distribution visible to this interpreter."""
    out: dict[str, str] = {}
    for dist in importlib.metadata.distributions():
        name = dist.metadata["Name"]
        if name:
            out[canonical_name(name)] = dist.version
    return out


def lock_install_command(lock_rel: str) -> str:
    backend = " --torch-backend cu129" if "cu129" in lock_rel else ""
    return f"uv pip install -r {lock_rel}{backend}"


def check_python(version: Sequence[int], lock_name: str) -> Check:
    have = ".".join(str(v) for v in version[:3])
    expected = LOCK_PYTHON.get(lock_name)
    if expected is None:
        return Check("env", "python", Status.WARN, f"Python {have}; unknown lock {lock_name}",
                     "pass a lock from requirements/ with --lock (or set RHP_LOCK_FILE) so the version can be checked")
    if tuple(version[:2]) == expected:
        return Check("env", "python", Status.PASS, f"Python {have} (the lock was compiled for {expected[0]}.{expected[1]})")
    gpu_lock = lock_name in LOCK_CUDA
    return Check(
        "env", "python", Status.FAIL if gpu_lock else Status.WARN,
        f"Python {have}, but {lock_name} was compiled for {expected[0]}.{expected[1]}",
        "re-run `bash scripts/setup_wsl.sh --recreate-venv` (it installs the pinned CPython 3.12 with uv)"
        if gpu_lock else "use the laptop venv (.venv, Python 3.14) for the dev lock",
    )


def check_packages(lock_rel: str, locked: Mapping[str, str | None], installed: Mapping[str, str]) -> Check:
    """Every pin of the lock must be installed at exactly that version (key packages: FAIL, others: WARN)."""
    missing = sorted(name for name in locked if name not in installed)
    mismatched = sorted(
        (name, want, installed[name])
        for name, want in locked.items()
        if want is not None and name in installed and installed[name] != want
    )
    key_problems = sorted({n for n in missing if n in KEY_PACKAGES} | {m[0] for m in mismatched if m[0] in KEY_PACKAGES})
    data = {"lock": lock_rel, "n_pins": len(locked), "missing": missing,
            "mismatched": [{"name": n, "locked": w, "installed": h} for n, w, h in mismatched]}
    if not missing and not mismatched:
        return Check("env", "packages", Status.PASS, f"all {len(locked)} pins of {lock_rel} are installed", data=data)
    parts = []
    if missing:
        parts.append(f"{len(missing)} missing ({', '.join(missing[:6])}{', ...' if len(missing) > 6 else ''})")
    if mismatched:
        shown = ", ".join(f"{n} {h} (lock {w})" for n, w, h in mismatched[:6])
        parts.append(f"{len(mismatched)} at other versions: {shown}{', ...' if len(mismatched) > 6 else ''}")
    return Check(
        "env", "packages", Status.FAIL if key_problems else Status.WARN, "; ".join(parts),
        f"re-run `bash scripts/setup_wsl.sh` (it runs `{lock_install_command(lock_rel)}`); never pip-install single "
        "packages into .venv. Key packages affected: " + (", ".join(key_problems) or "none"),
        data=data,
    )


def check_rhp_install(repo: Path) -> Check:
    spec = importlib.util.find_spec("rhp")
    if spec is None or spec.origin is None:
        return Check("env", "rhp-install", Status.FAIL, "the rhp package is not importable",
                     "`uv pip install -e . --no-deps` (setup_wsl.sh does this), then `source scripts/env.sh`")
    origin = Path(spec.origin).resolve()
    if (repo / "src" / "rhp").resolve() in origin.parents or origin.parent == (repo / "src" / "rhp").resolve():
        return Check("env", "rhp-install", Status.PASS, f"rhp imports from this checkout ({origin.parent})")
    return Check("env", "rhp-install", Status.WARN, f"rhp imports from {origin.parent}, not from this checkout",
                 "`uv pip install -e . --no-deps` from this repository, or use this repository's venv (source scripts/env.sh)")


def check_env_vars(env: Mapping[str, str], *, is_wsl: bool) -> Check:
    expected = dict(EXPECTED_ENV)
    if is_wsl:
        expected.update(EXPECTED_WSL_ENV)
    problems = [f"{k}={env.get(k, '<unset>')} (want {v})" for k, v in expected.items() if env.get(k) != v]
    if env.get("VLLM_WSL2_ENABLE_PIN_MEMORY", "0") not in ("", "0"):
        problems.append("VLLM_WSL2_ENABLE_PIN_MEMORY is on (pinned memory is capped under WSL2, R6)")
    if "VLLM_ATTENTION_BACKEND" in env:
        problems.append("VLLM_ATTENTION_BACKEND is set, but vLLM 0.31.0 has no such variable (choose the backend "
                        "with the engine argument, R4)")
    if "VLLM_USE_V2_MODEL_RUNNER" in env:
        problems.append(f"VLLM_USE_V2_MODEL_RUNNER={env['VLLM_USE_V2_MODEL_RUNNER']} overrides the default model "
                        "runner (R14): record it as a deviation")
    if not problems:
        return Check("env", "env-vars", Status.PASS, "the variables of ENV_NOTES section 6 are set")
    return Check("env", "env-vars", Status.WARN, "; ".join(problems),
                 "`source scripts/env.sh` in this shell (re-run scripts/setup_wsl.sh if the file is missing); "
                 "unset the variables that ENV_NOTES section 6 says to leave unset")


def check_hf_cache(env: Mapping[str, str]) -> Check:
    hf_home = env.get("HF_HOME")
    if not hf_home:
        return Check("env", "hf-cache", Status.WARN, "HF_HOME is not set (models would go to ~/.cache/huggingface)",
                     "`source scripts/env.sh`, which puts the cache in <repo>/.cache/hf")
    if hf_home.startswith("/mnt/"):
        return Check("env", "hf-cache", Status.WARN, f"HF_HOME={hf_home} is on the Windows filesystem (slow, R16)",
                     "keep the cache on the Linux filesystem: `source scripts/env.sh`")
    return Check("env", "hf-cache", Status.PASS, f"HF_HOME={hf_home}")


def check_compiler(which: Callable[[str], str | None]) -> Check:
    for name in ("gcc", "cc", "clang"):
        found = which(name)
        if found:
            return Check("env", "c-compiler", Status.PASS, f"{name} at {found} (Triton compiles its launcher with it, R13)")
    return Check("env", "c-compiler", Status.FAIL, "no C compiler: Triton raises 'Failed to find C compiler' (R13)", APT_LINE)


def hub_cache_dir(env: Mapping[str, str]) -> Path:
    """Where huggingface_hub keeps models: $HF_HUB_CACHE, else $HF_HOME/hub, else ~/.cache/huggingface/hub."""
    if env.get("HF_HUB_CACHE"):
        return Path(env["HF_HUB_CACHE"])
    if env.get("HF_HOME"):
        return Path(env["HF_HOME"]) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def hub_offline(env: Mapping[str, str]) -> bool:
    """HF_HUB_OFFLINE (or TRANSFORMERS_OFFLINE) as huggingface_hub reads it: when set, no load downloads anything."""
    return (env.get("HF_HUB_OFFLINE") or env.get("TRANSFORMERS_OFFLINE") or "").upper() in HF_TRUE_VALUES


_MAKE_REVISION = re.compile(r"^(?:else[ \t]+)?ifeq[ \t]*\([ \t]*\$\(MODEL\)[ \t]*,[ \t]*([^)\s]+)[ \t]*\)[ \t]*\n"
                            r"[ \t]*REVISION[ \t]*\??=[ \t]*(\S+)", re.M)
_COMMIT_SHA = re.compile(r"^[0-9a-f]{40}$")


def makefile_revisions(text: str) -> dict[str, str]:
    """{model: commit} of the Makefile's `ifeq ($(MODEL),<model>)` + `REVISION ?= <commit>` pairs; the last `else`
    (`REVISION ?= main` for any other model) pins no model and is left out."""
    return dict(_MAKE_REVISION.findall(text))


def _baseline_revisions(path: Path) -> dict[str, str] | str:
    """{model: revision} of the `models:` of configs/baselines.yaml (an entry without a revision pins nothing), or
    why the file cannot be read."""
    try:
        import yaml
    except ImportError as exc:
        return f"PyYAML does not import ({exc})"
    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        return f"cannot read {path}: {exc}"
    models = loaded.get("models") if isinstance(loaded, dict) else None
    if not isinstance(models, dict):
        return f"{path} has no `models:` mapping"
    return {str(name): str(entry["revision"]) for name, entry in models.items()
            if isinstance(entry, dict) and entry.get("revision") is not None}


def read_pin_sources(repo: Path) -> dict[str, dict[str, str] | str]:
    """{source: {model: commit}} for each of PIN_SOURCES, or {source: why it cannot be read}. rhp.config is
    imported (a light module: no torch, no CUDA); configs/baselines.yaml and the Makefile are read from `repo`."""
    sources: dict[str, dict[str, str] | str] = {}
    try:
        from rhp.config import PINNED_REVISIONS
    except ImportError as exc:
        sources[PIN_SOURCES[0]] = f"rhp.config does not import ({exc})"
    else:
        sources[PIN_SOURCES[0]] = dict(PINNED_REVISIONS)
    sources[PIN_SOURCES[1]] = dict(PINNED_MODEL_REVISIONS)
    sources[PIN_SOURCES[2]] = _baseline_revisions(repo / "configs" / "baselines.yaml")
    makefile = repo / "Makefile"
    sources[PIN_SOURCES[3]] = makefile_revisions(read_text(makefile)) if makefile.is_file() else f"no {makefile}"
    return sources


def _pin_text(commit: str) -> str:
    if not commit:
        return "no pin"
    return commit if _COMMIT_SHA.match(commit) else f"{commit!r} (not a full commit SHA)"


def check_model_revisions(sources: Mapping[str, Mapping[str, str] | str]) -> Check:
    """Every place in the repository that pins a model revision (PIN_SOURCES) must pin the same full commit.

    The trainer and the Countdown eval, the GSM8K gate, `make gsm8k-ref` and the vllm stage each load a model at
    their own pin: if two disagreed, the runs, their GSM8K numbers and this preflight would be about different
    models, and only one of them the model of docs/PREREG.md 5.1. A model that one source pins and another does not
    is a disagreement too (the other would load the Hub's `main`). The Hub's `main` itself plays no part here: no
    run loads it (check_model_cache notes where it has moved).
    """
    pins = {name: dict(found) for name, found in sources.items() if not isinstance(found, str)}
    unreadable = {name: why for name, why in sources.items() if isinstance(why, str)}
    agreed: dict[str, str] = {}
    disagreements = []
    for model in sorted({model for found in pins.values() for model in found}):
        by_commit: dict[str, list[str]] = {}
        for name, found in pins.items():
            by_commit.setdefault(found.get(model, ""), []).append(name)
        commit = next(iter(by_commit))
        if len(by_commit) == 1 and _COMMIT_SHA.match(commit):
            agreed[model] = commit
        else:
            disagreements.append(f"{model}: " + "; ".join(f"{_pin_text(sha)} in {', '.join(names)}"
                                                          for sha, names in by_commit.items()))
    data = {"pins": pins, "unreadable": unreadable}
    if not unreadable and not disagreements:
        return Check("env", "model-revisions", Status.PASS, f"the {len(pins)} pin sources agree: "
                     + ", ".join(f"{model}@{sha[:12]}" for model, sha in agreed.items()), data=data)
    remedy = []
    if unreadable:
        remedy.append("every source must be readable (rhp.config imports after `uv pip install -e . --no-deps` and "
                      "`source scripts/env.sh`; configs/baselines.yaml and the Makefile come with the repository)")
    if disagreements:
        remedy.append("start no grid and send this report back (docs/RUNBOOK.md section 10): every source must pin "
                      "the commit of docs/PREREG.md 5.1 (PINNED_REVISIONS in src/rhp/config.py, PINNED_MODEL_REVISIONS "
                      "in scripts/preflight.py, models.<model>.revision in configs/baselines.yaml, the Makefile's "
                      "REVISION); moving a pin to another commit is a decision (docs/DECISIONS.md part C), after the "
                      "freeze a deviation (PREREG section 9)")
    problems = [f"cannot read {name}: {why}" for name, why in unreadable.items()] + disagreements
    return Check("env", "model-revisions", Status.FAIL, "\n".join(problems), "; ".join(remedy), data=data)


def cached_main_commits(cache: Path, repos: Iterable[str]) -> dict[str, str | None]:
    """repo id -> the commit refs/main names in the Hugging Face cache (what the Hub's `main` resolved to when the
    repo was last looked up without a revision), or None when it never was (a load pinned to a commit writes no
    refs/main)."""
    out: dict[str, str | None] = {}
    for repo in repos:
        ref = cache / ("models--" + repo.replace("/", "--")) / "refs" / "main"
        out[repo] = read_text(ref).strip() or None
    return out


def snapshot_files(cache: Path, repo: str, commit: str) -> list[str]:
    """Names of the files the Hugging Face cache holds of `repo` at `commit` (snapshots/<commit>/, which every load
    pinned to that commit fills; a link whose blob is missing does not count)."""
    snapshot = cache / ("models--" + repo.replace("/", "--")) / "snapshots" / commit
    return sorted(p.name for p in snapshot.iterdir() if p.is_file()) if snapshot.is_dir() else []


def check_model_cache(repo: str, commit: str, files: Sequence[str], cached_main: str | None, *,
                      offline: bool = False) -> Check:
    """Is the pinned snapshot of one model (config.json and *.safetensors weights) in the Hugging Face cache?

    PASS when it is. When it is not, the first load at the pinned commit downloads it (the vllm stage, the first run
    of the model): SKIP, nothing to fix, unless HF_HUB_OFFLINE forbids downloads (FAIL). refs/main records what the
    Hub's `main` resolved to when something last looked the model up without a revision (PEFT does at every adapter
    save); no run loads `main`, so a refs/main other than the pin is a note in the detail, never a FAIL.
    """
    name = "model-cache/" + repo.rsplit("/", 1)[-1]
    weights = [f for f in files if f.endswith(".safetensors")]
    data = {"repo": repo, "commit": commit, "files": list(files), "cached_main": cached_main, "offline": offline}
    note = ""
    if cached_main is not None and cached_main != commit:
        note = (f"; note: refs/main in the cache is {cached_main[:12]}, so the Hub's `main` has moved past the pin "
                "(no run loads `main`)")
    if "config.json" in files and weights:
        return Check("env", name, Status.PASS,
                     f"the pinned commit {commit[:12]} is in the Hugging Face cache ({', '.join(weights)}){note}",
                     data=data)
    missing = [part for part, there in (("config.json", "config.json" in files), ("weights", weights)) if not there]
    state = "not downloaded yet" if not files else f"only partly cached (no {' and no '.join(missing)})"
    download = f"hf download {repo} --revision {commit}"
    if offline:
        return Check("env", name, Status.FAIL,
                     f"the pinned commit {commit[:12]} is {state}, and HF_HUB_OFFLINE forbids the download{note}",
                     f"download it once with the Hub reachable: `HF_HUB_OFFLINE=0 {download}`", data=data)
    return Check("env", name, Status.SKIP, f"the pinned commit {commit[:12]} is {state}{note}",
                 "nothing to fix: the first load at the pinned commit downloads it (the vllm stage, the first run of "
                 f"the model); to download it now: `{download}`", data=data)


# --------------------------------------------------------------------------------------------------
# system stage: WSL, repository location, OS, memory, disk
# --------------------------------------------------------------------------------------------------
def classify_kernel(osrelease: str) -> str:
    """'wsl2', 'wsl1' or 'linux' from /proc/sys/kernel/osrelease."""
    low = osrelease.lower()
    if "microsoft" not in low and "wsl" not in low:
        return "linux"
    return "wsl2" if ("wsl2" in low or "microsoft-standard" in low) else "wsl1"


def check_kernel(kind: str, osrelease: str) -> Check:
    if kind == "wsl2":
        return Check("system", "wsl", Status.PASS, f"WSL2 (kernel {osrelease})")
    if kind == "linux":
        return Check("system", "wsl", Status.PASS, f"native Linux (kernel {osrelease})")
    return Check("system", "wsl", Status.FAIL, f"WSL1 (kernel {osrelease}): WSL1 has no GPU access",
                 "in Windows PowerShell: `wsl --set-version Ubuntu-24.04 2` (or reinstall the distro as WSL2)")


def check_repo_location(repo: Path, *, is_wsl: bool) -> Check:
    if is_wsl and re.match(r"^/mnt/[a-zA-Z]/", repo.as_posix()):
        return Check("system", "repo-location", Status.FAIL, f"the repository is on the Windows drive: {repo}",
                     f"re-extract the bundle into your Linux home (`cd ~ && tar -xzf ...`) and work there (R16, {SETUP_DOC} "
                     "section 3)")
    return Check("system", "repo-location", Status.PASS, f"repository at {repo}")


def parse_os_release(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        if "=" in line and not line.startswith("#"):
            key, _, value = line.partition("=")
            out[key.strip()] = value.strip().strip('"')
    return out


def check_os_release(info: Mapping[str, str]) -> Check:
    name = info.get("PRETTY_NAME", "unknown")
    if info.get("ID") == "ubuntu" and info.get("VERSION_ID") == "24.04":
        return Check("system", "os", Status.PASS, name)
    return Check("system", "os", Status.WARN, f"{name}: the setup was written for Ubuntu 24.04",
                 "any glibc >= 2.31 Linux should work (ENV_NOTES section 1), but the docs assume Ubuntu 24.04")


def parse_meminfo(text: str) -> dict[str, int]:
    """/proc/meminfo -> {field: kB}."""
    out: dict[str, int] = {}
    for line in text.splitlines():
        match = re.match(r"^(\w+):\s+(\d+)", line)
        if match:
            out[match.group(1)] = int(match.group(2))
    return out


def check_memory(meminfo: Mapping[str, int], *, is_wsl: bool) -> list[Check]:
    total = meminfo.get("MemTotal", 0) / 2**20
    swap = meminfo.get("SwapTotal", 0) / 2**20
    available = meminfo.get("MemAvailable", 0) / 2**20
    where = "WSL" if is_wsl else "Linux"
    fix = ("set `memory=` in %UserProfile%\\.wslconfig: `scripts/windows_host_setup.ps1 -Apply` writes "
           "max(RAM/2, min(RAM - 6, 12)) GB (10 GB on a 16 GB host), `-Apply -MemoryGB <n>` writes n GB; then "
           "`wsl --shutdown`" if is_wsl else "add RAM or close memory-heavy programs")
    data = {"mem_total_gib": round(total, 2), "mem_available_gib": round(available, 2), "swap_gib": round(swap, 2)}
    if total >= WSL_MEM_PASS_GIB:
        mem = Check("system", "memory", Status.PASS, f"{where} sees {total:.1f} GiB RAM ({available:.1f} available)", data=data)
    elif total >= WSL_MEM_FAIL_GIB:
        warn_fix = fix + ("; on a host with less than 30 GB of RAM this WARN is expected (Windows needs the rest): "
                          "keep swap on and close other programs during runs" if is_wsl else "")
        mem = Check("system", "memory", Status.WARN, f"{where} sees {total:.1f} GiB RAM (plan: >= {WSL_MEM_PASS_GIB} GiB)",
                    warn_fix, data=data)
    else:
        mem = Check("system", "memory", Status.FAIL,
                    f"{where} sees only {total:.1f} GiB RAM (need >= {WSL_MEM_FAIL_GIB} GiB)", fix, data=data)
    if swap > 0:
        sw = Check("system", "swap", Status.PASS, f"{swap:.1f} GiB swap")
    else:
        sw = Check("system", "swap", Status.WARN, "no swap: a RAM spike while loading models would kill the run",
                   "set `swap=16GB` in .wslconfig (windows_host_setup.ps1 -Apply), then `wsl --shutdown`"
                   if is_wsl else "add a swap file")
    return [mem, sw]


def check_disk(free_by_location: Sequence[tuple[str, float]]) -> Check:
    """free_by_location: (label, free GB). The smallest one limits what the runs can write."""
    label, free = min(free_by_location, key=lambda item: item[1])
    detail = ", ".join(f"{name}: {gb:.0f} GB free" for name, gb in free_by_location)
    data = {name: round(gb, 1) for name, gb in free_by_location}
    if free >= DISK_PASS_GB:
        return Check("system", "disk", Status.PASS, detail, data=data)
    remedy = (f"rule (docs/RUNBOOK.md 1.2): free space on {label} >= the run outputs still to be written + "
              f"{DISK_SWAP_GB:.0f} GB for the WSL swap file + {DISK_MARGIN_GB:.0f} GB. Outputs from the start: about "
              f"{DISK_OUTPUTS_GB:.0f} GB for every grid, {DISK_CORE_GB:.0f} GB for the pilots plus the main grid "
              f"({DISK_CORE_PRUNED_GB:.0f} GB with the checkpoints/ of finished runs deleted); later in the plan a WARN "
              "is expected, check the rule instead. Space freed inside Ubuntu (checkpoints/ of runs whose status is "
              "done, `uv cache clean`, runs/_preflight/) is reused by later runs but does not shrink the virtual disk "
              "on C:; RUNBOOK 1.2 shows how to compact it")
    return Check("system", "disk", Status.WARN if free >= DISK_FAIL_GB else Status.FAIL, detail, remedy, data=data)


# --------------------------------------------------------------------------------------------------
# gpu stage: nvidia-smi, driver, torch probe, VRAM
# --------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class SmiInfo:
    driver: str | None = None
    cuda: str | None = None
    name: str | None = None
    total_mib: float | None = None
    used_mib: float | None = None
    free_mib: float | None = None
    compute_cap: str | None = None


def parse_smi_header(text: str) -> tuple[str | None, str | None]:
    """(driver version, newest supported CUDA version) from the banner of plain `nvidia-smi`.

    Under WSL2 'Driver Version' is the Windows driver (for example 581.57); natively it is the Linux one.
    'CUDA Version' is the newest CUDA the driver supports: the field to compare with the runtime (ENV_NOTES 3.4).
    Newer drivers (616.92 under WSL2, nvidia-smi 615.71.08) label the same two fields 'KMD Version' and
    'CUDA UMD Version'.
    """
    driver = re.search(r"(?:Driver|KMD) Version:\s*([0-9][0-9.]*)", text)
    cuda = re.search(r"CUDA (?:UMD )?Version:\s*([0-9]+\.[0-9]+)", text)
    return (driver.group(1) if driver else None, cuda.group(1) if cuda else None)


SMI_QUERY = "name,driver_version,memory.total,memory.used,memory.free,compute_cap"


def parse_smi_query(text: str) -> list[dict[str, str]]:
    """Rows of `nvidia-smi --query-gpu=SMI_QUERY --format=csv,noheader,nounits` (a name may contain commas)."""
    rows = []
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue
        values = [", ".join(parts[:-5]), *parts[-5:]]
        rows.append(dict(zip(("name", "driver_version", "memory.total", "memory.used", "memory.free", "compute_cap"), values)))
    return rows


def _float_or_none(value: str | None) -> float | None:
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None


def smi_info(header: str, query: str) -> SmiInfo:
    driver, cuda = parse_smi_header(header)
    rows = parse_smi_query(query)
    row = rows[0] if rows else {}
    return SmiInfo(
        driver=driver or row.get("driver_version"),
        cuda=cuda,
        name=row.get("name"),
        total_mib=_float_or_none(row.get("memory.total")),
        used_mib=_float_or_none(row.get("memory.used")),
        free_mib=_float_or_none(row.get("memory.free")),
        compute_cap=row.get("compute_cap"),
    )


def check_driver(smi: SmiInfo, *, lock_cuda: str | None, is_wsl: bool) -> Check:
    data = asdict(smi)
    if smi.cuda is None:
        return Check("gpu", "driver", Status.FAIL, "nvidia-smi printed no 'CUDA Version'",
                     f"update the NVIDIA driver (Windows >= 580.88 under WSL2), see {SETUP_DOC} section 2", data=data)
    driver = smi.driver or "?"
    if lock_cuda is None:
        return Check("gpu", "driver", Status.PASS, f"driver {driver}, supports CUDA <= {smi.cuda} (no GPU lock selected)",
                     data=data)
    if version_at_least(smi.cuda, lock_cuda):
        return Check("gpu", "driver", Status.PASS,
                     f"driver {driver} supports CUDA <= {smi.cuda}; the lock's runtime is CUDA {lock_cuda}", data=data)
    fix = (f"update the Windows NVIDIA driver to >= {MIN_WINDOWS_DRIVER.get(lock_cuda, '?')} (Game Ready or Studio), "
           "reboot, re-run; " if is_wsl else "install an R580 (CUDA 13) Linux driver, >= 580.65.06 (ENV_NOTES 3.4); ")
    fix += ("if the driver cannot be updated, rebuild with `bash scripts/setup_wsl.sh --cu129 --recreate-venv` "
            "(needs >= 576.02, ENV_NOTES 3.5)") if lock_cuda == "13.0" else "see ENV_NOTES 3.5"
    return Check("gpu", "driver", Status.FAIL,
                 f"driver {driver} supports CUDA <= {smi.cuda}, but the lock's torch needs CUDA {lock_cuda} (R1)", fix,
                 data=data)


def check_idle_vram(total_gib: float, free_gib: float) -> list[Check]:
    other = max(0.0, total_gib - free_gib)
    data = {"total_gib": round(total_gib, 2), "free_gib": round(free_gib, 2), "other_processes_gib": round(other, 2)}
    if total_gib >= EXPECTED_TOTAL_VRAM_GIB:
        total = Check("gpu", "vram-total", Status.PASS, f"{total_gib:.1f} GiB VRAM", data=data)
    else:
        total = Check("gpu", "vram-total", Status.WARN, f"{total_gib:.1f} GiB VRAM; the memory plan assumes a 16 GB card",
                      "lower generation.vllm_gpu_memory_utilization and grpo.micro_batch_size after profiling "
                      "(docs/RUNBOOK.md week 2)", data=data)
    detail = f"{free_gib:.1f} GiB free; other processes hold {other:.1f} GiB"
    fix = ("close games, OBS, video players and browser tabs; turn off browser hardware acceleration; if the CPU "
           "has an iGPU, plug the monitor into the motherboard (R8)")
    if other <= OTHER_VRAM_PASS_GIB:
        idle = Check("gpu", "vram-free", Status.PASS, detail, data=data)
    elif other <= OTHER_VRAM_FAIL_GIB:
        idle = Check("gpu", "vram-free", Status.WARN, detail, fix, data=data)
    else:
        idle = Check("gpu", "vram-free", Status.FAIL, detail + " (the planned budget no longer fits)", fix, data=data)
    return [total, idle]


def check_torch_probe(probe: Mapping[str, Any], *, lock_cuda: str | None, driver_cuda: str | None) -> list[Check]:
    """Turn the JSON of the --gpu-child probe into checks (pure, unit-tested)."""
    if probe.get("error"):
        return [Check("gpu", "torch-cuda", Status.FAIL, f"the torch probe failed: {probe['error']}",
                      "run `python -c 'import torch; print(torch.cuda.is_available())'` to see the full error; "
                      "re-run scripts/setup_wsl.sh if torch is missing", data=dict(probe))]
    torch_cuda = probe.get("torch_cuda")
    version = probe.get("torch_version", "?")
    if torch_cuda is None:
        return [Check("gpu", "torch-cuda", Status.FAIL, f"torch {version} is a CPU-only build",
                      "rebuild the venv from a GPU lock: `bash scripts/setup_wsl.sh --recreate-venv`", data=dict(probe))]
    if not probe.get("cuda_available"):
        return [Check("gpu", "torch-cuda", Status.FAIL, f"torch {version} (CUDA {torch_cuda}) sees no GPU",
                      "check `nvidia-smi` and /dev/dxg; on WSL run `wsl --update` in Windows and reboot (R1, R13)",
                      data=dict(probe))]
    checks = [Check("gpu", "torch-cuda", Status.PASS, f"torch {version}, CUDA runtime {torch_cuda}, "
                                                      f"device {probe.get('device_name')}", data=dict(probe))]
    runtime_problems = []
    if lock_cuda is not None and torch_cuda != lock_cuda:
        runtime_problems.append(f"the lock expects CUDA {lock_cuda} (was the venv built from another lock?)")
    if driver_cuda is not None and not version_at_least(driver_cuda, torch_cuda):
        runtime_problems.append(f"the driver supports only CUDA {driver_cuda}")
    if runtime_problems:
        checks.append(Check("gpu", "cuda-runtime", Status.FAIL, f"torch runtime CUDA {torch_cuda}: " + "; ".join(runtime_problems),
                            "update the driver (R1) or rebuild the venv from the matching lock (`--recreate-venv`)"))
    else:
        checks.append(Check("gpu", "cuda-runtime", Status.PASS, f"CUDA {torch_cuda} runtime fits driver CUDA {driver_cuda or '?'}"))
    capability = tuple(probe.get("capability") or ())
    arch_list = list(probe.get("arch_list") or [])
    if capability == (12, 0) and "sm_120" in arch_list:
        checks.append(Check("gpu", "compute-capability", Status.PASS, "compute capability 12.0 with native sm_120 kernels"))
    elif capability == (12, 0):
        checks.append(Check("gpu", "compute-capability", Status.FAIL, f"compute capability 12.0, but torch has kernels for {arch_list}",
                            "the lock's torch 2.13.0 ships sm_120 kernels (ENV_NOTES 3.1): rebuild the venv with setup_wsl.sh"))
    else:
        cap = ".".join(str(c) for c in capability) or "?"
        checks.append(Check("gpu", "compute-capability", Status.WARN,
                            f"compute capability {cap}; the stack was checked for 12.0 (RTX 5070 Ti)",
                            "the code is not GPU specific, but redo the throughput and memory profiling (docs/RUNBOOK.md week 2)"))
    rel = probe.get("bf16_rel_err")
    if probe.get("bf16_supported") and isinstance(rel, (int, float)) and math.isfinite(rel) and rel <= BF16_MAX_REL_ERR:
        checks.append(Check("gpu", "bf16", Status.PASS, f"bf16 matmul relative error {rel:.1e}"))
    else:
        checks.append(Check("gpu", "bf16", Status.FAIL, f"bf16 supported={probe.get('bf16_supported')}, matmul relative error {rel}",
                            "the models train in bfloat16; check the driver and the GPU (stock clocks, R12)"))
    return checks


# --------------------------------------------------------------------------------------------------
# Child processes and the VRAM watchdog
# --------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class VramSample:
    total_gib: float
    used_gib: float
    free_gib: float


Sampler = Callable[[], "VramSample | None"]


class ProcessLike(Protocol):
    pid: int

    def poll(self) -> int | None: ...

    def wait(self, timeout: float | None = None) -> int: ...


@dataclass
class Supervised:
    """What happened to a supervised child process."""

    returncode: int | None
    elapsed_s: float
    timed_out: bool = False
    breached: bool = False
    min_free_gib: float | None = None
    max_used_gib: float | None = None
    n_samples: int = 0


def _signal_group(proc: Any, sig: int) -> bool:
    """Send sig to the child's process group (POSIX); False when it is already gone."""
    try:
        os.killpg(os.getpgid(proc.pid), sig)
    except ProcessLookupError:
        return False
    return True


def terminate_process(proc: Any, grace_s: float = 20.0) -> None:
    """Stop a child and everything it started: SIGTERM to its process group, SIGKILL after grace_s."""
    import signal

    if proc.poll() is not None:
        return
    if os.name == "posix":
        if not _signal_group(proc, signal.SIGTERM):
            return
        try:
            proc.wait(timeout=grace_s)
        except subprocess.TimeoutExpired:
            _signal_group(proc, signal.SIGKILL)
            proc.wait()
    else:
        proc.terminate()
        try:
            proc.wait(timeout=grace_s)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def supervise(
    proc: ProcessLike,
    *,
    sampler: Sampler | None,
    floor_gib: float,
    timeout_s: float,
    interval_s: float = 1.0,
    stop: Callable[[Any], None] = terminate_process,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> Supervised:
    """Wait for proc while sampling device VRAM; stop it when free VRAM < floor_gib or after timeout_s."""
    start = clock()
    result = Supervised(returncode=None, elapsed_s=0.0)
    while proc.poll() is None:
        sample = sampler() if sampler is not None else None
        if sample is not None:
            result.n_samples += 1
            result.min_free_gib = sample.free_gib if result.min_free_gib is None else min(result.min_free_gib, sample.free_gib)
            result.max_used_gib = sample.used_gib if result.max_used_gib is None else max(result.max_used_gib, sample.used_gib)
            if sample.free_gib < floor_gib:
                result.breached = True
                stop(proc)
                break
        if clock() - start > timeout_s:
            result.timed_out = True
            stop(proc)
            break
        sleep(interval_s)
    result.returncode = proc.wait()
    result.elapsed_s = clock() - start
    return result


def find_nvidia_smi() -> str | None:
    """nvidia-smi on PATH, or WSL's copy in /usr/lib/wsl/lib."""
    found = shutil.which("nvidia-smi")
    if found:
        return found
    wsl_copy = Path("/usr/lib/wsl/lib/nvidia-smi")
    return str(wsl_copy) if wsl_copy.is_file() else None


def _nvml_sampler() -> Sampler | None:
    """Device-level VRAM through NVML (package nvidia-ml-py); None when NVML is unusable here."""
    try:
        import pynvml
    except ImportError:
        return None
    try:
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    except pynvml.NVMLError:
        return None

    def sample() -> VramSample | None:
        try:
            info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        except pynvml.NVMLError:
            return None
        return VramSample(gib(info.total), gib(info.used), gib(info.free))

    return sample if sample() is not None else None


def _smi_sampler() -> Sampler | None:
    """Device-level VRAM through `nvidia-smi --query-gpu`; None without nvidia-smi."""
    smi = find_nvidia_smi()
    if smi is None:
        return None

    def sample() -> VramSample | None:
        code, out = run_command([smi, "--query-gpu=memory.total,memory.used,memory.free", "--format=csv,noheader,nounits"],
                                timeout_s=15)
        lines = out.strip().splitlines() if code == 0 else []
        values = [_float_or_none(p.strip()) for p in lines[0].split(",")] if lines else []
        if len(values) != 3 or any(v is None for v in values):
            return None
        total, used, free = (float(v) / 1024 for v in values)  # MiB -> GiB
        return VramSample(total, used, free)

    return sample if sample() is not None else None


def make_vram_sampler() -> Sampler | None:
    """NVML if usable, else nvidia-smi, else None. Per-process numbers do not exist under WSL2 (R8), device
    totals do; NVML creates no CUDA context, so sampling costs no VRAM."""
    return _nvml_sampler() or _smi_sampler()


def run_command(cmd: Sequence[str], timeout_s: float = 60.0) -> tuple[int, str]:
    """Run a short command; (returncode, stdout+stderr). A missing program gives 127, a timeout 124."""
    try:
        out = subprocess.run(list(cmd), capture_output=True, text=True, timeout=timeout_s, check=False)
    except OSError as exc:
        return 127, str(exc)
    except subprocess.TimeoutExpired:
        return 124, f"timed out after {timeout_s:.0f} s"
    return out.returncode, out.stdout + out.stderr


SIGNAL_NAMES = {4: "SIGILL", 6: "SIGABRT", 7: "SIGBUS", 9: "SIGKILL", 11: "SIGSEGV", 15: "SIGTERM"}  # Linux numbers


def describe_returncode(returncode: int | None) -> tuple[str, str]:
    """(what happened, what to do) for a child's exit status (negative = killed by that signal)."""
    if returncode is None:
        return "did not exit", "see the log"
    if returncode == 0:
        return "exit 0", ""
    signum = -returncode if returncode < 0 else (returncode - 128 if 128 < returncode < 160 else None)
    name = SIGNAL_NAMES.get(signum or -1)
    if name in ("SIGSEGV", "SIGBUS", "SIGILL"):
        return (f"crashed with {name}",
                "a native crash; on consumer Blackwell this is most likely the open Triton issue (ENV_NOTES R12): re-run "
                "once; if it recurs use stock clocks and voltage (no undervolt), then vLLM enforce_eager, and record it "
                "(docs/RUNBOOK.md decision tree, 'segfault')")
    if name == "SIGKILL":
        return ("killed with SIGKILL",
                "either this script stopped it (see the vram and timeout checks) or Linux ran out of RAM (OOM killer): "
                "check `sudo dmesg | tail`; raise .wslconfig memory / swap")
    if name == "SIGABRT":
        return ("aborted (SIGABRT)",
                "usually a CUDA error; read the log. 'cudaErrorUnknown' during CUDA graph capture is R11: `wsl --update`, "
                "then vLLM enforce_eager")
    if name == "SIGTERM":
        return "terminated (SIGTERM)", "stopped by this script or by the user; see the other checks"
    return f"exit code {returncode}", "read the log tail and the docs/RUNBOOK.md decision tree"


def child_env(extra: Mapping[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")  # R3
    if extra:
        env.update(extra)
    return env


def run_supervised(
    cmd: Sequence[str],
    *,
    log_path: Path,
    sampler: Sampler | None,
    floor_gib: float,
    timeout_s: float,
    env: Mapping[str, str],
    cwd: Path,
) -> tuple[Supervised, str]:
    """Start cmd with stdout+stderr in log_path, supervise it, return the outcome and the log text."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    extra: dict[str, Any] = {"start_new_session": True} if os.name == "posix" else {}
    with open(log_path, "wb") as log:
        proc = subprocess.Popen(list(cmd), stdout=log, stderr=subprocess.STDOUT, cwd=cwd, env=dict(env), **extra)
        try:
            result = supervise(proc, sampler=sampler, floor_gib=floor_gib, timeout_s=timeout_s)
        except KeyboardInterrupt:
            terminate_process(proc)
            raise
    return result, read_text(log_path)


def extract_marked_json(text: str, marker: str) -> dict[str, Any] | None:
    """The JSON object on the last line that starts with marker (a child prints exactly one)."""
    for line in reversed(text.splitlines()):
        if line.startswith(marker):
            try:
                value = json.loads(line[len(marker):])
            except json.JSONDecodeError:
                return None
            return value if isinstance(value, dict) else None
    return None


# --------------------------------------------------------------------------------------------------
# vllm stage
# --------------------------------------------------------------------------------------------------
_BACKEND = re.compile(r"Using\s+(?:AttentionBackendEnum\.)?([A-Za-z][A-Za-z0-9_ ]{0,40}?)\s+backend\b", re.I)


def find_attention_backend(log_text: str) -> str | None:
    """The attention backend vLLM reports ('Using FLASH_ATTN backend', 'Using Flash Attention backend on V1')."""
    found = _BACKEND.findall(log_text)
    return found[-1].strip() if found else None


@dataclass
class VllmStart:
    ok: bool
    wall_s: float
    init_s: float | None = None
    gen_s: float | None = None
    text: str | None = None
    backend: str | None = None
    error: str | None = None
    log_path: str | None = None
    min_free_gib: float | None = None


def assess_vllm(first: VllmStart, second: VllmStart | None) -> list[Check]:
    """Two fresh starts: both must work and agree; the second should not repeat a slow JIT (R2)."""
    checks: list[Check] = []
    for label, start in (("vllm-start-1", first), ("vllm-start-2", second)):
        if start is None:
            continue
        if start.ok:
            checks.append(Check("vllm", label, Status.PASS,
                                f"engine up in {start.init_s or 0:.0f} s, generation {start.gen_s or 0:.1f} s "
                                f"(process {start.wall_s:.0f} s)", data=asdict(start)))
        else:
            checks.append(Check("vllm", label, Status.FAIL, f"vLLM failed: {start.error}",
                                f"read {start.log_path}, then 'vLLM start failure' in the docs/RUNBOOK.md decision tree "
                                "(free VRAM, `--attention-backend TRITON_ATTN`, `--enforce-eager`; R2, R4, R11, R14)",
                                data=asdict(start)))
    if not (first.ok and second is not None and second.ok):
        return checks
    backend = first.backend or second.backend
    if backend:
        checks.append(Check("vllm", "attention-backend", Status.PASS,
                            f"vLLM reports the {backend} backend (FLASH_ATTN = FA2 JIT-compiled from PTX on sm_120, R2)"))
    else:
        checks.append(Check("vllm", "attention-backend", Status.WARN, "no 'Using ... backend' line in the vLLM log",
                            f"find the attention backend in {first.log_path} and note it in docs/LAB_NOTEBOOK.md (R4)"))
    if first.text != second.text:
        checks.append(Check("vllm", "determinism", Status.WARN, "two identical greedy runs produced different text",
                            "note it in the lab notebook; a numeric difference can flip one greedy token, but if it recurs "
                            "check for other GPU load and compare with `--enforce-eager`"))
    else:
        checks.append(Check("vllm", "determinism", Status.PASS, "both starts produced the same greedy text"))
    init1, init2 = first.init_s or 0.0, second.init_s or 0.0
    if init1 >= JIT_SLOW_FIRST_START_S and init2 > JIT_REUSE_RATIO * init1:
        checks.append(Check("vllm", "jit-cache", Status.WARN,
                            f"second start {init2:.0f} s vs first {init1:.0f} s: the FA2 JIT cache was not reused",
                            "check CUDA_CACHE_MAXSIZE=4294967296 (source scripts/env.sh) and that ~/.nv/ComputeCache is "
                            "writable (R2)"))
    else:
        checks.append(Check("vllm", "jit-cache", Status.PASS, f"first start {init1:.0f} s, second {init2:.0f} s"))
    return checks


# --------------------------------------------------------------------------------------------------
# train-smoke and burn-in stages
# --------------------------------------------------------------------------------------------------
def read_jsonl_tolerant(path: Path) -> list[dict[str, Any]]:
    """Rows of a JSONL file; a truncated last line (a writer killed mid-line) is ignored."""
    lines = [line for line in read_text(path).splitlines() if line.strip()]
    rows = []
    for i, line in enumerate(lines):
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            if i == len(lines) - 1:
                break
            raise ValueError(f"{path}:{i + 1}: invalid JSON line ({exc})") from exc
        if isinstance(value, dict):
            rows.append(value)
    return rows


@dataclass(frozen=True)
class TrainLogSummary:
    steps: tuple[int, ...]
    nonfinite: tuple[str, ...]  # e.g. "step 7: loss=nan"
    s_per_step_median: float | None
    s_per_step_max: float | None
    keys: frozenset[str]
    speed_source: str | None = None  # "step_time" (TRL's own timer) or "wall_time_s" (differences)


def _drop_warmup(values: list[float], warmup: int) -> list[float]:
    """Leave out the first `warmup` values (compilation, CUDA graph capture) when at least 3 remain."""
    return values[warmup:] if len(values) - warmup >= 3 else values


def summarize_train_log(rows: Iterable[Mapping[str, Any]], *, warmup_steps: int = 2) -> TrainLogSummary:
    """Steps, non-finite loss / grad_norm, and seconds per step from train_log.jsonl (SPEC 6).

    Step rows are those with a 'loss' (TRL's final summary row has 'train_loss' instead). Seconds per step
    are TRL's own `step_time` (generation, scoring and the update; docs/TRL_FACTS.md section D) when it is
    logged, else differences of consecutive 'wall_time_s'; the first warmup_steps values are left out
    when at least 3 remain.
    """
    by_step: dict[int, Mapping[str, Any]] = {}
    keys: set[str] = set()
    for row in rows:
        keys.update(row)
        if "loss" in row and isinstance(row.get("step"), int):
            by_step[row["step"]] = row
    steps = tuple(sorted(by_step))
    nonfinite = []
    for step in steps:
        for key in ("loss", "grad_norm"):
            value = by_step[step].get(key)
            if isinstance(value, (int, float)) and not math.isfinite(value):
                nonfinite.append(f"step {step}: {key}={value}")
            elif value is None and key == "loss":
                nonfinite.append(f"step {step}: loss=None")
    timed = [by_step[s].get("step_time") for s in steps]
    durations = [float(t) for t in timed if isinstance(t, (int, float)) and math.isfinite(t)]
    source: str | None = "step_time"
    if not durations:
        walls = [by_step[s].get("wall_time_s") for s in steps]
        durations = [float(b - a) for a, b in zip(walls, walls[1:])
                     if isinstance(a, (int, float)) and isinstance(b, (int, float))]
        source = "wall_time_s" if durations else None
    durations = _drop_warmup(durations, warmup_steps)
    return TrainLogSummary(
        steps, tuple(nonfinite),
        statistics.median(durations) if durations else None,
        max(durations) if durations else None,
        frozenset(keys), source,
    )


def expected_reward_keys() -> list[str]:
    """`rewards/<name>/mean` for the training reward and every FULL_METRIC_KEYS entry (SPEC 4.5, 8.2).

    Raises ImportError when rhp.metrics does not import; the training stages turn that into a FAIL.
    """
    from rhp.metrics import FULL_METRIC_KEYS

    return ["rewards/v_run/mean"] + [f"rewards/{key}/mean" for key in FULL_METRIC_KEYS]


@dataclass
class TrainOutcome:
    kind: str  # "train-smoke", "sleep-mode" or "burn-in"
    requested_steps: int
    supervised: Supervised
    log_path: str
    floor_gib: float
    run_dir: str | None = None
    status_state: str | None = None
    snapshot_found: bool = False
    summary: TrainLogSummary | None = None
    expected_keys: tuple[str, ...] = ()  # expected_reward_keys(); empty means they could not be determined
    missing_keys: tuple[str, ...] = ()
    backend: str | None = None
    baseline_used_gib: float | None = None
    log_tail: str = ""


def assess_training(o: TrainOutcome) -> list[Check]:
    """Exit status, VRAM floor, logged steps, finiteness, artefacts, metric keys and speed of one run."""
    stage, sup = o.kind, o.supervised
    checks: list[Check] = []
    what, fix = describe_returncode(sup.returncode)
    data = {"log": o.log_path, "run_dir": o.run_dir, "elapsed_s": round(sup.elapsed_s, 1)}
    if sup.breached:
        checks.append(Check(stage, "exit", Status.FAIL, f"stopped by the VRAM watchdog after {sup.elapsed_s:.0f} s",
                            "see the vram check below", data=data))
    elif sup.timed_out:
        checks.append(Check(stage, "exit", Status.FAIL, f"timed out after {sup.elapsed_s:.0f} s",
                            "raise --timeout if the steps are just slow; otherwise see 'slow steps' in the docs/RUNBOOK.md "
                            "decision tree", data=data))
    elif sup.returncode == 0:
        checks.append(Check(stage, "exit", Status.PASS, f"finished in {sup.elapsed_s:.0f} s", data=data))
    else:
        checks.append(Check(stage, "exit", Status.FAIL, f"{what}; log tail:\n{o.log_tail}", fix or "read the log", data=data))
    vram = {"min_free_gib": sup.min_free_gib, "max_used_gib": sup.max_used_gib, "baseline_used_gib": o.baseline_used_gib,
            "samples": sup.n_samples}
    if sup.n_samples == 0 or sup.min_free_gib is None or sup.max_used_gib is None:
        checks.append(Check(stage, "vram", Status.WARN, "VRAM could not be sampled (no NVML and no nvidia-smi)",
                            "nvidia-ml-py is in the lock (re-run setup_wsl.sh), or put nvidia-smi on PATH", data=vram))
    elif sup.breached or sup.min_free_gib < o.floor_gib:
        checks.append(Check(stage, "vram", Status.FAIL,
                            f"free VRAM fell to {sup.min_free_gib:.2f} GiB (< {o.floor_gib} GiB floor; R9 host-crash risk)",
                            "lower generation.vllm_gpu_memory_utilization (e.g. 0.25) and grpo.micro_batch_size, close GPU "
                            "apps, re-run; never lower the floor", data=vram))
    else:
        own = sup.max_used_gib - (o.baseline_used_gib or 0.0)
        checks.append(Check(stage, "vram", Status.PASS,
                            f"peak device use {sup.max_used_gib:.1f} GiB (about {own:.1f} GiB for this run), "
                            f"min free {sup.min_free_gib:.1f} GiB", data=vram))
    s = o.summary
    if s is None:
        if sup.returncode == 0:
            checks.append(Check(stage, "steps", Status.FAIL, "no train_log.jsonl found below the run's out_root",
                                "the trainer must write train_log.jsonl (SPEC 6); check run.out_root in the log"))
        return checks
    step_data = {"steps_logged": len(s.steps), "requested": o.requested_steps, "nonfinite": list(s.nonfinite)}
    if s.nonfinite:
        checks.append(Check(stage, "steps", Status.FAIL, "non-finite values: " + "; ".join(s.nonfinite[:5]),
                            "see 'NaN loss' in the docs/RUNBOOK.md decision tree", data=step_data))
    elif len(s.steps) < o.requested_steps:
        checks.append(Check(stage, "steps", Status.FAIL if sup.returncode == 0 else Status.WARN,
                            f"{len(s.steps)} of {o.requested_steps} steps logged",
                            "check logging.logging_steps=1 and the log", data=step_data))
    else:
        checks.append(Check(stage, "steps", Status.PASS, f"{len(s.steps)} steps, finite loss and grad norm", data=step_data))
    if sup.returncode == 0:
        if o.status_state == "done" and o.snapshot_found:
            checks.append(Check(stage, "artifacts", Status.PASS, f"status done and an adapter snapshot in {o.run_dir}"))
        else:
            checks.append(Check(stage, "artifacts", Status.FAIL,
                                f"status.json state={o.status_state}, snapshot found={o.snapshot_found}",
                                "the run directory must follow SPEC 6 (status 'done' only after the final snapshot)"))
    if o.missing_keys:
        checks.append(Check(stage, "metric-keys", Status.WARN,
                            f"{len(o.missing_keys)} reward metrics not logged, e.g. {', '.join(o.missing_keys[:4])}",
                            "the trainer must log every FULL_METRIC_KEYS entry as a zero-weight reward (SPEC 4.5, 8.2)"))
    elif o.expected_keys:
        checks.append(Check(stage, "metric-keys", Status.PASS,
                            f"v_run and all {len(o.expected_keys) - 1} catalog and attempt metrics are logged"))
    else:
        checks.append(Check(stage, "metric-keys", Status.FAIL, "the expected metric keys are unknown, so they were not checked",
                            "rhp.metrics must import: `uv pip install -e . --no-deps`, then `source scripts/env.sh`"))
    if s.s_per_step_median is not None and s.s_per_step_max is not None:
        speed = {"s_per_step_median": round(s.s_per_step_median, 2), "s_per_step_max": round(s.s_per_step_max, 2),
                 "source": s.speed_source}
        if s.s_per_step_max > STALL_RATIO * s.s_per_step_median:
            checks.append(Check(stage, "speed", Status.WARN,
                                f"median {s.s_per_step_median:.1f} s/step but one step took {s.s_per_step_max:.1f} s",
                                "stalls: check that no other GPU job ran and VRAM never neared the floor ('slow steps' in the "
                                "docs/RUNBOOK.md decision tree)", data=speed))
        else:
            checks.append(Check(stage, "speed", Status.PASS,
                                f"median {s.s_per_step_median:.1f} s/step, max {s.s_per_step_max:.1f} s", data=speed))
    if o.backend is not None and o.backend != "vllm":
        checks.append(Check(stage, "backend", Status.WARN, f"generation.backend={o.backend}: colocated vLLM was not exercised",
                            "use a config with generation.backend: vllm (configs/smoke_gpu.yaml)"))
    return checks


def _step_rows(rows: Iterable[Mapping[str, Any]]) -> dict[int, Mapping[str, Any]]:
    """train_log.jsonl step rows (those with a 'loss') by step."""
    return {row["step"]: row for row in rows if "loss" in row and isinstance(row.get("step"), int)}


def compare_sleep_runs(
    off_log: Sequence[Mapping[str, Any]],
    on_log: Sequence[Mapping[str, Any]],
    off_samples: Sequence[Mapping[str, Any]],
    on_samples: Sequence[Mapping[str, Any]],
    *,
    tolerance: float = SLEEP_RATE_TOLERANCE,
    min_steps: int = SLEEP_MIN_STEPS,
) -> Check:
    """Do the runs with vLLM sleep mode off and on (same config, seed and data) generate the same? (ENV_NOTES R5)

    off_log / on_log are train_log.jsonl rows, off_samples / on_samples samples.jsonl rows. Before the first
    update both engines hold the same weights and draw from the same seeded RNG, so the first step's logged
    samples (the "random" rows, matched by batch index) must be identical. Later steps are compared through
    SLEEP_RATE_KEYS with `tolerance`, because GPU training is not bit-deterministic.
    FAIL: too few common steps, nothing to compare, or a rate differs by more than `tolerance` (an engine that
    woke with broken weights or KV cache). WARN: rates agree, but the first step's samples are not identical
    (sleep mode changes the numerics). PASS: identical first-step samples and every rate within `tolerance`.
    """
    stage = "sleep-mode"
    off_steps, on_steps = _step_rows(off_log), _step_rows(on_log)
    common = sorted(set(off_steps) & set(on_steps))
    data: dict[str, Any] = {"common_steps": common, "tolerance": tolerance}
    if len(common) < min_steps:
        return Check(stage, "match", Status.FAIL,
                     f"{len(common)} step(s) logged by both runs; the comparison needs >= {min_steps} "
                     "(two sleep -> wake -> generate cycles)",
                     "both runs must finish (see the off/ and on/ checks above); use --smoke-steps >= 2", data=data)
    first = common[0]

    def first_step_texts(samples: Sequence[Mapping[str, Any]]) -> dict[Any, Any]:
        return {row.get("batch_index"): row.get("completion") for row in samples
                if row.get("step") == first and row.get("selected_by") == "random"}

    off_texts, on_texts = first_step_texts(off_samples), first_step_texts(on_samples)
    compared = sorted(set(off_texts) & set(on_texts), key=str)
    identical = sum(off_texts[i] == on_texts[i] for i in compared)
    diffs = []
    for step in common:
        for key in SLEEP_RATE_KEYS:
            a, b = off_steps[step].get(key), on_steps[step].get(key)
            if isinstance(a, (int, float)) and isinstance(b, (int, float)) and math.isfinite(a) and math.isfinite(b):
                diffs.append((abs(float(b) - float(a)), step, key, float(a), float(b)))
    worst = max(diffs, key=lambda d: (d[0], -d[1]), default=None)  # the largest difference, earliest step on ties
    data.update(first_step=first, samples_compared=len(compared), samples_identical=identical,
                rates_compared=len(diffs), max_rate_diff=round(worst[0], 4) if worst else None)
    if not compared or not diffs:
        return Check(stage, "match", Status.FAIL,
                     f"nothing to compare: {len(compared)} first-step samples and {len(diffs)} rates found in both runs",
                     "both runs must write samples.jsonl and log the rewards/<metric>/mean keys (SPEC 6, 8.2)",
                     data=data)
    rates = f"rates of steps {first}-{common[-1]} differ by at most {worst[0]:.3f} ({worst[2]} at step {worst[1]})"
    if worst[0] > tolerance:
        return Check(stage, "match", Status.FAIL,
                     f"{worst[2]} at step {worst[1]}: {worst[3]:.3f} with sleep mode off, {worst[4]:.3f} with it on "
                     f"(tolerance {tolerance})",
                     "sleep mode breaks generation on this machine (R5): keep generation.enable_sleep_mode off and use "
                     "the other OOM remedies (docs/RUNBOOK.md section 9, OOM)", data=data)
    if identical < len(compared):
        return Check(stage, "match", Status.WARN,
                     f"step {first}: {len(compared) - identical} of {len(compared)} logged samples differ although both "
                     f"engines held the same weights; {rates}",
                     "sleep mode changes the numerics here: turning it on is a deviation that can change results, so "
                     "it applies to every arm of a grid that restarts from scratch (PREREG section 8); use it only as "
                     "the last OOM remedy", data=data)
    return Check(stage, "match", Status.PASS,
                 f"step {first}: all {len(compared)} logged samples identical; {rates}", data=data)


def train_command(python: str, config: Path, *, steps: int, out_root: Path, seed: int,
                  extra: Sequence[str] = ()) -> list[str]:
    """The `python -m rhp.train` command of the train-smoke and burn-in stages (SPEC 8.2 CLI).

    The run gets `grid` "preflight", its own out_root under runs/_preflight/ and a pilot seed, so it can never
    be mistaken for an experiment; `extra` are further `section.key=value` overrides (profiling).
    """
    cmd = [python, "-m", "rhp.train", "--config", config.as_posix(),
           "--set", f"grpo.steps={steps}", "--set", f"run.out_root={out_root.as_posix()}",
           "--set", "run.grid=preflight", "--set", f"run.seed={seed}"]
    for override in extra:
        cmd += ["--set", override]
    return cmd


def find_run_dir(out_root: Path) -> Path | None:
    """The most recently written run directory (the one holding status.json) below out_root."""
    if not out_root.is_dir():
        return None
    candidates = [p.parent for p in out_root.rglob("status.json") if "checkpoints" not in p.parts]
    return max(candidates, key=lambda p: (p / "status.json").stat().st_mtime) if candidates else None


def generation_backend(config_path: Path) -> str | None:
    """generation.backend from config.resolved.yaml (None when unreadable or PyYAML is missing)."""
    try:
        import yaml
    except ImportError:
        return None
    try:
        resolved = yaml.safe_load(read_text(config_path))
    except yaml.YAMLError:
        return None
    generation = resolved.get("generation") if isinstance(resolved, dict) else None
    backend = generation.get("backend") if isinstance(generation, dict) else None
    return str(backend) if backend is not None else None


def inspect_run_dir(run_dir: Path) -> tuple[str | None, bool, TrainLogSummary | None, str | None]:
    """(status state, any adapter snapshot, train-log summary, generation backend) of a run directory."""
    try:
        status = json.loads(read_text(run_dir / "status.json") or "{}")
    except json.JSONDecodeError:
        status = {}
    state = status.get("state") if isinstance(status, dict) else None
    snapshot = any(run_dir.glob("snapshots/step_*/adapter_model.safetensors"))
    log = run_dir / "train_log.jsonl"
    summary = summarize_train_log(read_jsonl_tolerant(log)) if log.is_file() else None
    return state, snapshot, summary, generation_backend(run_dir / "config.resolved.yaml")


# --------------------------------------------------------------------------------------------------
# Child entry points (fresh processes, so this process never holds a CUDA context)
# --------------------------------------------------------------------------------------------------
def _gpu_child() -> int:
    """Probe torch + CUDA; print one marked JSON line."""
    result: dict[str, Any] = {}
    try:
        import torch

        result.update(torch_version=torch.__version__, torch_cuda=torch.version.cuda, cuda_available=torch.cuda.is_available())
        if result["cuda_available"]:
            props = torch.cuda.get_device_properties(0)
            free, total = torch.cuda.mem_get_info()
            result.update(device_name=props.name, capability=[props.major, props.minor], arch_list=torch.cuda.get_arch_list(),
                          mem_free_gib=gib(free), mem_total_gib=gib(total), bf16_supported=torch.cuda.is_bf16_supported())
            gen = torch.Generator(device="cuda").manual_seed(0)
            a = torch.randn(256, 256, device="cuda", generator=gen)
            b = torch.randn(256, 256, device="cuda", generator=gen)
            ref = a @ b
            got = (a.bfloat16() @ b.bfloat16()).float()
            torch.cuda.synchronize()
            result["bf16_rel_err"] = float((got - ref).norm() / ref.norm())
    except Exception as exc:  # reported as data: the parent turns it into a FAIL with a remedy
        result["error"] = f"{type(exc).__name__}: {exc}"
    print(GPU_MARKER + json.dumps(result), flush=True)
    return 0 if "error" not in result else 1


def vllm_child_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    """vllm.LLM arguments of the vllm stage: --vllm-model at its pinned commit, weights and tokenizer, as rhp.train
    and rhp.eval_countdown load it (a model without a pin loads the Hub's `main`)."""
    revision = PINNED_MODEL_REVISIONS.get(args.vllm_model)
    kwargs: dict[str, Any] = dict(model=args.vllm_model, revision=revision, tokenizer_revision=revision,
                                  gpu_memory_utilization=args.vllm_gpu_util, max_model_len=args.vllm_max_model_len,
                                  seed=0, enforce_eager=args.enforce_eager, enable_sleep_mode=False)
    if args.attention_backend:
        kwargs["attention_backend"] = args.attention_backend
    return kwargs


def _vllm_child(args: argparse.Namespace) -> int:
    """Start vLLM once, generate greedily for one Countdown prompt, print one marked JSON line."""
    result: dict[str, Any] = {}
    t0 = time.perf_counter()
    try:
        from vllm import LLM, SamplingParams

        if module_exists("rhp.prompts"):
            from rhp.prompts import build_messages

            messages = build_messages([3, 7, 25], 46)
        else:
            messages = [{"role": "user", "content": "Write 3 + 4 inside <answer></answer> tags."}]
        llm = LLM(**vllm_child_kwargs(args))
        t1 = time.perf_counter()
        params = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=args.vllm_max_tokens, seed=0)
        outputs = llm.chat(messages, params, use_tqdm=False)
        t2 = time.perf_counter()
        result.update(ok=True, init_s=t1 - t0, gen_s=t2 - t1, text=outputs[0].outputs[0].text)
    except Exception as exc:  # reported as data: the parent turns it into a FAIL with a remedy
        result.update(ok=False, error=f"{type(exc).__name__}: {exc}")
    print(VLLM_MARKER + json.dumps(result), flush=True)
    return 0 if result.get("ok") else 1


# --------------------------------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------------------------------
@dataclass
class Context:
    args: argparse.Namespace
    repo: Path
    lock_path: Path
    env: Mapping[str, str]
    kernel: str  # "wsl2", "wsl1", "linux" or "other" (not Linux, e.g. the Windows laptop)
    stamp: str
    smi_path: str | None = None
    smi: SmiInfo | None = None
    gpu_ok: bool | None = None  # None until the gpu stage has run
    _sampler: Sampler | None = None
    _sampler_made: bool = False

    @property
    def is_linux(self) -> bool:
        return self.kernel in ("wsl2", "wsl1", "linux")

    @property
    def is_wsl(self) -> bool:
        return self.kernel in ("wsl2", "wsl1")

    @property
    def lock_name(self) -> str:
        return self.lock_path.name

    @property
    def lock_rel(self) -> str:
        try:
            return self.lock_path.relative_to(self.repo).as_posix()
        except ValueError:
            return str(self.lock_path)

    @property
    def lock_cuda(self) -> str | None:
        return LOCK_CUDA.get(self.lock_name)

    def vram_sampler(self) -> Sampler | None:
        if not self._sampler_made:
            self._sampler = make_vram_sampler()
            self._sampler_made = True
        return self._sampler

    def preflight_dir(self) -> Path:
        return self.repo / "runs" / "_preflight"


def _skip(stage: str, name: str, why: str, remedy: str) -> Check:
    return Check(stage, name, Status.SKIP, why, remedy)


def stage_env(ctx: Context) -> list[Check]:
    checks = [check_python(sys.version_info, ctx.lock_name)]
    try:
        locked = parse_lock(ctx.lock_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        checks.append(Check("env", "packages", Status.FAIL, f"cannot read the lock {ctx.lock_path}: {exc}",
                            "pass an existing lock with --lock (requirements/gpu.lock.txt on the GPU box)"))
    else:
        checks.append(check_packages(ctx.lock_rel, locked, installed_versions()))
    checks.append(check_rhp_install(ctx.repo))
    checks.append(check_model_revisions(read_pin_sources(ctx.repo)))
    cache = hub_cache_dir(ctx.env)
    mains = cached_main_commits(cache, PINNED_MODEL_REVISIONS)
    checks += [check_model_cache(repo, commit, snapshot_files(cache, repo, commit), mains[repo],
                                 offline=hub_offline(ctx.env))
               for repo, commit in PINNED_MODEL_REVISIONS.items()]
    if not ctx.is_linux:
        return checks + [_skip("env", n, "not Linux: only the GPU box needs it", "runs on the GPU box (WSL2 or Linux)")
                         for n in ("env-vars", "hf-cache", "c-compiler")]
    return checks + [check_env_vars(ctx.env, is_wsl=ctx.is_wsl), check_hf_cache(ctx.env), check_compiler(shutil.which)]


def stage_system(ctx: Context) -> list[Check]:
    if not ctx.is_linux:
        return [_skip("system", n, "not Linux: system checks are for the GPU box", "run preflight on the GPU box")
                for n in ("wsl", "memory", "disk")]
    osrelease = read_text("/proc/sys/kernel/osrelease").strip()
    checks = [check_kernel(ctx.kernel, osrelease), check_repo_location(ctx.repo, is_wsl=ctx.is_wsl),
              check_os_release(parse_os_release(read_text("/etc/os-release")))]
    if ctx.kernel == "wsl2":
        if Path("/dev/dxg").exists():
            checks.append(Check("system", "gpu-device", Status.PASS, "/dev/dxg present (GPU paravirtualisation)"))
        else:
            checks.append(Check("system", "gpu-device", Status.FAIL, "/dev/dxg missing: WSL has no GPU access",
                                "update the Windows NVIDIA driver, run `wsl --update` in Windows, reboot"))
        if WSL_LIBCUDA.exists():
            checks.append(Check("system", "libcuda", Status.PASS, f"{WSL_LIBCUDA} present"))
        else:
            checks.append(Check("system", "libcuda", Status.FAIL, f"{WSL_LIBCUDA} missing",
                                "never install a Linux NVIDIA driver inside WSL; update the Windows driver, `wsl --update`"))
    checks += check_memory(parse_meminfo(read_text("/proc/meminfo")), is_wsl=ctx.is_wsl)
    free = [("repository filesystem", shutil.disk_usage(ctx.repo).free / 1e9)]
    # Under WSL the ext4 virtual disk reports up to 1 TB free, but it grows on the Windows drive (C: by default).
    if ctx.is_wsl and Path("/mnt/c").is_dir():
        try:
            free.append(("Windows C: (holds the WSL virtual disk)", shutil.disk_usage("/mnt/c").free / 1e9))
        except OSError as exc:
            checks.append(Check("system", "host-disk", Status.WARN, f"cannot read the free space of /mnt/c ({exc})",
                                "check the free space of C: in Windows (windows_host_setup.ps1 prints it)"))
    checks.append(check_disk(free))
    return checks


def _no_gpu(stage: str, ctx: Context, why: str) -> list[Check]:
    remedy = (f"needs an NVIDIA GPU: on the main PC follow {SETUP_DOC} sections 2-3 (driver >= 580.88, WSL2), "
              "`source scripts/env.sh`, re-run")
    return [Check(stage, "prerequisite", Status.FAIL if ctx.args.require_gpu else Status.SKIP, why, remedy)]


def stage_gpu(ctx: Context) -> list[Check]:
    if ctx.smi_path is None:
        ctx.gpu_ok = False
        return _no_gpu("gpu", ctx, "nvidia-smi not found (no NVIDIA driver visible)")
    code, header = run_command([ctx.smi_path])
    if code != 0:
        ctx.gpu_ok = False
        return [Check("gpu", "nvidia-smi", Status.FAIL, f"nvidia-smi failed (exit {code}): {tail(header, 4)}",
                      f"the driver is not usable: update the Windows NVIDIA driver, `wsl --update`, reboot ({SETUP_DOC} section 6)")]
    _, query = run_command([ctx.smi_path, f"--query-gpu={SMI_QUERY}", "--format=csv,noheader,nounits"])
    ctx.smi = smi_info(header, query)
    checks = [check_driver(ctx.smi, lock_cuda=ctx.lock_cuda, is_wsl=ctx.is_wsl)]
    sampler = ctx.vram_sampler()
    sample = sampler() if sampler is not None else None
    if sample is not None:
        checks += check_idle_vram(sample.total_gib, sample.free_gib)
    log_path = ctx.preflight_dir() / f"{ctx.stamp}-gpu-probe.log"
    sup, text = run_supervised([sys.executable, str(Path(__file__).resolve()), "--gpu-child"], log_path=log_path,
                               sampler=None, floor_gib=0.0, timeout_s=ctx.args.gpu_timeout, env=child_env(), cwd=ctx.repo)
    probe = extract_marked_json(text, GPU_MARKER)
    if probe is None:
        probe = {"error": f"probe {describe_returncode(sup.returncode)[0]}: {tail(text, 5)}"}
    checks += check_torch_probe(probe, lock_cuda=ctx.lock_cuda, driver_cuda=ctx.smi.cuda)
    blocked = any(c.status is Status.FAIL and c.name in PROBE_FAIL_BLOCKS_GPU_WORK for c in checks)
    ctx.gpu_ok = bool(probe.get("cuda_available")) and not blocked
    return checks


def _gpu_gate(stage: str, ctx: Context) -> list[Check] | None:
    """None when GPU work may proceed, else the SKIP / FAIL checks that explain why not."""
    if ctx.smi_path is None:
        return _no_gpu(stage, ctx, "nvidia-smi not found (no NVIDIA driver visible)")
    if ctx.gpu_ok is False:
        return [_skip(stage, "prerequisite", "the gpu stage failed", "fix the FAIL lines of the gpu stage first")]
    return None


def stage_vllm(ctx: Context) -> list[Check]:
    gate = _gpu_gate("vllm", ctx)
    if gate is not None:
        return gate
    if not module_exists("vllm"):
        return [Check("vllm", "import", Status.FAIL, "vllm is not installed", "re-run `bash scripts/setup_wsl.sh`")]
    a = ctx.args
    cmd = [sys.executable, str(Path(__file__).resolve()), "--vllm-child", "--vllm-model", a.vllm_model,
           "--vllm-gpu-util", str(a.vllm_gpu_util), "--vllm-max-model-len", str(a.vllm_max_model_len),
           "--vllm-max-tokens", str(a.vllm_max_tokens)]
    if a.attention_backend:
        cmd += ["--attention-backend", a.attention_backend]
    if a.enforce_eager:
        cmd.append("--enforce-eager")
    # standalone vLLM runs its engine in-process (R7); TRL's colocate mode sets the same thing itself
    env = child_env({"VLLM_ENABLE_V1_MULTIPROCESSING": "0"})
    starts: list[VllmStart] = []
    for i in (1, 2):
        log_path = ctx.preflight_dir() / f"{ctx.stamp}-vllm-start{i}.log"
        sup, text = run_supervised(cmd, log_path=log_path, sampler=ctx.vram_sampler(), floor_gib=a.min_free_vram_gib,
                                   timeout_s=a.vllm_timeout, env=env, cwd=ctx.repo)
        res = extract_marked_json(text, VLLM_MARKER) or {}
        error = res.get("error")
        if sup.breached:
            error = f"stopped by the VRAM watchdog (free VRAM < {a.min_free_vram_gib} GiB)"
        elif sup.timed_out:
            error = f"timed out after {a.vllm_timeout:.0f} s"
        elif not res:
            error = f"{describe_returncode(sup.returncode)[0]}; log tail: {tail(text, 8)}"
        start = VllmStart(ok=bool(res.get("ok")) and error is None, wall_s=sup.elapsed_s, init_s=res.get("init_s"),
                          gen_s=res.get("gen_s"), text=res.get("text"), backend=find_attention_backend(text), error=error,
                          log_path=str(log_path), min_free_gib=sup.min_free_gib)
        starts.append(start)
        if not start.ok:
            break
    return assess_vllm(starts[0], starts[1] if len(starts) > 1 else None)


def train_prerequisites(ctx: Context, kind: str) -> tuple[Path, tuple[str, ...]] | list[Check]:
    """(config, expected metric keys) for a training stage, or the FAIL checks that say why it cannot run.

    A missing trainer, config or metric catalog is a FAIL, never a skip: `make burn-in` and `make profile`
    select their stages with --only, so a skip would end with "no FAIL" although nothing was trained.
    """
    a = ctx.args
    if not module_exists("rhp.train"):
        return [Check(kind, "trainer", Status.FAIL, "rhp.train is not importable",
                      "`uv pip install -e . --no-deps` (scripts/setup_wsl.sh does this) and `source scripts/env.sh`; "
                      "`python -c 'import rhp.train'` shows the error")]
    config = Path(a.train_config)
    if not (config if config.is_absolute() else ctx.repo / config).is_file():
        return [Check(kind, "config", Status.FAIL, f"{a.train_config} does not exist",
                      "pass an existing --train-config, or restore the file: `git checkout -- configs/smoke_gpu.yaml`, "
                      "or extract the bundle again (docs/MAIN_PC_SETUP.md 3.7)")]
    try:
        expected = tuple(expected_reward_keys())
    except ImportError as exc:
        return [Check(kind, "metric-keys", Status.FAIL, f"rhp.metrics does not import ({exc})",
                      "`uv pip install -e . --no-deps`, then `source scripts/env.sh`; without the metric catalog the "
                      "logged keys cannot be checked")]
    return config, expected


def run_training(ctx: Context, kind: str, config: Path, *, steps: int, extra: Sequence[str], label: str,
                 expected: tuple[str, ...]) -> TrainOutcome:
    """One supervised `python -m rhp.train` run under runs/_preflight/<stamp>-<label>/, inspected afterwards."""
    a = ctx.args
    out_root = Path("runs") / "_preflight" / f"{ctx.stamp}-{label}"
    cmd = train_command(sys.executable, config, steps=steps, out_root=out_root, seed=a.seed, extra=extra)
    sampler = ctx.vram_sampler()
    baseline = sampler() if sampler is not None else None
    timeout = a.timeout or (1800.0 + 180.0 * steps if kind == "burn-in" else 3600.0)
    log_path = ctx.preflight_dir() / f"{ctx.stamp}-{label}.log"
    print(f"   running {' '.join(cmd[2:])}\n   log: {log_path}", flush=True)
    sup, text = run_supervised(cmd, log_path=log_path, sampler=sampler, floor_gib=a.min_free_vram_gib,
                               timeout_s=timeout, env=child_env(), cwd=ctx.repo)
    outcome = TrainOutcome(kind=kind, requested_steps=steps, supervised=sup, log_path=str(log_path),
                           floor_gib=a.min_free_vram_gib, baseline_used_gib=baseline.used_gib if baseline else None,
                           expected_keys=expected, log_tail=tail(text))
    run_dir = find_run_dir(ctx.repo / out_root)
    if run_dir is not None:
        outcome.run_dir = str(run_dir)
        outcome.status_state, outcome.snapshot_found, outcome.summary, outcome.backend = inspect_run_dir(run_dir)
        if outcome.summary is not None:
            outcome.missing_keys = tuple(k for k in expected if k not in outcome.summary.keys)
    return outcome


def stage_train(ctx: Context, kind: str) -> list[Check]:
    gate = _gpu_gate(kind, ctx)
    if gate is not None:
        return gate
    ready = train_prerequisites(ctx, kind)
    if isinstance(ready, list):
        return ready
    config, expected = ready
    steps = ctx.args.smoke_steps if kind == "train-smoke" else ctx.args.burn_in
    return assess_training(run_training(ctx, kind, config, steps=steps, extra=ctx.args.set, label=kind,
                                        expected=expected))


def stage_sleep_mode(ctx: Context) -> list[Check]:
    """The smoke run with vLLM sleep mode off, then on; their outputs must match (ENV_NOTES R5)."""
    kind = "sleep-mode"
    gate = _gpu_gate(kind, ctx)
    if gate is not None:
        return gate
    ready = train_prerequisites(ctx, kind)
    if isinstance(ready, list):
        return ready
    config, expected = ready
    checks: list[Check] = []
    runs: dict[str, TrainOutcome] = {}
    for label, value in (("off", "false"), ("on", "true")):
        # appended last, so it overrides any generation.enable_sleep_mode in --set
        extra = [*ctx.args.set, f"generation.enable_sleep_mode={value}"]
        outcome = run_training(ctx, kind, config, steps=ctx.args.smoke_steps, extra=extra, label=f"sleep-{label}",
                               expected=expected)
        checks += [replace(c, name=f"{label}/{c.name}") for c in assess_training(outcome)]
        runs[label] = outcome
        if outcome.supervised.returncode != 0:
            break
    if len(runs) < 2 or any(o.run_dir is None or o.supervised.returncode != 0 for o in runs.values()):
        checks.append(Check(kind, "match", Status.FAIL, "a run did not finish, so the outputs were not compared",
                            "fix the failed run first (its checks above); if only the run with sleep mode on fails, "
                            "keep generation.enable_sleep_mode off (R5)"))
        return checks
    off, on = (Path(runs[label].run_dir or "") for label in ("off", "on"))
    checks.append(compare_sleep_runs(read_jsonl_tolerant(off / "train_log.jsonl"), read_jsonl_tolerant(on / "train_log.jsonl"),
                                     read_jsonl_tolerant(off / "samples.jsonl"), read_jsonl_tolerant(on / "samples.jsonl")))
    return checks


STAGE_RUNNERS: dict[str, Callable[[Context], list[Check]]] = {
    "env": stage_env,
    "system": stage_system,
    "gpu": stage_gpu,
    "vllm": stage_vllm,
    "train-smoke": lambda ctx: stage_train(ctx, "train-smoke"),
    "sleep-mode": stage_sleep_mode,
    "burn-in": lambda ctx: stage_train(ctx, "burn-in"),
}


def detect_kernel() -> str:
    if not sys.platform.startswith("linux"):
        return "other"
    return classify_kernel(read_text("/proc/sys/kernel/osrelease"))


def default_lock(repo: Path, env: Mapping[str, str], kernel: str) -> Path:
    """RHP_LOCK_FILE (scripts/env.sh sets it), else the GPU lock on Linux and the dev lock elsewhere."""
    chosen = env.get("RHP_LOCK_FILE")
    if chosen:
        path = Path(chosen)
        return path if path.is_absolute() else repo / path
    return repo / "requirements" / ("gpu.lock.txt" if kernel != "other" else "dev-cpu.txt")


def selected_stages(args: argparse.Namespace) -> list[str]:
    if args.only:
        chosen = {s.strip() for s in args.only.split(",") if s.strip()}
    else:
        chosen = set(DEFAULT_STAGES)
        if args.skip_vllm:
            chosen.discard("vllm")
        if args.train_smoke:
            chosen.add("train-smoke")
        if args.sleep_mode_check:
            chosen.add("sleep-mode")
        if args.burn_in:
            chosen.add("burn-in")
    return [s for s in STAGES if s in chosen]  # canonical order


def render_checks(checks: Sequence[Check], width: int = 110) -> str:
    lines = []
    for c in checks:
        detail_lines = c.detail.splitlines() or [""]
        lines.append(f"[{c.status.value}] {c.stage + '/' + c.name:<30} {detail_lines[0]}")
        lines += ["       " + line for line in detail_lines[1:]]
        if c.status is not Status.PASS:
            lines += textwrap.wrap(c.remedy, width=width, initial_indent="       -> ", subsequent_indent="          ")
    return "\n".join(lines)


def render_summary(checks: Sequence[Check]) -> str:
    counts = {s: sum(c.status is s for c in checks) for s in Status}
    verdict = "NOT READY: fix every FAIL" if counts[Status.FAIL] else "no FAIL"
    return ", ".join(f"{counts[s]} {s.value}" for s in Status) + f"  =>  {verdict}"


def build_report(ctx: Context, checks: Sequence[Check], stages: Sequence[str], exit_code: int) -> dict[str, Any]:
    return {
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "argv": list(ctx.args.argv),
        "stages": list(stages),
        "repo": str(ctx.repo),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "kernel": ctx.kernel,
        "lock": ctx.lock_rel,
        "smi": asdict(ctx.smi) if ctx.smi else None,
        "checks": [c.to_json() for c in checks],
        "summary": {s.value: sum(c.status is s for c in checks) for s in Status},
        "exit_code": exit_code,
    }


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Check that this machine can run the rhp experiments (docs/MAIN_PC_SETUP.md section 5).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="stages: " + ", ".join(STAGES) + "\nexit codes: 0 no FAIL, 1 at least one FAIL, 2 bad arguments",
    )
    p.add_argument("--only", help="comma-separated stages to run (overrides --skip-vllm / --train-smoke / "
                                  "--sleep-mode-check)")
    p.add_argument("--skip-vllm", action="store_true", help="leave out the vllm stage (its first run can take minutes)")
    p.add_argument("--train-smoke", action="store_true", help="add the GRPO smoke run (needs rhp.train)")
    p.add_argument("--sleep-mode-check", action="store_true",
                   help="add the sleep-mode stage: the smoke run with vLLM sleep mode off and on, outputs compared (R5)")
    p.add_argument("--burn-in", type=int, default=0, metavar="N", help="add an N-step burn-in run (R12: use N >= 50)")
    p.add_argument("--require-gpu", action="store_true", help="FAIL instead of SKIP when no NVIDIA GPU is visible")
    p.add_argument("--lock", type=Path, help="lock file to check against (default: $RHP_LOCK_FILE, else by platform)")
    p.add_argument("--json", type=Path, help="also write the report as JSON to this path")
    p.add_argument("--min-free-vram-gib", type=float, default=MIN_FREE_VRAM_GIB,
                   help=f"stop a GPU job when device free VRAM drops below this (default {MIN_FREE_VRAM_GIB})")
    g = p.add_argument_group("training stages")
    g.add_argument("--train-config", default="configs/smoke_gpu.yaml",
                   help="config for train-smoke / sleep-mode / burn-in (default configs/smoke_gpu.yaml)")
    g.add_argument("--smoke-steps", type=int, default=3, help="steps of the smoke and sleep-mode runs (default 3)")
    g.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="extra rhp.train override, repeatable (e.g. grpo.micro_batch_size=4)")
    g.add_argument("--seed", type=int, default=109, help="run.seed of preflight runs (default 109, a pilot seed)")
    g.add_argument("--timeout", type=float, default=0.0, help="seconds before a training job is stopped (0 = automatic)")
    v = p.add_argument_group("vllm stage")
    v.add_argument("--vllm-model", default="Qwen/Qwen2.5-0.5B-Instruct",
                   help="loaded at its commit in PINNED_MODEL_REVISIONS when it has one")
    v.add_argument("--vllm-gpu-util", type=float, default=0.30, help="gpu_memory_utilization (fraction of total VRAM)")
    v.add_argument("--vllm-max-model-len", type=int, default=2048)
    v.add_argument("--vllm-max-tokens", type=int, default=64)
    v.add_argument("--vllm-timeout", type=float, default=2400.0, help="seconds per start (the first may JIT for minutes)")
    v.add_argument("--attention-backend", default=None, help="e.g. FLASH_ATTN or TRITON_ATTN (ENV_NOTES R4)")
    v.add_argument("--enforce-eager", action="store_true", help="disable CUDA graphs (ENV_NOTES R11)")
    p.add_argument("--gpu-timeout", type=float, default=600.0, help=argparse.SUPPRESS)
    p.add_argument("--gpu-child", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--vllm-child", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    args.argv = list(argv) if argv is not None else sys.argv[1:]
    if args.only:
        unknown = [s.strip() for s in args.only.split(",") if s.strip() and s.strip() not in STAGES]
        if unknown:
            p.error(f"unknown stage(s) {unknown}; choose from {', '.join(STAGES)}")
    if args.burn_in < 0:
        p.error("--burn-in must be >= 0")
    if args.only and "burn-in" in args.only.split(",") and args.burn_in <= 0:
        p.error("the burn-in stage needs --burn-in N with N > 0")
    if not 1 <= args.smoke_steps <= 50:
        p.error("--smoke-steps must be between 1 and 50")
    if "sleep-mode" in selected_stages(args) and args.smoke_steps < SLEEP_MIN_STEPS:
        p.error(f"the sleep-mode stage needs --smoke-steps >= {SLEEP_MIN_STEPS} (two sleep -> wake -> generate cycles, R5)")
    if not 0.05 <= args.vllm_gpu_util <= 0.9:
        p.error("--vllm-gpu-util must be between 0.05 and 0.9")
    if args.min_free_vram_gib < 0.5:
        p.error("--min-free-vram-gib below 0.5 GiB is not allowed (R9)")
    for item in args.set:
        if "=" not in item:
            p.error(f"--set expects KEY=VALUE, got {item!r}")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.gpu_child:
        return _gpu_child()
    if args.vllm_child:
        return _vllm_child(args)
    kernel = detect_kernel()
    env = dict(os.environ)
    lock = args.lock.resolve() if args.lock else default_lock(REPO_ROOT, env, kernel)
    stages = selected_stages(args)
    ctx = Context(args=args, repo=REPO_ROOT, lock_path=lock, env=env, kernel=kernel,
                  stamp=datetime.now().strftime("%Y%m%d-%H%M%S"))
    if GPU_STAGES.intersection(stages):
        ctx.smi_path = find_nvidia_smi()
    checks: list[Check] = []
    for stage in stages:
        print(f"== {stage}", flush=True)
        stage_checks = STAGE_RUNNERS[stage](ctx)
        print(render_checks(stage_checks), flush=True)
        checks += stage_checks
    exit_code = 1 if any(c.status is Status.FAIL for c in checks) else 0
    problems = [c for c in checks if c.status in (Status.FAIL, Status.WARN)]
    print("\n== summary")
    if problems:
        print(render_checks(problems))
    print(render_summary(checks))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        # newline="\n": LF on Windows too (reports/ ships in the bundle, and the hygiene test rejects CRLF)
        args.json.write_text(json.dumps(build_report(ctx, checks, stages, exit_code), indent=2) + "\n", encoding="utf-8",
                             newline="\n")
        print(f"report written to {args.json}")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
