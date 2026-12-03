"""Environment provenance recorded with every run: package versions, hardware, git state."""
from __future__ import annotations

import hashlib
import logging
import platform
import socket
import subprocess
from collections.abc import Sequence
from importlib import metadata
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

TRACKED_PACKAGES = (
    "torch",
    "transformers",
    "trl",
    "peft",
    "accelerate",
    "datasets",
    "vllm",
    "flashinfer-python",
    "tokenizers",
    "safetensors",
    "numpy",
    "scipy",
    "pandas",
    "matplotlib",
    "pyyaml",
    "lm-eval",
)

# The paths whose uncommitted state can change what a run computes; git_state's dirty fields look
# only here. The documented workflow always leaves other files modified or untracked (reports/ from
# `make preflight` and the evals, docs/LAB_NOTEBOOK.md), and a flag that is always set gets ignored.
# Untracked files count (a new module in src/ or a new grid in configs/grids/ is uncommitted code);
# files that .gitignore excludes (caches, *.egg-info, runs/) do not.
CODE_PATHS = ("src", "scripts", "configs", "requirements", "pyproject.toml", "Makefile")


def package_versions() -> dict[str, str | None]:
    """Installed version of every tracked package (None when it is not installed)."""
    out: dict[str, str | None] = {}
    for name in TRACKED_PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def _git_bytes(args: list[str], cwd: Path) -> bytes | None:
    """Raw stdout of `git ARGS` run in cwd; None when git is missing, fails or times out."""
    try:
        res = subprocess.run(["git", *args], cwd=cwd, capture_output=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return res.stdout if res.returncode == 0 else None


def _git(args: list[str], cwd: Path) -> str | None:
    out = _git_bytes(args, cwd)
    return None if out is None else out.decode("utf-8", "surrogateescape").strip()


def _content_digest(path: Path) -> str:
    """sha256 of a working-tree file; "deleted" when it is gone, "unreadable" when it cannot be read."""
    try:
        with open(path, "rb") as fh:
            return hashlib.file_digest(fh, "sha256").hexdigest()
    except FileNotFoundError:
        return "deleted"
    except OSError as exc:  # a directory (an untracked nested repository) or no permission
        logger.warning("git fingerprint: cannot read %s (%s); recorded as unreadable", path, exc)
        return "unreadable"


def dirty_fingerprint(root: Path, paths: Sequence[str]) -> str:
    """sha256 over the sorted (path, content digest) pairs of `paths`, which are relative to `root`.

    It depends only on the working-tree content of those files, not on whether a change is staged
    or on the order of the paths, so equal fingerprints at one commit mean the same code ran.
    """
    h = hashlib.sha256()
    for rel in sorted(paths):
        h.update(rel.encode("utf-8", "surrogateescape") + b"\0" + _content_digest(root / rel).encode() + b"\0")
    return h.hexdigest()


def git_state(repo_root: Path) -> dict[str, Any]:
    """The code version of a run: HEAD and the uncommitted changes under CODE_PATHS.

    commit        HEAD's hash; None when git is missing, this is not a repository or it has no commit
    dirty         True when a file under CODE_PATHS differs from HEAD (staged or not) or is untracked
                  and not ignored; None when git cannot tell
    dirty_paths   those files, relative to the repository root, sorted ([] when clean)
    dirty_sha256  dirty_fingerprint of dirty_paths (None when clean): two runs with the same commit
                  and the same dirty_sha256 ran the same code
    code_paths    CODE_PATHS, the scope of the three dirty fields
    Every dirty field is None when git cannot tell.
    """
    commit = _git(["rev-parse", "HEAD"], repo_root)
    top = _git(["rev-parse", "--show-toplevel"], repo_root)
    # -z: NUL-separated "XY PATH" entries with unquoted repository-relative paths (no strip: X may be a
    # space); --no-renames: one path per entry; --no-optional-locks: never take the index lock.
    status = _git_bytes(
        ["--no-optional-locks", "status", "--porcelain=v1", "-z", "--untracked-files=all", "--no-renames",
         "--", *CODE_PATHS],
        repo_root,
    )
    paths = None
    if status is not None and top:
        paths = sorted({entry[3:].decode("utf-8", "surrogateescape") for entry in status.split(b"\0") if entry})
    return {
        "commit": commit,
        "dirty": None if paths is None else bool(paths),
        "dirty_paths": paths,
        "dirty_sha256": dirty_fingerprint(Path(top), paths) if paths and top else None,
        "code_paths": list(CODE_PATHS),
    }


def gpu_info() -> dict[str, Any]:
    """CUDA/GPU facts; every field is None/False when torch or CUDA is unavailable."""
    info: dict[str, Any] = {
        "cuda_available": False,
        "torch_cuda": None,
        "device_name": None,
        "total_memory_gb": None,
        "capability": None,
    }
    try:
        import torch
    except ImportError:
        return info
    info["torch_cuda"] = torch.version.cuda
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info.update(
            cuda_available=True,
            device_name=props.name,
            total_memory_gb=round(props.total_memory / 2**30, 2),
            capability=f"{props.major}.{props.minor}",
        )
    return info


def collect_provenance(repo_root: str | Path | None = None) -> dict[str, Any]:
    """Everything needed to say 'this result came from that software on that machine'."""
    root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[2]
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "hostname": socket.gethostname(),
        "packages": package_versions(),
        "gpu": gpu_info(),
        "git": git_state(root),
    }
