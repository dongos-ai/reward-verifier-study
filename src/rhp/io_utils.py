"""Small file helpers shared by every rhp module (stdlib + PyYAML only).

All text is UTF-8 with LF line endings regardless of platform. Every whole-file write is atomic
and durable: the data goes to a temp file in the same directory, is fsync'ed, then replaces the
target with os.replace, after which (on POSIX) the directory is fsync'ed too. A reader therefore
sees the old file or the new one, never a truncated or empty file, after a killed process and
after a host crash (a VRAM bugcheck, docs/ENV_NOTES.md R9) alike. Appends (append_jsonl) are only
flushed to the OS: a killed process loses at most the line in flight, a host crash also the lines
not yet on disk, and iter_jsonl ignores a torn final line.
"""
from __future__ import annotations

import contextlib
import errno
import gzip
import json
import os
import tempfile
from collections.abc import Iterable, Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PathLike = str | os.PathLike[str]


def utc_now_iso() -> str:
    """Current UTC time, ISO-8601 with second resolution, e.g. 2026-10-27T21:30:19Z."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _open_text(path: Path, mode: str):
    if path.suffix == ".gz":
        return gzip.open(path, mode + "t", encoding="utf-8", newline="\n")
    return open(path, mode, encoding="utf-8", newline="\n")


def iter_jsonl(path: PathLike) -> Iterator[dict[str, Any]]:
    """Yield the objects of a (optionally gzip-compressed) JSONL file.

    Blank lines are skipped. A final line that does not parse is ignored, because that is the
    signature of a writer killed mid-line; an unparsable line anywhere else raises ValueError.
    """
    p = Path(path)
    with _open_text(p, "r") as fh:
        # JSONL separates records only with LF. Valid JSON strings may contain
        # U+0085, U+2028 and U+2029, which str.splitlines() also splits.
        lines = fh.read().split("\n")
    last = max((i for i, line in enumerate(lines) if line.strip()), default=-1)
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            yield json.loads(line)
        except json.JSONDecodeError as exc:
            if i == last:
                return
            raise ValueError(f"{p}:{i + 1}: invalid JSON line ({exc})") from exc


def read_jsonl(path: PathLike) -> list[dict[str, Any]]:
    """Read a whole JSONL file into a list (see iter_jsonl for the tolerance rules)."""
    return list(iter_jsonl(path))


def append_jsonl(path: PathLike, obj: dict[str, Any]) -> None:
    """Append one object as a single line and flush, so a killed process loses at most the line in flight."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(obj, ensure_ascii=False) + "\n")
        fh.flush()


# fsync of a directory is refused with these by some filesystems (network and FUSE mounts); the file
# itself is already on disk by then, only its new name may still be in the filesystem's journal.
_DIR_FSYNC_UNSUPPORTED = frozenset({errno.EINVAL, errno.ENOTSUP, errno.EOPNOTSUPP})


def _fsync_directory(directory: Path) -> None:
    """Make a rename inside `directory` durable. POSIX only: Windows cannot open a directory with
    os.open, and NTFS journals the rename itself."""
    if os.name != "posix":
        return
    fd = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(fd)
    except OSError as exc:
        if exc.errno not in _DIR_FSYNC_UNSUPPORTED:
            raise
    finally:
        os.close(fd)


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            # on disk before the rename: without this a host crash can leave the new name on an empty file
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        raise
    _fsync_directory(path.parent)


def atomic_write_text(path: PathLike, text: str) -> None:
    """Write text (UTF-8, newlines untouched) atomically."""
    _atomic_write_bytes(Path(path), text.encode("utf-8"))


def write_jsonl(path: PathLike, rows: Iterable[dict[str, Any]]) -> None:
    """Atomically write rows as JSONL; a .gz suffix gzip-compresses deterministically (mtime=0)."""
    p = Path(path)
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
    if p.suffix == ".gz":
        data = gzip.compress(data, mtime=0)
    _atomic_write_bytes(p, data)


def read_json(path: PathLike) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def write_json(path: PathLike, obj: Any, *, indent: int | None = 2) -> None:
    """Atomically write JSON followed by a trailing newline."""
    atomic_write_text(path, json.dumps(obj, indent=indent, ensure_ascii=False) + "\n")


def load_yaml(path: PathLike) -> Any:
    import yaml

    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def dump_yaml(obj: Any, path: PathLike | None = None) -> str:
    """Serialise to YAML (keys keep insertion order); also write atomically to path if given."""
    import yaml

    text = yaml.safe_dump(obj, sort_keys=False, allow_unicode=True)
    if path is not None:
        atomic_write_text(path, text)
    return text
