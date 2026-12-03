#!/usr/bin/env python3
"""Pack the source tree into one archive for moving the project to the GPU box (SPEC 8.5).

Creates ``dist/rhp-bundle-YYYYMMDD.tar.gz`` (with ``--zip`` also ``dist/rhp-bundle-YYYYMMDD.zip``):

* every file of the repository except environments, caches, outputs and weights (``EXCLUDED_DIRS``,
  ``EXCLUDED_FILE_PATTERNS`` and ``GENERATED_PATHS`` below). Research outputs under top-level
  ``reports/`` travel in the separate byte-preserving evidence bundle;
* POSIX member paths under one top-level directory (``reward-hack-patching/...``), so extracting the
  archive creates exactly one directory;
* text files normalised to LF line endings and stripped of a UTF-8 byte-order mark, so bash never sees
  CRLF and every file reads the same on Linux as on the Windows laptop; binary files are copied verbatim;
* mode 0755 on ``.sh`` files and on files that start with a shebang, 0644 on every other file, 0755 on
  directories; owner uid/gid 0, which a non-root ``tar -x`` ignores (files belong to whoever extracts);
* real modification times (a constant mtime would let Python reuse stale ``__pycache__`` entries when a
  newer bundle is extracted over an older one), a gzip header with mtime 0 and sorted members, so the
  same tree always gives the same bytes.

The script then re-opens each archive and checks it member by member against what was packed (names,
sizes, modes, sha256 of every file, no CRLF in text members, no absolute or ``..`` paths), writes
``<archive>.sha256`` in ``sha256sum -c`` format and prints the digest.

Usage (from the repository root):
    .venv/Scripts/python.exe scripts/make_bundle.py --zip      # on the Windows laptop
    python3 scripts/make_bundle.py --zip                        # on Linux / WSL (no venv needed)
    python3 scripts/make_bundle.py --dry-run                    # list what would be packed
Verify on the receiving side:
    sha256sum -c rhp-bundle-YYYYMMDD.tar.gz.sha256              # Linux / WSL
    Get-FileHash -Algorithm SHA256 .\\rhp-bundle-YYYYMMDD.tar.gz # Windows PowerShell

Exit codes: 0 success, 1 a file is too large or an archive failed verification, 2 bad arguments.
Standard library only, so it runs before any environment exists.
"""
from __future__ import annotations

import argparse
import fnmatch
import gzip
import hashlib
import io
import os
import sys
import tarfile
import time
import zipfile
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path, PurePosixPath

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PREFIX = "reward-hack-patching"

# Directory names that are never packed, wherever they occur. SPEC 8.5 requires the first six; the rest
# mirror .gitignore (caches, editor state, experiment outputs) plus .git (use git itself to move history).
EXCLUDED_DIRS = frozenset(
    {
        ".venv",
        ".cache",
        "runs",
        "dist",
        "__pycache__",
        ".pytest_cache",
        "venv",
        ".hypothesis",
        ".git",
        ".ruff_cache",
        ".mypy_cache",
        ".ipynb_checkpoints",
        ".idea",
        ".vscode",
        "build",
        "wandb",
        "tensorboard",
    }
)
EXCLUDED_DIR_SUFFIXES = (".egg-info",)
# File name patterns that are never packed: bytecode, model weights and checkpoints, OS clutter.
EXCLUDED_FILE_PATTERNS = (
    "*.pyc",
    "*.pyo",
    "*.safetensors",
    "*.pt",
    "*.bin",
    "*.ckpt",
    ".DS_Store",
    "Thumbs.db",
)
# Machine-specific files on the GPU box, so they never travel: scripts/env.sh (written by scripts/setup_wsl.sh)
# and scripts/env.local.sh (the user's own additions, which env.sh sources and setup never overwrites).
GENERATED_PATHS = frozenset({"scripts/env.sh", "scripts/env.local.sh"})

TEXT_SUFFIXES = frozenset(
    {
        ".py", ".pyi", ".md", ".rst", ".txt", ".toml", ".cfg", ".ini", ".yaml", ".yml", ".json",
        ".jsonl", ".csv", ".tsv", ".sh", ".bash", ".ps1", ".psm1", ".in", ".tex", ".bib", ".html",
        ".css", ".js", ".svg", ".xml", ".mk",
    }
)
TEXT_NAMES = frozenset({"Makefile", ".gitignore", ".gitattributes", ".editorconfig", "LICENSE", "NOTICE"})
BINARY_SUFFIXES = frozenset(
    {
        ".png", ".jpg", ".jpeg", ".gif", ".pdf", ".gz", ".tgz", ".zip", ".whl", ".tar", ".npz", ".npy",
        ".parquet", ".arrow", ".pkl", ".xlsx", ".ico", ".woff", ".woff2", ".ttf", ".so", ".dll", ".exe",
    }
)
UTF8_BOM = b"\xef\xbb\xbf"
DEFAULT_MAX_FILE_MB = 20.0


class BundleError(RuntimeError):
    """The bundle cannot be built, or an archive does not match what was packed."""


@dataclass(frozen=True)
class Entry:
    """One file as it is stored in the archive."""

    relpath: str  # POSIX path relative to the repository root
    data: bytes  # the bytes that are packed (after LF normalisation for text files)
    mode: int  # permission bits
    mtime: int  # seconds since the epoch
    is_text: bool
    normalised: bool  # True when normalisation changed the bytes on disk

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.data).hexdigest()


def is_excluded_dir(name: str) -> bool:
    """True for a directory name that is never packed (see EXCLUDED_DIRS)."""
    return name in EXCLUDED_DIRS or name.endswith(EXCLUDED_DIR_SUFFIXES)


def is_excluded_file(relpath: str, *, include_generated: bool = False) -> bool:
    """True for a file (POSIX path relative to the root) that is never packed."""
    name = PurePosixPath(relpath).name
    if any(fnmatch.fnmatchcase(name, pattern) for pattern in EXCLUDED_FILE_PATTERNS):
        return True
    return not include_generated and relpath in GENERATED_PATHS


def iter_source_files(root: Path, *, include_generated: bool = False) -> list[str]:
    """POSIX paths (relative to root, sorted) of every regular file that belongs in a bundle.

    Symbolic links are skipped, never followed: a link could point outside the tree. With
    include_generated=True the machine-specific GENERATED_PATHS are listed as well (the repository
    hygiene test checks them too).
    """
    found: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        # Keep research receipts out of the setup source archive. They have their own byte-level bundle.
        rel_dir = Path(dirpath).relative_to(root)
        dirnames[:] = sorted(d for d in dirnames if not is_excluded_dir(d)
                             and not (rel_dir == Path(".") and d == "reports"))
        for filename in filenames:
            path = Path(dirpath) / filename
            if path.is_symlink() or not path.is_file():
                continue
            relpath = (rel_dir / filename).as_posix()
            if not is_excluded_file(relpath, include_generated=include_generated):
                found.append(relpath)
    return sorted(found)


def is_text(relpath: str, raw: bytes) -> bool:
    """Decide whether a file is text (and so gets LF normalisation).

    Known binary suffixes are binary; known text suffixes and names are text unless they contain a NUL
    byte (a misnamed binary file is never rewritten); anything else is text when it has no NUL byte and
    decodes as UTF-8.
    """
    path = PurePosixPath(relpath)
    suffix = path.suffix.lower()
    if suffix in BINARY_SUFFIXES or b"\x00" in raw:
        return False
    if suffix in TEXT_SUFFIXES or path.name in TEXT_NAMES:
        return True
    try:
        raw.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True


def normalise_text(raw: bytes) -> bytes:
    """Drop a leading UTF-8 byte-order mark and turn CRLF into LF (a lone CR is left alone)."""
    if raw.startswith(UTF8_BOM):
        raw = raw[len(UTF8_BOM):]
    return raw.replace(b"\r\n", b"\n")


def file_mode(relpath: str, data: bytes) -> int:
    """0755 for shell scripts and for any file with a shebang, 0644 otherwise."""
    return 0o755 if relpath.endswith(".sh") or data.startswith(b"#!") else 0o644


def build_entries(root: Path, *, max_file_bytes: int) -> list[Entry]:
    """Read and normalise every packable file; refuse files above max_file_bytes (likely data or weights)."""
    entries: list[Entry] = []
    too_large: list[str] = []
    for relpath in iter_source_files(root):
        path = root / relpath
        size = path.stat().st_size
        if size > max_file_bytes:
            too_large.append(f"{relpath} ({size / 2**20:.1f} MB)")
            continue
        raw = path.read_bytes()
        text = is_text(relpath, raw)
        data = normalise_text(raw) if text else raw
        entries.append(
            Entry(
                relpath=relpath,
                data=data,
                mode=file_mode(relpath, data),
                mtime=max(0, int(path.stat().st_mtime)),
                is_text=text,
                normalised=data != raw,
            )
        )
    if too_large:
        raise BundleError(
            "refusing to pack files larger than the limit (outputs or weights?): "
            + ", ".join(too_large)
            + "; move them out of the tree or raise --max-file-mb"
        )
    if not entries:
        raise BundleError(f"no files to pack under {root}")
    return entries


def directory_names(entries: Sequence[Entry], prefix: str) -> list[str]:
    """Every directory (prefix included) that holds a packed file, as sorted archive paths."""
    dirs = {prefix}
    for entry in entries:
        parent = PurePosixPath(entry.relpath).parent
        while str(parent) != ".":
            dirs.add(f"{prefix}/{parent.as_posix()}")
            parent = parent.parent
    return sorted(dirs)


def _check_member_name(name: str, prefix: str, *, is_dir: bool) -> None:
    """Archive member names must be relative POSIX paths inside the prefix directory."""
    pure = PurePosixPath(name)
    if pure.is_absolute() or "\\" in name or ".." in pure.parts:
        raise BundleError(f"unsafe member path in archive: {name!r}")
    if pure.parts[0] != prefix:
        raise BundleError(f"member {name!r} is outside the top-level directory {prefix!r}")
    dir_parts = pure.parts[1:] if is_dir else pure.parts[1:-1]
    if any(is_excluded_dir(part) for part in dir_parts):
        raise BundleError(f"member {name!r} lies in an excluded directory")


def write_tar(entries: Sequence[Entry], out_path: Path, prefix: str) -> None:
    """Write a deterministic POSIX (pax) tar.gz: sorted members, root ownership, gzip mtime 0."""
    newest = max(entry.mtime for entry in entries)
    # filename="" keeps the output path out of the gzip header; mtime=0 makes the header constant
    with open(out_path, "wb") as raw, gzip.GzipFile(
        filename="", mode="wb", fileobj=raw, compresslevel=9, mtime=0
    ) as gz, tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for dirname in directory_names(entries, prefix):
            info = tarfile.TarInfo(dirname)
            info.type = tarfile.DIRTYPE
            info.mode = 0o755
            info.mtime = newest
            tar.addfile(info)
        for entry in entries:
            info = tarfile.TarInfo(f"{prefix}/{entry.relpath}")
            info.size = len(entry.data)
            info.mode = entry.mode
            info.mtime = entry.mtime
            tar.addfile(info, io.BytesIO(entry.data))


def _zip_time(mtime: int) -> tuple[int, int, int, int, int, int]:
    """ZIP stores an MS-DOS date and time without a time zone (UTC here, so the bytes do not depend on
    the machine's zone) and cannot represent anything before 1980-01-01 (315532800 s)."""
    stamp = time.gmtime(max(mtime, 315532800))
    return (stamp.tm_year, stamp.tm_mon, stamp.tm_mday, stamp.tm_hour, stamp.tm_min, stamp.tm_sec)


def write_zip(entries: Sequence[Entry], out_path: Path, prefix: str) -> None:
    """Write the same content as a zip (for Windows Explorer); unix modes go into external_attr."""
    newest = max(entry.mtime for entry in entries)
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for dirname in directory_names(entries, prefix):
            info = zipfile.ZipInfo(dirname + "/", date_time=_zip_time(newest))
            info.create_system = 3  # unix, so `unzip` honours the mode bits below
            info.external_attr = ((0o040000 | 0o755) << 16) | 0x10  # S_IFDIR | 0755, MS-DOS directory flag
            zf.writestr(info, b"")
        for entry in entries:
            info = zipfile.ZipInfo(f"{prefix}/{entry.relpath}", date_time=_zip_time(entry.mtime))
            info.create_system = 3
            info.external_attr = (0o100000 | entry.mode) << 16  # S_IFREG | mode
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, entry.data)


def _compare(name: str, data: bytes, mode: int, expected: dict[str, Entry]) -> Entry:
    entry = expected.get(name)
    if entry is None:
        raise BundleError(f"unexpected member {name!r}")
    if hashlib.sha256(data).hexdigest() != entry.sha256:
        raise BundleError(f"content of {name!r} differs from the packed file")
    if mode != entry.mode:
        raise BundleError(f"mode of {name!r} is {mode:o}, expected {entry.mode:o}")
    if entry.is_text and (b"\r\n" in data or data.startswith(UTF8_BOM)):
        raise BundleError(f"text member {name!r} still has CRLF line endings or a BOM")
    return entry


def verify_tar(path: Path, entries: Sequence[Entry], prefix: str) -> None:
    """Re-read the tar.gz and check every member against the packed entries (raises BundleError)."""
    expected = {f"{prefix}/{entry.relpath}": entry for entry in entries}
    seen: set[str] = set()
    with tarfile.open(path, "r:gz") as tar:
        for member in tar.getmembers():
            _check_member_name(member.name, prefix, is_dir=member.isdir())
            if member.isdir():
                continue
            if not member.isreg():
                raise BundleError(f"member {member.name!r} is not a regular file or directory")
            if member.name in seen:
                raise BundleError(f"duplicate member {member.name!r}")
            handle = tar.extractfile(member)
            if handle is None:
                raise BundleError(f"cannot read member {member.name!r}")
            _compare(member.name, handle.read(), member.mode, expected)
            seen.add(member.name)
    missing = sorted(set(expected) - seen)
    if missing:
        raise BundleError(f"{len(missing)} packed files are missing from the archive, e.g. {missing[0]!r}")


def verify_zip(path: Path, entries: Sequence[Entry], prefix: str) -> None:
    """Re-read the zip and check every member against the packed entries (raises BundleError)."""
    expected = {f"{prefix}/{entry.relpath}": entry for entry in entries}
    seen: set[str] = set()
    with zipfile.ZipFile(path) as zf:
        bad = zf.testzip()
        if bad is not None:
            raise BundleError(f"zip CRC check failed for {bad!r}")
        for info in zf.infolist():
            name = info.filename.rstrip("/")
            _check_member_name(name, prefix, is_dir=info.is_dir())
            if info.is_dir():
                continue
            if name in seen:
                raise BundleError(f"duplicate member {name!r}")
            _compare(name, zf.read(info), (info.external_attr >> 16) & 0o7777, expected)
            seen.add(name)
    missing = sorted(set(expected) - seen)
    if missing:
        raise BundleError(f"{len(missing)} packed files are missing from the zip, e.g. {missing[0]!r}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_sha256(path: Path) -> str:
    """Write <path>.sha256 as '<hex>  <name>\\n' (the format `sha256sum -c` reads) and return the hex."""
    hexdigest = sha256_file(path)
    sidecar = path.with_name(path.name + ".sha256")
    sidecar.write_bytes(f"{hexdigest}  {path.name}\n".encode("ascii"))
    return hexdigest


@dataclass(frozen=True)
class BundleResult:
    archives: tuple[Path, ...]
    digests: tuple[str, ...]
    entries: tuple[Entry, ...]


def _write_verified(
    writer: Callable[[Sequence[Entry], Path, str], None],
    verifier: Callable[[Path, Sequence[Entry], str], None],
    entries: Sequence[Entry],
    final_path: Path,
    prefix: str,
) -> None:
    """Write to <final>.partial, verify it, then rename; a failed archive never takes the final name."""
    final_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = final_path.with_name(final_path.name + ".partial")
    try:
        writer(entries, tmp, prefix)
        verifier(tmp, entries, prefix)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    os.replace(tmp, final_path)


def _check_simple_name(value: str, what: str) -> None:
    if not value or "/" in value or "\\" in value or value in (".", ".."):
        raise BundleError(f"invalid {what} {value!r}: must be a plain name without path separators")


def make_bundle(
    root: Path,
    out_dir: Path,
    name: str,
    *,
    prefix: str = DEFAULT_PREFIX,
    make_zip: bool = False,
    max_file_bytes: int = int(DEFAULT_MAX_FILE_MB * 2**20),
) -> BundleResult:
    """Build, verify and checksum the archive(s); returns their paths, sha256 digests and the entries."""
    _check_simple_name(prefix, "top-level directory name")
    _check_simple_name(name, "archive name")
    entries = build_entries(root, max_file_bytes=max_file_bytes)
    archives = [out_dir / f"{name}.tar.gz"]
    _write_verified(write_tar, verify_tar, entries, archives[0], prefix)
    if make_zip:
        archives.append(out_dir / f"{name}.zip")
        _write_verified(write_zip, verify_zip, entries, archives[1], prefix)
    digests = tuple(write_sha256(archive) for archive in archives)
    return BundleResult(tuple(archives), digests, tuple(entries))


def _summary(entries: Iterable[Entry]) -> str:
    items = list(entries)
    n_text = sum(entry.is_text for entry in items)
    n_norm = sum(entry.normalised for entry in items)
    n_exec = sum(entry.mode == 0o755 for entry in items)
    size = sum(len(entry.data) for entry in items)
    return (
        f"{len(items)} files ({n_text} text, {n_norm} normalised to LF, {n_exec} executable), "
        f"{size / 2**20:.2f} MB uncompressed"
    )


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pack the repository into dist/rhp-bundle-YYYYMMDD.tar.gz (optionally also a .zip).",
        epilog="See docs/MAIN_PC_SETUP.md section 1 for how to move and verify the bundle.",
    )
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="repository root (default: this checkout)")
    parser.add_argument("--out-dir", type=Path, default=None, help="output directory (default: <root>/dist)")
    parser.add_argument("--name", default=None, help="archive base name (default: rhp-bundle-YYYYMMDD, today)")
    parser.add_argument("--prefix", default=DEFAULT_PREFIX, help=f"top-level directory (default: {DEFAULT_PREFIX})")
    parser.add_argument("--zip", action="store_true", help="also write a .zip (opens in Windows Explorer)")
    parser.add_argument(
        "--max-file-mb",
        type=float,
        default=DEFAULT_MAX_FILE_MB,
        help=f"refuse files larger than this (default {DEFAULT_MAX_FILE_MB:g} MB)",
    )
    parser.add_argument("--dry-run", action="store_true", help="list the files that would be packed and exit")
    args = parser.parse_args(argv)
    if args.max_file_mb <= 0:
        parser.error("--max-file-mb must be positive")
    for flag, value in (("--prefix", args.prefix), ("--name", args.name)):
        if value is not None:
            try:
                _check_simple_name(value, flag)
            except BundleError as exc:
                parser.error(str(exc))
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    root = args.root.resolve()
    if not (root / "pyproject.toml").is_file():
        print(f"error: {root} does not look like the repository root (no pyproject.toml)", file=sys.stderr)
        return 2
    if args.dry_run:
        files = iter_source_files(root)
        for relpath in files:
            print(relpath)
        total = sum((root / relpath).stat().st_size for relpath in files)
        print(f"{len(files)} files, {total / 2**20:.2f} MB (nothing written)")
        return 0
    out_dir = (args.out_dir or root / "dist").resolve()
    name = args.name or f"rhp-bundle-{date.today():%Y%m%d}"
    try:
        result = make_bundle(
            root,
            out_dir,
            name,
            prefix=args.prefix,
            make_zip=args.zip,
            max_file_bytes=int(args.max_file_mb * 2**20),
        )
    except BundleError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"packed {_summary(result.entries)}")
    for archive, digest in zip(result.archives, result.digests):
        print(f"verified {archive} ({archive.stat().st_size / 2**20:.2f} MB)")
        print(f"sha256  {digest}  {archive.name}   (also in {archive.name}.sha256)")
    print(
        "next: move the archive to the main PC and follow docs/MAIN_PC_SETUP.md section 1; "
        "check the sha256 there before extracting"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
