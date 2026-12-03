from __future__ import annotations

import errno
import gzip
import importlib.util
import os
import stat
import sys
from pathlib import Path

import pytest

from rhp import io_utils, versions
from rhp.versions import collect_provenance


def test_jsonl_roundtrip_plain_and_gz(tmp_path):
    rows = [{"a": 1, "s": "é×÷"}, {"a": 2, "s": "x"}]
    for name in ("x.jsonl", "x.jsonl.gz"):
        p = tmp_path / name
        io_utils.write_jsonl(p, rows)
        assert io_utils.read_jsonl(p) == rows
    assert gzip.decompress((tmp_path / "x.jsonl.gz").read_bytes()).endswith(b"\n")


@pytest.mark.parametrize("separator", ["\u0085", "\u2028", "\u2029"])
@pytest.mark.parametrize("suffix", [".jsonl", ".jsonl.gz"])
def test_jsonl_unicode_inside_completions_is_not_a_record_separator(tmp_path, separator, suffix):
    rows = [{"completion": f"before{separator}after"}, {"completion": "next answer"}]
    path = tmp_path / f"samples{suffix}"
    io_utils.write_jsonl(path, rows)
    assert io_utils.read_jsonl(path) == rows


def test_append_jsonl_is_lf_only(tmp_path):
    p = tmp_path / "log.jsonl"
    io_utils.append_jsonl(p, {"step": 1})
    io_utils.append_jsonl(p, {"step": 2})
    assert b"\r" not in p.read_bytes()
    assert [r["step"] for r in io_utils.read_jsonl(p)] == [1, 2]


def test_truncated_last_line_is_ignored_but_middle_corruption_raises(tmp_path):
    p = tmp_path / "t.jsonl"
    p.write_text('{"a": 1}\n{"a": 2}\n{"a": 3', encoding="utf-8")
    assert io_utils.read_jsonl(p) == [{"a": 1}, {"a": 2}]
    q = tmp_path / "bad.jsonl"
    q.write_text('{"a": 1}\nnot json\n{"a": 3}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        io_utils.read_jsonl(q)


def test_atomic_writes_leave_no_temp_files(tmp_path):
    io_utils.write_json(tmp_path / "d" / "a.json", {"k": [1, 2, 3]})
    io_utils.atomic_write_text(tmp_path / "d" / "b.txt", "hello\n")
    names = sorted(p.name for p in (tmp_path / "d").iterdir())
    assert names == ["a.json", "b.txt"]
    assert io_utils.read_json(tmp_path / "d" / "a.json") == {"k": [1, 2, 3]}
    assert (tmp_path / "d" / "b.txt").read_bytes() == b"hello\n"


def _record_syncs(monkeypatch) -> list[tuple]:
    """Log, in order, every os.fsync (file size, or "dir") and os.replace that io_utils performs."""
    events: list[tuple] = []
    real_fsync, real_replace = os.fsync, os.replace

    def fsync(fd):
        st = os.fstat(fd)
        events.append(("fsync", "dir" if stat.S_ISDIR(st.st_mode) else st.st_size))
        real_fsync(fd)

    def replace(src, dst):
        events.append(("replace", Path(dst).name))
        real_replace(src, dst)

    monkeypatch.setattr(io_utils.os, "fsync", fsync)
    monkeypatch.setattr(io_utils.os, "replace", replace)
    return events


def test_atomic_write_is_durable_before_the_rename(tmp_path, monkeypatch):
    """The data is flushed and fsync'ed before os.replace (else a host crash can leave the new name on
    an empty file, docs/ENV_NOTES.md R9), and on POSIX the directory is fsync'ed after it."""
    events = _record_syncs(monkeypatch)
    io_utils.write_json(tmp_path / "eval" / "step_0025.json", {"gold": 0.25})
    size = (tmp_path / "eval" / "step_0025.json").stat().st_size
    expected = [("fsync", size), ("replace", "step_0025.json")]
    if os.name == "posix":
        expected.append(("fsync", "dir"))
    assert events == expected


def test_failed_fsync_keeps_the_old_file_and_no_temp_file(tmp_path, monkeypatch):
    target = tmp_path / "status.json"
    io_utils.write_json(target, {"state": "running"})

    def broken(fd):
        raise OSError(errno.EIO, "I/O error")

    monkeypatch.setattr(io_utils.os, "fsync", broken)
    with pytest.raises(OSError):
        io_utils.write_json(target, {"state": "done"})
    assert io_utils.read_json(target) == {"state": "running"}
    assert [p.name for p in tmp_path.iterdir()] == ["status.json"]


@pytest.mark.skipif(os.name != "posix", reason="directories are fsync'ed on POSIX only")
def test_directory_fsync_tolerates_filesystems_that_refuse_it(tmp_path, monkeypatch):
    real_fsync = os.fsync

    def refuse_dirs(code):
        def fsync(fd):
            if stat.S_ISDIR(os.fstat(fd).st_mode):
                raise OSError(code, os.strerror(code))
            real_fsync(fd)
        return fsync

    monkeypatch.setattr(io_utils.os, "fsync", refuse_dirs(errno.EINVAL))
    io_utils.atomic_write_text(tmp_path / "a.txt", "x\n")  # e.g. a network mount: not an error
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "x\n"
    monkeypatch.setattr(io_utils.os, "fsync", refuse_dirs(errno.EIO))
    with pytest.raises(OSError):
        io_utils.atomic_write_text(tmp_path / "b.txt", "y\n")  # a real I/O error is never hidden


def test_yaml_roundtrip_keeps_order(tmp_path):
    pytest.importorskip("yaml")
    obj = {"z": 1, "a": {"y": 2, "b": [1, 2]}}
    io_utils.dump_yaml(obj, tmp_path / "c.yaml")
    loaded = io_utils.load_yaml(tmp_path / "c.yaml")
    assert loaded == obj
    assert list(loaded) == ["z", "a"]


def test_provenance_has_expected_keys():
    prov = collect_provenance()
    assert {"python", "platform", "hostname", "packages", "gpu", "git"} <= set(prov)
    assert {"commit", "dirty", "dirty_paths", "dirty_sha256", "code_paths"} == set(prov["git"])
    assert "torch" in prov["packages"]
    assert isinstance(prov["gpu"]["cuda_available"], bool)


HEAD = "0123456789abcdef0123456789abcdef01234567"


def _fake_git(monkeypatch, top: Path, status: bytes | None) -> list[list[str]]:
    """Replace git with canned answers for one repository at `top`; returns the argument lists seen."""
    seen: list[list[str]] = []

    def run(args, cwd):
        seen.append(list(args))
        if args == ["rev-parse", "HEAD"]:
            return HEAD.encode() + b"\n"
        if args == ["rev-parse", "--show-toplevel"]:
            return str(top).encode() + b"\n"
        if "status" in args:
            return status
        raise AssertionError(f"unexpected git call {args}")

    monkeypatch.setattr(versions, "_git_bytes", run)
    return seen


def test_git_dirty_covers_only_the_code_paths_untracked_files_included(tmp_path, monkeypatch):
    """Reports, docs and the lab notebook are always modified or untracked in the documented workflow
    (make preflight writes reports/preflight/*.json), so `dirty` must not look at them; a new,
    uncommitted module or grid must still count."""
    seen = _fake_git(monkeypatch, tmp_path, b"")
    state = versions.git_state(tmp_path)
    assert state == {"commit": HEAD, "dirty": False, "dirty_paths": [], "dirty_sha256": None,
                     "code_paths": list(versions.CODE_PATHS)}
    status = next(args for args in seen if "status" in args)
    assert status[status.index("--") + 1:] == list(versions.CODE_PATHS)
    assert {"--untracked-files=all", "--porcelain=v1", "-z", "--no-renames"} <= set(status)
    assert {"src", "scripts", "configs", "requirements", "pyproject.toml", "Makefile"} == set(versions.CODE_PATHS)


def test_git_dirty_fingerprint_tracks_content_not_staging(tmp_path, monkeypatch):
    (tmp_path / "src").mkdir()
    (tmp_path / "configs").mkdir()
    (tmp_path / "src" / "a.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "configs" / "new.yaml").write_text("k: 1\n", encoding="utf-8")
    # porcelain -z: "XY PATH" + NUL; X is a space for an unstaged change, so the output must not be stripped
    _fake_git(monkeypatch, tmp_path, b" M src/a.py\0?? configs/new.yaml\0D  src/gone.py\0")
    first = versions.git_state(tmp_path)
    assert first["dirty"] is True
    assert first["dirty_paths"] == ["configs/new.yaml", "src/a.py", "src/gone.py"]
    assert len(first["dirty_sha256"]) == 64

    _fake_git(monkeypatch, tmp_path, b"D  src/gone.py\0?? configs/new.yaml\0M  src/a.py\0")  # staged, reordered
    assert versions.git_state(tmp_path)["dirty_sha256"] == first["dirty_sha256"]
    (tmp_path / "src" / "a.py").write_text("x = 2\n", encoding="utf-8")  # same files, other code
    assert versions.git_state(tmp_path)["dirty_sha256"] != first["dirty_sha256"]


def test_git_state_without_git_or_repository(tmp_path, monkeypatch):
    monkeypatch.setattr(versions, "_git_bytes", lambda args, cwd: None)
    assert versions.git_state(tmp_path) == {"commit": None, "dirty": None, "dirty_paths": None,
                                            "dirty_sha256": None, "code_paths": list(versions.CODE_PATHS)}


def test_machine_specific_files_under_the_code_paths_are_git_ignored():
    """scripts/setup_wsl.sh writes scripts/env.sh on the GPU box and the user may add scripts/env.local.sh
    (scripts/make_bundle.py GENERATED_PATHS). Both lie under CODE_PATHS, where untracked files count, so
    unless .gitignore lists them every run on that machine records dirty=true."""
    repo = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("rhp_script_make_bundle_for_git_state",
                                                  repo / "scripts" / "make_bundle.py")
    assert spec is not None and spec.loader is not None
    bundle = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = bundle  # dataclasses resolve their module through sys.modules
    try:
        spec.loader.exec_module(bundle)
    finally:
        del sys.modules[spec.name]
    generated = {p for p in bundle.GENERATED_PATHS if p.split("/", 1)[0] in versions.CODE_PATHS}
    ignored = {line.strip() for line in (repo / ".gitignore").read_text(encoding="utf-8").splitlines()}
    assert generated >= {"scripts/env.sh", "scripts/env.local.sh"}
    assert generated <= ignored
