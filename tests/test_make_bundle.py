"""Tests for scripts/make_bundle.py: contents, excludes, line endings, modes, determinism, verification.

Two kinds of trees are packed: a small synthetic tree with every awkward case (CRLF, BOM, binary bytes
that look like CRLF, scripts without the exec bit, every excluded directory), and a temporary copy of
this repository's own source tree, so the real bundle is known to contain what the main PC needs.
"""
from __future__ import annotations

import hashlib
import importlib.util
import re
import shlex
import shutil
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _load_script(name: str):
    path = REPO / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"rhp_script_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve their module through sys.modules
    spec.loader.exec_module(module)
    return module


mb = _load_script("make_bundle")
PREFIX = mb.DEFAULT_PREFIX

PNG_BYTES = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\r\n"  # a binary file that contains CRLF and NUL
EXCLUDED = [
    ".venv/lib/site.py",
    ".cache/hf/hub/tokenizer.json",
    "runs/main/gold/beta0/seed0/train_log.jsonl",
    "dist/old-bundle.tar.gz",
    "src/pkg/__pycache__/mod.cpython-312.pyc",
    ".pytest_cache/v/cache/nodeids",
    ".hypothesis/examples/abc",
    ".git/config",
    "src/pkg.egg-info/PKG-INFO",
    "weights/model.safetensors",
    "scripts/env.sh",
    "scripts/env.local.sh",
    "notes/.DS_Store",
]


def _write(root: Path, rel: str, data: bytes) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


@pytest.fixture()
def mini_repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    _write(root, "pyproject.toml", b"[project]\r\nname = \"pkg\"\r\n")
    _write(root, "Makefile", b"test:\r\n\tpytest -q\r\n")
    _write(root, "scripts/setup.sh", b"#!/usr/bin/env bash\r\nset -euo pipefail\r\necho ok\r\n")
    _write(root, "scripts/tool.py", b"#!/usr/bin/env python3\nprint('tool')\n")
    _write(root, "src/pkg/mod.py", b"\xef\xbb\xbfx = 1\r\ny = 2\r\n")
    _write(root, "src/pkg/__init__.py", b"")
    _write(root, "docs/guide.md", "# Guide\n\nUTF-8 text: \N{GREEK SMALL LETTER BETA} = 0.05\n".encode("utf-8"))
    _write(root, "docs/img/logo.png", PNG_BYTES)
    _write(root, "notes/plain.unknownext", b"no NUL here\r\n")
    for rel in EXCLUDED:
        _write(root, rel, b"must not ship\n")
    return root


def _bundle(root: Path, out: Path, **kwargs):
    return mb.make_bundle(root, out, "test-bundle", **kwargs)


def _tar_members(path: Path) -> dict[str, tuple[tarfile.TarInfo, bytes | None]]:
    out = {}
    with tarfile.open(path, "r:gz") as tar:
        for member in tar.getmembers():
            handle = tar.extractfile(member) if member.isreg() else None
            out[member.name] = (member, handle.read() if handle else None)
    return out


def test_contents_and_excludes(mini_repo, tmp_path):
    result = _bundle(mini_repo, tmp_path / "out")
    members = _tar_members(result.archives[0])
    files = sorted(name for name, (m, _) in members.items() if m.isreg())
    assert files == sorted(f"{PREFIX}/{rel}" for rel in [
        "Makefile", "docs/guide.md", "docs/img/logo.png", "notes/plain.unknownext", "pyproject.toml",
        "scripts/setup.sh", "scripts/tool.py", "src/pkg/__init__.py", "src/pkg/mod.py"])
    for rel in EXCLUDED:
        assert f"{PREFIX}/{rel}" not in members
    assert not any(part in mb.EXCLUDED_DIRS for name in members for part in name.split("/"))


def test_member_paths_are_relative_posix_under_one_directory(mini_repo, tmp_path):
    members = _tar_members(_bundle(mini_repo, tmp_path / "out").archives[0])
    for name, (member, _) in members.items():
        assert not name.startswith("/") and "\\" not in name and ".." not in name.split("/")
        assert name == PREFIX or name.startswith(PREFIX + "/")
        assert (member.uid, member.gid) == (0, 0)
    assert members[PREFIX][0].isdir()
    assert members[f"{PREFIX}/src/pkg"][0].isdir()


def test_text_files_get_lf_and_lose_the_bom_binary_files_are_untouched(mini_repo, tmp_path):
    members = _tar_members(_bundle(mini_repo, tmp_path / "out").archives[0])
    data = {name.split("/", 1)[1]: blob for name, (m, blob) in members.items() if m.isreg()}
    assert data["pyproject.toml"] == b'[project]\nname = "pkg"\n'
    assert data["Makefile"] == b"test:\n\tpytest -q\n"
    assert data["scripts/setup.sh"] == b"#!/usr/bin/env bash\nset -euo pipefail\necho ok\n"
    assert data["src/pkg/mod.py"] == b"x = 1\ny = 2\n"
    assert data["notes/plain.unknownext"] == b"no NUL here\n"
    assert data["docs/guide.md"] == (mini_repo / "docs/guide.md").read_bytes()
    assert data["docs/img/logo.png"] == PNG_BYTES


def test_modes(mini_repo, tmp_path):
    members = _tar_members(_bundle(mini_repo, tmp_path / "out").archives[0])
    modes = {name.split("/", 1)[1] if "/" in name else name: m.mode for name, (m, _) in members.items()}
    assert modes["scripts/setup.sh"] == 0o755
    assert modes["scripts/tool.py"] == 0o755  # has a shebang
    assert modes["src/pkg/mod.py"] == 0o644
    assert modes["pyproject.toml"] == 0o644
    assert modes["src/pkg"] == 0o755 and modes[PREFIX] == 0o755


def test_sha256_sidecar_matches_and_has_sha256sum_format(mini_repo, tmp_path):
    result = _bundle(mini_repo, tmp_path / "out")
    archive = result.archives[0]
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    assert result.digests[0] == digest
    sidecar = archive.with_name(archive.name + ".sha256")
    assert sidecar.read_bytes() == f"{digest}  {archive.name}\n".encode("ascii")


def test_same_tree_gives_identical_bytes(mini_repo, tmp_path):
    first = _bundle(mini_repo, tmp_path / "a").archives[0].read_bytes()
    second = _bundle(mini_repo, tmp_path / "b").archives[0].read_bytes()
    assert first == second


def test_zip_matches_the_tar(mini_repo, tmp_path):
    result = _bundle(mini_repo, tmp_path / "out", make_zip=True)
    tar_path, zip_path = result.archives
    tar_files = {name: (m.mode, blob) for name, (m, blob) in _tar_members(tar_path).items() if m.isreg()}
    with zipfile.ZipFile(zip_path) as zf:
        zip_files = {info.filename: ((info.external_attr >> 16) & 0o7777, zf.read(info))
                     for info in zf.infolist() if not info.is_dir()}
        assert zf.testzip() is None
    assert zip_files == tar_files
    assert zip_path.with_name(zip_path.name + ".sha256").is_file()


def test_verification_detects_tampering(mini_repo, tmp_path):
    entries = mb.build_entries(mini_repo, max_file_bytes=2**20)
    archive = tmp_path / "x.tar.gz"
    mb.write_tar(entries, archive, PREFIX)
    mb.verify_tar(archive, entries, PREFIX)  # the untouched archive passes
    changed = [e if e.relpath != "src/pkg/mod.py" else mb.Entry(e.relpath, b"x = 2\n", e.mode, e.mtime, True, True)
               for e in entries]
    with pytest.raises(mb.BundleError, match="differs"):
        mb.verify_tar(archive, changed, PREFIX)
    with pytest.raises(mb.BundleError, match="missing"):
        mb.verify_tar(archive, [*entries, mb.Entry("extra.txt", b"x\n", 0o644, 0, True, False)], PREFIX)
    with pytest.raises(mb.BundleError, match="unexpected member"):
        mb.verify_tar(archive, entries[1:], PREFIX)
    wrong_mode = [mb.Entry(e.relpath, e.data, 0o644, e.mtime, e.is_text, e.normalised) for e in entries]
    with pytest.raises(mb.BundleError, match="mode"):
        mb.verify_tar(archive, wrong_mode, PREFIX)


def test_large_files_are_refused(mini_repo, tmp_path):
    _write(mini_repo, "data/big.jsonl", b"x" * 4096)
    with pytest.raises(mb.BundleError, match="data/big.jsonl"):
        _bundle(mini_repo, tmp_path / "out", max_file_bytes=1024)
    assert not list((tmp_path / "out").glob("*.tar.gz*"))


def test_cli(mini_repo, tmp_path, capsys):
    out = tmp_path / "out"
    assert mb.main(["--root", str(mini_repo), "--out-dir", str(out), "--name", "cli", "--zip"]) == 0
    assert sorted(p.name for p in out.iterdir()) == ["cli.tar.gz", "cli.tar.gz.sha256", "cli.zip", "cli.zip.sha256"]
    assert "sha256" in capsys.readouterr().out
    assert mb.main(["--root", str(mini_repo), "--dry-run"]) == 0
    assert "scripts/setup.sh" in capsys.readouterr().out
    assert mb.main(["--root", str(tmp_path), "--out-dir", str(out)]) == 2  # no pyproject.toml
    with pytest.raises(SystemExit) as exc:
        mb.main(["--name", "../escape"])
    assert exc.value.code == 2


def test_the_makefile_bundle_command_parses():
    match = re.search(r"scripts/make_bundle\.py([^\n]*)", (REPO / "Makefile").read_text(encoding="utf-8"))
    assert match is not None, "the Makefile has no bundle target"
    args = mb.parse_args(shlex.split(match.group(1).replace("$(ARGS)", "")))
    assert args.zip and not args.dry_run


def _copy_source_tree(dst: Path) -> None:
    """Copy this repository without its environments (fast), as a stand-in for the user's checkout."""
    heavy = {".venv", ".cache", ".hypothesis", "runs", "dist", ".git", "__pycache__", ".pytest_cache"}
    shutil.copytree(REPO, dst, ignore=lambda d, names: [n for n in names if n in heavy or n.endswith(".egg-info")])


def test_bundle_of_a_copy_of_this_repository(tmp_path):
    root = tmp_path / "checkout"
    _copy_source_tree(root)
    for rel in ("runs/main/x/status.json", ".venv/pyvenv.cfg", ".cache/hf/x.json",
                "src/rhp/__pycache__/x.pyc", "reports/raw-evidence.json"):
        _write(root, rel, b"{}\n")  # recreate the excluded directories so the excludes are exercised
    result = _bundle(root, tmp_path / "out", make_zip=True)
    members = _tar_members(result.archives[0])
    names = {name.split("/", 1)[1] for name, (m, _) in members.items() if m.isreg()}
    for required in ("pyproject.toml", "README.md", "src/rhp/verifiers.py", "src/rhp/metrics.py",
                     "requirements/gpu.lock.txt", "requirements/gpu.cu129.lock.txt", "requirements/gpu.fallback.lock.txt",
                     "scripts/preflight.py", "scripts/make_bundle.py", "scripts/setup_wsl.sh",
                     "scripts/windows_host_setup.ps1", "Makefile", "docs/SPEC.md", "docs/ENV_NOTES.md",
                     "docs/MAIN_PC_SETUP.md", "docs/RUNBOOK.md", "docs/PREREG.md", "docs/DECISIONS.md"):
        assert required in names, required
    assert not any(n.startswith(("runs/", ".venv/", ".cache/", "reports/")) or "__pycache__" in n for n in names)
    for name, (member, blob) in members.items():
        if member.isreg() and name.endswith((".sh", ".py", ".md", ".txt", ".toml", ".yaml", ".ps1")):
            assert b"\r\n" not in blob, name
    assert members[f"{PREFIX}/scripts/setup_wsl.sh"][0].mode == 0o755
    assert members[f"{PREFIX}/src/rhp/verifiers.py"][0].mode == 0o644
