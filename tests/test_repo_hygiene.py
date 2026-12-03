"""Repository hygiene (SPEC 1 and 10): what ships to the GPU box must run there unchanged.

Checked over every file a bundle would contain (scripts/make_bundle.py decides, plus generated files
such as scripts/env.sh when they exist):
  * text files are UTF-8 without a byte-order mark and have no CRLF line endings (.ps1 may: .gitattributes
    checks them out with CRLF, which PowerShell accepts);
  * every .sh has a shebang; .sh and .ps1 files are ASCII only;
  * every .py compiles, and parses with the Python 3.12 grammar of the GPU box (the laptop runs 3.14);
  * no file is larger than 1 MB;
and over src/:
  * the light modules of SPEC 1 import only the standard library, numpy, scipy, pandas, matplotlib, PyYAML
    and other light rhp modules at import time (checked through the whole chain of rhp imports with ast);
  * vllm is imported only inside functions of vllm_utils.py, eval_gsm8k.py, eval_countdown.py and train.py;
  * no eval(, exec( or pickle-style deserialisation (model outputs are untrusted input);
  * no TODO, FIXME or XXX markers;
and over the Makefile and the ops documents (README.md, docs/MAIN_PC_SETUP.md, docs/RUNBOOK.md, ...), which the
user copies commands from on a machine nobody else can reach:
  * every relative link resolves;
  * every `make <target>` they name is defined in the Makefile;
  * every --option they pass to `python -m rhp...` or `python scripts/....py` exists in that program's source;
  * every training grid they run is evaluated and enters the report; host-script calls start with a cd; the
    GPU tests come after `make preflight-gpu`;
and over the behaviour of scripts/setup_wsl.sh and scripts/windows_host_setup.ps1 where bash or Windows
PowerShell exists (functions run in isolation, never the whole script).
Modules and documents that are not written yet are skipped, so the suite stays green while the build is in
progress (the trainer's CLI is checked as soon as src/rhp/train.py and scripts/run_grid.py exist).
"""
from __future__ import annotations

import ast
import importlib.util
import re
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
PKG = SRC / "rhp"
MAX_FILE_BYTES = 1_000_000
GPU_PYTHON = (3, 12)

# SPEC 1: modules that must import with the standard library plus these packages only.
LIGHT_MODULES = ("expr", "prompts", "countdown", "verifiers", "rewards", "seeding", "io_utils", "versions", "config")
ALLOWED_THIRD_PARTY = frozenset({"numpy", "scipy", "pandas", "matplotlib", "yaml"})
VLLM_MODULES = frozenset({"vllm_utils.py", "eval_gsm8k.py", "eval_countdown.py", "train.py"})
PICKLE_LIKE = frozenset({"pickle", "cPickle", "_pickle", "dill", "cloudpickle", "marshal", "shelve"})
UNSAFE_LOADERS = frozenset({"load", "loads", "Unpickler", "open"})  # shelve.open unpickles too


def _load_script(name: str):
    path = REPO / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"rhp_script_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


make_bundle = _load_script("make_bundle")
SHIPPED = make_bundle.iter_source_files(REPO, include_generated=True)


def _files(*suffixes: str) -> list[str]:
    return [rel for rel in SHIPPED if rel.endswith(suffixes)]


def _text_files() -> Iterator[tuple[str, bytes]]:
    for rel in SHIPPED:
        raw = (REPO / rel).read_bytes()
        if make_bundle.is_text(rel, raw):
            yield rel, raw


# ---------------------------------------------------------------- whole-tree checks
def test_the_tree_is_seen():
    assert "pyproject.toml" in SHIPPED and "src/rhp/verifiers.py" in SHIPPED
    assert not any(rel.startswith((".venv/", ".cache/", "runs/", "dist/")) for rel in SHIPPED)


def test_text_files_are_utf8_without_bom_or_crlf():
    problems = []
    for rel, raw in _text_files():
        if raw.startswith(b"\xef\xbb\xbf"):
            problems.append(f"{rel}: UTF-8 byte-order mark")
        try:
            raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            problems.append(f"{rel}: not UTF-8 ({exc})")
        if b"\r\n" in raw and not rel.endswith(".ps1"):
            problems.append(f"{rel}: CRLF line endings (author files with the Write/Edit tools, never PowerShell redirection)")
    assert not problems, "\n".join(problems)


def test_no_file_over_1_mb():
    big = [f"{rel}: {(REPO / rel).stat().st_size / 1e6:.1f} MB" for rel in SHIPPED
           if (REPO / rel).stat().st_size > MAX_FILE_BYTES]
    assert not big, "files over 1 MB (outputs or data belong in runs/ or reports/):\n" + "\n".join(big)


def test_shell_scripts_have_a_shebang_and_ps1_sh_are_ascii():
    problems = []
    for rel in _files(".sh"):
        first = (REPO / rel).read_bytes().split(b"\n", 1)[0]
        if not re.match(rb"#!\s*/(usr/)?bin/(env\s+)?(ba)?sh\b", first):
            problems.append(f"{rel}: first line {first[:60]!r} is not a bash/sh shebang")
    for rel in _files(".sh", ".ps1"):
        raw = (REPO / rel).read_bytes()
        bad = [i for i, byte in enumerate(raw) if byte > 127]
        if bad:
            line = raw[: bad[0]].count(b"\n") + 1
            problems.append(f"{rel}: non-ASCII byte at line {line} (PowerShell 5.1 reads BOM-less files as ANSI)")
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize("rel", _files(".py"))
def test_python_file_compiles_for_the_gpu_python(rel):
    source = (REPO / rel).read_text(encoding="utf-8")
    compile(source, rel, "exec", dont_inherit=True)
    try:
        ast.parse(source, filename=rel, feature_version=GPU_PYTHON)
    except SyntaxError as exc:
        pytest.fail(f"{rel}:{exc.lineno}: needs a newer Python than the GPU box's 3.12: {exc.msg}")


# ---------------------------------------------------------------- import discipline in src/
def _is_type_checking(test: ast.expr) -> bool:
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING")


class _ImportFinder(ast.NodeVisitor):
    """Every import with its line and whether it runs at import time (outside any function body).

    Class bodies run at import time, so they count; `if TYPE_CHECKING:` bodies never run, so they are skipped.
    """

    def __init__(self) -> None:
        self.depth = 0
        self.found: list[tuple[int, str, int, tuple[str, ...], bool]] = []  # line, module, level, names, import time

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self.depth += 1
        self.generic_visit(node)
        self.depth -= 1

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_If(self, node: ast.If) -> None:
        if _is_type_checking(node.test):
            for stmt in node.orelse:
                self.visit(stmt)
        else:
            self.generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self.found.append((node.lineno, alias.name, 0, (), self.depth == 0))

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        names = tuple(alias.name for alias in node.names)
        self.found.append((node.lineno, node.module or "", node.level, names, self.depth == 0))


def _imports(path: Path) -> list[tuple[int, str, int, tuple[str, ...], bool]]:
    finder = _ImportFinder()
    finder.visit(ast.parse(path.read_text(encoding="utf-8"), filename=str(path)))
    return finder.found


def _module_file(dotted: str) -> Path | None:
    """src/ file of an rhp module or package, None when it does not exist (yet)."""
    base = SRC.joinpath(*dotted.split("."))
    for candidate in (base.with_suffix(".py"), base / "__init__.py"):
        if candidate.is_file():
            return candidate
    return None


def _module_name(path: Path) -> str:
    rel = path.relative_to(SRC).with_suffix("")
    parts = rel.parts[:-1] if rel.name == "__init__" else rel.parts
    return ".".join(parts)


def _resolve(module: str, level: int, names: tuple[str, ...], importer: Path) -> list[str]:
    """Absolute module names an import statement loads (a `from pkg import sub` may load pkg.sub)."""
    if level:
        package = _module_name(importer).split(".")
        if importer.name != "__init__.py":
            package = package[:-1]
        package = package[: len(package) - (level - 1)]
        module = ".".join(package + ([module] if module else []))
    loaded = [module]
    for name in names:
        if module.startswith("rhp") and _module_file(f"{module}.{name}") is not None:
            loaded.append(f"{module}.{name}")
    return loaded


def _parents(dotted: str) -> list[str]:
    """Importing a.b.c runs a, a.b and a.b.c."""
    parts = dotted.split(".")
    return [".".join(parts[: i + 1]) for i in range(len(parts))]


def heavy_import_chains(start: str) -> list[str]:
    """Import-time imports reachable from rhp module `start` that SPEC 1 forbids, with the chain that reaches them."""
    allowed = set(sys.stdlib_module_names) | ALLOWED_THIRD_PARTY
    problems: list[str] = []
    seen: set[str] = set()
    stack: list[tuple[str, tuple[str, ...]]] = [(name, ()) for name in _parents(start)]
    while stack:
        dotted, chain = stack.pop()
        if dotted in seen:
            continue
        seen.add(dotted)
        path = _module_file(dotted)
        if path is None:
            continue  # not written yet; its own test will import it once it exists
        for line, module, level, names, import_time in _imports(path):
            if not import_time:
                continue
            for target in _resolve(module, level, names, path):
                top = target.split(".")[0]
                if top == "rhp":
                    stack.extend((name, (*chain, f"{dotted}:{line}")) for name in _parents(target))
                elif top not in allowed:
                    problems.append(" -> ".join((*chain, f"{dotted}:{line}", target)))
    return sorted(set(problems))


def _light_targets() -> list[str]:
    targets = [f"rhp.{name}" for name in LIGHT_MODULES]
    analysis = PKG / "analysis"
    if analysis.is_dir():
        targets += sorted(_module_name(p) for p in analysis.glob("*.py"))
    return targets


@pytest.mark.parametrize("module", _light_targets())
def test_light_modules_import_no_heavy_library(module):
    if _module_file(module) is None:
        pytest.skip(f"{module} is not written yet")
    problems = heavy_import_chains(module)
    assert not problems, (
        f"{module} pulls in packages outside the stdlib + {sorted(ALLOWED_THIRD_PARTY)} at import time "
        "(import them inside the function that needs them, SPEC 1):\n" + "\n".join(problems))


def test_the_import_checker_catches_violations(tmp_path, monkeypatch):
    pkg = tmp_path / "rhp"
    (pkg / "analysis").mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "analysis" / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "light.py").write_text(
        "from __future__ import annotations\nimport json\nfrom typing import TYPE_CHECKING\nimport numpy as np\n"
        "if TYPE_CHECKING:\n    import torch\n\ndef f():\n    import trl\n    return trl\n", encoding="utf-8")
    (pkg / "middle.py").write_text("from rhp import heavy\n", encoding="utf-8")
    (pkg / "heavy.py").write_text("import json\ntry:\n    import vllm\nexcept ImportError:\n    vllm = None\n", encoding="utf-8")
    (pkg / "analysis" / "report.py").write_text("from .stats import x\n", encoding="utf-8")
    (pkg / "analysis" / "stats.py").write_text("class A:\n    import transformers\nx = 1\n", encoding="utf-8")
    monkeypatch.setattr(sys.modules[__name__], "SRC", tmp_path)
    assert heavy_import_chains("rhp.light") == []
    assert heavy_import_chains("rhp.middle") == ["rhp.middle:1 -> rhp.heavy:3 -> vllm"]
    assert heavy_import_chains("rhp.analysis.report") == ["rhp.analysis.report:1 -> rhp.analysis.stats:2 -> transformers"]


def _src_files() -> list[Path]:
    return sorted(PKG.rglob("*.py"))


def test_vllm_is_imported_only_inside_functions_of_the_allowed_modules():
    problems = []
    for path in _src_files():
        for line, module, level, _, import_time in _imports(path):
            if level or module.split(".")[0] != "vllm":
                continue
            rel = path.relative_to(REPO).as_posix()
            if import_time:
                problems.append(f"{rel}:{line}: module-level vllm import (import it inside a function)")
            elif not (path.parent == PKG and path.name in VLLM_MODULES):
                problems.append(f"{rel}:{line}: vllm imported outside {sorted(VLLM_MODULES)}")
    assert not problems, "\n".join(problems)


def _unsafe_calls(tree: ast.AST) -> list[tuple[int, str]]:
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("eval", "exec"):
            found.append((node.lineno, f"{node.func.id}("))
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            owner, attr = node.value.id, node.attr
            if owner in ("builtins", "__builtins__") and attr in ("eval", "exec"):
                found.append((node.lineno, f"{owner}.{attr}"))
            elif owner in PICKLE_LIKE and attr in UNSAFE_LOADERS:
                found.append((node.lineno, f"{owner}.{attr}"))
        elif isinstance(node, ast.ImportFrom) and node.module in PICKLE_LIKE:
            for alias in node.names:
                if alias.name in UNSAFE_LOADERS:
                    found.append((node.lineno, f"from {node.module} import {alias.name}"))
    return found


def test_no_eval_exec_or_pickle_load_in_src():
    problems = [f"{path.relative_to(REPO).as_posix()}:{line}: {what}"
                for path in _src_files()
                for line, what in _unsafe_calls(ast.parse(path.read_text(encoding="utf-8")))]
    assert not problems, "model outputs are untrusted input (SPEC 1):\n" + "\n".join(problems)


def test_the_unsafe_call_checker_catches_violations():
    source = ("import pickle, builtins\nfrom pickle import loads\nx = eval('1')\nexec('y=1')\npickle.load(f)\n"
              "builtins.eval('2')\nimport ast\nast.literal_eval('3')\nmodel.eval()\n")
    found = sorted(what for _, what in _unsafe_calls(ast.parse(source)))
    assert found == ["builtins.eval", "eval(", "exec(", "from pickle import loads", "pickle.load"]


def test_no_todo_fixme_xxx_in_src():
    pattern = re.compile(r"\b(TODO|FIXME|XXX)\b")
    hits = [f"{path.relative_to(REPO).as_posix()}:{i}: {line.strip()}"
            for path in sorted(p for p in PKG.rglob("*") if p.is_file() and p.suffix in (".py", ".md", ".txt", ".yaml"))
            for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1) if pattern.search(line)]
    assert not hits, "\n".join(hits)


# ---------------------------------------------------------------- script syntax, where the tools exist
def _bash() -> str | None:
    if sys.platform != "win32":
        return shutil.which("bash")
    git = shutil.which("git")  # Git for Windows ships bash; C:\Windows\System32\bash.exe would start WSL instead
    if git is None:
        return None
    for candidate in (Path(git).parents[1] / "bin" / "bash.exe", Path(git).parents[2] / "bin" / "bash.exe"):
        if candidate.is_file():
            return str(candidate)
    return None


@pytest.mark.parametrize("rel", _files(".sh"))
def test_shell_script_syntax(rel):
    bash = _bash()
    if bash is None:
        pytest.skip("no bash here")
    result = subprocess.run([bash, "-n", rel], cwd=REPO, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr


def _bash_path(path: Path) -> str:
    """A path as bash sees it: /c/Users/... under Git for Windows (a drive colon would split PATH)."""
    posix = path.resolve().as_posix()
    if sys.platform == "win32" and re.match(r"^[A-Za-z]:/", posix):
        return f"/{posix[0].lower()}{posix[2:]}"
    return posix


SMI_HEADER = "| NVIDIA-SMI 580.95.02    Driver Version: {driver}    CUDA Version: {cuda}     |"


def _setup_functions(tmp_path: Path, commands: str, *, smi_header: str | None = None,
                     smi_query: str = "NVIDIA GeForce RTX 5070 Ti, 16303 MiB") -> subprocess.CompletedProcess:
    """Run `commands` in bash after loading scripts/setup_wsl.sh's functions (everything but its last line,
    `main "$@"`), with a fake nvidia-smi first on PATH when smi_header is given."""
    bash = _bash()
    if bash is None:
        pytest.skip("no bash here")
    body, last = (REPO / "scripts" / "setup_wsl.sh").read_text(encoding="utf-8").rstrip("\n").rsplit("\n", 1)
    assert last == 'main "$@"', "setup_wsl.sh must end with the call of main"
    lib = tmp_path / "setup_functions.sh"
    lib.write_bytes((body + "\n").encode("utf-8"))
    prefix = ""
    if smi_header is not None:
        bindir = tmp_path / "bin"
        bindir.mkdir()
        fake = bindir / "nvidia-smi"
        fake.write_bytes(("#!/bin/sh\n"
                          f'case "$1" in\n  --query-gpu=*) printf \'%s\\n\' "{smi_query}" ;;\n'
                          f"  *) printf '%s\\n' '{smi_header}' ;;\nesac\n").encode("ascii"))
        fake.chmod(0o755)
        # exit 99 when this bash does not treat the fake as a program (then the test is skipped)
        prefix = (f'PATH="{_bash_path(bindir)}:$PATH"; '
                  f'[ "$(command -v nvidia-smi)" = "{_bash_path(fake)}" ] || exit 99; ')
    result = subprocess.run([bash, "-c", f'source "{_bash_path(lib)}"; {prefix}{commands}'],
                            capture_output=True, text=True, timeout=60)
    if result.returncode == 99:
        pytest.skip("this bash cannot run the fake nvidia-smi")
    return result


def test_setup_wsl_version_comparison(tmp_path):
    result = _setup_functions(tmp_path, "version_ge 13.0 13.0 && version_ge 13.2 13.0 && version_ge 581.57 580.88 "
                                        "&& ! version_ge 12.9 13.0 && ! version_ge 576.88 580.88 && echo ok")
    assert result.returncode == 0 and result.stdout.strip().endswith("ok"), result.stderr


@pytest.mark.parametrize(
    ("cuda", "lock", "query", "ok", "expected"),
    [("13.0", "default", "NVIDIA GeForce RTX 5070 Ti, 16303 MiB", True, "GPU: NVIDIA GeForce RTX 5070 Ti"),
     ("13.2", "default", "", True, "supports CUDA <= 13.2"),  # an empty GPU query must not end the script
     ("12.9", "default", "x", False, "--cu129"),
     ("12.9", "cu129", "x", True, "needs CUDA 12.9"),
     ("12.8", "cu129", "x", False, "576.02")],
)
def test_setup_wsl_driver_check(tmp_path, cuda, lock, query, ok, expected):
    plan_c = ('LOCK_REL=requirements/gpu.cu129.lock.txt; NEED_CUDA=12.9; NEED_WINDOWS_DRIVER=576.02; '
              if lock == "cu129" else "")
    result = _setup_functions(tmp_path, f"{plan_c}IS_WSL=0; check_driver; echo DRIVER-CHECK-PASSED",
                              smi_header=SMI_HEADER.format(driver="581.57", cuda=cuda), smi_query=query)
    output = result.stdout + result.stderr
    assert ("DRIVER-CHECK-PASSED" in result.stdout) is ok, output
    assert (result.returncode == 0) is ok, output
    assert expected in output


def test_setup_wsl_driver_check_kmd_banner(tmp_path):
    """Newer drivers (616.92 under WSL2) print 'KMD Version' and 'CUDA UMD Version' in the banner."""
    header = "| NVIDIA-SMI 615.71.08    KMD Version: 616.92    CUDA UMD Version: 13.4     |"
    result = _setup_functions(tmp_path, "IS_WSL=0; check_driver; echo DRIVER-CHECK-PASSED", smi_header=header)
    output = result.stdout + result.stderr
    assert result.returncode == 0 and "DRIVER-CHECK-PASSED" in result.stdout, output
    assert "driver 616.92, supports CUDA <= 13.4" in output


def test_setup_wsl_skip_gpu_check(tmp_path):
    result = _setup_functions(tmp_path, "GPU_CHECK=0; check_driver; echo DRIVER-CHECK-PASSED")
    assert result.returncode == 0 and "DRIVER-CHECK-PASSED" in result.stdout, result.stderr
    assert "--skip-gpu-check" in result.stderr


def test_setup_wsl_runs_only_the_cpu_tests_with_the_gpu_hidden(tmp_path):
    """The gpu-marked tests start vLLM (the first start JIT-compiles for many minutes) and setup has no VRAM
    watchdog, so step 7 is `make test-cpu`; an empty CUDA_VISIBLE_DEVICES also keeps rhp.train on the CPU."""
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / "scripts" / "env.sh").write_bytes(  # a stand-in whose `python` reports how it was called
        b'python() { echo "ARGS=$*"; echo "CVD=[${CUDA_VISIBLE_DEVICES-unset}]"; }\n')
    result = _setup_functions(tmp_path, f'REPO_ROOT="{_bash_path(repo)}"; RUN_TESTS=1; run_tests')
    assert result.returncode == 0, result.stderr
    assert "ARGS=-m pytest -q -m not gpu" in result.stdout and "CVD=[]" in result.stdout
    makefile = (REPO / "Makefile").read_text(encoding="utf-8")
    assert 'CUDA_VISIBLE_DEVICES= python -m pytest -q -m "not gpu"' in makefile, "setup and `make test-cpu` must agree"


def test_setup_wsl_keeps_local_additions_to_env_sh(tmp_path):
    """Setup rewrites scripts/env.sh on every run; lines the user needs (R18's TRITON_PTXAS_BLACKWELL_PATH under
    Plan C) live in scripts/env.local.sh, which env.sh sources and setup never touches."""
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    local = repo / "scripts" / "env.local.sh"
    local.write_bytes(b"export RHP_LOCAL_CHECK=kept\n")
    result = _setup_functions(tmp_path, f'REPO_ROOT="{_bash_path(repo)}"; LOCK_REL=requirements/gpu.cu129.lock.txt; '
                                        'TORCH_BACKEND=cu129; IS_WSL=0; write_env_sh && write_env_sh && '
                                        f'source "{_bash_path(repo)}/scripts/env.sh" && echo "LOCAL=$RHP_LOCAL_CHECK"')
    assert result.returncode == 0, result.stderr
    assert "LOCAL=kept" in result.stdout
    assert local.read_bytes() == b"export RHP_LOCAL_CHECK=kept\n"
    env_sh = (repo / "scripts" / "env.sh").read_text(encoding="utf-8")
    assert re.search(r"env\.local\.sh[^\n]*\n# export TRITON_PTXAS_BLACKWELL_PATH=", env_sh), "R18 must point to env.local.sh"
    assert "scripts/env.local.sh" in make_bundle.GENERATED_PATHS, "env.local.sh is machine specific: never bundled"


@pytest.mark.parametrize(("lock", "other"), [("requirements/gpu.lock.txt", "bash scripts/setup_wsl.sh --fallback --recreate-venv"),
                                             ("requirements/gpu.fallback.lock.txt", "bash scripts/setup_wsl.sh --recreate-venv")])
def test_setup_wsl_prints_the_next_steps_and_the_other_lock(tmp_path, lock, other):
    """SPEC 8.5: setup prints the fallback-lock command; the GPU tests come after preflight-gpu."""
    result = _setup_functions(tmp_path, f"LOCK_REL={lock}; next_steps")
    assert result.returncode == 0, result.stderr
    assert other in result.stdout
    assert re.findall(r"^\s+make ([a-z-]+)", result.stdout, re.M) == ["preflight", "preflight-gpu", "test", "burn-in"]


@pytest.mark.parametrize("rel", _files(".ps1"))
def test_powershell_script_parses_in_windows_powershell(rel):
    powershell = shutil.which("powershell") if sys.platform == "win32" else None
    if powershell is None:
        pytest.skip("Windows PowerShell 5.1 is only available on Windows")
    path = str(REPO / rel).replace("'", "''")
    command = ("$t = $null; $e = $null; [void][System.Management.Automation.Language.Parser]::ParseFile("
               f"'{path}', [ref]$t, [ref]$e); $e | ForEach-Object {{ $_.ToString() }}; exit $e.Count")
    result = subprocess.run([powershell, "-NoProfile", "-NonInteractive", "-Command", command],
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr


def _host_script_functions(expression: str) -> str:
    """Define every function of scripts/windows_host_setup.ps1 (taken from its syntax tree, so the script body
    never runs), evaluate `expression` in Windows PowerShell 5.1 and return what it prints."""
    powershell = shutil.which("powershell") if sys.platform == "win32" else None
    if powershell is None:
        pytest.skip("Windows PowerShell 5.1 is only available on Windows")
    path = str(REPO / "scripts" / "windows_host_setup.ps1").replace("'", "''")
    command = ("$ErrorActionPreference = 'Stop'; $t = $null; $e = $null; "
               f"$ast = [System.Management.Automation.Language.Parser]::ParseFile('{path}', [ref]$t, [ref]$e); "
               "foreach ($f in $ast.FindAll({ param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] }, "
               "$false)) { . ([scriptblock]::Create($f.Extent.Text)) }; " + expression)
    result = subprocess.run([powershell, "-NoProfile", "-NonInteractive", "-Command", command],
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def test_host_check_tells_a_missing_wsl_from_the_old_inbox_one():
    """Without WSL, wsl.exe is a stub: --version exits 1 and --status exits 50. That is "not installed" (install
    it), not "the old in-box WSL" (update it)."""
    out = _host_script_functions("Get-WslState $true 0; Get-WslState $false 0; Get-WslState $false 50; "
                                 "Get-WslState $false 1")
    assert out.split() == ["store", "inbox", "missing", "missing"]


def test_wslconfig_recommendation_gives_the_memory_verdict_the_host_check_promises():
    """For every host size, the memory= that -Apply writes must give the preflight memory verdict that the host
    check's RAM verdict promises (memory=N GB shows up in WSL as about N - 0.4 GiB); it used to write 7-8 GB on a
    16 GB host, which preflight FAILed or WARNed about while pointing back to -Apply."""
    preflight = _load_script("preflight")
    out = _host_script_functions("foreach ($r in 8..64) { '{0} {1} {2}' -f $r, (Get-RecommendedWslMemoryGB $r), "
                                 "(Get-RamStatus $r) }")
    rows = [line.split() for line in out.splitlines() if line.strip()]
    assert len(rows) == 57
    for ram, memory, host_status in rows:
        meminfo = {"MemTotal": int((int(memory) - 0.4) * 2**20), "SwapTotal": 16 * 2**20}
        verdict = preflight.check_memory(meminfo, is_wsl=True)[0].status.value
        assert verdict == host_status, f"{ram} GB host: memory={memory}GB gives {verdict}, the host check says {host_status}"
        if int(ram) >= 12:
            assert int(ram) - int(memory) >= 6, f"{ram} GB host: Windows keeps only {int(ram) - int(memory)} GB"


# ---------------------------------------------------------------- the Makefile
def _make_targets(text: str) -> dict[str, str]:
    return {m.group(1): m.group(2) for m in re.finditer(r"^([a-z][a-z0-9_-]*):[^=\n]*?(?:## (.*))?$", text, re.M)}


# ---------------------------------------------------------------- the ops docs and the Makefile agree with the code
OPS_DOCS = ("README.md", "docs/MAIN_PC_SETUP.md", "docs/RUNBOOK.md", "docs/PREREG.md", "docs/DECISIONS.md",
            "docs/LAB_NOTEBOOK.md", "docs/BLOG_OUTLINE.md")
_LINK = re.compile(r"\[[^\]\n]*\]\(([^)\s]+)\)")
_FENCE = re.compile(r"^[ \t]*```[^\n]*\n(.*?)^[ \t]*```", re.M | re.S)
_INLINE_CODE = re.compile(r"`([^`\n]+)`")
_MAKE_CALL = re.compile(r"(?:^|[\s;&|(])make[ \t]+([^\n#|;&]*)")
_PY_CALL = re.compile(r"\bpython3?[ \t]+(?:-m[ \t]+(rhp(?:\.\w+)+)|(scripts/\w+\.py))((?:[ \t]+[^\s|;&#]+)*)")
_LONG_OPTION = re.compile(r"(?<![\w-])(--[a-z0-9][a-z0-9-]*)")
_ARGPARSE_BUILTIN = frozenset({"--help"})


def _ops_docs() -> list[Path]:
    return [REPO / rel for rel in OPS_DOCS if (REPO / rel).is_file()]


def _join_continuations(text: str) -> str:
    """Shell and make line continuations (backslash-newline and the blanks around it) become one space."""
    return re.sub(r"[ \t]*\\\n[ \t]*", " ", text)


def _code_snippets(markdown: str) -> list[str]:
    """Fenced code blocks and inline code spans of a markdown text, continuations joined."""
    blocks = [m.group(1) for m in _FENCE.finditer(markdown)]
    spans = _INLINE_CODE.findall(_FENCE.sub("", markdown))
    return [_join_continuations(s) for s in (*blocks, *spans)]


def _make_calls(snippet: str) -> list[str]:
    """Targets of every `make ...` command in a snippet: the words after `make` up to the first VAR=value,
    option or comment (`make switch beta ladder` names three)."""
    targets = []
    for match in _MAKE_CALL.finditer(snippet):
        for token in match.group(1).split():
            if not re.fullmatch(r"[a-z][a-z0-9_-]*", token):
                break
            targets.append(token)
    return targets


def _cli_options(text: str) -> list[tuple[str, str]]:
    """(source file relative to the repo, --option) for every `python -m rhp.x` / `python scripts/x.py` call."""
    found = []
    for match in _PY_CALL.finditer(text):
        module, script, rest = match.groups()
        source = f"src/{module.replace('.', '/')}.py" if module else script
        found += [(source, option) for option in _LONG_OPTION.findall(rest)]
    return found


def test_the_doc_parsers_work():
    snippet = _join_continuations('make preflight && make burn-in N=50\nmake switch beta ladder   # optional\n'
                                  'make: *** Error 75\npython -m rhp.analysis.power --endpoints e.csv \\\n  --n 5 8 | tee x\n'
                                  'python3 scripts/make_bundle.py --zip # comment --not-an-option\n')
    assert _make_calls(snippet) == ["preflight", "burn-in", "switch", "beta", "ladder"]
    assert _cli_options(snippet) == [("src/rhp/analysis/power.py", "--endpoints"), ("src/rhp/analysis/power.py", "--n"),
                                     ("scripts/make_bundle.py", "--zip")]
    md = "Run `make test`.\n\n```bash\nmake setup \\\n  SETUP_ARGS=--cu129\n```\nSee [x](docs/X.md#a) and [y](https://e.org).\n"
    assert sorted(_code_snippets(md)) == ["make setup SETUP_ARGS=--cu129\n", "make test"]
    assert _LINK.findall(md) == ["docs/X.md#a", "https://e.org"]


@pytest.mark.parametrize("doc", _ops_docs(), ids=lambda p: p.relative_to(REPO).as_posix())
def test_links_in_the_ops_docs_resolve(doc):
    broken = []
    for target in _LINK.findall(doc.read_text(encoding="utf-8")):
        if re.match(r"[a-z][a-z0-9+.-]*:", target) or target.startswith("#"):
            continue  # URLs and in-page anchors
        if not (doc.parent / target.split("#", 1)[0]).exists():
            broken.append(target)
    assert not broken, f"{doc.relative_to(REPO).as_posix()}: links to missing files {broken}"


def test_make_targets_named_in_the_ops_docs_exist():
    makefile = REPO / "Makefile"
    if not makefile.is_file():
        pytest.skip("no Makefile yet")
    defined = set(_make_targets(makefile.read_text(encoding="utf-8")))
    named: dict[str, set[str]] = {}
    for doc in _ops_docs():
        for snippet in _code_snippets(doc.read_text(encoding="utf-8")):
            for target in _make_calls(snippet):
                named.setdefault(target, set()).add(doc.relative_to(REPO).as_posix())
    assert {"preflight", "calib", "main"} <= set(named), "the parser found too few make commands in the docs"
    missing = {target: sorted(docs) for target, docs in named.items() if target not in defined}
    assert not missing, f"make targets named in the docs but not defined in the Makefile: {missing}"


def test_cli_options_in_the_makefile_and_the_ops_docs_exist():
    texts = {doc.relative_to(REPO).as_posix(): "\n".join(_code_snippets(doc.read_text(encoding="utf-8")))
             for doc in _ops_docs()}
    if (REPO / "Makefile").is_file():
        texts["Makefile"] = _join_continuations((REPO / "Makefile").read_text(encoding="utf-8"))
    problems, checked = [], 0
    for where, text in texts.items():
        for source, option in _cli_options(text):
            path = REPO / source
            if option in _ARGPARSE_BUILTIN or not path.is_file():
                continue  # argparse adds --help itself; a program that is not written yet is checked later
            checked += 1
            code = path.read_text(encoding="utf-8")
            if f'"{option}"' not in code and f"'{option}'" not in code:
                problems.append(f"{where}: {source} defines no option {option}")
    assert checked >= 10, "the parser found too few command lines"
    assert not problems, "\n".join(problems)


TRAINING_GRIDS = {"pilot-lr": "pilot_lr", "pilot-hack": "pilot_hack", "main": "main", "switch": "switch",
                  "beta": "beta", "ladder": "ladder"}


def _doc_code(rel: str) -> str:
    return "\n".join(_code_snippets((REPO / rel).read_text(encoding="utf-8")))


@pytest.mark.parametrize("rel", ["README.md", "docs/RUNBOOK.md"])
def test_every_training_grid_the_docs_run_is_evaluated(rel):
    """Gates 2a and 3a and the reports read eval/step_*.json, which `make eval-all` writes (run_grid.py evaluates
    only with --eval): a doc that runs a training grid must evaluate it too."""
    text = _doc_code(rel)
    run = {TRAINING_GRIDS[target] for target in _make_calls(text) if target in TRAINING_GRIDS}
    evaluated = set(re.findall(r"make eval-all GRID=(\w+)", text))
    assert {"pilot_lr", "pilot_hack", "main"} <= run, f"{rel}: the parser found too few grids"
    assert run <= evaluated, f"{rel}: grids run but never evaluated: {sorted(run - evaluated)}"


@pytest.mark.parametrize("rel", ["README.md", "docs/RUNBOOK.md"])
def test_the_main_report_includes_every_optional_grid_the_doc_runs(rel):
    text = _doc_code(rel)
    optional = {TRAINING_GRIDS[t] for t in _make_calls(text) if t in ("switch", "beta", "ladder")}
    reports = [line for line in text.splitlines() if re.search(r"make report GRID=main\b", line) and "--runs" in line]
    assert reports, f"{rel}: no combined report"
    for line in reports:
        assert all(f"--runs runs/{grid}" in line for grid in optional), f"{rel}: {line}"


def test_every_host_script_call_in_the_docs_starts_in_the_scripts_folder():
    """A new PowerShell window (after the reboot of MAIN_PC_SETUP 2.4, say) starts in the user's home or in
    system32, so a block that runs .\\windows_host_setup.ps1 must cd into the scripts folder first."""
    calls = 0
    for doc in _ops_docs():
        for block in (m.group(1) for m in _FENCE.finditer(doc.read_text(encoding="utf-8"))):
            lines = block.splitlines()
            for i, line in enumerate(lines):
                if ".\\windows_host_setup.ps1" in line and not line.lstrip().startswith("#"):
                    calls += 1
                    assert any(re.match(r"\s*cd\s+\S*scripts\s*$", prev) for prev in lines[:i]), f"{doc.name}: {line}"
    assert calls >= 3, "the parser found too few calls of the host script"


def test_the_docs_run_the_gpu_tests_only_after_preflight_gpu():
    """`make test` starts vLLM several times (the first start JIT-compiles FlashAttention-2): it comes after
    `make preflight-gpu`, which checks the GPU under the VRAM watchdog."""
    for doc in _ops_docs():
        for snippet in _code_snippets(doc.read_text(encoding="utf-8")):
            calls = _make_calls(snippet)
            if "test" in calls and "preflight-gpu" in calls:
                assert calls.index("preflight-gpu") < calls.index("test"), f"{doc.name}: {snippet.strip()!r}"


def test_makefile_structure():
    path = REPO / "Makefile"
    if not path.is_file():
        pytest.skip("no Makefile yet")
    text = path.read_text(encoding="utf-8")
    targets = _make_targets(text)
    phony = set(re.search(r"^\.PHONY:((?:.*\\\n)*.*)$", text, re.M).group(1).replace("\\\n", " ").split())
    assert phony == set(targets), f"phony and defined targets differ: {sorted(phony ^ set(targets))}"
    required = {"setup", "test", "preflight", "preflight-gpu", "calib", "pilot-lr", "pilot-hack", "main", "switch",
                "beta", "ladder", "eval", "report", "gsm8k", "bundle"}
    assert required <= set(targets), sorted(required - set(targets))
    assert all(targets[t] for t in targets), "every target needs a '## help' comment"
    lines = text.splitlines()
    for i, line in enumerate(lines):
        previous = lines[i - 1] if i else ""
        if line.startswith(" ") and not previous.rstrip().endswith("\\"):
            pytest.fail(f"Makefile:{i + 1}: recipe lines must start with a tab")


@pytest.mark.parametrize("target", ["help", "test", "test-cpu", "preflight", "preflight-gpu", "preflight-sleep",
                                    "burn-in", "profile",
                                    "calib", "main", "eval RUN=runs/main/gold/beta0/seed0", "eval-all", "status",
                                    "report", "gsm8k", "gsm8k-ref MODEL=Qwen/Qwen2.5-0.5B-Instruct", "handlabel",
                                    "critique-pack", "bundle"])
def test_makefile_dry_run(target, tmp_path):
    make = shutil.which("make")
    if make is None or sys.platform == "win32":
        pytest.skip("GNU make is not installed here (it is on the GPU box: build-essential)")
    result = subprocess.run([make, "-n", "-f", str(REPO / "Makefile"), *target.split(), f"LABELS={tmp_path}/labels.csv"],
                            cwd=REPO, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
