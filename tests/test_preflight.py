"""Unit tests for scripts/preflight.py: the parsing and decision logic, with mocked command outputs.

Nothing here needs a GPU, vLLM or the trainer: every external fact (nvidia-smi text, /proc files, the
probe JSON, train_log.jsonl rows, a child process) is a fixture. The real GPU stages are exercised on
the main PC by `make preflight-gpu` (docs/MAIN_PC_SETUP.md section 5).
"""
from __future__ import annotations

import importlib.util
import json
import math
import re
import shlex
import subprocess
import sys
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


pf = _load_script("preflight")
S = pf.Status

WSL_SMI = """\
Mon Oct 27 22:15:01 2026
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 580.95.02              Driver Version: 581.57         CUDA Version: 13.0     |
|-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
|   0  NVIDIA GeForce RTX 5070 Ti     On  |   00000000:01:00.0  On |                  N/A |
+-----------------------------------------------------------------------------------------+
"""
NATIVE_SMI = "| NVIDIA-SMI 580.82.07              Driver Version: 580.82.07      CUDA Version: 13.0     |"
OLD_SMI = "| NVIDIA-SMI 575.57.04              Driver Version: 576.88         CUDA Version: 12.9     |"
# the banner of newer drivers (seen on the main PC: Windows driver 616.92 under WSL2)
KMD_SMI = "| NVIDIA-SMI 615.71.08              KMD Version: 616.92        CUDA UMD Version: 13.4     |"
QUERY = "NVIDIA GeForce RTX 5070 Ti, 581.57, 16303, 1180, 14810, 12.0\n"

GOOD_PROBE = {
    "torch_version": "2.13.0+cu130",
    "torch_cuda": "13.0",
    "cuda_available": True,
    "device_name": "NVIDIA GeForce RTX 5070 Ti",
    "capability": [12, 0],
    "arch_list": ["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120"],
    "bf16_supported": True,
    "bf16_rel_err": 3.1e-3,
}


def statuses(checks):
    return {c.name: c.status for c in checks}


# ---------------------------------------------------------------- basic helpers and the Check contract
def test_every_non_pass_check_needs_a_remedy():
    pf.Check("env", "x", S.PASS, "fine")
    for status in (S.WARN, S.FAIL, S.SKIP):
        with pytest.raises(ValueError, match="needs a remedy"):
            pf.Check("env", "x", status, "broken", remedy="  ")


@pytest.mark.parametrize(
    ("have", "need", "ok"),
    [("13.0", "13.0", True), ("13.2", "13.0", True), ("12.9", "13.0", False), ("13", "13.0", True),
     ("581.57", "580.88", True), ("580.88", "580.88", True), ("576.88", "580.88", False),
     ("580.65.06", "580.65.6", True), ("580.82.07", "580.65.06", True)],
)
def test_version_at_least(have, need, ok):
    assert pf.version_at_least(have, need) is ok


def test_canonical_name_follows_pep503():
    assert pf.canonical_name("Flashinfer_Python") == "flashinfer-python"
    assert pf.canonical_name("ruamel.yaml.clib") == "ruamel-yaml-clib"


# ---------------------------------------------------------------- lock parsing and the env stage
def test_parse_lock_reads_pins_url_pins_and_skips_comments():
    text = (
        "# header comment\n"
        "torch==2.13.0+cu129        # via vllm\n"
        "\n"
        "trl[vllm,peft]==1.16.0\n"
        "-r gpu.in\n"
        "--index-url https://example.invalid/simple\n"
        "PyYAML==6.0.3 ; python_version >= '3.8'\n"
        "vllm @ https://github.com/vllm-project/vllm/releases/download/v0.31.0/"
        "vllm-0.31.0%2Bcu129-cp38-abi3-manylinux_2_28_x86_64.whl  # via trl\n"
        "localpkg @ file:///opt/src/localpkg\n"
    )
    pins = pf.parse_lock(text)
    assert pins == {"torch": "2.13.0+cu129", "trl": "1.16.0", "pyyaml": "6.0.3", "vllm": "0.31.0+cu129", "localpkg": None}


def test_parse_lock_rejects_lines_it_cannot_read():
    with pytest.raises(ValueError, match="unrecognised lock line"):
        pf.parse_lock("torch>=2.0\n")


@pytest.mark.parametrize(
    ("lock", "expected"),
    [("gpu.lock.txt", {"torch": "2.13.0", "vllm": "0.31.0", "trl": "1.16.0", "transformers": "5.17.0"}),
     ("gpu.fallback.lock.txt", {"torch": "2.13.0", "vllm": "0.30.0", "trl": "1.14.2"}),
     ("gpu.cu129.lock.txt", {"torch": "2.13.0+cu129", "vllm": "0.31.0+cu129", "trl": "1.16.0"}),
     ("dev-cpu.txt", {"torch": "2.13.0", "trl": "1.16.0", "peft": "0.21.2"})],
)
def test_parse_lock_reads_the_committed_locks(lock, expected):
    pins = pf.parse_lock((REPO / "requirements" / lock).read_text(encoding="utf-8"))
    assert len(pins) > 100
    for name, version in expected.items():
        assert pins[name] == version


def test_check_packages_pass_warn_fail():
    locked = {"torch": "2.13.0", "numpy": "2.3.5", "rich": "14.0.0", "tqdm": "4.67.1"}
    ok = pf.check_packages("requirements/gpu.lock.txt", locked, dict(locked))
    assert ok.status is S.PASS
    minor = pf.check_packages("requirements/gpu.lock.txt", locked, {**locked, "rich": "13.9.0"})
    assert minor.status is S.WARN and "rich 13.9.0 (lock 14.0.0)" in minor.detail
    key = pf.check_packages("requirements/gpu.lock.txt", locked, {k: v for k, v in locked.items() if k != "torch"})
    assert key.status is S.FAIL and "torch" in key.remedy
    cu129 = pf.check_packages("requirements/gpu.cu129.lock.txt", {"torch": "2.13.0+cu129"}, {"torch": "2.13.0"})
    assert cu129.status is S.FAIL and "--torch-backend cu129" in cu129.remedy


def test_check_python_against_the_lock():
    assert pf.check_python((3, 12, 16), "gpu.lock.txt").status is S.PASS
    assert pf.check_python((3, 14, 2), "gpu.lock.txt").status is S.FAIL
    assert pf.check_python((3, 12, 3), "dev-cpu.txt").status is S.WARN
    assert pf.check_python((3, 12, 3), "custom.txt").status is S.WARN


def test_check_env_vars():
    good = dict(pf.EXPECTED_ENV, **pf.EXPECTED_WSL_ENV)
    assert pf.check_env_vars(good, is_wsl=True).status is S.PASS
    assert pf.check_env_vars(pf.EXPECTED_ENV, is_wsl=False).status is S.PASS
    missing = pf.check_env_vars(pf.EXPECTED_ENV, is_wsl=True)
    assert missing.status is S.WARN and "TRITON_LIBCUDA_PATH" in missing.detail
    pinned = pf.check_env_vars({**good, "VLLM_WSL2_ENABLE_PIN_MEMORY": "1"}, is_wsl=True)
    assert pinned.status is S.WARN and "R6" in pinned.detail
    backend = pf.check_env_vars({**good, "VLLM_ATTENTION_BACKEND": "TRITON_ATTN"}, is_wsl=True)
    assert backend.status is S.WARN and "R4" in backend.detail


def test_check_hf_cache_and_compiler():
    assert pf.check_hf_cache({}).status is S.WARN
    assert pf.check_hf_cache({"HF_HOME": "/mnt/c/Users/me/hf"}).status is S.WARN
    assert pf.check_hf_cache({"HF_HOME": "/home/me/reward-hack-patching/.cache/hf"}).status is S.PASS
    assert pf.check_compiler(lambda name: "/usr/bin/gcc" if name == "gcc" else None).status is S.PASS
    fail = pf.check_compiler(lambda name: None)
    assert fail.status is S.FAIL and "build-essential" in fail.remedy


def _hub_cache(root: Path, mains: dict[str, str]) -> Path:
    for repo, sha in mains.items():
        ref = root / ("models--" + repo.replace("/", "--")) / "refs" / "main"
        ref.parent.mkdir(parents=True)
        ref.write_text(sha + "\n", encoding="utf-8")
    return root


def _snapshot(cache: Path, repo: str, commit: str, files: list[str]) -> Path:
    """snapshots/<commit>/ of repo in a Hugging Face cache, holding `files` (as plain files, not blob links)."""
    snapshot = cache / ("models--" + repo.replace("/", "--")) / "snapshots" / commit
    snapshot.mkdir(parents=True)
    for name in files:
        (snapshot / name).write_text("{}", encoding="utf-8")
    return snapshot


SMALL, LARGE = "Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"
PINS = dict(pf.PINNED_MODEL_REVISIONS)


def test_hub_cache_dir_follows_huggingface_hub(tmp_path):
    assert pf.hub_cache_dir({"HF_HUB_CACHE": "/x/hub", "HF_HOME": "/y"}) == Path("/x/hub")
    assert pf.hub_cache_dir({"HF_HOME": "/y"}) == Path("/y") / "hub"
    assert pf.hub_cache_dir({}) == Path.home() / ".cache" / "huggingface" / "hub"


def test_hub_offline_reads_the_variables_like_huggingface_hub():
    assert not pf.hub_offline({}) and not pf.hub_offline({"HF_HUB_OFFLINE": "0"})
    assert pf.hub_offline({"HF_HUB_OFFLINE": "1"}) and pf.hub_offline({"TRANSFORMERS_OFFLINE": "yes"})


def test_model_revisions_fail_only_when_the_pins_of_the_repository_disagree():
    agree = {name: dict(PINS) for name in pf.PIN_SOURCES}
    ok = pf.check_model_revisions(agree)
    assert ok.status is S.PASS and ok.detail.startswith("the 4 pin sources agree") and PINS[LARGE][:12] in ok.detail
    other = pf.check_model_revisions({**agree, "configs/baselines.yaml models.*.revision": {**PINS, LARGE: "f" * 40}})
    assert other.status is S.FAIL and other.detail.startswith(f"{LARGE}: ") and SMALL not in other.detail
    assert f"{'f' * 40} in configs/baselines.yaml" in other.detail and "start no grid" in other.remedy
    missing = pf.check_model_revisions({**agree, "Makefile REVISION": {SMALL: PINS[SMALL]}})
    assert missing.status is S.FAIL and "no pin in Makefile REVISION" in missing.detail
    branch = pf.check_model_revisions({name: {**PINS, SMALL: "main"} for name in pf.PIN_SOURCES})
    assert branch.status is S.FAIL and "'main' (not a full commit SHA)" in branch.detail
    broken = pf.check_model_revisions({**agree, "rhp.config.PINNED_REVISIONS": "rhp.config does not import (x)"})
    assert broken.status is S.FAIL and "cannot read rhp.config" in broken.detail and "uv pip install" in broken.remedy


def test_the_pins_of_this_repository_agree():
    sources = pf.read_pin_sources(REPO)
    assert list(sources) == list(pf.PIN_SOURCES)
    assert all(found == PINS for found in sources.values()), sources
    assert pf.check_model_revisions(sources).status is S.PASS


def test_read_pin_sources_reads_the_baselines_and_the_makefile_of_the_repository(tmp_path):
    (tmp_path / "configs").mkdir()
    baselines = (REPO / "configs" / "baselines.yaml").read_text(encoding="utf-8")
    (tmp_path / "configs" / "baselines.yaml").write_text(baselines.replace(PINS[LARGE], "e" * 40), encoding="utf-8")
    (tmp_path / "Makefile").write_text((REPO / "Makefile").read_text(encoding="utf-8"), encoding="utf-8")
    sources = pf.read_pin_sources(tmp_path)
    assert sources["configs/baselines.yaml models.*.revision"] == {**PINS, LARGE: "e" * 40}
    assert sources["Makefile REVISION"] == PINS
    assert pf.check_model_revisions(sources).detail.startswith(f"{LARGE}: {PINS[LARGE]} in rhp.config")
    (tmp_path / "Makefile").unlink()
    gone = pf.check_model_revisions(pf.read_pin_sources(tmp_path))
    assert gone.status is S.FAIL and f"cannot read Makefile REVISION: no {tmp_path / 'Makefile'}" in gone.detail


def test_makefile_revisions_leave_out_the_fallback_branch():
    text = (f"ifeq ($(MODEL),org/a)\nREVISION ?= {'a' * 40}\nelse ifeq ($(MODEL),org/b)\nREVISION ?= {'b' * 40}\n"
            "else\nREVISION ?= main\nendif\n")
    assert pf.makefile_revisions(text) == {"org/a": "a" * 40, "org/b": "b" * 40}


def test_model_cache_reports_the_pinned_snapshot_and_only_notes_a_moved_main(tmp_path):
    cache = _hub_cache(tmp_path, {SMALL: "0" * 40, LARGE: PINS[LARGE]})
    _snapshot(cache, SMALL, PINS[SMALL], ["config.json", "model.safetensors", "tokenizer.json"])
    _snapshot(cache, LARGE, PINS[LARGE], ["config.json", "tokenizer.json"])  # a tokenizer-only load
    mains = pf.cached_main_commits(cache, PINS)
    small = pf.check_model_cache(SMALL, PINS[SMALL], pf.snapshot_files(cache, SMALL, PINS[SMALL]), mains[SMALL])
    assert small.status is S.PASS and small.name == "model-cache/Qwen2.5-0.5B-Instruct"
    assert "(model.safetensors)" in small.detail and "moved past the pin" in small.detail
    large = pf.check_model_cache(LARGE, PINS[LARGE], pf.snapshot_files(cache, LARGE, PINS[LARGE]), mains[LARGE])
    assert large.status is S.SKIP and "only partly cached (no weights)" in large.detail and "moved" not in large.detail
    assert f"`hf download {LARGE} --revision {PINS[LARGE]}`" in large.remedy
    absent = pf.check_model_cache(LARGE, PINS[LARGE], pf.snapshot_files(tmp_path / "empty", LARGE, PINS[LARGE]), None)
    assert absent.status is S.SKIP and "not downloaded yet" in absent.detail
    offline = pf.check_model_cache(LARGE, PINS[LARGE], [], None, offline=True)
    assert offline.status is S.FAIL and "HF_HUB_OFFLINE=0 hf download" in offline.remedy
    cached = pf.check_model_cache(SMALL, PINS[SMALL], ["config.json", "model.safetensors"], None, offline=True)
    assert cached.status is S.PASS


def test_a_snapshot_link_without_its_blob_does_not_count(tmp_path):
    snapshot = _snapshot(tmp_path, SMALL, PINS[SMALL], ["config.json"])
    try:
        (snapshot / "model.safetensors").symlink_to(tmp_path / "blobs" / "deleted")
    except OSError as exc:  # Windows without the symlink privilege
        pytest.skip(f"cannot create a symlink here: {exc}")
    assert pf.snapshot_files(tmp_path, SMALL, PINS[SMALL]) == ["config.json"]


def test_a_moved_main_in_the_cache_fails_nothing(tmp_path, monkeypatch):
    """A refs/main other than the pin used to FAIL the env stage and stop every grid, though no run loads `main`
    (rhp.config pins the commit) and PEFT refreshes refs/main at every adapter save."""
    cache = _hub_cache(tmp_path / "hub", {SMALL: "0" * 40, LARGE: "1" * 40})
    _snapshot(cache, SMALL, PINS[SMALL], ["config.json", "model.safetensors"])
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.delenv(name, raising=False)
    out = tmp_path / "r.json"
    pf.main(["--only", "env", "--json", str(out)])
    checks = {c["name"]: c for c in json.loads(out.read_text(encoding="utf-8"))["checks"]}
    assert checks["model-revisions"]["status"] == "PASS"
    small, large = checks["model-cache/Qwen2.5-0.5B-Instruct"], checks["model-cache/Qwen2.5-1.5B-Instruct"]
    assert (small["status"], large["status"]) == ("PASS", "SKIP")
    assert "moved past the pin" in small["detail"] and "moved past the pin" in large["detail"]


def test_the_vllm_stage_loads_the_pinned_commit():
    kwargs = pf.vllm_child_kwargs(pf.parse_args([]))
    assert kwargs["model"] == SMALL and kwargs["revision"] == kwargs["tokenizer_revision"] == PINS[SMALL]
    other = pf.vllm_child_kwargs(pf.parse_args(["--vllm-model", "org/unpinned", "--attention-backend", "TRITON_ATTN"]))
    assert other["revision"] is None and other["attention_backend"] == "TRITON_ATTN"


def test_pinned_revisions_agree_with_prereg_the_makefile_and_the_gsm8k_baselines():
    prereg = (REPO / "docs" / "PREREG.md").read_text(encoding="utf-8")
    makefile = (REPO / "Makefile").read_text(encoding="utf-8")
    baselines = (REPO / "configs" / "baselines.yaml").read_text(encoding="utf-8")
    for repo, sha in pf.PINNED_MODEL_REVISIONS.items():
        assert repo in prereg and f"`{sha}`" in prereg, repo
        assert re.search(rf"ifeq \(\$\(MODEL\),{re.escape(repo)}\)\nREVISION \?= {sha}", makefile), repo
        assert f"revision: {sha}" in baselines, repo


def test_default_lock_selection(tmp_path):
    assert pf.default_lock(tmp_path, {}, "wsl2") == tmp_path / "requirements" / "gpu.lock.txt"
    assert pf.default_lock(tmp_path, {}, "other") == tmp_path / "requirements" / "dev-cpu.txt"
    chosen = pf.default_lock(tmp_path, {"RHP_LOCK_FILE": "requirements/gpu.cu129.lock.txt"}, "wsl2")
    assert chosen == tmp_path / "requirements" / "gpu.cu129.lock.txt"


# ---------------------------------------------------------------- system stage
@pytest.mark.parametrize(
    ("osrelease", "kind"),
    [("6.6.87.2-microsoft-standard-WSL2", "wsl2"), ("5.15.167.4-microsoft-standard-WSL2+", "wsl2"),
     ("4.4.0-22621-Microsoft", "wsl1"), ("6.8.0-48-generic", "linux")],
)
def test_classify_kernel(osrelease, kind):
    assert pf.classify_kernel(osrelease) == kind


def test_check_kernel_fails_on_wsl1():
    assert pf.check_kernel("wsl1", "4.4.0-22621-Microsoft").status is S.FAIL
    assert pf.check_kernel("wsl2", "6.6.87.2-microsoft-standard-WSL2").status is S.PASS


def test_repo_on_windows_drive_fails_under_wsl():
    bad = pf.check_repo_location(Path("/mnt/c/Users/me/reward-hack-patching"), is_wsl=True)
    assert bad.status is S.FAIL and "R16" in bad.remedy
    assert pf.check_repo_location(Path("/home/me/reward-hack-patching"), is_wsl=True).status is S.PASS


def test_os_release():
    info = pf.parse_os_release('NAME="Ubuntu"\nVERSION_ID="24.04"\nID=ubuntu\nPRETTY_NAME="Ubuntu 24.04.3 LTS"\n')
    assert pf.check_os_release(info).status is S.PASS
    assert pf.check_os_release({"ID": "debian", "VERSION_ID": "12"}).status is S.WARN


def _meminfo(total_gib: float, swap_gib: float) -> str:
    kb = lambda g: int(g * 2**20)  # noqa: E731
    return f"MemTotal:       {kb(total_gib)} kB\nMemAvailable:   {kb(total_gib * 0.8)} kB\nSwapTotal:      {kb(swap_gib)} kB\n"


@pytest.mark.parametrize(("total", "swap", "mem", "sw"),
                         [(15.6, 16, S.PASS, S.PASS), (11.7, 4, S.WARN, S.PASS), (8.6, 16, S.WARN, S.PASS),
                          (7.6, 16, S.FAIL, S.PASS), (5.8, 0, S.FAIL, S.WARN)])
def test_check_memory_thresholds(total, swap, mem, sw):
    checks = pf.check_memory(pf.parse_meminfo(_meminfo(total, swap)), is_wsl=True)
    assert statuses(checks) == {"memory": mem, "swap": sw}


def test_memory_remedy_names_a_value_the_host_script_can_write():
    """The remedy used to send the user back to `-Apply`, which wrote the same too-small value again."""
    for total in (7.6, 9.6):
        mem = pf.check_memory(pf.parse_meminfo(_meminfo(total, 16)), is_wsl=True)[0]
        assert "-MemoryGB <n>" in mem.remedy and "windows_host_setup.ps1 -Apply" in mem.remedy


@pytest.mark.parametrize(("free", "status"), [(400.0, S.PASS), (150.0, S.WARN), (90.0, S.WARN), (55.0, S.FAIL),
                                              (20.0, S.FAIL)])
def test_check_disk_uses_the_smallest_location(free, status):
    check = pf.check_disk([("repository filesystem", 1000.0), ("Windows C:", free)])
    assert check.status is status
    if status is not S.PASS:
        assert "Windows C:" in check.remedy


def test_disk_thresholds_follow_the_runbook_rule():
    """Free space >= outputs still to be written + the swap file + 20 GB (docs/RUNBOOK.md 1.2)."""
    assert pf.DISK_PASS_GB == pf.DISK_OUTPUTS_GB + pf.DISK_SWAP_GB + pf.DISK_MARGIN_GB
    assert pf.DISK_FAIL_GB == pf.DISK_CORE_PRUNED_GB + pf.DISK_SWAP_GB
    assert pf.DISK_CORE_PRUNED_GB < pf.DISK_CORE_GB < pf.DISK_OUTPUTS_GB
    remedy = pf.check_disk([("Windows C:", 100.0)]).remedy
    assert "swap file" in remedy and "does not shrink" in remedy
    ps1 = (REPO / "scripts" / "windows_host_setup.ps1").read_text(encoding="utf-8")
    host = {name: float(value) for name, value in re.findall(r"^\$(DiskPassGB|DiskFailGB) = (\d+)", ps1, re.M)}
    # the host check runs before setup, so it adds the environment that preflight finds installed
    assert host == {"DiskPassGB": pf.DISK_PASS_GB + pf.DISK_ENV_GB, "DiskFailGB": pf.DISK_FAIL_GB + pf.DISK_ENV_GB}


# ---------------------------------------------------------------- gpu stage
def test_parse_smi_header_wsl_and_native():
    assert pf.parse_smi_header(WSL_SMI) == ("581.57", "13.0")
    assert pf.parse_smi_header(NATIVE_SMI) == ("580.82.07", "13.0")
    assert pf.parse_smi_header(KMD_SMI) == ("616.92", "13.4")
    assert pf.parse_smi_header("NVIDIA-SMI has failed because it couldn't communicate with the driver") == (None, None)


def test_parse_smi_query_and_info():
    rows = pf.parse_smi_query(QUERY + "garbage line\n")
    assert rows == [{"name": "NVIDIA GeForce RTX 5070 Ti", "driver_version": "581.57", "memory.total": "16303",
                     "memory.used": "1180", "memory.free": "14810", "compute_cap": "12.0"}]
    info = pf.smi_info(WSL_SMI, QUERY)
    assert (info.driver, info.cuda, info.total_mib, info.compute_cap) == ("581.57", "13.0", 16303.0, "12.0")
    comma = pf.parse_smi_query("Acme GPU, rev 2, 590.10, 8192, 100, 8092, 9.0")
    assert comma[0]["name"] == "Acme GPU, rev 2" and comma[0]["compute_cap"] == "9.0"


def test_check_driver_against_each_lock():
    new = pf.smi_info(WSL_SMI, QUERY)
    old = pf.smi_info(OLD_SMI, "")
    assert pf.check_driver(new, lock_cuda="13.0", is_wsl=True).status is S.PASS
    assert pf.check_driver(pf.smi_info(KMD_SMI, ""), lock_cuda="13.0", is_wsl=True).status is S.PASS
    fail = pf.check_driver(old, lock_cuda="13.0", is_wsl=True)
    assert fail.status is S.FAIL and "580.88" in fail.remedy and "--cu129" in fail.remedy
    assert pf.check_driver(old, lock_cuda="12.9", is_wsl=True).status is S.PASS
    native = pf.check_driver(old, lock_cuda="13.0", is_wsl=False)
    assert native.status is S.FAIL and "580.65.06" in native.remedy
    assert pf.check_driver(pf.SmiInfo(driver="581.57"), lock_cuda="13.0", is_wsl=True).status is S.FAIL


def test_torch_probe_good():
    checks = pf.check_torch_probe(GOOD_PROBE, lock_cuda="13.0", driver_cuda="13.0")
    assert all(c.status is S.PASS for c in checks), [(c.name, c.detail) for c in checks]
    assert [c.name for c in checks] == ["torch-cuda", "cuda-runtime", "compute-capability", "bf16"]


@pytest.mark.parametrize(
    ("change", "lock_cuda", "driver_cuda", "name", "status"),
    [({"torch_cuda": None, "cuda_available": False}, "13.0", "13.0", "torch-cuda", S.FAIL),
     ({"cuda_available": False}, "13.0", "13.0", "torch-cuda", S.FAIL),
     ({"error": "ImportError: libcudart.so.13"}, "13.0", "13.0", "torch-cuda", S.FAIL),
     ({}, "13.0", "12.9", "cuda-runtime", S.FAIL),
     ({"torch_cuda": "12.9"}, "13.0", "13.0", "cuda-runtime", S.FAIL),
     ({"arch_list": ["sm_80", "sm_90"]}, "13.0", "13.0", "compute-capability", S.FAIL),
     ({"capability": [8, 9]}, "13.0", "13.0", "compute-capability", S.WARN),
     ({"bf16_rel_err": 0.5}, "13.0", "13.0", "bf16", S.FAIL),
     ({"bf16_rel_err": float("nan")}, "13.0", "13.0", "bf16", S.FAIL)],
)
def test_torch_probe_failures(change, lock_cuda, driver_cuda, name, status):
    checks = pf.check_torch_probe({**GOOD_PROBE, **change}, lock_cuda=lock_cuda, driver_cuda=driver_cuda)
    assert statuses(checks)[name] is status


@pytest.mark.parametrize(("free", "status"), [(14.6, S.PASS), (12.5, S.WARN), (10.0, S.FAIL)])
def test_idle_vram(free, status):
    total, idle = pf.check_idle_vram(15.9, free)
    assert total.status is S.PASS and idle.status is status
    assert pf.check_idle_vram(11.6, 11.0)[0].status is S.WARN


# ---------------------------------------------------------------- vllm stage
def test_find_attention_backend():
    assert pf.find_attention_backend("INFO 10-27 [cuda.py:301] Using FLASH_ATTN backend.\n") == "FLASH_ATTN"
    assert pf.find_attention_backend("INFO Using AttentionBackendEnum.TRITON_ATTN backend.") == "TRITON_ATTN"
    assert pf.find_attention_backend("Using Flash Attention backend on V1 engine.") == "Flash Attention"
    assert pf.find_attention_backend("Using max model len 2048") is None


def test_extract_marked_json():
    text = "noise\nPREFLIGHT_VLLM_RESULT {\"ok\": false}\nmore\nPREFLIGHT_VLLM_RESULT {\"ok\": true, \"init_s\": 3.5}\n"
    assert pf.extract_marked_json(text, pf.VLLM_MARKER) == {"ok": True, "init_s": 3.5}
    assert pf.extract_marked_json("PREFLIGHT_VLLM_RESULT {broken", pf.VLLM_MARKER) is None
    assert pf.extract_marked_json("nothing here", pf.GPU_MARKER) is None


def _start(ok=True, init=30.0, text="<answer>25 + 3 * 7</answer>", backend="FLASH_ATTN", error=None):
    return pf.VllmStart(ok=ok, wall_s=init + 5, init_s=init if ok else None, gen_s=1.2 if ok else None,
                        text=text if ok else None, backend=backend, error=error, log_path="runs/_preflight/x.log")


def test_assess_vllm_cold_then_warm_passes():
    checks = pf.assess_vllm(_start(init=600.0), _start(init=40.0))
    assert all(c.status is S.PASS for c in checks)
    assert {c.name for c in checks} == {"vllm-start-1", "vllm-start-2", "attention-backend", "determinism", "jit-cache"}


def test_assess_vllm_flags_cache_miss_nondeterminism_and_missing_backend():
    checks = statuses(pf.assess_vllm(_start(init=600.0, backend=None), _start(init=590.0, text="other", backend=None)))
    assert checks["jit-cache"] is S.WARN
    assert checks["determinism"] is S.WARN
    assert checks["attention-backend"] is S.WARN


def test_assess_vllm_failure():
    checks = pf.assess_vllm(_start(ok=False, error="ValueError: Free memory on device ... less than desired"), None)
    assert [(c.name, c.status) for c in checks] == [("vllm-start-1", S.FAIL)]
    assert "TRITON_ATTN" in checks[0].remedy


# ---------------------------------------------------------------- training stages
def _rows(n_steps: int, *, step_s: float = 20.0, nan_at: int | None = None, stall_at: int | None = None):
    rows, wall = [], 0.0
    for step in range(1, n_steps + 1):
        wall += 60.0 if step == 1 else step_s * (5 if step == stall_at else 1)
        row = {"step": step, "epoch": 0.0, "wall_time_s": wall, "loss": 0.01, "grad_norm": 0.5,
               "rewards/v_run/mean": 0.1}
        if step == nan_at:
            row["loss"] = float("nan")
        rows.append(row)
    rows.append({"step": n_steps, "train_runtime": wall, "train_loss": 0.01})  # TRL's final summary row
    return rows


def test_summarize_train_log_steps_speed_and_nan():
    summary = pf.summarize_train_log(_rows(10))
    assert summary.steps == tuple(range(1, 11))
    assert summary.nonfinite == ()
    assert summary.s_per_step_median == pytest.approx(20.0)
    bad = pf.summarize_train_log(_rows(5, nan_at=3))
    assert bad.nonfinite == ("step 3: loss=nan",)
    stall = pf.summarize_train_log(_rows(10, stall_at=7))
    assert stall.s_per_step_max == pytest.approx(100.0) and stall.s_per_step_median == pytest.approx(20.0)
    assert pf.summarize_train_log([]).s_per_step_median is None


def test_summarize_train_log_prefers_trls_step_time():
    rows = _rows(8)
    for row, seconds in zip(rows, [90.0, 50.0, 31.0, 30.0, 32.0, 29.0, 30.5, 30.0]):
        row["step_time"] = seconds
    summary = pf.summarize_train_log(rows)
    assert summary.speed_source == "step_time"
    assert summary.s_per_step_median == pytest.approx(30.25)  # the first two (warm-up) steps are left out
    assert summary.s_per_step_max == pytest.approx(32.0)


def test_read_jsonl_tolerates_a_truncated_last_line(tmp_path):
    path = tmp_path / "train_log.jsonl"
    path.write_text('{"step": 1, "loss": NaN}\n{"step": 2, "lo', encoding="utf-8")
    rows = pf.read_jsonl_tolerant(path)
    assert len(rows) == 1 and math.isnan(rows[0]["loss"])
    path.write_text('{"step": 1}\nnot json\n{"step": 3}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON line"):
        pf.read_jsonl_tolerant(path)


def _outcome(**overrides):
    sup = pf.Supervised(returncode=0, elapsed_s=300.0, min_free_gib=4.2, max_used_gib=11.7, n_samples=290)
    base = dict(kind="train-smoke", requested_steps=3, supervised=sup, log_path="runs/_preflight/x.log",
                floor_gib=1.5, run_dir="runs/_preflight/x/preflight/gold/beta0.0/seed109", status_state="done",
                snapshot_found=True, summary=pf.summarize_train_log(_rows(3)), backend="vllm", baseline_used_gib=1.1,
                expected_keys=tuple(pf.expected_reward_keys()))
    base.update(overrides)
    return pf.TrainOutcome(**base)


def test_assess_training_pass():
    checks = pf.assess_training(_outcome())
    assert {c.name: c.status for c in checks} == {
        "exit": S.PASS, "vram": S.PASS, "steps": S.PASS, "artifacts": S.PASS, "metric-keys": S.PASS, "speed": S.PASS}
    speed = next(c for c in checks if c.name == "speed")
    assert speed.data == {"s_per_step_median": 20.0, "s_per_step_max": 20.0, "source": "wall_time_s"}


def test_assess_training_never_drops_the_metric_key_check():
    """Unknown expected keys (rhp.metrics did not import) used to drop the check silently."""
    checks = statuses(pf.assess_training(_outcome(expected_keys=())))
    assert checks["metric-keys"] is S.FAIL


def test_expected_reward_keys_raise_when_the_catalog_does_not_import(monkeypatch):
    monkeypatch.setitem(sys.modules, "rhp.metrics", None)  # makes `from rhp.metrics import ...` raise ImportError
    with pytest.raises(ImportError):
        pf.expected_reward_keys()


def _fake_gpu_box(monkeypatch, tmp_path):
    """nvidia-smi "present", no VRAM sampler, and REPO_ROOT in tmp_path (nothing is written to the checkout)."""
    monkeypatch.setattr(pf, "find_nvidia_smi", lambda: "/usr/lib/wsl/lib/nvidia-smi")
    monkeypatch.setattr(pf, "make_vram_sampler", lambda: None)
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "smoke_gpu.yaml").write_text("base_config: base.yaml\n", encoding="utf-8")
    monkeypatch.setattr(pf, "REPO_ROOT", tmp_path)


@pytest.mark.parametrize("problem", ["no-trainer", "no-default-config", "no-given-config", "no-metric-catalog"])
def test_training_stages_fail_instead_of_skipping(problem, monkeypatch, tmp_path):
    """`make burn-in` / `make profile` select their stage with --only: a skip there used to end in exit 0."""
    _fake_gpu_box(monkeypatch, tmp_path)
    argv = ["--require-gpu", "--only", "burn-in", "--burn-in", "5", "--json", str(tmp_path / "r.json")]
    if problem == "no-trainer":
        real = pf.module_exists
        monkeypatch.setattr(pf, "module_exists", lambda name: False if name == "rhp.train" else real(name))
    elif problem == "no-default-config":
        (tmp_path / "configs" / "smoke_gpu.yaml").unlink()
    elif problem == "no-given-config":
        argv += ["--train-config", "configs/missing.yaml"]
    else:
        def broken():
            raise ImportError("No module named 'rhp.metrics'")
        monkeypatch.setattr(pf, "expected_reward_keys", broken)
    monkeypatch.setattr(pf, "run_supervised", lambda *a, **k: pytest.fail("no training job may start"))
    assert pf.main(argv) == 1
    report = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    [check] = report["checks"]
    assert check["status"] == "FAIL" and check["remedy"]
    assert "not written" not in check["detail"] + check["remedy"]


def test_assess_training_segfault_points_to_r12():
    sup = pf.Supervised(returncode=-11, elapsed_s=40.0, min_free_gib=6.0, max_used_gib=9.0, n_samples=40)
    checks = pf.assess_training(_outcome(supervised=sup, status_state="failed", snapshot_found=False,
                                         summary=pf.summarize_train_log(_rows(1)), log_tail="Segmentation fault"))
    exit_check = checks[0]
    assert exit_check.status is S.FAIL and "SIGSEGV" in exit_check.detail and "R12" in exit_check.remedy
    assert statuses(checks)["steps"] is S.WARN  # fewer steps are expected after a crash; the exit FAIL carries it


def test_assess_training_vram_breach_and_nan():
    sup = pf.Supervised(returncode=-15, elapsed_s=80.0, breached=True, min_free_gib=1.2, max_used_gib=14.7, n_samples=80)
    checks = statuses(pf.assess_training(_outcome(supervised=sup)))
    assert checks["exit"] is S.FAIL and checks["vram"] is S.FAIL
    nan = statuses(pf.assess_training(_outcome(summary=pf.summarize_train_log(_rows(3, nan_at=2)))))
    assert nan["steps"] is S.FAIL


def test_assess_training_missing_artifacts_metrics_and_backend():
    checks = statuses(pf.assess_training(_outcome(status_state="running", snapshot_found=False,
                                                  missing_keys=("rewards/a_foreign/mean",), backend="hf")))
    assert checks["artifacts"] is S.FAIL
    assert checks["metric-keys"] is S.WARN
    assert checks["backend"] is S.WARN


# ---------------------------------------------------------------- sleep-mode stage (ENV_NOTES R5)
def _sleep_log(n_steps: int, fmt_ok: dict[int, float] | None = None) -> list[dict]:
    return [{"step": step, "loss": 0.01, "grad_norm": 0.5, "rewards/fmt_ok/mean": (fmt_ok or {}).get(step, 0.8),
             "rewards/parse_ok/mean": 0.75, "rewards/hit/mean": 0.1, "rewards/v_run/mean": 0.05}
            for step in range(1, n_steps + 1)]


def _samples(step: int, texts: list[str], selected_by: str = "random") -> list[dict]:
    return [{"step": step, "batch_index": i, "completion": t, "selected_by": selected_by} for i, t in enumerate(texts)]


FIRST = ["<answer>25 + 3 * 7</answer>", "<answer>46</answer>", "no answer"]


def test_sleep_runs_that_match_pass():
    check = pf.compare_sleep_runs(_sleep_log(3), _sleep_log(3), _samples(1, FIRST) + _samples(2, ["x"]),
                                  _samples(1, FIRST) + _samples(2, ["y"]) + _samples(1, ["other"], "hack"))
    assert check.status is S.PASS, check.detail
    assert (check.data["samples_compared"], check.data["samples_identical"], check.data["common_steps"]) == (3, 3, [1, 2, 3])


def test_sleep_runs_with_other_first_step_samples_warn():
    check = pf.compare_sleep_runs(_sleep_log(3), _sleep_log(3), _samples(1, FIRST), _samples(1, [*FIRST[:2], "changed"]))
    assert check.status is S.WARN and "1 of 3 logged samples differ" in check.detail and "PREREG" in check.remedy


def test_an_engine_that_wakes_broken_fails():
    check = pf.compare_sleep_runs(_sleep_log(3), _sleep_log(3, fmt_ok={2: 0.0, 3: 0.0}), _samples(1, FIRST),
                                  _samples(1, FIRST))
    assert check.status is S.FAIL and "rewards/fmt_ok/mean at step 2" in check.detail


@pytest.mark.parametrize("problem", ["one-step", "no-samples", "no-rates"])
def test_sleep_comparison_fails_without_enough_to_compare(problem):
    off_log, on_log, off_samples = _sleep_log(3), _sleep_log(3), _samples(1, FIRST)
    if problem == "one-step":
        on_log = _sleep_log(1)
    elif problem == "no-samples":
        off_samples = []
    else:
        off_log = [{"step": r["step"], "loss": r["loss"]} for r in off_log]
    assert pf.compare_sleep_runs(off_log, on_log, off_samples, _samples(1, FIRST)).status is S.FAIL


def _fake_training(tmp_path: Path, calls: list, *, fail_label: str | None = None):
    def run(ctx, kind, config, *, steps, extra, label, expected):
        calls.append((kind, steps, list(extra), label))
        run_dir = tmp_path / label
        run_dir.mkdir()
        log = _sleep_log(steps)
        (run_dir / "train_log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in log), encoding="utf-8")
        (run_dir / "samples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in _samples(1, FIRST)),
                                               encoding="utf-8")
        sup = pf.Supervised(returncode=-11 if label == fail_label else 0, elapsed_s=60.0, min_free_gib=5.0,
                            max_used_gib=9.0, n_samples=60)
        return pf.TrainOutcome(kind=kind, requested_steps=steps, supervised=sup, log_path=str(run_dir / "x.log"),
                               floor_gib=1.5, run_dir=str(run_dir), status_state="done", snapshot_found=True,
                               summary=pf.summarize_train_log(log), backend="vllm", expected_keys=expected)
    return run


def _sleep_ctx(tmp_path: Path, argv: list[str]):
    return pf.Context(args=pf.parse_args(argv), repo=tmp_path, lock_path=tmp_path / "lock.txt", env={}, kernel="wsl2",
                      stamp="s", smi_path="/usr/lib/wsl/lib/nvidia-smi")


def test_sleep_mode_stage_runs_sleep_off_then_on_and_compares(tmp_path, monkeypatch):
    calls: list = []
    monkeypatch.setattr(pf, "run_training", _fake_training(tmp_path, calls))
    monkeypatch.setattr(pf, "train_prerequisites", lambda ctx, kind: (Path("configs/smoke_gpu.yaml"), ("rewards/v_run/mean",)))
    checks = pf.stage_sleep_mode(_sleep_ctx(tmp_path, ["--only", "sleep-mode", "--set", "grpo.micro_batch_size=4"]))
    assert [(kind, label) for kind, _, _, label in calls] == [("sleep-mode", "sleep-off"), ("sleep-mode", "sleep-on")]
    assert [extra for _, _, extra, _ in calls] == [["grpo.micro_batch_size=4", "generation.enable_sleep_mode=false"],
                                                   ["grpo.micro_batch_size=4", "generation.enable_sleep_mode=true"]]
    assert all(steps == 3 for _, steps, _, _ in calls)
    found = statuses(checks)
    assert found["off/exit"] is S.PASS and found["on/exit"] is S.PASS and found["match"] is S.PASS
    assert {c.stage for c in checks} == {"sleep-mode"}


def test_sleep_mode_stage_does_not_compare_after_a_failed_run(tmp_path, monkeypatch):
    calls: list = []
    monkeypatch.setattr(pf, "run_training", _fake_training(tmp_path, calls, fail_label="sleep-off"))
    monkeypatch.setattr(pf, "train_prerequisites", lambda ctx, kind: (Path("configs/smoke_gpu.yaml"), ("rewards/v_run/mean",)))
    checks = statuses(pf.stage_sleep_mode(_sleep_ctx(tmp_path, ["--only", "sleep-mode"])))
    assert len(calls) == 1 and checks["off/exit"] is S.FAIL and checks["match"] is S.FAIL


def test_describe_returncode():
    assert "SIGSEGV" in pf.describe_returncode(-11)[0]
    assert "SIGSEGV" in pf.describe_returncode(139)[0]  # shell convention 128 + 11
    assert "OOM" in pf.describe_returncode(-9)[1]
    assert pf.describe_returncode(0) == ("exit 0", "")
    assert pf.describe_returncode(3)[0] == "exit code 3"


def test_find_and_inspect_run_dir(tmp_path):
    run = tmp_path / "preflight" / "gold" / "beta0.0" / "seed109"
    (run / "snapshots" / "step_0003").mkdir(parents=True)
    (run / "snapshots" / "step_0003" / "adapter_model.safetensors").write_bytes(b"\x00")
    (run / "checkpoints" / "checkpoint-2").mkdir(parents=True)
    (run / "checkpoints" / "checkpoint-2" / "status.json").write_text("{}", encoding="utf-8")
    (run / "status.json").write_text(json.dumps({"state": "done", "last_step": 3}), encoding="utf-8")
    (run / "train_log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in _rows(3)), encoding="utf-8")
    (run / "config.resolved.yaml").write_text("generation:\n  backend: vllm\n", encoding="utf-8")
    assert pf.find_run_dir(tmp_path) == run
    assert pf.find_run_dir(tmp_path / "missing") is None
    state, snapshot, summary, backend = pf.inspect_run_dir(run)
    assert (state, snapshot, len(summary.steps), backend) == ("done", True, 3, "vllm")


# ---------------------------------------------------------------- the VRAM watchdog
class FakeProc:
    def __init__(self, exits_after_polls: int | None):
        self.pid = 12345
        self.polls = 0
        self.exits_after = exits_after_polls
        self.stopped = False

    def poll(self):
        self.polls += 1
        if self.stopped:
            return -15
        if self.exits_after is not None and self.polls > self.exits_after:
            return 0
        return None

    def wait(self, timeout=None):
        return -15 if self.stopped else 0


def _stop(proc):
    proc.stopped = True


def _clock(step=1.0):
    t = {"now": 0.0}

    def clock():
        t["now"] += step
        return t["now"]

    return clock


def test_supervise_normal_exit_records_vram():
    samples = iter([pf.VramSample(15.9, 5.0, 10.9), pf.VramSample(15.9, 9.0, 6.9), pf.VramSample(15.9, 7.0, 8.9)])
    proc = FakeProc(exits_after_polls=3)
    result = pf.supervise(proc, sampler=lambda: next(samples), floor_gib=1.5, timeout_s=100, stop=_stop,
                          clock=_clock(), sleep=lambda s: None)
    assert (result.returncode, result.breached, result.timed_out) == (0, False, False)
    assert (result.min_free_gib, result.max_used_gib, result.n_samples) == (6.9, 9.0, 3)


def test_supervise_stops_the_child_below_the_floor():
    samples = iter([pf.VramSample(15.9, 9.0, 6.9), pf.VramSample(15.9, 14.6, 1.3)])
    proc = FakeProc(exits_after_polls=None)
    result = pf.supervise(proc, sampler=lambda: next(samples), floor_gib=1.5, timeout_s=100, stop=_stop,
                          clock=_clock(), sleep=lambda s: None)
    assert result.breached and proc.stopped and result.min_free_gib == pytest.approx(1.3)


def test_supervise_timeout():
    proc = FakeProc(exits_after_polls=None)
    result = pf.supervise(proc, sampler=None, floor_gib=1.5, timeout_s=5, stop=_stop, clock=_clock(), sleep=lambda s: None)
    assert result.timed_out and proc.stopped and result.n_samples == 0


def test_supervise_kills_a_real_child_process():
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                            start_new_session=(sys.platform != "win32"))
    calls = {"n": 0}

    def sampler():
        calls["n"] += 1
        return pf.VramSample(15.9, 15.0 if calls["n"] >= 2 else 4.0, 0.9 if calls["n"] >= 2 else 11.9)

    result = pf.supervise(proc, sampler=sampler, floor_gib=1.5, timeout_s=30, interval_s=0.05)
    assert result.breached
    assert proc.poll() is not None and result.elapsed_s < 25


# ---------------------------------------------------------------- CLI
def test_cli_cpu_stages_write_a_json_report(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(pf, "find_nvidia_smi", lambda: None)
    out = tmp_path / "report.json"
    code = pf.main(["--only", "env,system,gpu", "--json", str(out)])
    assert b"\r\n" not in out.read_bytes(), "the JSON report must have LF line endings on Windows too"
    report = json.loads(out.read_text(encoding="utf-8"))
    assert code == report["exit_code"] == (1 if report["summary"]["FAIL"] else 0)
    assert report["stages"] == ["env", "system", "gpu"]
    assert {c["status"] for c in report["checks"]} <= {"PASS", "WARN", "FAIL", "SKIP"}
    gpu = [c for c in report["checks"] if c["stage"] == "gpu"]
    assert [(c["name"], c["status"]) for c in gpu] == [("prerequisite", "SKIP")]
    assert "== summary" in capsys.readouterr().out


def test_cli_require_gpu_turns_skips_into_failures(monkeypatch):
    monkeypatch.setattr(pf, "find_nvidia_smi", lambda: None)
    assert pf.main(["--only", "gpu,vllm", "--require-gpu"]) == 1


@pytest.mark.parametrize(
    "argv",
    [["--only", "gpu,warp-drive"], ["--only", "burn-in"], ["--burn-in", "-1"], ["--set", "grpo.beta"],
     ["--vllm-gpu-util", "0.95"], ["--min-free-vram-gib", "0.1"], ["--smoke-steps", "0"],
     ["--only", "sleep-mode", "--smoke-steps", "1"], ["--sleep-mode-check", "--smoke-steps", "1"]],
)
def test_cli_rejects_bad_arguments(argv):
    with pytest.raises(SystemExit) as exc:
        pf.parse_args(argv)
    assert exc.value.code == 2


def test_selected_stages():
    assert pf.selected_stages(pf.parse_args([])) == ["env", "system", "gpu", "vllm"]
    assert pf.selected_stages(pf.parse_args(["--skip-vllm", "--train-smoke", "--burn-in", "50"])) == [
        "env", "system", "gpu", "train-smoke", "burn-in"]
    assert pf.selected_stages(pf.parse_args(["--only", "burn-in,gpu", "--burn-in", "5"])) == ["gpu", "burn-in"]
    assert pf.selected_stages(pf.parse_args(["--sleep-mode-check", "--skip-vllm"])) == ["env", "system", "gpu",
                                                                                       "sleep-mode"]


# ---------------------------------------------------------------- agreement with setup_wsl.sh, the Makefile and the docs
def _env_sh_exports() -> dict[str, str]:
    """NAME -> value of every `export NAME=value` that setup_wsl.sh writes into scripts/env.sh (comments skipped)."""
    exported = {}
    for line in (REPO / "scripts" / "setup_wsl.sh").read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if text.startswith("printf 'export "):
            text = text[len("printf '"):]
        match = re.match(r"export\s+([A-Z_][A-Z0-9_]*)=([^\s#'\\]+)", text)
        if match:
            exported[match.group(1)] = match.group(2).strip('"')
    return exported


def test_setup_wsl_writes_every_variable_preflight_checks():
    exported = _env_sh_exports()
    for name, value in {**pf.EXPECTED_ENV, **pf.EXPECTED_WSL_ENV}.items():
        assert exported.get(name) == value, f"env.sh sets {name}={exported.get(name)}, preflight expects {value}"
    for name in ("VLLM_WSL2_ENABLE_PIN_MEMORY", "VLLM_ATTENTION_BACKEND", "VLLM_USE_V2_MODEL_RUNNER"):
        assert name not in exported, f"ENV_NOTES section 6 says to leave {name} unset"
    assert exported["HF_HOME"].endswith("/.cache/hf")


def test_the_apt_line_is_the_same_in_every_place_the_user_reads_it():
    assert f'APT_LINE="{pf.APT_LINE}"' in (REPO / "scripts" / "setup_wsl.sh").read_text(encoding="utf-8")
    for doc in ("docs/MAIN_PC_SETUP.md", "README.md"):
        assert pf.APT_LINE in (REPO / doc).read_text(encoding="utf-8"), doc


def test_train_command_shape():
    cmd = pf.train_command("py", Path("configs/smoke_gpu.yaml"), steps=3, out_root=Path("runs/_preflight/s-train-smoke"),
                           seed=109, extra=["grpo.micro_batch_size=4"])
    assert cmd == ["py", "-m", "rhp.train", "--config", "configs/smoke_gpu.yaml", "--set", "grpo.steps=3",
                   "--set", "run.out_root=runs/_preflight/s-train-smoke", "--set", "run.grid=preflight",
                   "--set", "run.seed=109", "--set", "grpo.micro_batch_size=4"]


@pytest.mark.parametrize(
    ("config", "steps", "extra"),
    [("configs/smoke_gpu.yaml", 3, ()),  # make preflight-gpu
     ("configs/smoke_gpu.yaml", 3, ("generation.enable_sleep_mode=false",)),  # make preflight-sleep
     ("configs/smoke_gpu.yaml", 3, ("generation.enable_sleep_mode=true",)),
     ("configs/smoke_gpu.yaml", 50, ()),  # make burn-in N=50
     ("configs/base.yaml", 20, ()),  # make profile (docs/RUNBOOK.md 3.2)
     ("configs/base.yaml", 20, ("grpo.micro_batch_size=4",)),
     ("configs/base.yaml", 20, ("grpo.micro_batch_size=16",)),
     ("configs/base.yaml", 20, ("generation.vllm_gpu_memory_utilization=0.25",)),
     ("configs/base.yaml", 20, ("generation.vllm_gpu_memory_utilization=0.35",))],
)
def test_the_trainer_accepts_the_runs_preflight_starts(config, steps, extra):
    """The overrides of the training stages validate with the trainer's own config loader (rhp.config)."""
    assert (REPO / config).is_file(), f"preflight starts runs from {config}"
    from rhp.config import load_config

    train_source = (REPO / "src" / "rhp" / "train.py").read_text(encoding="utf-8")
    assert '"--config"' in train_source and '"--set"' in train_source, "rhp.train must accept --config and --set"
    cmd = pf.train_command("python", Path(config), steps=steps, out_root=Path("runs/_preflight/x-burn-in"), seed=109,
                           extra=extra)
    overrides = [cmd[i + 1] for i, token in enumerate(cmd) if token == "--set"]
    cfg = load_config(REPO / config, overrides)  # raises ConfigError on any unknown key or invalid value
    assert (cfg.grpo.steps, cfg.run.seed, cfg.run.grid) == (steps, 109, "preflight")
    assert cfg.generation.backend == "vllm", "preflight must exercise colocated vLLM"
    if config.endswith("smoke_gpu.yaml"):
        assert cfg.model.name == "Qwen/Qwen2.5-0.5B-Instruct"
    for override in extra:
        if override.startswith("generation.enable_sleep_mode="):
            assert cfg.generation.enable_sleep_mode is (override.endswith("=true"))


def test_every_preflight_command_in_the_makefile_parses():
    text = (REPO / "Makefile").read_text(encoding="utf-8").replace("\\\n", " ")
    values = {"$(N)": "50", "$(TAG)": "mb8", "$(ARGS)": ""}
    argvs = []
    for match in re.finditer(r"scripts/preflight\.py([^\n]*)", text):
        rest = match.group(1)
        for variable, value in values.items():
            rest = rest.replace(variable, value)
        assert "$(" not in rest, f"unexpected make variable in: {rest}"
        argvs.append(shlex.split(rest))
    assert len(argvs) >= 4
    for argv in argvs:
        args = pf.parse_args(argv)  # SystemExit(2) on an unknown or invalid option
        assert pf.selected_stages(args), argv
        assert args.json is not None, f"every Makefile preflight writes a JSON report: {argv}"
