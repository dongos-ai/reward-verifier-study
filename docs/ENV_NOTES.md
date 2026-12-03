# ENV_NOTES: pinned stacks, CUDA/driver requirements, Blackwell + WSL2 risks

Owner: research / env-lock track. Written 2026-10-27 with uv 0.13.6.
Everything here was checked against primary sources: PyPI wheel metadata and the wheel bytes
themselves (read with HTTP range requests), source code at the exact release tags, NVIDIA and
Microsoft documentation, and release notes. Anything I could not source is marked **UNVERIFIED**.
None of it has been run on the RTX 5070 Ti yet; section 9 lists what the GPU box must confirm.

Citation shorthand: `trl/...` = the installed TRL 1.16.0 wheel (`.venv/Lib/site-packages/trl`);
`vllm/...`, `csrc/...`, `CMakeLists.txt`, `.buildkite/...` = vllm-project/vllm at tag `v0.31.0`;
`triton/...` = triton-lang/triton at tag `v3.7.1`; `pytorch/...` = pytorch/pytorch at tag `v2.13.0`.

## 0. TL;DR

* **GPU stack** (`requirements/gpu.lock.txt`, 250 pins): trl 1.16.0, vllm 0.31.0, torch 2.13.0
  (CUDA 13.0 build with sm_120 kernels), transformers 5.17.0, peft 0.21.2, accelerate 1.15.0,
  datasets 5.1.0, triton 3.7.1, flashinfer-python 0.7.0.post1, numpy 2.3.5, lm-eval 0.4.13. This is
  the newest set that respects TRL's own declared vLLM bound.
* **Windows driver**: the R580 branch or newer, i.e. **>= 580.88**, the first R580 Windows driver.
  The R570 drivers the RTX 50 series launched with (CUDA 12.8), and the later R575 drivers (CUDA
  12.9), cannot run CUDA 13 binaries. **Recommendation: update to the current Game Ready or Studio
  driver and use `gpu.lock.txt`.**
* **Plan B** (a TRL or vLLM regression): `gpu.fallback.lock.txt`, which is trl 1.14.2 + vllm 0.30.0
  on the same torch.
* **Plan C** (the driver cannot be updated): `gpu.cu129.lock.txt`, which uses torch 2.13.0+cu129 and
  vLLM's CUDA 12.9 build. Install it with `--torch-backend cu129`. It needs at least R575 (Windows
  >= 576.02) and has not been tested on hardware (section 3.5).
* **Laptop**: `requirements/dev-cpu.txt` has 105 pins. Every pin matches `gpu.lock.txt` except
  `tzdata`, which only Windows pandas needs. It is installed in `.venv` (Python 3.14.2, torch
  2.13.0+cpu), every import was checked, and the full test suite passes (765 tests).
* **One change to `gpu.in`**: I added `pytablewriter>=1.2.1` as a resolver guard. Without it,
  lm-eval's results table prints without its column headers. No ML pin moved.
* **Main risks**:
  * vLLM's FlashAttention-2 kernels have no sm_120 code, so the driver JIT-compiles them from PTX.
  * FlashInfer can only compile at run time and needs `nvcc`, so keep it off.
  * Triton needs `gcc`, and there are open reports of Triton crashes on consumer Blackwell.
  * WSL2 limits pinned memory, and Windows shares the VRAM with the desktop.

  Sections 6 and 7 cover the mitigations.

## 1. Files in `requirements/`

| file | purpose | how it is generated | reproducibility check (2026-10-27) |
|---|---|---|---|
| `gpu.in` | direct dependencies of the GPU run env | by hand | reviewed (section 2.3) |
| `gpu.lock.txt` | **main GPU lock** (Linux x86_64, CPython 3.12) | `uv pip compile requirements/gpu.in --python-platform x86_64-manylinux_2_28 --python-version 3.12 -o requirements/gpu.lock.txt --no-header --annotation-style=line` | re-runs, including one with `--refresh`, give an identical file; adding `--exclude-newer 2026-10-27T23:55:00Z` also gives an identical file (use that to rebuild it bit for bit later); `--python-platform x86_64-manylinux_2_39` (glibc 2.39, as on Ubuntu 24.04) gives identical pins |
| `gpu.fallback.in`, `gpu.fallback.lock.txt` | Plan B | same command on `gpu.fallback.in` plus `--exclude-newer 2026-10-07T00:00:00Z` | re-run: identical |
| `gpu.cu129.in`, `gpu.cu129.lock.txt` | Plan C (older driver) | `uv pip compile requirements/gpu.cu129.in --torch-backend cu129 --python-platform x86_64-manylinux_2_28 --python-version 3.12 -o requirements/gpu.cu129.lock.txt --no-header --annotation-style=line` | re-run: identical |
| `dev-cpu.in`, `dev-cpu.txt` | laptop CPU env (Windows, CPython 3.14) | `uv pip compile requirements/dev-cpu.in --python-platform x86_64-pc-windows-msvc --python-version 3.14 -o requirements/dev-cpu.txt --annotation-style=line --custom-compile-command "see requirements/dev-cpu.in"` (the `.in` file constrains every package with `-c gpu.lock.txt`) | installed; `uv pip check` reports no conflicts |

Install-time checks for the three Linux locks:

* **Dry runs.** Each one dry-run-installs cleanly for cp312 on manylinux_2_39 (`uv pip install
  --dry-run --target <tmp> --python-platform x86_64-manylinux_2_39 --python-version 3.12 -r <lock>`;
  the Plan C lock also takes `--torch-backend cu129`).
* **Source builds.** Every pin has a binary wheel for Ubuntu 24.04 except three pure-Python sdists
  that lm-eval pulls in: rouge-score 0.1.2, sqlitedict 2.1.0 and word2number 1.1. uv builds them
  without needing a compiler.
* **glibc.** llguidance 1.7.6, a vLLM dependency, ships its CPython 3.12 x86_64 wheel only as
  `cp39-abi3-manylinux_2_31`. On a distro with glibc older than 2.31 it would need a Rust source
  build. Ubuntu 24.04 ships glibc 2.39, so this does not apply here.

## 2. Pins and why

### 2.1 Constraint chain (all from wheel METADATA on PyPI)

| step | source | consequence |
|---|---|---|
| trl 1.16.0 (2026-10-15) is the newest TRL | PyPI | GRPO trainer |
| trl 1.16.0 extra `vllm`: `vllm<=0.31.0,>=0.22.0`; extra `peft`: `peft>=0.13.0`; TRL does not depend on torch directly | trl 1.16.0 wheel METADATA; [TRL docs v1.16.0](https://huggingface.co/docs/trl/v1.16.0/en/vllm_integration): "supports vLLM versions from `0.22.0` to `0.31.0`" | **vllm 0.31.0**. vllm 0.32.0 (2026-10-18) is excluded by TRL's bound, which is deliberately not overridden |
| vllm 0.31.0 requires `torch==2.13.0`, `torchvision==0.28.0`, `torchaudio==2.11.0`, `transformers<5.18.0,>=5.10.4`, `flashinfer-python==0.7.0.post1`, `xgrammar==0.2.7`, `nvidia-cutlass-dsl[cu13]==4.7.1`, `humming-kernels[cu13]==0.1.16` | vllm 0.31.0 wheel METADATA | **torch 2.13.0**, not the newest 2.14.1; **transformers 5.17.0**, not the newest 5.21.0 |
| torch 2.13.0 (Linux) requires `cuda-toolkit[...]==13.0.3`, `triton==3.7.1`, `nvidia-cudnn-cu13==9.20.0.48`, `nvidia-nccl-cu13==2.29.7` | torch 2.13.0 cp312 manylinux wheel METADATA | **CUDA 13.0 user-space libraries**, with cudart 13.0.96 (section 3.1) |
| vllm 0.32.0, for comparison, also pins `torch==2.13.0` and declares `transformers<5.20.0,>=5.16.1` | vllm 0.32.0 METADATA | upgrading vLLM later would not change torch |

### 2.2 Key pins (`gpu.lock.txt`)

| package | pin | note |
|---|---|---|
| trl | 1.16.0 | newest |
| vllm | 0.31.0 | newest allowed by TRL |
| torch | 2.13.0 | `+cu130` build from PyPI; chosen by vllm |
| transformers | 5.17.0 | capped by vllm |
| peft / accelerate / datasets | 0.21.2 / 1.15.0 / 5.1.0 | newest |
| tokenizers / safetensors / huggingface-hub | 0.23.3 / 0.8.0 / 1.33.0 | |
| triton | 3.7.1 | chosen by torch |
| flashinfer-python | 0.7.0.post1 | chosen by vllm; JIT-only (section 7, R3) |
| xgrammar | 0.2.7 | chosen by vllm |
| nvidia-cuda-runtime / cuda-toolkit | 13.0.96 / 13.0.3.0 | CUDA 13.0 Update 2 runtime |
| nvidia-cudnn-cu13 / nvidia-nccl-cu13 | 9.20.0.48 / 2.29.7 | |
| nvidia-cuda-nvcc | 13.4.92 | pulled in by humming-kernels[cu13]; supplies `nvidia/cu13/bin/nvcc` |
| numpy / scipy / pandas / matplotlib / pyyaml | 2.3.5 / 1.18.1 / 3.1.0 / 3.11.2 / 6.0.3 | numpy and pyyaml match the laptop |
| pytest / hypothesis | 9.2.0 / 6.170.12 | match the laptop |
| tensorboard / lm-eval / pyarrow / psutil / nvidia-ml-py | 2.21.0 / 0.4.13 / 26.0.0 / 7.2.2 / 13.615.71 | |
| pytablewriter / python-dateutil | 1.2.1 / 2.9.0.post0 | resolver guard (section 2.3) |

### 2.3 Review of `gpu.in` (the stopped attempt's file)

* The direct dependencies match the brief. torch is left out on purpose, and TRL's vLLM bound is
  not overridden. Both are kept.
* **Fix: `pytablewriter>=1.2.1` added.**
  * **What went wrong.** python-dateutil 3.0.0 was published on 2026-10-21. typepy[datetime] 1.3.5,
    which pytablewriter>=1.0 requires, declares `python-dateutil<3.0.0`. The resolver therefore kept
    dateutil 3.0.0 and backtracked to **pytablewriter 0.38.0 from 2019**, together with typepy
    0.3.1 and dataproperty 0.37.0.
  * **Why it matters.** lm-eval 0.4.13's `make_table()` (`lm_eval/utils.py:479-560`) sets
    `MarkdownTableWriter().headers`. pytablewriter 0.38.0 ignores that attribute.
  * **Reproduced** in a scratch venv: with 0.38.0 the table prints columns `A | B | C | ...`; with
    1.2.1 it prints `Tasks | Version | Filter | ...`.
  * **Effect of the guard.** dateutil drops to 2.9.0.post0. No other pin outside that subtree changed.
* The brief's `--python-platform x86_64-manylinux_2_28` only changes which wheel *tags* the
  resolver considers; it picks versions from metadata. The 2_39 resolve for Ubuntu 24.04 gives the
  same pins (section 1). Binary wheels for every pin exist from glibc 2.31 up (llguidance is the
  limiting package), which Ubuntu 24.04's glibc 2.39 satisfies.

## 3. CUDA, drivers and Blackwell (RTX 5070 Ti = compute capability 12.0)

### 3.1 The torch wheel: CUDA 13.0, with sm_120 kernels

* The PyPI wheel `torch-2.13.0-cp312-cp312-manylinux_2_28_x86_64.whl` contains `torch/version.py`
  with `__version__ = '2.13.0+cu130'` and `cuda = '13.0'` (read from the wheel itself).
* The PyTorch 2.13 build matrix has `CUDA_ARCHES = ["12.6", "12.9", "13.0", "13.2"]` and
  `CUDA_STABLE = "13.0"` (`pytorch/.github/scripts/generate_binary_build_matrix.py:27-28`). The
  13.0 builds pin `cuda-toolkit[...]==13.0.3` (`:32`, `:75`). PyPI serves that stable variant.
* In the lock, `cuda-toolkit==13.0.3.0` resolves to `nvidia-cuda-runtime==13.0.96`. NVIDIA's CUDA
  13.0 Update 2 release notes list "CUDA Runtime (cudart) 13.0.96". So the runtime is **CUDA 13.0
  Update 2**.
* **sm_120 kernels**:
  * The architecture string compiled into the wheel's `torch/lib/libtorch_python.so` (what
    `torch.cuda.get_arch_list()` returns) is `sm_75 sm_80 sm_86 sm_90 sm_100 sm_120`.
  * This matches the build table entry `"13.0": {"x86_64": {75, 80, 86, 90, 100, 120}}`
    (`pytorch/.ci/manywheel/build_env_setup.py:72-82`).
  * Release builds add no `+PTX` (`_PTX_ARCHES = {120}` at `:94` applies only to non-release builds,
    `_ptx_arches()` at `:110-112`).
  * So the RTX 5070 Ti runs native SASS, with no PTX JIT for torch's own kernels.
* The cu129 wheel (`torch-2.13.0+cu129`) has `cuda = '12.9'` and the same architecture string.
* There is **no cu128 build of torch 2.13.0**: the newest torch on `download.pytorch.org/whl/cu128`
  is 2.11.0. The cu126 builds have no sm_120 (build table `"12.6": {..., 90}`).

### 3.2 The vLLM 0.31.0 wheel: CUDA 13.0, sm_120 included, but FlashAttention-2 is PTX-only

* **Variants published.**
  * The [v0.31.0 release notes](https://github.com/vllm-project/vllm/releases/tag/v0.31.0) list
    "PyPI (CUDA 13.0) `pip install vllm`" and "CUDA 12.9 Python wheels" as GitHub assets.
  * The release assets include `vllm-0.31.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl` and no cu128
    or cu132 wheel.
  * Note: the [installation docs](https://docs.vllm.ai/en/v0.31.0/getting_started/installation/gpu/)
    still say "CUDA (12.9)". The release notes, the wheel metadata (`[cu13]` extras) and the binary
    linkage below all say 13.0, so the docs are stale.
* **Linkage.** In the PyPI wheel, `vllm/_C_stable_libtorch.abi3.so` links `libcudart.so.13` and
  `vllm/cumem_allocator.abi3.so` links `libnvrtc.so.13`. In the `+cu129` asset, the same module
  links `libcudart.so.12` (all read from the wheels with range requests).
* **Architectures built.** The release wheels are built with `CUDA_VERSION=13.0.2` and
  `torch_cuda_arch_list="7.5 8.0 8.6 8.9 9.0 10.0 12.0"` (`.buildkite/release-pipeline.yaml:10,
  44-50`). The cu129 build uses CUDA 12.9.1 with the same list (`:17, 145`). `CMakeLists.txt:120-131`
  keeps 12.0 for CUDA >= 12.8. So vLLM's own kernels include sm_120.
* **FlashAttention-2 exception.**
  * vLLM bundles vllm-flash-attn at commit `9cd61de3`
    (`cmake/external_projects/vllm_flash_attn.cmake:40-42`).
  * That revision compiles the FA2 kernels with `cuda_archs_loose_intersection(FA2_ARCHS "8.0+PTX"
    ...)` (vllm-project/flash-attention@9cd61de CMakeLists.txt:135-145), which yields **sm_80 SASS
    plus compute_80 PTX only**.
  * On sm_120 the driver must therefore JIT-compile FA2 from PTX the first time each kernel is used.
  * A third-party fork reports the same finding independently
    ([QuixiAI/SlimServe#91](https://github.com/QuixiAI/SlimServe/pull/91), 2026-10-16).
  * The results are cached in `~/.nv/ComputeCache` (default limit 1 GiB, maximum 4 GiB:
    [CUDA environment variables](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html)).
  * PTX can only be JIT-compiled by a driver at least as new as the toolkit that produced it
    ([minor version compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html):
    "Applications that compile device code to PTX will not work on older drivers").
* **Attention backend selected on sm_120.**
  * For non-MLA models on compute capability 12.x, the priority order is
    `FLASH_ATTN, FLASHINFER, TRITON_ATTN, FLEX_ATTENTION, TURBOQUANT` (`vllm/platforms/cuda.py:158-178`).
  * FLASH_ATTN accepts capability >= 8.0 (`vllm/v1/attention/backends/flash_attn.py:451-452`).
  * The FA version is 3 only on SM90 and 4 only on SM100; everything else gets FA2
    (`vllm/v1/attention/backends/fa_utils.py:99-107`).
  * **Default on the RTX 5070 Ti: FLASH_ATTN with FA2, JIT-compiled from PTX.**

### 3.3 Triton 3.7.1 on sm_120

* For any architecture >= 100, Triton compiles with its bundled `ptxas-blackwell` 13.1.80
  (`triton/third_party/nvidia/backend/compiler.py:34-35`; `cmake/nvidia-toolchain-version.json`:
  `"ptxas-blackwell": "13.1.80"`). The output is a cubin, so no driver JIT is involved.
* The path can be overridden with `TRITON_PTXAS_BLACKWELL_PATH` (`python/triton/knobs.py:193-200, 492`).
* At run time Triton needs a **C compiler**: it raises "Failed to find C compiler" when `gcc` and
  `clang` are both missing (`python/triton/runtime/build.py:26-33`).
* It finds `libcuda.so.1` through `TRITON_LIBCUDA_PATH`, then `/sbin/ldconfig -p`, then
  `LD_LIBRARY_PATH` (`third_party/nvidia/backend/driver.py:24-45`). On WSL2 the library lives in
  `/usr/lib/wsl/lib`.

### 3.4 Minimum NVIDIA Windows driver for this lock under WSL2

* **NVIDIA's tables.** The CUDA 13.0 Update 2 release notes
  ([archive](https://docs.nvidia.com/cuda/archive/13.0.2/cuda-toolkit-release-notes/index.html)) say:
  * Table 2 ("minimum required driver for minor version compatibility"): **13.x: >= 580**, and
    12.x: >= 525 and < 580.
  * Table 3 (toolkit driver versions): CUDA 13.0 GA needs Linux >= 580.65.06, 13.0 Update 1 needs
    >= 580.82.07, and 13.0 Update 2 needs >= 580.95.05. The Windows column is **"N/A"** for every
    13.0 row, because "Starting with CUDA 13.0, the Windows display driver is no longer bundled with
    the CUDA Toolkit package". For comparison: CUDA 12.8 GA needs >= 570.65 on Windows, 12.8
    Update 1 needs >= 572.61, 12.9 GA needs >= 576.02, and 12.9 Update 1 needs >= 576.57.
  * The current release notes list only driver branches (13.0 -> R580, 13.1 -> R590, 13.2 -> R595,
    13.3 -> R610, 13.4 -> R615).
* **First Windows R580 driver.** Under WSL2 the only driver is the Windows one. The Linux driver in
  the distro is a stub (`libcuda.so`), and NVIDIA says not to install a Linux driver there
  ([CUDA on WSL](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)). The first R580 Windows
  driver is **580.88 WHQL**. Its release notes (RN-08399-580.88_v01, dated July 31, 2025) list
  "Software Module Versions: CUDA - 13.0" and "What's New in Release 580: Support for CUDA 13.0"
  ([PDF](https://us.download.nvidia.com/Windows/580.88/580.88-win11-win10-release-notes.pdf)).
* **Answer: Windows driver >= 580.88, from the R580 branch or newer.**
  * Our runtime is 13.0 Update 2, whose Linux toolkit driver is 580.95.05. Under minor version
    compatibility any R580 driver runs it.
  * The only extra requirement is driver JIT of vLLM's FA2 PTX (built with nvcc 13.0.2), which an
    R580 driver can compile.
  * Any newer branch (R590 to R615) also works, because drivers are backward compatible.
  * The R570 and R575 drivers (CUDA 12.8 and 12.9: Windows 570.65 to 576.xx) are too old for this
    lock.
* **Check inside WSL**: the `nvidia-smi` header must show `CUDA Version: 13.0` or higher. This is the
  driver's maximum supported CUDA version, so it is the right field to check. Programmatically,
  `cuDriverGetVersion() >= 13000`.
* **Native Linux** (SPEC section 1 requires it): the same R580 rule applies, i.e. Linux driver
  >= 580.65.06 (Table 3, CUDA 13.0 GA). Do not run `nvidia-smi`-based checks that assume
  per-process data, because WSL's NVML does not provide it (R8).

### 3.5 Older driver: options and exact install arguments

* **The only CUDA 12 option for an RTX 5070 Ti with this stack is cu129.** torch 2.13.0 has no
  cu128 build, cu126 has no sm_120, and vLLM 0.31.0 publishes only cu130 (PyPI) and cu129
  (GitHub asset).
* **`requirements/gpu.cu129.lock.txt`** resolves cleanly. It differs from `gpu.lock.txt` only in:
  * `torch==2.13.0+cu129`, `torchvision==0.28.0+cu129`, `torchaudio==2.11.0+cu129` and
    `torchcodec==0.16.0+cu129`;
  * `vllm @ https://github.com/vllm-project/vllm/releases/download/v0.31.0/vllm-0.31.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl`;
  * the CUDA wheels, which are the `-cu12` 12.9.x equivalents (`cuda-toolkit==12.9.1`,
    `nvidia-cuda-runtime-cu12==12.9.79`, `nvidia-cuda-nvcc-cu12==12.9.86`, ...), and
    `cuda-bindings`/`cuda-python` 12.9.10.

  Everything else is the same.
* **Exact install** (fresh venv; the flag sends only the torch family to the PyTorch index and keeps
  every other pin from PyPI):

```bash
uv pip install -r requirements/gpu.cu129.lock.txt --torch-backend cu129
# pip-style equivalent (less safe, because PyTorch's index also mirrors some PyPI packages):
#   uv pip install -r requirements/gpu.cu129.lock.txt \
#     --extra-index-url https://download.pytorch.org/whl/cu129 --index-strategy unsafe-best-match
```

* **Driver needed: >= R575, Windows >= 576.02.** This is derived, not tested on hardware.
  * vLLM's cu129 FA2 kernels are compute_80 PTX made by nvcc 12.9.1, so the driver must support CUDA
    12.9.
  * On an R570 (CUDA 12.8) driver the expected failure is "the provided PTX was compiled with an
    unsupported toolchain". [SlimServe#91](https://github.com/QuixiAI/SlimServe/pull/91) reports
    that error for the analogous case of an R595 driver with nvcc 13.3 PTX.
* **UNVERIFIED: Triton under Plan C.** Triton would still assemble sm_120 cubins with its CUDA 13.1
  `ptxas-blackwell`, and it is unclear whether a CUDA 12.x driver loads them. If Triton kernels fail
  under this plan, set
  `TRITON_PTXAS_BLACKWELL_PATH=$VIRTUAL_ENV/lib/python3.12/site-packages/nvidia/cuda_nvcc/bin/ptxas`.
  That is the 12.9.86 ptxas shipped in this lock (the path was checked inside the wheel).

### 3.6 Recommendation

Update the Windows driver to the current R580+ Game Ready or Studio driver (>= 580.88) and use
`gpu.lock.txt`. It is upstream's default combination: the PyPI vLLM wheel is built against exactly
this torch. CUDA 13.0 runs throughout, torch and vLLM have native sm_120 SASS (except FA2, R2), and
the CUDA 13.1 Triton cubins avoid any cross-major-version issue. Treat the cu129 lock as a last
resort.

## 4. Laptop dev env (`requirements/dev-cpu.txt`)

* **How it is pinned.** `dev-cpu.in` lists the non-CUDA direct dependencies and constrains them with
  `-c gpu.lock.txt`. So every package the laptop shares with the GPU box has the GPU-lock version.
  * Included: torch, trl[peft], transformers, peft, accelerate, datasets, huggingface_hub,
    safetensors, tokenizers, pyarrow, psutil, numpy, scipy, pandas, matplotlib, pyyaml, pytest,
    hypothesis, tensorboard, lm-eval, and the pytablewriter guard.
  * Left out: vllm, triton, flashinfer-python, every `nvidia-*` and `cuda-*` wheel (nvidia-ml-py
    included), xgrammar, and everything only vllm pulls in. torchvision and torchaudio are also out,
    because only vllm needs them.
* **Result.** 105 pins, identical to `gpu.lock.txt` except `tzdata==2026.5` (pandas needs it on
  Windows). There are **no deviations**: every pinned version has a Windows wheel for CPython 3.14,
  apart from the same three pure-Python sdists, which uv built locally. pytest 9.2.0, hypothesis
  6.170.12, numpy 2.3.5 and pyyaml 6.0.3 were already installed and are unchanged.
* **Installed** with `uv pip install --python .venv/Scripts/python.exe -r requirements/dev-cpu.txt`:
  95 packages added, nothing removed or downgraded.
* **Imports verified** (Python 3.14.2):

| torch | transformers | trl | peft | accelerate | datasets | tokenizers | safetensors | huggingface_hub |
|---|---|---|---|---|---|---|---|---|
| 2.13.0+cpu | 5.17.0 | 1.16.0 | 0.21.2 | 1.15.0 | 5.1.0 | 0.23.3 | 0.8.0 | 1.33.0 |

| numpy | scipy | pandas | matplotlib | pyyaml | pytest | hypothesis | tensorboard | pyarrow | psutil | lm-eval | scikit-learn |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2.3.5 | 1.18.1 | 3.1.0 | 3.11.2 | 6.0.3 | 9.2.0 | 6.170.12 | 2.21.0 | 26.0.0 | 7.2.2 | 0.4.13 | 1.9.1 |

  * `torch.version.cuda` is None and `torch.cuda.is_available()` is False: PyPI's Windows wheel is a
    CPU build.
  * A bf16 CPU matmul works, and `from trl import GRPOConfig, GRPOTrainer` and
    `from peft import LoraConfig` import.
  * `uv pip check` reports "All installed packages are compatible".
  * `pytest -q` (with `HF_HUB_OFFLINE=1`): 765 passed.
* **The laptop does not run the same code as the GPU box in two places:**
  * vLLM is absent, so `generation.backend: hf` is the only CPU path.
  * TRL's GRPO log-prob/entropy path runs TRL's **Triton kernels only on CUDA/XPU**
    (`trl/kernels/chunked_logprob.py:48-49`, `_use_triton`). Elsewhere it uses the torch fallback,
    so a loss-match test passing on the laptop validates the fallback, not the GPU kernel. Re-run
    `tests/test_trl_loss_match.py` on the GPU box.

## 5. Exact build commands

GPU env on the main PC. Run inside WSL2 Ubuntu 24.04, with the repo on the WSL ext4 filesystem,
not under `/mnt/c` (section 7, R16):

```bash
sudo apt-get update && sudo apt-get install -y build-essential   # gcc for Triton's runtime helper (R13)
uv python install 3.12          # uv 0.13.6 resolves this to CPython 3.12.16; pin "3.12.16" for exact reproducibility
uv venv --python 3.12           # creates ./.venv in the repo root
source .venv/bin/activate
uv pip install -r requirements/gpu.lock.txt
uv pip install -e . --no-deps
# Plan B (fresh venv):  uv pip install -r requirements/gpu.fallback.lock.txt
# Plan C (fresh venv):  uv pip install -r requirements/gpu.cu129.lock.txt --torch-backend cu129
```

Laptop dev env (Windows, repo root, the existing `.venv`; never recreate it):

```bash
.venv/Scripts/uv.exe pip install --python .venv/Scripts/python.exe -r requirements/dev-cpu.txt
.venv/Scripts/uv.exe pip install --python .venv/Scripts/python.exe -e . --no-deps
```

These are the same as `uv pip install -r requirements/dev-cpu.txt; uv pip install -e . --no-deps`
with the venv active.

Regenerating the locks: use the commands in section 1. Re-running them later picks up newer
releases; the `--exclude-newer` dates given there reproduce the committed files exactly. Never run
`uv pip sync` in the shared laptop venv: it would remove the editable `rhp` install.

## 6. Environment variables for the GPU box (for `scripts/setup_wsl.sh`)

```bash
export HF_HOME="$HOME/.cache/huggingface"      # or <repo>/.cache/hf; keep it on the WSL ext4 filesystem
export HF_HUB_DISABLE_TELEMETRY=1
export VLLM_USE_FLASHINFER_SAMPLER=0           # FlashInfer is JIT-only and needs nvcc (R3); TRL colocate already uses the torch sampler
export VLLM_WORKER_MULTIPROC_METHOD=spawn      # vLLM forces spawn on WSL anyway (R7); this only silences the override warning
export TRITON_LIBCUDA_PATH=/usr/lib/wsl/lib    # WSL2 location of libcuda.so.1 (R13); harmless if ldconfig already finds it
export CUDA_CACHE_MAXSIZE=4294967296           # keep the JIT-compiled FA2 kernels cached (R2); 4 GiB is the documented maximum
# For standalone vLLM eval scripts only (TRL colocate sets this itself, see R7):
#   export VLLM_ENABLE_V1_MULTIPROCESSING=0
# Leave unset unless a risk below says otherwise:
#   VLLM_WSL2_ENABLE_PIN_MEMORY (default 0 = pinned memory off on WSL2, R6)
#   VLLM_USE_V2_MODEL_RUNNER    (default: Model Runner V2, R14)
#   PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True (optional, only if fragmentation OOMs show up)
```

There is **no `VLLM_ATTENTION_BACKEND` variable in vLLM 0.31.0**: it is not defined in `vllm/envs.py`.
I did not search the whole repository, so another module reading it is UNVERIFIED but unlikely. The
backend is chosen with the engine argument `attention_backend=` / `attention_config={"backend": ...}`
(`vllm/engine/arg_utils.py:778, 2615-2630`). See R4 for how to set it under TRL.

## 7. Risk register: vLLM 0.31.0 + TRL 1.16.0 GRPO colocate on RTX 5070 Ti (sm_120) under WSL2

Status key: **SRC** = established from source code or vendor docs. **REPORTED** = third-party
reports, not reproduced. **UNVERIFIED** = my inference, without a source.

**R1. Driver too old for the CUDA 13 wheels.** (SRC)
* Evidence: CUDA 13.0 U2 release notes, Tables 2 and 3; 580.88 release notes.
* Mitigation: Windows driver >= 580.88 (R580+). Check `CUDA Version >= 13.0` in `nvidia-smi` inside
  WSL. If the driver can't be updated, use Plan C (3.5).

**R2. FA2 is JIT-compiled from PTX on sm_120.** (SRC: build config; also REPORTED by SlimServe#91)
* Effect: the first use of each FA2 kernel is slow, and the driver must be at least as new as the
  toolkit that produced the PTX.
* Evidence: flash-attention@9cd61de CMakeLists.txt:135-145;
  [SlimServe#91](https://github.com/QuixiAI/SlimServe/pull/91).
* Mitigation:
  * Keep the R580+ driver.
  * `CUDA_CACHE_MAXSIZE=4294967296`, so later runs reuse the JIT results from `~/.nv/ComputeCache`.
  * Time the first vLLM start against the second in preflight.
  * Alternative: the `TRITON_ATTN` backend, which Triton compiles natively for sm_120.

**R3. FlashInfer is JIT-only.** (SRC)
* Detail:
  * The PyPI `flashinfer-python` 0.7.0.post1 compiles kernels at run time with nvcc. It looks for
    nvcc through `CUDA_HOME`/`CUDA_PATH`, then `which nvcc`, then `/usr/local/cuda`, and raises
    "Could not find nvcc" if none exists (flashinfer `v0.7.0.post1`
    `flashinfer/jit/cpp_ext.py:47-64`).
  * PyPI has no `flashinfer-cubin` 0.7.x (newest 0.6.13) and no `flashinfer-jit-cache` at all.
  * vLLM's sampler uses FlashInfer by default (`VLLM_USE_FLASHINFER_SAMPLER` defaults to on,
    `vllm/envs.py:872-876`), but not when `logprobs_mode` is processed. TRL passes
    `logprobs_mode="processed_logprobs"` (`trl/generation/vllm_generation.py:361`;
    `vllm/v1/sample/ops/topk_topp_sampler.py:216-226`).
  * FlashInfer attention ranks below FLASH_ATTN on sm_120 (3.2).
* Mitigation:
  * Set `VLLM_USE_FLASHINFER_SAMPLER=0` everywhere, so evals sample exactly like training.
  * Never select `FLASHINFER` attention.
  * Do not install a system CUDA toolkit just to enable it.

**R4. Choosing or overriding the attention backend.** (SRC)
* Detail:
  * Known options on sm_120: FLASH_ATTN (FA2; the default; see R2), TRITON_ATTN (Triton; see R12
    and R13), FLASHINFER (needs nvcc; R3).
  * FA3 is SM90 only and FA4 is SM100 only (`fa_utils.py:99-107`).
  * TRL calls `LLM(...)` with fixed keyword arguments (`trl/generation/vllm_generation.py:347-363`),
    and vLLM 0.31.0 has no environment variable for the backend.
* Mitigation:
  * In our own eval code, pass `attention_backend="FLASH_ATTN"` or `"TRITON_ATTN"` to `vllm.LLM`.
  * Under TRL, wrap the name TRL imported before building the trainer:
    `import functools, trl.generation.vllm_generation as vg;
    vg.LLM = functools.partial(vg.LLM, attention_backend="TRITON_ATTN")`. The same trick works for
    `enforce_eager=True`.
  * Log the "Using ... attention backend" line.

**R5. vLLM sleep mode (CuMemAllocator) under WSL2.** (SRC for the mechanism; REPORTED working on WSL2; UNVERIFIED on this GPU and version)
* Detail:
  * There is no WSL gate: sleep mode is available on every CUDA platform
    (`vllm/platforms/interface.py:229-233`).
  * It uses the CUDA VMM APIs `cuMemCreate`, `cuMemMap` and `cuMemSetAccess`
    (`csrc/cumem_allocator.cpp:126-165`).
  * vLLM PR [#63271](https://github.com/vllm-project/vllm/pull/63271) (2026-10-23, dev commit)
    reports the cumem and sleep-mode tests passing on an RTX 4060 under WSL2.
  * VMM-based `expandable_segments` was used on WSL2 with an RTX 5090
    ([#37242](https://github.com/vllm-project/vllm/issues/37242)).
  * Open generic issues: cumem MemPool overhead caused an OOM on 16 GB SM120 cards on native Linux
    ([#48680](https://github.com/vllm-project/vllm/issues/48680)), and a double-unmap / stale-error
    bug on wake-up ([PR #59228](https://github.com/vllm-project/vllm/pull/59228), open).
* What TRL does with `vllm_enable_sleep_mode` (default `False`, `trl/trainer/grpo_config.py:612`):
  * `LLM(enable_sleep_mode=True)`, then `sleep(level=2)` right after init (`:366`).
  * Before each generation: `empty_cache`, `wake_up(tags=["weights"])`, re-push all weights
    (`:491, :511`), `wake_up(tags=["kv_cache"])` (`:705`).
  * After generating: `sleep(level=2)` (`:751`).
  * Level 2 discards the weights instead of copying them to pinned host memory, so it does not run
    into R6.
* Mitigation:
  * Default to sleep mode off for 0.5B and 1.5B. TRL's default `vllm_gpu_memory_utilization=0.3`
    (`grpo_config.py:656`) gives vLLM 0.3 x total VRAM, about 4.6-4.8 GB on a 16 GB card. That is
    enough for 1.5B bf16 weights (about 3.1 GB) plus KV cache.
  * Turn it on only if training OOMs.
  * If it is on, preflight must run at least two sleep -> wake -> generate cycles and check that the
    outputs match a run with sleep mode off.

**R6. Pinned (page-locked) host memory is capped under WSL2.** (SRC)
* Evidence:
  * The [CUDA on WSL guide](https://docs.nvidia.com/cuda/wsl-user-guide/index.html), "Known
    Limitations": "Pinned system memory ... availability for applications is limited".
  * NVIDIA staff on the
    [NVIDIA forum](https://forums.developer.nvidia.com/t/change-limit-of-50-for-cudahostalloc-pinned-memory-on-windows-10-11/228235):
    the limit is set by Windows, is typically about 50% of RAM, cannot be overridden, and is likely
    lower on WSL2.
  * vLLM turns pinned memory off on WSL2 unless `VLLM_WSL2_ENABLE_PIN_MEMORY=1`
    (`vllm/platforms/cuda.py:301-320`).
  * Model Runner V2 then falls back to plain device buffers (`vllm/v1/worker/gpu/buffer_utils.py:41-58, 80`).
* Mitigation:
  * Leave `VLLM_WSL2_ENABLE_PIN_MEMORY` unset.
  * Do not use vLLM CPU offload (vLLM warns that CPU offload combined with CUDA graphs on WSL2 can
    hang the host: `cuda.py:345-365`).
  * Sleep mode, if used, stays at level 2.
  * Do not try to "fix" this with `.wslconfig`.

**R7. Multiprocessing start method.** (SRC; REPORTED for the hang)
* Detail:
  * On WSL, vLLM forces `spawn` ("WSL is detected and NVML is not compatible with fork",
    `vllm/utils/system_utils.py:121-160`).
  * In TRL colocate mode, TRL sets `RANK`, `LOCAL_RANK`, `WORLD_SIZE`, `MASTER_ADDR` and
    `MASTER_PORT` (`vllm_generation.py:331-335`) and uses `distributed_executor_backend="external_launcher"`.
  * That makes vLLM set `VLLM_ENABLE_V1_MULTIPROCESSING=0` (`vllm/config/parallel.py:985-987`), so
    the engine runs in-process and nothing is spawned.
  * Standalone `vllm.LLM(...)` in eval scripts does start an EngineCore process. An RTX 5090 + WSL2
    startup hang in the ZMQ handshake was reported for vLLM 0.21-0.22
    ([#44732](https://github.com/vllm-project/vllm/issues/44732), closed without a fix).
* Mitigation:
  * Eval scripts: `VLLM_ENABLE_V1_MULTIPROCESSING=0` and an `if __name__ == "__main__":` guard.
  * Run training and evals as separate processes. TRL writes the distributed variables into
    `os.environ` and does not restore them (`vllm_generation.py:331-335`); TRL 1.16.0 had to fix
    the same leak in its own test suite (#7723).

**R8. The Windows desktop shares the VRAM.** (SRC for the mechanism; amounts UNVERIFIED)
* Detail:
  * Under WSL2, CUDA goes through WDDM, so Windows apps hold part of the 16 GB.
  * NVML inside WSL cannot report per-process usage (CUDA on WSL guide, 5.2).
  * vLLM asks for `total * gpu_memory_utilization` and refuses to start if *free* memory is lower
    (`vllm/v1/worker/utils.py:539-557`).
* Mitigation:
  * Close GPU-heavy Windows apps, and turn off browser hardware acceleration.
  * If the CPU has an iGPU, drive the monitor from the motherboard output.
  * Log `torch.cuda.mem_get_info()` at startup.
  * Size budgets so that training + vLLM <= free - 1.5 GB.

**R9. Exhausting VRAM can bugcheck (BSOD) the Windows host.** (REPORTED)
* Evidence: [NVIDIA forum, 2026-08-31](https://forums.developer.nvidia.com/t/wsl2-wddm-a-vectorised-64-bit-global-load-at-zero-free-vram-takes-the-windows-host-down-250-line-pure-cuda-reproducer-one-flag-flips-it/381943).
  Reported on a Blackwell laptop GPU with WSL2 and drivers 596.86 / 597.06; unresolved.
* Mitigation:
  * Never oversubscribe VRAM; keep the R8 headroom.
  * Optionally set NVIDIA Control Panel -> "CUDA - Sysmem Fallback Policy" -> "Prefer No Sysmem
    Fallback". UNVERIFIED that this setting affects WSL2.

**R10. Large allocations fail despite free VRAM on WSL2 + Blackwell.** (REPORTED)
* Evidence: [microsoft/WSL#40401](https://github.com/microsoft/WSL/issues/40401), open; an RTX 5070
  owner also reports it.
* Mitigation: keep headroom, use moderate micro-batches, and treat native Linux as the fallback if it
  shows up.

**R11. CUDA graph capture fails with `cudaErrorUnknown` on WSL2 + Blackwell.** (REPORTED)
* Evidence: [vLLM #37242](https://github.com/vllm-project/vllm/issues/37242); the reporter fixed it
  by moving to the WSL 2.7.0 pre-release, removing Tailscale and masking `nvidia-cdi-refresh`.
* Mitigation: run `wsl --update`. Fall back to `enforce_eager=True` (through the R4 wrapper) and
  record that as a deviation.

**R12. Triton on consumer Blackwell: crashes or wrong results reported.** (REPORTED; open)
* Evidence:
  * [pytorch#176426](https://github.com/pytorch/pytorch/issues/176426) is open and includes RTX
    5070 Ti reports.
  * The proposed Triton fix [#9734](https://github.com/triton-lang/triton/pull/9734) was reverted
    the next day ([#9755](https://github.com/triton-lang/triton/pull/9755), "based on Nvidia's
    feedback this doesn't seem to be a correct PR"). Triton 3.7.1's release branch (cut 2026-02-04)
    contains neither.
* What is exposed: TRL's GRPO log-prob kernels and vLLM's compiled kernels are Triton on CUDA.
* Mitigation:
  * Run preflight `--train-smoke` for at least 50 steps as a burn-in.
  * Stock clocks and voltage. The original reporter blamed undervolting and persistence mode.
  * If segfaults appear, use `enforce_eager` for vLLM and report it.

**R13. Triton run-time prerequisites on WSL2.** (SRC)
* Detail: Triton needs `gcc` (`triton/python/triton/runtime/build.py:26-33`) and must find
  `libcuda.so.1` (`driver.py:24-45`).
* Mitigation: `sudo apt-get install -y build-essential` and
  `TRITON_LIBCUDA_PATH=/usr/lib/wsl/lib`.

**R14. Model Runner V2 is vLLM 0.31.0's default for our configuration.** (SRC)
* Detail:
  * MRV2 is used unless unsupported features are present (`vllm/config/vllm.py:701-759, 3051+`),
    so it is a new code path.
  * TRL's weight sync calls `driver_worker.model_runner.model.load_weights` (`vllm_generation.py:511`).
    MRV2 has `self.model` (`vllm/v1/worker/gpu/model_runner.py:379`).
* Mitigation:
  * Keep the default.
  * If MRV2 misbehaves, set `VLLM_USE_V2_MODEL_RUNNER=0`. Note that the V1 runner's warm-up uses
    `top_k = vocab - 1` (`vllm/v1/worker/gpu_model_runner.py:6228`), which was reported to hang on
    SM120 with vLLM 0.20.1 ([#42987](https://github.com/vllm-project/vllm/issues/42987)).

**R15. TRL's loss runs different code on the laptop CPU and the GPU.** (SRC)
* Evidence: `trl/kernels/chunked_logprob.py:48-49`.
* Mitigation: re-run `tests/test_trl_loss_match.py` on the GPU box (section 9).

**R16. Repo or HF cache on `/mnt/c` is slow.** (SRC)
* Evidence: [Microsoft docs](https://learn.microsoft.com/en-us/windows/wsl/filesystems): "For the
  fastest performance speed, store your files in the WSL file system".
* Mitigation: keep the repo, `.venv`, the HF cache and `runs/` under `~` inside WSL.

**R17. The lm-eval results table loses its headers.** (SRC; reproduced)
* Mitigation: fixed by `pytablewriter>=1.2.1` (2.3).

**R18. Plan C on an R57x driver.** (UNVERIFIED, derived)
* Detail: PTX JIT and Triton's CUDA 13.1 ptxas cubins on a CUDA 12.x driver (3.5).
* Mitigation: Windows driver >= 576.02, plus `TRITON_PTXAS_BLACKWELL_PATH` set to the 12.9 ptxas.

Also checked and not a problem here: `NCCL_CUMEM_ENABLE=0`, which one WSL2 write-up uses for
multi-GPU NCCL failures. We run a single GPU (TP=1), so it does not apply.

## 8. `.wslconfig` (Windows: `%UserProfile%\.wslconfig`, then `wsl --shutdown`)

Microsoft's defaults ([wsl-config](https://learn.microsoft.com/en-us/windows/wsl/wsl-config)):
`memory` is 50% of Windows memory, `swap` is 25% of that rounded up to a whole GB, `processors` is
all of them, and `[experimental] autoMemoryReclaim` is `dropCache`. This workload is one process
with a 0.5B or 1.5B model plus vLLM. Host-RAM use is dominated by model loading and Python, and is
well under 16 GB (UNVERIFIED estimate; preflight records the peak). Recommendation:

```ini
[wsl2]
# host RAM minus about 8 GB for Windows: 32 GB host -> 24GB; 64 GB host -> 48GB (the default 50% is also fine)
memory=24GB
swap=16GB
```

A larger `memory=` does **not** raise the pinned-memory ceiling. Windows/WDDM sets that ceiling
(R6). vLLM's own warning text suggests raising `memory=`, but I could not find evidence that this
changes the pinned limit (UNVERIFIED).

## 9. Must be validated on the GPU box (input for `scripts/preflight.py`)

1. `nvidia-smi` (at `/usr/lib/wsl/lib/nvidia-smi`) shows `CUDA Version` >= 13.0, and
   `torch.version.cuda == "13.0"`.
2. `torch.cuda.get_device_capability() == (12, 0)` and `"sm_120" in torch.cuda.get_arch_list()`.
3. A bf16 matmul runs. A tiny vLLM generation with Qwen2.5-0.5B-Instruct logs the FLASH_ATTN
   backend. The second cold start is clearly faster than the first (R2).
4. TRL GRPO for 2 steps in colocate mode with sleep mode off. If sleep mode might be needed, repeat
   with it on and compare the outputs (R5).
5. A burn-in of at least 50 steps with no segfault (R12). Record free VRAM before and after (R8-R10).
6. `tests/test_trl_loss_match.py` on CUDA (R15).
7. `pytest -q` passes under WSL as well.

## 10. Notes for other tracks

* **trainer**:
  * In colocate mode TRL fixes most `LLM()` arguments: `max_num_batched_tokens=4096`,
    `logprobs_mode="processed_logprobs"`, `external_launcher`, and `seed=process_index // tp`
    (`vllm_generation.py:347-363`).
  * `vllm_gpu_memory_utilization` is a fraction of *total* VRAM (`vllm/v1/worker/utils.py:539-557`).
  * GRPOConfig defaults: `vllm_mode="colocate"`, `vllm_enable_sleep_mode=False`,
    `vllm_gpu_memory_utilization=0.3`, `vllm_model_impl="vllm"` (`grpo_config.py:594-656`).
  * Use the R4 wrapper to change the backend or `enforce_eager`.
* **evals**: set `VLLM_ENABLE_V1_MULTIPROCESSING=0` and `VLLM_USE_FLASHINFER_SAMPLER=0`, add a main
  guard, and pass `attention_backend` explicitly if needed (R4, R7).
* **refloss**: the GPU runs TRL's Triton log-prob kernels; the laptop runs the torch fallback (R15).
* **ops**:
  * Driver check (3.4).
  * `build-essential`.
  * Section 6's variables.
  * Section 8's `.wslconfig`.
  * Plan B/C commands (section 5).
  * Run `uv pip install` with `--torch-backend cu129` only for Plan C.

## 11. Sources

* PyPI JSON API and PEP 658 metadata for trl 1.14.2/1.15.0/1.16.0, vllm 0.30.0/0.31.0/0.32.0,
  torch 2.13.0, cuda-toolkit 13.0.3.0, humming-kernels 0.1.16, lm-eval 0.4.13, pytablewriter,
  typepy, python-dateutil, llguidance 1.7.6, triton 3.7.1 and flashinfer-*:
  `https://pypi.org/pypi/<name>/<version>/json`.
* Wheel contents (range-read): `torch-2.13.0-cp312-cp312-manylinux_2_28_x86_64.whl` (PyPI),
  `torch-2.13.0+cu129` (download.pytorch.org/whl/cu129),
  `vllm-0.31.0-cp38-abi3-manylinux_2_28_x86_64.whl` (PyPI), the `vllm-0.31.0+cu129` GitHub asset,
  `nvidia-cuda-nvcc-cu12 12.9.86`, and `nvidia-cuda-nvcc 13.4.92`.
* vLLM: https://github.com/vllm-project/vllm/releases/tag/v0.31.0 ;
  https://docs.vllm.ai/en/v0.31.0/getting_started/installation/gpu/ ; source at
  https://github.com/vllm-project/vllm/tree/v0.31.0 (files cited inline) ;
  https://github.com/vllm-project/flash-attention/blob/9cd61de38763d712bb6ce56e2a02cc2bf718c89f/CMakeLists.txt
* TRL: https://github.com/huggingface/trl/releases (v1.14.0, v1.15.0, v1.16.0) ;
  https://huggingface.co/docs/trl/v1.16.0/en/vllm_integration
* PyTorch: https://github.com/pytorch/pytorch/blob/v2.13.0/.github/scripts/generate_binary_build_matrix.py ;
  https://github.com/pytorch/pytorch/blob/v2.13.0/.ci/manywheel/build_env_setup.py ;
  https://download.pytorch.org/whl/cu128/torch/ ; https://download.pytorch.org/whl/cu129/torch/
* Triton: https://github.com/triton-lang/triton/tree/v3.7.1 (`cmake/nvidia-toolchain-version.json`,
  `third_party/nvidia/backend/compiler.py`, `driver.py`, `python/triton/knobs.py`,
  `python/triton/runtime/build.py`) ; PRs #9734 and #9755 ;
  https://github.com/pytorch/pytorch/issues/176426
* FlashInfer: https://github.com/flashinfer-ai/flashinfer/blob/v0.7.0.post1/flashinfer/jit/cpp_ext.py
* NVIDIA: https://docs.nvidia.com/cuda/archive/13.0.2/cuda-toolkit-release-notes/index.html ;
  https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html ;
  https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html ;
  https://docs.nvidia.com/cuda/wsl-user-guide/index.html ;
  https://us.download.nvidia.com/Windows/580.88/580.88-win11-win10-release-notes.pdf ;
  https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html ;
  https://forums.developer.nvidia.com/t/change-limit-of-50-for-cudahostalloc-pinned-memory-on-windows-10-11/228235
* Microsoft: https://learn.microsoft.com/en-us/windows/wsl/wsl-config ;
  https://learn.microsoft.com/en-us/windows/wsl/filesystems ;
  https://github.com/microsoft/WSL/issues/40401
* Issues and PRs cited in section 7: vllm-project/vllm #37242, #42987, #44732, #48680, #59228,
  #63271 ; QuixiAI/SlimServe#91 ; NVIDIA forum thread 381943.
