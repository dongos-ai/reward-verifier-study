#!/usr/bin/env bash
# setup_wsl.sh - build the GPU environment for rhp inside WSL2 Ubuntu 24.04 (or on native Linux).
#
# Steps. Re-running the script is safe: steps 3 and 4 skip what is already in place, step 5 only re-checks the
# installed packages against the lock, step 6 rewrites scripts/env.sh, and step 7 runs the tests again
# (--skip-tests leaves them out).
#   1. platform: Linux x86_64; WSL2 (not WSL1) or native Linux; Ubuntu 24.04 recommended; the repository
#      on the Linux filesystem, never under /mnt/c (docs/ENV_NOTES.md R16); the system packages below;
#   2. NVIDIA driver: nvidia-smi must work and its "CUDA Version" must cover the lock's CUDA runtime
#      (13.0 for the default and fallback locks = Windows driver >= 580.88; 12.9 for --cu129 = >= 576.02);
#   3. uv (pinned version) at user level: pip-installed into a bootstrap venv made with the system python3,
#      so no `curl | sh`; only if that fails, and after printing a notice, uv's official installer script;
#   4. CPython 3.12 (pinned patch release) via uv, and .venv in the repository root;
#   5. the pinned lock (default requirements/gpu.lock.txt) and the project itself (editable, no deps);
#   6. scripts/env.sh: the environment variables of docs/ENV_NOTES.md section 6, HF cache inside the
#      repository; the Makefile and docs/RUNBOOK.md source it. It sources scripts/env.local.sh last, if that
#      exists: put your own additions there, since this step rewrites env.sh and never touches env.local.sh;
#   7. the CPU tests (`make test-cpu`: no GPU, no vLLM start); the GPU tests run later with `make test`, after
#      `make preflight-gpu` has checked the GPU (docs/MAIN_PC_SETUP.md sections 4-5). Then the next steps,
#      including the Plan B command.
# It never runs sudo. When system packages are missing it prints the apt-get line and stops.
#
# Usage:  bash scripts/setup_wsl.sh [options]
#   --fallback        Plan B lock: requirements/gpu.fallback.lock.txt (TRL 1.14.2 + vLLM 0.30.0, same torch)
#   --cu129           Plan C lock: requirements/gpu.cu129.lock.txt with --torch-backend cu129 (driver >= 576.02)
#   --recreate-venv   delete .venv and build it again (needed when switching locks)
#   --skip-tests      do not run the CPU tests at the end
#   --skip-gpu-check  build the environment without a working NVIDIA driver (the GPU stages will fail later)
#   -h, --help        show this help
# Details and troubleshooting: docs/MAIN_PC_SETUP.md.
set -euo pipefail

UV_VERSION="0.13.6"          # the uv that compiled the locks (docs/ENV_NOTES.md)
PYTHON_VERSION="3.12.16"     # what uv 0.13.6 resolves "3.12" to (docs/ENV_NOTES.md section 5)
APT_LINE="sudo apt-get update && sudo apt-get install -y build-essential python3-venv git curl ca-certificates tmux"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
VENV="$REPO_ROOT/.venv"
LOCK_REL="requirements/gpu.lock.txt"
TORCH_BACKEND=""
NEED_CUDA="13.0"
NEED_WINDOWS_DRIVER="580.88"
RECREATE=0
RUN_TESTS=1
GPU_CHECK=1
IS_WSL=0

info() { printf '\033[1;34m[setup]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[setup] WARNING:\033[0m %s\n' "$*" >&2; }
die() { printf '\033[1;31m[setup] ERROR:\033[0m %s\n' "$*" >&2; exit 1; }
step() { printf '\n\033[1m== %s\033[0m\n' "$*"; }

usage() { sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; }

# version_ge A B: true when dotted version A >= B (numeric, field by field)
version_ge() { [[ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -n1)" == "$2" ]]; }

parse_args() {
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --fallback) LOCK_REL="requirements/gpu.fallback.lock.txt" ;;
            --cu129) LOCK_REL="requirements/gpu.cu129.lock.txt"; TORCH_BACKEND="cu129"; NEED_CUDA="12.9"; NEED_WINDOWS_DRIVER="576.02" ;;
            --recreate-venv) RECREATE=1 ;;
            --skip-tests) RUN_TESTS=0 ;;
            --skip-gpu-check) GPU_CHECK=0 ;;
            -h|--help) usage; exit 0 ;;
            *) usage >&2; die "unknown option: $1" ;;
        esac
        shift
    done
    [[ -f "$REPO_ROOT/$LOCK_REL" ]] || die "lock file $LOCK_REL not found in $REPO_ROOT"
}

check_platform() {
    step "1/7 platform"
    [[ "$(uname -s)" == "Linux" ]] || die "run this inside WSL2 Ubuntu or on Linux (found $(uname -s))"
    [[ "$(uname -m)" == "x86_64" ]] || die "the pinned wheels are x86_64 only (found $(uname -m))"
    local osrelease
    osrelease="$(cat /proc/sys/kernel/osrelease 2>/dev/null || true)"
    if grep -qi 'microsoft\|wsl' <<<"$osrelease"; then
        grep -qi 'wsl2\|microsoft-standard' <<<"$osrelease" \
            || die "this is WSL1 (kernel $osrelease), which has no GPU access. In Windows PowerShell run: wsl --set-version Ubuntu-24.04 2"
        IS_WSL=1
        info "WSL2 detected (kernel $osrelease)"
        [[ -e /dev/dxg ]] || die "/dev/dxg is missing: WSL has no GPU access. Update the Windows NVIDIA driver, run 'wsl --update' in Windows, reboot."
    else
        info "native Linux (kernel $osrelease)"
    fi
    if [[ -r /etc/os-release ]]; then
        local os_id os_version os_name
        os_id="$(. /etc/os-release && echo "${ID:-}")"
        os_version="$(. /etc/os-release && echo "${VERSION_ID:-}")"
        os_name="$(. /etc/os-release && echo "${PRETTY_NAME:-unknown}")"
        if [[ "$os_id" == "ubuntu" && "$os_version" == "24.04" ]]; then
            info "$os_name"
        else
            warn "$os_name: these scripts were written for Ubuntu 24.04 (other glibc >= 2.31 distros should work)"
        fi
    fi
    case "$REPO_ROOT" in
        /mnt/[a-zA-Z]/*)
            die "the repository is on the Windows drive ($REPO_ROOT): installs and training there are very slow (R16).
       Extract the bundle into your Linux home instead, e.g.:  cd ~ && tar -xzf /mnt/c/Users/<you>/Downloads/rhp-bundle-YYYYMMDD.tar.gz
       then run:  cd ~/reward-hack-patching && bash scripts/setup_wsl.sh" ;;
    esac
    info "repository: $REPO_ROOT"

    local missing=()
    command -v gcc >/dev/null 2>&1 || missing+=("gcc (build-essential; Triton needs a C compiler, R13)")
    command -v make >/dev/null 2>&1 || missing+=("make (build-essential)")
    command -v python3 >/dev/null 2>&1 || missing+=("python3")
    if command -v python3 >/dev/null 2>&1 && ! python3 -c 'import ensurepip, venv' >/dev/null 2>&1; then
        missing+=("python3-venv (to bootstrap uv without curl | sh)")
    fi
    command -v git >/dev/null 2>&1 || missing+=("git (run provenance and the pre-registration freeze)")
    command -v curl >/dev/null 2>&1 || missing+=("curl")
    if [[ ${#missing[@]} -gt 0 ]]; then
        printf '  missing: %s\n' "${missing[@]}" >&2
        die "install the system packages first (this script never uses sudo):
       $APT_LINE"
    fi
    command -v tmux >/dev/null 2>&1 || warn "tmux is not installed; it keeps overnight runs alive when the terminal closes ($APT_LINE)"
}

check_driver() {
    step "2/7 NVIDIA driver"
    if [[ "$GPU_CHECK" -eq 0 ]]; then
        warn "--skip-gpu-check: not checking the driver; the GPU stages of preflight will tell you what is wrong"
        return
    fi
    local smi=""
    if command -v nvidia-smi >/dev/null 2>&1; then
        smi="$(command -v nvidia-smi)"
    elif [[ -x /usr/lib/wsl/lib/nvidia-smi ]]; then
        smi="/usr/lib/wsl/lib/nvidia-smi"
    fi
    if [[ -z "$smi" ]]; then
        if [[ "$IS_WSL" -eq 1 ]]; then
            die "nvidia-smi not found. Install or update the NVIDIA driver in WINDOWS (>= $NEED_WINDOWS_DRIVER), run 'wsl --update', reboot. Never install a Linux NVIDIA driver inside WSL."
        fi
        die "nvidia-smi not found: install an NVIDIA driver with CUDA >= $NEED_CUDA support (R580 for CUDA 13)."
    fi
    local out cuda driver
    out="$("$smi" 2>&1)" || die "nvidia-smi failed:
$out
Update the NVIDIA driver (Windows >= $NEED_WINDOWS_DRIVER under WSL2), run 'wsl --update' in Windows, reboot."
    # Older drivers print "Driver Version: ... CUDA Version: X.Y"; newer ones (616.92 under WSL2, nvidia-smi
    # 615.71.08) label the same two fields "KMD Version: ... CUDA UMD Version: X.Y".
    cuda="$(sed -n 's/.*CUDA \(UMD \)\{0,1\}Version: *\([0-9][0-9]*\.[0-9][0-9]*\).*/\2/p' <<<"$out" | head -n1)"
    driver="$(sed -n 's/.*\(Driver\|KMD\) Version: *\([0-9][0-9.]*\).*/\2/p' <<<"$out" | head -n1)"
    [[ -n "$cuda" ]] || die "could not read 'CUDA Version' (or 'CUDA UMD Version') from nvidia-smi output:
$out"
    info "driver ${driver:-?}, supports CUDA <= $cuda; $LOCK_REL needs CUDA $NEED_CUDA"
    if ! version_ge "$cuda" "$NEED_CUDA"; then
        if [[ "$NEED_CUDA" == "13.0" ]]; then
            die "the driver is too old for $LOCK_REL (R1). Update the Windows NVIDIA driver to >= $NEED_WINDOWS_DRIVER (Game Ready or Studio) and reboot.
       If you cannot update it, use Plan C:  bash scripts/setup_wsl.sh --cu129   (needs >= 576.02, docs/ENV_NOTES.md 3.5)"
        fi
        die "the driver supports only CUDA $cuda; Plan C needs >= $NEED_CUDA (Windows driver >= $NEED_WINDOWS_DRIVER)."
    fi
    if [[ "$IS_WSL" -eq 1 ]]; then
        [[ -e /usr/lib/wsl/lib/libcuda.so.1 ]] \
            || die "/usr/lib/wsl/lib/libcuda.so.1 is missing: update the Windows driver and run 'wsl --update'."
        if dpkg-query -W -f='${Status}\n' 'nvidia-driver-*' 2>/dev/null | grep -q 'install ok installed'; then
            warn "a Linux nvidia-driver package is installed inside WSL; NVIDIA says not to (it can shadow libcuda). Consider: sudo apt-get remove 'nvidia-driver-*'"
        fi
    fi
    local gpu
    gpu="$("$smi" --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -n1 || true)"
    # an if, not `[[ ... ]] && info`: as a function's last command a false test would return 1 and set -e
    # would end the script without a message
    if [[ -n "$gpu" ]]; then
        info "GPU: $gpu"
    fi
}

UV_HOME="${RHP_UV_HOME:-$HOME/.local/share/rhp-uv/$UV_VERSION}"
UV_BIN=""

uv_ok() { [[ -x "$1" ]] && [[ "$("$1" --version 2>/dev/null | awk '{print $2}')" == "$UV_VERSION" ]]; }

ensure_uv() {
    step "3/7 uv $UV_VERSION"
    local candidate
    for candidate in "$UV_HOME/bin/uv" "$UV_HOME/bin/bin/uv"; do
        if uv_ok "$candidate"; then
            UV_BIN="$candidate"
            info "uv $UV_VERSION already installed at $UV_BIN"
            link_uv
            return
        fi
    done
    info "installing uv $UV_VERSION with pip into a bootstrap venv at $UV_HOME"
    mkdir -p "$(dirname "$UV_HOME")"
    if python3 -m venv --clear "$UV_HOME" \
        && "$UV_HOME/bin/python" -m pip install --disable-pip-version-check --no-input --quiet "uv==$UV_VERSION" \
        && uv_ok "$UV_HOME/bin/uv"; then
        UV_BIN="$UV_HOME/bin/uv"
    else
        warn "NOTICE: installing uv with pip failed. Falling back to uv's official installer script,"
        warn "        downloaded from https://astral.sh/uv/$UV_VERSION/install.sh and run with sh."
        warn "        It installs only the uv binary into $UV_HOME/bin and does not edit your shell profile."
        warn "        Press Ctrl-C within 10 s to stop here."
        sleep 10
        local script
        script="$(mktemp)"
        curl -LsSf "https://astral.sh/uv/$UV_VERSION/install.sh" -o "$script"
        env UV_INSTALL_DIR="$UV_HOME/bin" UV_NO_MODIFY_PATH=1 sh "$script"
        rm -f "$script"
        for candidate in "$UV_HOME/bin/uv" "$UV_HOME/bin/bin/uv"; do
            uv_ok "$candidate" && UV_BIN="$candidate" && break
        done
        [[ -n "$UV_BIN" ]] || die "uv $UV_VERSION could not be installed (see the messages above)"
    fi
    info "uv: $("$UV_BIN" --version)"
    link_uv
}

link_uv() {
    # Offer `uv` on PATH for manual use, without replacing a uv the user already has.
    mkdir -p "$HOME/.local/bin"
    if [[ ! -e "$HOME/.local/bin/uv" && ! -L "$HOME/.local/bin/uv" ]]; then
        ln -s "$UV_BIN" "$HOME/.local/bin/uv"
        info "linked $HOME/.local/bin/uv -> $UV_BIN (Ubuntu puts ~/.local/bin on PATH at the next login)"
    fi
}

ensure_venv() {
    step "4/7 Python $PYTHON_VERSION and .venv"
    # uv-managed CPython only: Ubuntu's own python3 (3.12.3) must never end up in .venv
    export UV_PYTHON_PREFERENCE=only-managed
    "$UV_BIN" python install "$PYTHON_VERSION"
    if [[ -x "$VENV/bin/python" ]]; then
        local have built_from=""
        have="$("$VENV/bin/python" -c 'import platform; print(platform.python_version())' 2>/dev/null || echo broken)"
        [[ -f "$VENV/.rhp-lock" ]] && built_from="$(cat "$VENV/.rhp-lock")"
        if [[ "$RECREATE" -eq 0 && "$have" != "$PYTHON_VERSION" ]]; then
            die ".venv has Python $have, expected $PYTHON_VERSION. Re-run with --recreate-venv."
        fi
        if [[ "$RECREATE" -eq 0 && -n "$built_from" && "$built_from" != "$LOCK_REL" ]]; then
            die ".venv was built from $built_from, not $LOCK_REL. Switching locks needs a fresh venv: re-run with --recreate-venv."
        fi
    fi
    if [[ "$RECREATE" -eq 1 && -e "$VENV" ]]; then
        info "--recreate-venv: removing $VENV"
        rm -rf -- "$VENV"
    fi
    if [[ ! -x "$VENV/bin/python" ]]; then
        "$UV_BIN" venv --python "$PYTHON_VERSION" "$VENV"
    else
        info ".venv exists ($("$VENV/bin/python" --version))"
    fi
}

install_packages() {
    step "5/7 packages from $LOCK_REL"
    info "the first install downloads about 8-10 GB (torch, CUDA libraries, vLLM); later runs only check"
    local args=(pip install --python "$VENV/bin/python" -r "$REPO_ROOT/$LOCK_REL")
    [[ -n "$TORCH_BACKEND" ]] && args+=(--torch-backend "$TORCH_BACKEND")
    UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-300}" "$UV_BIN" "${args[@]}"
    "$UV_BIN" pip install --python "$VENV/bin/python" -e "$REPO_ROOT" --no-deps
    printf '%s\n' "$LOCK_REL" > "$VENV/.rhp-lock"
    if ! "$UV_BIN" pip check --python "$VENV/bin/python"; then
        warn "uv pip check reports conflicts (see above); preflight's env stage lists every difference from the lock"
    fi
}

write_env_sh() {
    step "6/7 scripts/env.sh"
    local target="$REPO_ROOT/scripts/env.sh" tmp
    tmp="$(mktemp "$target.XXXXXX")"
    {
        cat <<'EOF'
#!/usr/bin/env bash
# Environment for running rhp on the GPU box. Generated by scripts/setup_wsl.sh (re-running it rewrites
# this file; it is machine specific and never bundled). Source it, do not execute it, in every new shell:
#     source scripts/env.sh
# The values and reasons are in docs/ENV_NOTES.md section 6; R-numbers refer to its risk register.
# Do not edit this file: put your own lines into scripts/env.local.sh, which is sourced at the end and which
# setup never writes (also machine specific and never bundled).
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    echo "scripts/env.sh must be sourced, not executed:  source scripts/env.sh" >&2
    exit 1
fi
RHP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
export RHP_ROOT
EOF
        printf 'export RHP_LOCK_FILE=%q   # the lock this venv was built from (preflight checks against it)\n' "$LOCK_REL"
        cat <<'EOF'

# The project venv (what `source .venv/bin/activate` does, without changing the prompt).
export VIRTUAL_ENV="$RHP_ROOT/.venv"
case ":$PATH:" in
    *":$VIRTUAL_ENV/bin:"*) ;;
    *) export PATH="$VIRTUAL_ENV/bin:$PATH" ;;
esac
unset PYTHONHOME
export PYTHONUNBUFFERED=1                    # logs captured by run_grid.py appear in real time

# Hugging Face cache inside the repository, on the Linux filesystem (R16); never bundled.
export HF_HOME="$RHP_ROOT/.cache/hf"
export HF_HUB_DISABLE_TELEMETRY=1

# vLLM
export VLLM_USE_FLASHINFER_SAMPLER=0         # FlashInfer is JIT-only and needs nvcc (R3)
export VLLM_WORKER_MULTIPROC_METHOD=spawn    # vLLM forces spawn under WSL anyway (R7); this silences the warning
export VLLM_ENABLE_V1_MULTIPROCESSING=0      # standalone vLLM (evals, lm-eval) runs its engine in-process (R7);
                                             # TRL's colocate mode sets the same value itself
# Leave unset: VLLM_WSL2_ENABLE_PIN_MEMORY (R6) and VLLM_USE_V2_MODEL_RUNNER (R14). vLLM 0.31.0 has no
# VLLM_ATTENTION_BACKEND variable; the backend is an engine argument (R4).

# CUDA and Triton
export CUDA_CACHE_MAXSIZE=4294967296         # keep the JIT-compiled FlashAttention-2 kernels (R2); 4 GiB is the maximum
# Only if fragmentation OOMs appear (ENV_NOTES section 6):
# export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
EOF
        if [[ "$IS_WSL" -eq 1 ]]; then
            printf 'export TRITON_LIBCUDA_PATH=/usr/lib/wsl/lib  # where WSL2 keeps libcuda.so.1 (R13)\n'
        fi
        if [[ -n "$TORCH_BACKEND" ]]; then
            cat <<'EOF'
# Plan C only, if Triton kernels fail on the CUDA 12.9 driver (ENV_NOTES 3.5, R18): put this line into
# scripts/env.local.sh (not here: re-running setup rewrites this file):
# export TRITON_PTXAS_BLACKWELL_PATH="$VIRTUAL_ENV/lib/python3.12/site-packages/nvidia/cuda_nvcc/bin/ptxas"
EOF
        fi
        cat <<'EOF'

# Machine-specific additions that survive re-running setup (docs/MAIN_PC_SETUP.md 3.5).
if [[ -f "$RHP_ROOT/scripts/env.local.sh" ]]; then
    source "$RHP_ROOT/scripts/env.local.sh"
fi
EOF
    } > "$tmp"
    chmod 644 "$tmp"
    mv "$tmp" "$target"
    info "wrote $target"
}

run_tests() {
    step "7/7 CPU tests"
    if [[ "$RUN_TESTS" -eq 0 ]]; then
        info "--skip-tests: run them later with:  source scripts/env.sh && make test-cpu"
        return
    fi
    # The same command as `make test-cpu`. The gpu-marked tests start vLLM several times (the first start
    # JIT-compiles FlashAttention-2 for 5-30 minutes, R2) and get no VRAM watchdog here, so they wait for
    # `make test` after `make preflight-gpu`. An empty CUDA_VISIBLE_DEVICES hides the GPU from the rest too:
    # rhp.train trains on the GPU whenever torch sees one.
    info "pytest -m 'not gpu' with the GPU hidden (about 10-15 minutes; the CPU smoke tests download the Qwen tokenizer into .cache/hf)"
    if ! (cd "$REPO_ROOT" && source scripts/env.sh && CUDA_VISIBLE_DEVICES= python -m pytest -q -m "not gpu"); then
        die "the environment is installed, but some tests failed (output above). See docs/MAIN_PC_SETUP.md section 4 before running preflight."
    fi
}

next_steps() {
    local plan_b
    if [[ "$LOCK_REL" == "requirements/gpu.lock.txt" ]]; then
        plan_b="Plan B, if the default TRL/vLLM pair fails (docs/RUNBOOK.md section 9, 'vLLM start failure'):
    bash scripts/setup_wsl.sh --fallback --recreate-venv"
    else
        plan_b="Back to the default lock (requirements/gpu.lock.txt):
    bash scripts/setup_wsl.sh --recreate-venv"
    fi
    cat <<EOF

Setup complete ($LOCK_REL). Next, in this and every new shell:
    cd $REPO_ROOT && source scripts/env.sh
    make preflight         # env, system and GPU checks (about a minute)
    make preflight-gpu     # adds two vLLM starts and a 3-step GRPO smoke run (the first vLLM start can take 10+ min)
    make test              # the full suite, GPU tests included, once preflight-gpu ends with "no FAIL"
    make burn-in N=50      # 50 GRPO steps (R12)
See docs/MAIN_PC_SETUP.md sections 4-5 for what each line means.
$plan_b
EOF
}

main() {
    parse_args "$@"
    check_platform
    check_driver
    ensure_uv
    ensure_venv
    install_packages
    write_env_sh
    run_tests
    next_steps
}

main "$@"
