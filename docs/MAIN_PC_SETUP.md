# Setting up the reward verifier study

## 1. Choose a path

**Inspect the study.** From the root of the [public repository](https://github.com/dongos-ai/reward-verifier-study), run `python scripts/verify_results.py` with Python 3.12. This path uses the standard library and the published endpoints. It does not start training. Save `git rev-parse HEAD` with your output so others can identify the snapshot.

**Test the implementation.** Start in a fresh Python 3.12 virtual environment. The full CPU suite includes a small training smoke test. Allow network access on the first run to cache public tokenizer and dataset files. No provider key is needed.

```bash
python -m pip install -r requirements/dev-cpu.txt
python -m pip install --no-deps -e .
python -m pytest -q
```

**Train new models.** The remaining steps are for an x86-64 Linux GPU machine or Ubuntu 24.04 under WSL2. Use a separate checkout for the GPU environment. The [reproduction guide](REPRODUCTION.md) explains which analyses require the original evidence archive. Anyone who received that archive should verify its checksums before use.

## 2. Check the Windows host (WSL2 only)

Start PowerShell in the project root. The [host checker](../scripts/windows_host_setup.ps1) inspects the driver, GPU memory, virtualization, installed distributions and disk space. Each of these examples starts from the root and only prints proposed settings.

Run the default check first.

```powershell
cd .\scripts
.\windows_host_setup.ps1
```

To preview a specific memory and swap budget in a new PowerShell session, supply values in GB.

```powershell
cd .\scripts
.\windows_host_setup.ps1 -MemoryGB 12 -SwapGB 16
```

To see how a CPU cap would change the recommendation, open another session and choose a processor count suitable for your host.

```powershell
cd .\scripts
.\windows_host_setup.ps1 -Processors 8
```

Review any failures before continuing. No changes to Windows settings are required to inspect the study.

## 3. Prepare Linux

1. For WSL, confirm that the Ubuntu distribution uses WSL version 2.
2. Start the Linux shell as a regular user.
3. Run `nvidia-smi` inside Linux. Confirm that the driver supports the CUDA runtime of the chosen lock. See the [environment notes](ENV_NOTES.md).
4. Check disk space for model downloads, checkpoints and evaluation logs.
5. On a fresh Ubuntu system, install the missing prerequisites if needed.

```bash
sudo apt-get update && sudo apt-get install -y build-essential python3-venv git curl ca-certificates tmux
```

### 3.6. Put the checkout on the Linux filesystem

Use a new directory under the Linux home folder. The [runbook](RUNBOOK.md) uses the original working directory name. Avoid Windows-mounted paths such as `/mnt/c`.

```bash
cd ~
git clone https://github.com/dongos-ai/reward-verifier-study.git reward-hack-patching
cd reward-hack-patching
git rev-parse HEAD
```

## 4. Build the environment

Review the [setup script](../scripts/setup_wsl.sh) and chosen lock, then run the setup target in the new checkout. It creates the virtual environment, writes `scripts/env.sh` and runs the CPU tests.

```bash
make setup
```

## 5. Check the GPU before launching experiments

Run preflight on an available GPU. It checks the environment and exercises the model stack. If the check fails, use its diagnostic and the [environment notes](ENV_NOTES.md) before retrying.

```bash
make preflight-gpu && make test
```

Follow the [runbook](RUNBOOK.md) for the pilot sequence and evaluation criteria. Keep new run directories and reports separate from the published measurements.
