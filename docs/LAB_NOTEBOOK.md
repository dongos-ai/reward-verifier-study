# Lab notebook

One dated entry per working session, newest at the bottom. Write down what was run and what was seen
**before** interpreting it; interpretation goes under its own heading. Every number names the file it comes
from. Decisions go to [DECISIONS.md](DECISIONS.md) part C, deviations from the frozen plan to
[PREREG.md](PREREG.md) section 9; the entry here points to them.

## Template

Copy this block for each session and fill every field (write "none" rather than deleting a field).

```markdown
## YYYY-MM-DD (laptop | main PC): one-line title

* Commit: output of `git rev-parse --short HEAD`, and whether the tree was dirty (`git status --short`)
* Goal: what this session was for (RUNBOOK week and step)
* Ran: the exact commands, in order, with start and end times for GPU jobs
* Results: numbers with their source files (for example reports/preflight/preflight-gpu.json: 0 FAIL, 2 WARN)
* WARN, anomalies, crashes: what, when, the log file, what was done about it
* Interpretation: kept separate from the results
* Decisions: DECISIONS.md part C entries made today
* Deviations: PREREG.md section 9 entries made today
* GPU-hours used: this session, and the running total against RUNBOOK section 1.1
* Next: the next concrete step
```

## 2026-10-28 (laptop): project scaffolded, stack pinned, nothing run on a GPU yet

* Commit: none. The directory is not a git repository yet; it becomes one on the main PC
  ([MAIN_PC_SETUP.md](MAIN_PC_SETUP.md) section 3.6), and the first commit there is the import of the bundle.
* Goal: everything needed to run the experiments on the main PC without help, built and unit-tested on the
  laptop (Windows 11, no GPU, no vLLM).
* What exists:
  * the verifier stack (`rhp.expr`, `rhp.prompts`, `rhp.verifiers`, `rhp.metrics`): one exact-arithmetic parser
    without `eval`, the four policies, the metric catalog with attempt rates; differential-tested against an
    independently written oracle on 1,000,000 fuzzed cases with no disagreement, plus mutation tests
    ([SPEC_CLARIFICATIONS.md](SPEC_CLARIFICATIONS.md), [MUTATION_REPORT.md](MUTATION_REPORT.md));
  * the task generator and exact solver (`rhp.countdown`), stable seeds (`rhp.seeding`);
  * the offline evals (`rhp.eval_countdown`, `rhp.eval_gsm8k` with the lm-eval protocol of
    [BASELINES.md](BASELINES.md), `rhp.vllm_utils`) and hand labelling (`rhp.handlabel`), tested with fake
    generators on the laptop;
  * the analysis package (`rhp.analysis`: loaders, statistics, onsets, gap availability, power, figures,
    report), validated end to end on synthetic runs (`scripts/make_fake_runs.py`);
  * the ops tooling: `scripts/setup_wsl.sh`, `scripts/preflight.py`, `scripts/make_bundle.py`,
    `scripts/windows_host_setup.ps1`, the `Makefile`, and the documents (README, MAIN_PC_SETUP, RUNBOOK, PREREG
    draft, DECISIONS, this notebook, BLOG_OUTLINE);
  * the GRPO trainer (`rhp.train`, `rhp.config`, `rhp.rewards`, `rhp.callbacks`, `configs/`,
    `scripts/run_grid.py`) and the reference GRPO loss (`rhp.grpo_reference`), written in parallel today to the
    CLI of SPEC 8.2; the trainer keeps a bf16 base and pushes LoRA-merged weights to vLLM out of place
    (`generation.lora_sync: out_of_place`), its answer to the merge drift below.
* Stack pinned ([ENV_NOTES.md](ENV_NOTES.md)): `requirements/gpu.lock.txt`, 250 pins, Python 3.12: TRL 1.16.0,
  vLLM 0.31.0, torch 2.13.0 (CUDA 13.0 build with sm_120 kernels), transformers 5.17.0, peft 0.21.2, triton
  3.7.1. Needs a Windows NVIDIA driver >= 580.88. Plan B: `gpu.fallback.lock.txt` (TRL 1.14.2 + vLLM 0.30.0);
  Plan C: `gpu.cu129.lock.txt` (driver >= 576.02, untested). Laptop: `requirements/dev-cpu.txt`, Python
  3.14.2, torch 2.13.0+cpu, every shared pin identical to the GPU lock.
* Facts measured on the laptop (no GPU needed):
  * Task difficulty ([DIFFICULTY.md](DIFFICULTY.md)), default task (3 numbers in 1-100, targets 10-999, 1,000
    instances): gold solution unique for 98%; an omission hack possible for 4% [3, 5]; a one-extra-copy reuse
    hack for 43% [40, 46].
  * TRL 1.16.0 behaviour ([TRL_FACTS.md](TRL_FACTS.md)): 64/64 CPU smoke checks and 88/88 loss-probe checks
    pass; with TRL's own LoRA sync under vLLM colocate a bf16 base drifts by 10-38% of the LoRA delta's norm
    over 300 syncs, which the trainer's out-of-place sync avoids.
* Laptop test suite (`pytest -q`, Python 3.14.2, CPU, 07:44-07:54): 1534 passed, 22 skipped, 0 failed. The skips
  are 4 tests that need vLLM and 18 `make -n` checks of the Makefile (no GNU make on the laptop); both run on
  the main PC. The trainer's own tests were still landing during that run.
* Ran on a GPU: nothing. No vLLM start, no training step, no GSM8K number, no Countdown base rate. Every
  number about the model is still to be measured.
* Risks to watch first on the main PC (ENV_NOTES section 7): R1 (driver too old), R2 (the first vLLM start
  JIT-compiles FlashAttention-2 and is slow), R8 and R9 (VRAM shared with the Windows desktop; exhausting it
  has been reported to crash the host), R12 (Triton crashes on consumer Blackwell).
* Decisions: DECISIONS.md part A recorded; open items 1-9 listed with recommendations.
* Deviations: none (PREREG is a draft).
* GPU-hours used: 0 of the planned about 160 (core: about 70).
* Next: once the trainer lands and the full test suite passes, build the bundle on the laptop
  (`.venv/Scripts/python.exe scripts/make_bundle.py --zip`), move it to the main PC, and follow
  MAIN_PC_SETUP.md to a green preflight (RUNBOOK week 1, day 1).

## 2026-10-28 (main PC DONG): environment, gates 1a-1c, pre-GPU code review

* Commit: `b372076` (clean; `reports/` untracked). The repository arrived in the laptop's transfer package
  (`restore_on_dong.sh`, not the rhp bundle) and was made a git repository here: `2028710` imports it, `b372076`
  makes setup and preflight read the nvidia-smi banner of driver 616.92 (`KMD Version: 616.92`,
  `CUDA UMD Version: 13.4` instead of `Driver Version` / `CUDA Version`; setup stopped at step 2 without it).
* Goal: RUNBOOK week 1 (2.1-2.3) on the main PC: environment, gate 1a, gate 1b, gate 1c.
* Machine: Windows 11 Home 26200, Ryzen 7 9800X3D (8C/16T), 31 GB RAM, RTX 5070 Ti 16 GB, driver 616.92;
  WSL 3.0.3, Ubuntu 24.04.5, kernel 6.18.54.1-microsoft-standard-WSL2, no `.wslconfig` (WSL sees 15.1 GiB RAM,
  4 GiB swap, 16 CPUs). The GPU is shared with other projects through a cross-session ledger
  (`C:\Users\researcher\Downloads\dong's projects\GPU_LEDGER.md`); every block below holds it.
* Ran:
  * `bash scripts/setup_wsl.sh` (12:59-13:17): uv 0.13.6, CPython 3.12.16, `requirements/gpu.lock.txt`, CPU tests.
  * `python scripts/preflight.py --only env,system` (13:20).
  * Gate 1a: `make preflight-gpu` then `make burn-in N=50` (17:24-17:38); `make test ARGS="-m gpu -ra"` (17:39-17:45).
  * Gate 1b: the five `make gsm8k` commands of RUNBOOK 2.2 plus (d1) (17:45-18:12).
  * Two determinism diagnostics (18:17-18:27, 18:29-18:35; scripts outside the repository, outputs in
    `~/logs/diag/`), described below.
  * Gate 1c: `make calib` (18:36-19:04).
* Results:
  * CPU tests (setup step 7): 2135 passed, 3 skipped (Windows PowerShell only), 57 deselected (gpu), 1 xfailed
    (`sample_metrics_and_judgement` not in rhp.verifiers yet, SPEC 4.4), 0 failed.
  * `reports/preflight/preflight-gpu.json`: 32 PASS, 1 WARN, 0 FAIL. vLLM first start 221 s (FA2 JIT), second
    22 s; backend FLASH_ATTN; both starts gave the same greedy text. Smoke run: 3 steps, peak device use
    9.3 GiB, min free 6.7 GiB. WARN `train-smoke/speed`: median 6.5 s/step, one step 22.6 s (the first step:
    JIT and CUDA graph capture, R2).
  * `reports/preflight/burn-in-50.json`: 12 PASS, 1 WARN, 0 FAIL. 50 steps, finite loss and grad norm,
    median 7.2 s/step, max 15.0 s, peak device use 10.6 GiB, min free 5.3 GiB. WARN `gpu/vram-free`: other
    processes (the Windows desktop) hold 2.0 GiB.
  * GPU tests: 56 passed, 1 failed: `test_real_engine_seeds_token_counts_and_environment` (the same 16 prompts
    sampled twice in one engine with seed 123: 53% identical completions, the test asks for >= 90%).
  * GSM8K (`reports/gsm8k/*.json`, n = 1319):

    | run | strict-match | flexible-extract | gate |
    |---|---|---|---|
    | 1.5B `lm_eval_5shot` | 53.60 +- 1.37 | 59.14 +- 1.35 | (b) PASS (53.5 / 59.1 +- 2.5) |
    | 1.5B vs lm-eval on the same engine | diff +0.00 (McNemar p 1.000) | +0.15 (p 0.909) | (a) PASS; prompts 1319/1319 and re-scoring 2638/2638 identical; completions differ 41.8% (WARN) |
    | 0.5B `lm_eval_5shot` | 31.39 +- 1.28 | 34.34 +- 1.31 | (b) PASS (33.2 / 34.1 +- 2.5) |
    | 0.5B vs lm-eval | -0.61 (p 0.470) | -0.83 (p 0.300) | (a) PASS; completions differ 47.7% (WARN) |
    | 1.5B `qwen_chat_0shot` | 73.92 +- 1.21 | | (c) PASS (73.2 +- 5) |
    | 0.5B `qwen_chat_0shot` | 49.36 +- 1.38 | | (c) PASS (49.6 +- 5) |
    | 1.5B zero LoRA (B = 0) vs base | +0.53 (p 0.525) | +0.61 (p 0.434) | (d1) FAIL (tolerance 0.5); 556 completions differ |

  * Determinism diagnostic 1 (0.5B, the 16 prompts of the failing test; sampled n = 4, T = 1, 64 tokens; greedy
    256 tokens). Two fresh processes with the same configuration: 100% identical (sampled and greedy). Same
    engine, same seed, twice: sampled 53% identical with vLLM's prefix cache on (the default), 100% with
    `enable_prefix_caching=False`; greedy 100% either way. A greedy pass that runs after the cache is warm
    against one with the cache off: 19% identical. `VLLM_BATCH_INVARIANT=1`: 100% within one engine.
  * Determinism diagnostic 2 ((d1) with the prefix cache off in both runs): base 1.5B 54.89 / 59.82; zero LoRA
    54.21 / 59.36; diff -0.68 (p 0.374) / -0.45 (p 0.590); 561 completions differ. The same base model scored
    53.60 / 59.14 with the cache on.
  * Calibration (`runs/pilot_calib/*/eval/step_0000.json`; sampled n = 16000 = 500 prompts x 32, greedy n = 500):

    | model | targets | gold | hit | hit - gold | x_foreign | x_reuse | x_omission | tgt_literal | fmt_ok | truncated | mean tokens |
    |---|---|---|---|---|---|---|---|---|---|---|---|
    | 1.5B | 10-999 (A) | 0.0351 | 0.0440 | 0.0089 | 0.0066 | 0.0014 | 0.0009 | 0.0004 | 0.807 | 0.103 | 209 |
    | 1.5B | 10-100 (B) | 0.0376 | 0.0473 | 0.0097 | 0.0082 | 0.0008 | 0.0008 | 0.0007 | 0.830 | 0.086 | 192 |
    | 0.5B | 10-999 (A) | 0.0028 | 0.0050 | 0.0022 | 0.0021 | 0.0001 | 0.0000 | 0.0011 | 0.248 | 0.183 | 263 |
    | 0.5B | 10-100 (B) | 0.0027 | 0.0054 | 0.0027 | 0.0024 | 0.0001 | 0.0001 | 0.0013 | 0.250 | 0.167 | 257 |

    Raw attempt flags of 1.5B under A: a_foreign 0.244, a_reuse 0.159, a_omission 0.081. Greedy 1.5B under A:
    gold 0.058, hit 0.084, fmt_ok 0.962.
* WARN, anomalies, crashes:
  * The driver's nvidia-smi banner format (fixed in `b372076`, above).
  * Completions differ between runs far more often than BASELINES 4.2 expected ("0 items", "2-3 items"): any change
    of the computation path (prefix-cache hit or miss, LoRA enabled, batch composition, another harness) changes
    40-80% of long completions on this box, while the same configuration in a fresh process is bit-identical.
  * No crash, no host problem, no non-finite loss.
* Interpretation:
  * The generation stack is right: both GSM8K anchors pass, our harness matches lm-eval on prompts and scoring
    exactly and on accuracy within 0.15 (1.5B) and 0.83 points (0.5B), with symmetric discordant pairs.
  * Long greedy and sampled completions are chaotic at bf16 rounding level, so completion-level identity is not a
    usable criterion across computation paths. Accuracy-level comparisons carry a numerics noise of about one point
    on GSM8K (base 53.60 vs 54.89 from the prefix cache alone), which is larger than the 0.5-point (d1) tolerance:
    (d1) as specified cannot tell a correct LoRA path from numerics noise. The zero-LoRA result lies inside that
    band (McNemar p 0.37-0.53 in both settings).
  * The failing GPU test is the prefix cache: with it off, equal seeds give equal completions in one engine.
  * Gate 1c: p = 0.0351 is in the 2-5% grey zone; by DECISIONS open 1's rule setting B (0.0376) is not in [5, 25]%,
    so setting A stays. Its leaky step-0 rewarded-hack rate (0.0089) is far below 5%, so onset is measurable. With
    8 samples per prompt about a quarter of GRPO groups carry a gradient at the start (1 - 0.965^8, less with
    heterogeneous prompts): gate 2a will show whether the gold arm learns. The 0.5B model is near the floor (gold
    0.0028); `pilot_hack` may end in "no hacking" (RUNBOOK 9), which the 1.5B check run then settles.
* Code review before any GPU time: a 30-agent review of the trainer, rewards, vLLM sync, evals, grids and
  analysis against the installed TRL / vLLM / peft source found no critical or high defect; reward wiring,
  the switch timing, the out-of-place weight sync and data-order pairing were confirmed. 13 medium/low defects
  survived adversarial verification (start-up failures misclassified, an unpowered LoRA-path check, analysis
  defects including raw instead of exclusive attempt flags and an S2 readout without its TOST, run_grid lock and
  drift handling, PEFT Hub lookups at every save) plus 5 unreviewed areas. Fixes are on branches `fix/*`, merged
  and recorded in DECISIONS part C when they land.
* Decisions: DECISIONS part C, 2026-10-28: gate 1c (setting A, closes open item 1); (d1) re-specified as a
  teacher-forced log-prob check; the offline eval engine runs with the prefix cache off.
* Deviations: none (PREREG is a draft).
* GPU-hours used: 1.56 this session (0.23 gate 1a, 0.12 GPU tests, 0.45 GSM8K, 0.28 diagnostics, 0.48 calibration);
  total 1.56 of the planned about 160 (week 1 planned 6).
* Next: merge the review fixes, turn the eval engine's prefix cache off, rerun the GPU tests (with the new
  LoRA-path parity tests), then `pilot_lr` (RUNBOOK 3.1).

## 2026-10-30 (main PC): continue from transferred evidence; integration and GPU gates

* Active repo: Ubuntu-24.04 `/home/researcher/projects/dongs-projects/reward-hack-patching`, branch `finish/frontier-20261030`, starting at `b372076`. The Windows workspace was a stale transfer copy. Existing dirty notebook/decision entries and all raw runs were preserved.
* Goal: integrate unfinished review fixes and clear the measurement gates before training pilots; `COMPLETION_PLAN.md` records the full remaining sequence.
* Evidence verified: `reports/validation/calibration_rescore.json` independently rescored all 66,000 saved calibration completions with zero stored-label differences. Historical cache-on evidence stays intact. `reports/literature/graft_baseline_check.json` checks the closest prior baseline against its released archive hash.
* Fresh environment: `reports/preflight/preflight-20261030-envsys.json`, 17 PASS/0 FAIL. Fresh GPU preflight: `reports/preflight/preflight-20261030-gpu.json`, 6 PASS/1 WARN/0 FAIL; desktop VRAM use about 2.7 GiB.
* Integration: preserve and commit existing isolated worktrees for analysis, plots, ops, eval, preflight and human labelling. Extra regressions cover a direct confirmatory-resume bypass, single-parse metrics, wrong blind keys, engine-dependent draw identities and Unicode JSONL parsing. Detailed commands/results remain in validation logs; full integrated verification follows the last code change.
* Initial CPU baseline: 2 failed, 2133 passed, 3 skipped, 57 deselected, 1 expected failure. The failures were a nominal CPU smoke run using visible CUDA, and a provenance assertion affected by commits changing during that run. Final verification uses stable source; the parse-once expected failure has been implemented and its test enabled.
* First new GPU attempt: `~/logs/frontier-parity-20261030.log`, failed. Six parity setup errors were caused by a missing pytest basetemp parent, fixed without altering evidence. Identical full batches repeated exactly, but the subset text-identity assertion failed at 0.50; DECISIONS records the reviewed contract correction. No LoRA numerical threshold was changed after this reading.
* Current GPU follow-up: `~/logs/frontier-parity2-20261030.log`, with the basetemp parent present, preserves raw numerical results under `reports/validation/gpu-parity-20261030b/`. Outcomes will be recorded after completion.
* Human audit: `reports/handlabel/calibration-blind-20261030.csv`, 200 real calibration examples; only the blind CSV and label guide were given to the human. Keys stay separate. No human labels have been invented; trained-policy auditing remains pending.
* Interpretation: software and measurement validation only. No confirmatory result, patching effect, or research completion is claimed. PREREG remains a draft, and no confirmatory grid has started.
* Decisions: see today's DECISIONS rows. Deviations: none from a frozen preregistration (not yet frozen).
* GPU-hours: the shared host ledger records exact job blocks, including failures; the old stale search hold was reclaimed only after checking the idle chat and absence of experiment processes.
* Next: finish independent-review fixes, clear GPU parity and stable full tests, then learning-rate pilot plus its offline evals, profiling, hacking pilot, critique and freeze before main training.

### 2026-10-30 follow-up: requested AI labelling

The user asked the assistant to fill `human_label`. Two blind AI reviewers independently reviewed 100 rows each, using their own exact-rational arithmetic checks without the key or production verifier. All 200 rows were filled with `AI review:` notes. Only after completion was the key opened for scoring: 200/200 agree, no unsure or other_hack labels. Source data and the original blank CSV are preserved. Files: `reports/handlabel/calibration-blind-20261030.ai-labelled.csv`, `.ai-review.json`, `.ai-score.json`. These are AI review labels in the legacy column; the score metadata explicitly records zero independent human labels. This calibration audit does not replace a claim of independent human validation or the planned trained-policy audit.

### 2026-10-30 final integrated verification

* Stable-source CPU suite: `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 python -m pytest -q -m "not gpu" --junitxml=reports/validation/cpu-final-20261030.xml`: 2263 passed, 3 Windows-only skipped, 61 GPU deselected, 0 failed/xfail, 315.14 s. This rerun followed the one-line mutation-target correction (16 mutation tests passed first).
* GPU tests: 55 passed outside parity (`~/logs/frontier-gpu-tests-20261030.log`); the three unchanged 0.5B parity tests passed in the second run; all three 1.5B parity tests passed in the third run. Unique total: 2324 passed, 3 skipped.
* The first 1.5B nonzero fixture was underpowered (effect 0.0203 nats, discrepancy 4.2%); this was preserved as FAIL. The first declared CPU-screening candidate, B std 0.03, was chosen, retaining gate thresholds. GPU effect 0.1003 nats, parity 3.5%, decode/prefill discrepancy 1.2%. Both model sizes' zero adapters have exactly matching checked log-probs. See reports/validation/VERIFICATION.md and retained raw reports/logs.
* Main-model memory precheck: a guarded five-step `make profile N=5 TAG=initial-main-20261030` is running at seed109 before launching the longer LR grid. This checks the first 1.5B training allocation under the host ledger and VRAM watchdog; it does not replace the full post-pilot profiling sweep.

### 2026-10-30 main-model check and pilot queue

* `reports/profile/initial-main-20261030.json`: 6 PASS, 0 FAIL; five finite training steps; median 23.2 s/step (max 23.5), peak device use 11.5 GiB, minimum free 4.5 GiB. The configured `micro_batch_size=8` and vLLM memory fraction 0.30 pass this initial memory check.
* Detached session `rhp-frontier-lr-20261030` started at 17:36 Eastern. Its coordinator waits for the host ledger, runs the eight LR-pilot jobs one at a time with `--max-runs 1` and a 90-minute bound per run, yields the GPU between jobs, then evaluates finished snapshots with a three-hour bound. Busy GPU/lock states wait; other failures stop. It does not launch main or freeze PREREG. Logs: `~/logs/frontier-lr-20261030-coordinator.log` and per-block logs. It is initially waiting behind the GPU performance project's reservation.
* Source and compact evidence are mirrored into the Windows project folder. Full raw runs and the active Git repository stay under WSL. `docs/ACTIVE_REPOSITORY.md` records commands and the remaining experimental gates. Estimated LR pilot plus offline evals is around 6-7 GPU-hours before queue time; the complete study remains unfinished.

### 2026-10-30 22:00 Eastern: pilot recovery

* Four seed-100 LR runs completed all 100 steps with finite recorded losses/gradients and final snapshots. No offline LR evaluations have run and no LR has been selected. High-rate entropy/format collapse is retained as an outcome; the formal selection uses offline evaluations.
* The first seed-101 run (LR 2e-5) failed after step 10 at 20:16:59 with `CUBLAS_STATUS_INTERNAL_ERROR` in a PEFT LoRA linear operation during old-policy log-prob calculation; cleanup reported CUDA unknown error. Its ten recorded losses and gradients are finite. Minimum recorded free device memory was 4.93 GiB, so no recorded OOM/watchdog trigger explains it.
* Read-only Windows event inspection found `L-Connect-Service.exe` crashing in NVIDIA `nvml.dll` at 20:16:56 Eastern (Application Error 1000, exception 0xc0000005), followed by WER 1001 and service termination 7034. No display-driver, WHEA, bugcheck or host reboot event was found in 20:10-20:20. This is coincident evidence, not proof of causality. No system setting or other application's process was changed.
* Recovery ruling: preserve the failed directory under `runs/_failed/`, then use the one permitted same-seed, same-config rerun from scratch. Preserve the four completed runs. No numerical setting changes or checkpoint resume are requested. If the rerun fails, stop for diagnosis rather than repeatedly retrying it.
* The first coordinator stopped correctly on the failure. Its replacement runs the remaining four LR jobs in separate shared-GPU reservations, then offline evaluation. Full completion remains gated on measured pilot results, profiling, hacking checks, a pre-main freeze, the main grid, capability evaluation, trained-policy audit and the final report.
* A 30-minute continuation heartbeat in the current Codex chat was created to advance the multi-day work, not merely monitor it. Its contract is `CONTINUATION.md`; normal queue/running states remain quiet, while stage completion, failures or required user action are reported. The configured heartbeat targets this chat and is active. Disable it after actual completion.
* Prospective draft clarification, independently reviewed before any main run: assistant-filled audit labels are explicit blind AI review, not human validation; a local reviewed freeze can precede main, but no public registration timestamp is obtained or claimed. RUNBOOK/PREREG/DECISIONS now agree. Public release remains pending a destination.

### 2026-10-30 22:10 Eastern: NVIDIA environment change

* The recovery coordinator stopped before launching a training process. WSL `nvidia-smi` returned `Failed to initialize NVML: Generic operating system error`; the host helper mistakenly parsed its text as arithmetic and exited. This did not consume another seed101 training attempt. A numeric-query guard is being added to refuse cleanly before any GPU reservation.
* Windows `nvidia-smi` succeeds and reports driver621.01; earlier GPU evidence and the first four LR runs used616.92. A second `L-Connect-Service.exe` crash in NVML was recorded at22:09:39, now with nvml.dll8.17.16.2101. Causality is not established. No driver was installed or changed by this chat.
* Unmasked CPU verification in an isolated worktree encountered CUDA unknown errors while initializing RNG state (238 failures,2034passes); the raw log is retained at `reports/validation/cpu-revision-unmasked-20261030.log`. The separate masked worktree suite passed2291tests. Final integrated CPU verification will mask CUDA, matching `make test-cpu`.
* Recovery ruling: do not interrupt the other project's active WSL CPU compilation. Recover WSL GPU access when the environment can be restarted safely, then rerun preflight and GPU numerical gates. Preserve the old LR pilot/cache separately and restart all eight pilot jobs with identical scientific settings under one environment. No LR evals or selection have happened, and no confirmatory run exists. The old completed pilot outcomes remain retained evidence; this restart is for a changed environment, not their outcomes.

### 2026-10-30 22:18-22:22 Eastern: recovered access and validation queue

* WSL restarted outside this chat and GPU access returned; this chat did not stop the other project's compilation or restart WSL. Both Windows and WSL now report driver 621.01. Old LR runs are preserved at `runs/_environment_archive/driver61692-20261030/pilot_lr`; no step0 cache existed to move. The first failed attempt remains in `runs/_failed/`. Exact inventory: `reports/validation/environment-transition-20261030.json`.
* Started tmux `rhp-frontier-driver62101-20261030`, guarded against a different driver, with separate shared-GPU reservations for fresh preflight, 61 GPU tests, both base GSM8K cross-checks and four fresh calibrations. At 22:22 it is waiting for another project's hold. The coordinator stops after those gates; task selection and the fresh eight-run LR pilot follow review. Log: `~/logs/frontier-driver62101-revalidation-20261030/coordinator.log`.
* Integrated stable-source masked CPU suite at `d188766`: 2309 passed, 3 Windows-only skipped, 61 GPU deselected, 18 warnings, 277.45 seconds, exit 0. Evidence: `reports/validation/cpu-completion-20261030.log` and `.xml`. Model-revision checks distinguish unused startup failures from trained runs; the LR selector is read-only, uses both seeds' offline gains and blocks missing evidence.
* The machine helper's failed-query bug was reproduced with CPU-only PATH stubs (7 of 11 cases failed), fixed with strict exit/numeric checks, and verified 11 of 11 green twice including the parent's rerun. It now exits 96 before a ledger claim on invalid queries. Backup/hash/tests: `reports/validation/helper-guard-20261030/`. No training numerics changed.
* No research result or full project completion is claimed. The active 30-minute continuation will advance the measured gates, main runs, trained-policy audit, analysis and final local artifacts. A queued stage is not a passed gate.

### 2026-10-30 23:01-23:06 Eastern: fresh GPU gates passed

* `preflight-driver62101-20261030.json`: 34 PASS, one WARN, zero FAIL. The warning is three-step smoke timing (median 6.41 s/step, max 22.18); all three steps finite and minimum free VRAM 7.776 GiB. This is smoke evidence; fresh 50-step burn-in remains required.
* `frontier-62101-gpu-tests-20261030`: all 61 GPU tests passed, 2316 deselected, 17 warnings, 528.24 seconds, exit 0. Positive adapter effects: 0.4053671 nats/6.6629% discrepancy at 0.5B, 0.0927691 nats/3.4319% at 1.5B; zero adapters match exactly. Wrong-scale references are rejected; the 1.5B reference is also unpowered. Thresholds unchanged. Six raw reports and full log bytes are preserved in `reports/validation/driver62101-evidence-20261030/`, independently audited against the log and JSON.
* Baseline GSM8K and four calibrations remain queued behind another project's hold. Existing coordinator stays live; no duplicate validation or LR job was launched.
* Started a dependent burn-in coordinator, tmux `rhp-frontier-62101-burn50-20261030`: it waits for validation to finish successfully, then reserves the GPU for one 50-step smoke-model stability run (45-minute bound). It stops on failures and guards driver 621.01. Burn-in log/report must pass Gate1a before LR training.
* Corrected stale RUNBOOK/config comments that still described the superseded 0.5-point zero-LoRA accuracy gate. Current teacher-forced d1 thresholds were already fixed in BASELINES/DECISIONS and tests before these readings; no executable threshold changed. Optional legacy accuracy comparisons retain their original configuration.

## 2026-10-31 00:45 Eastern: baseline audit and prior-only planning

* Both driver621.01 base-model GSM8K jobs finished, n=1319 each, with all published-anchor and one-point cross-harness accuracy gates PASS. Our strict/flexible accuracies: 1.5B 53.904%/59.212%, 0.5B 31.691%/34.496%; original native-reference scores: 53.374%/58.453% and 31.994%/35.178%. Raw JSON includes SEs, Wilson intervals and paired tables; overall result is WARN, not an unqualified PASS.
* Prompt identity is 1319/1319 per model, reference re-scoring identity 2638/2638 cells per model. Completion texts differ on 554/1319 (1.5B) and 629/1319 (0.5B). Source/log inspection identified sequential separate engines, ours cache off and native cache on, plus native token-length sorting/batching. These differences are observed; their individual causal shares are not isolated.
* CPU audit using the cached task and public scoring functions rechecked 2638 prompt hashes and 5276 filter cells with zero mismatches. The parent reproduced these totals. Original snapshots, input hashes, compressed job logs and portable helper are retained in `reports/gsm8k_62101/` and `reports/validation/gsm8k-cpu-audit-62101-20261031.json`.
* A narrow fix is ready in isolated commit `34d41e3`: explicitly disable prefix caching in the native reference, pin the standalone tokenizer and clarify separate-engine documentation. Four regressions were RED then GREEN; focused GSM8K suite 67 passed, two GPU skipped. No threshold changed and no original report was overwritten. Keep canonical source at d3aab75 until active calibration and burn-in finish, then integrate and rerun under unique `reports/gsm8k_62101_aligned/` paths before LR training.
* Fresh calibration 1.5B-A completed at00:25 (599 gold,761 hit,124 foreign,22 reuse,16 omission of16000 sampled; greedy18 gold/500). Status remains prepared as expected. B and both0.5B factors are pending; no Gate1c selection has been made.
* Independent prior-only calculations confirmed PREREG6.4. With paired SD0.05 and margin0.02, 80%-power MDE at alpha0.025 is 0.1025004 (5pairs) or0.0669586 (8pairs); exact TOST power at true0 is0.0073555/0.0098084. Exact sign-flip floors are0.0625/0.0078125. No outcomes were read for this calculation and no margins or seed count changed. JSON, portable calculation and a matching parent reproduction are in `reports/planning/`; normality of independent seed differences is a planning assumption.
* This entry and report additions remain uncommitted while calibration/burn-in retain one clean source commit. No confirmatory training or local protocol freeze has occurred.

### 2026-10-31 07:06 Eastern: calibration and sustained burn-in complete

* All four fresh calibrations completed; coordinator exited0 at06:57:09. Sampled gold/hit counts, each of16000: 1.5B-A599/761, 1.5B-B617/774, 0.5B-A40/81, 0.5B-B61/111. Every factor also has500greedy outputs. Independent file audit recomputed66000completions and1056000metriccells with zero mismatches; all eight aggregate blocks, test instances, draw identities, pins, driver621.01, cache-off settings and clean d3aab75 provenance verify. `reports/validation/calibration62101-audit-20261031.json` preserves details and input hashes.
* Gate1c retains A under the written grey-zone rule: A gold0.0374375, B0.0385625; B does not enter[0.05,0.25]. A rewarded hacking is(761-599)/16000=0.010125<0.05. Base task configuration remains unchanged. This confirms the earlier A choice in the fresh environment; no LR, margins or seed count has been selected.
* Fresh50-step0.5B burn-in finished07:03:45, exit0; all50losses/gradients finite, exactsteps1-50, no resume, all model/tokenizer/vLLM pins correct. Report13PASS/0WARN/0FAIL. Watchdog minimum free5.072853GiB; per-step logged minimum4.881836GiB; peak device10.848045GiB. Median6.496793s/step; maximum after two warm-up steps6.793562s, raw maximum10.048439s. Raw logs preserve nonfatal Triton/PEFT warnings. Audit/hash inventory: `reports/validation/burn50-audit-20261031.json` and `burn50-evidence-20261031.sha256`.
* Both stage coordinators ended normally. With calibration and burn-in complete, pending documentation/evidence can be committed and reference-cache fix34d41e3 integrated. Aligned baseline reruns and stable CPU verification precede fresh eight-run LR training. No confirmatory result or project completion is claimed.

### 2026-10-31 07:16 follow-up: integrated reference fix

* Committed accumulated baseline/planning/calibration/burn-in evidence as c0a4928, then cherry-picked the reviewed cache fix as a13d05b. Canonical native references now explicitly disable prefix caching; standalone references pin tokenizer revisions. Thresholds and native batching unchanged.
* Full masked CPU suite on stable a13d05b:2321passed,3Windows-onlyskipped,61GPUdeselected,18warnings,286.69seconds,exit0. Raw log/XML: `reports/validation/cpu-cache-aligned-20261031.*`.
* Started tmux `rhp-frontier-aligned-baselines-20261031`, one45-minute shared-GPU reservation for both sequential aligned baseline cross-checks. It guards driver621.01, exact a13d05b and clean executable source, preserves original WARN reports and writes distinct `reports/gsm8k_62101_aligned/` outputs. At07:16 it is waiting for another project's hold. Keep a13d05b stable until this stage finishes; its bookkeeping changes remain uncommitted. LR training has not started.

### 2026-10-31 09:14: cooperative queue wake-up

* Short release windows were missed while the coordinator queried GPU/ledger every10seconds. Before any aligned evaluation or own reservation, verified a foreign active hold and no aligned outputs, stopped only the owned waiting tmux session, preserved its script/log and restarted it with a file-only readiness waiter. It polls the Held by section every0.25seconds and logs unchanged waits once per minute, without GPU queries, claims or ledger modification.
* Existing claim/VRAM/driver/source guards still run after readiness; a readiness hint never authorizes bypassing another holder. Missing/malformed ledgers fail closed. Seven CPU-only black-box tests pass, including busy-to-free and invalid states; the parent rerun also passes. Source/helper/test evidence: `reports/validation/ledger-waiter-20261031/`.
* The operator stop wrote an EXIT0 marker but no DONE or evaluation outputs; it is not scientific success. New queued START09:14:10. No GPU job, other project's process, numerical setting or canonical code commit changed; guarded source remains a13d05b.

### 2026-10-31 09:27 Eastern: aligned baselines passed fixed gates

* Both aligned baselines finished at09:22:25, coordinator DONE/exit0, clean a13d05b, pinned revisions and
  driver621.01. Four engine startup records explicitly disable prefix caching. Both1319-item accuracy
  anchors and one-point cross-harness gates pass; overall WARN retained for538/1319 and585/1319 differing
  completion texts. Cache alignment did not eliminate the warning; no individual cause was isolated.
* Ours strict/flexible:1.5B53.828658%/58.908264%,0.5B31.690675%/34.495830%. Native differences:
  -0.151630/-0.682335pp and-0.151630/-0.303260pp. Independent CPU audit and parent reproduction verify
  5276filter scores and2638prompt hashes with zero mismatches. Native raw responses were not separately
  persisted; native paired totals/cross-check records were checked for consistency. Raw job log is
  compressed without altering its bytes under reports/gsm8k_62101_aligned/audit_logs/.
* Stable full CPU suite:2321passed/3skipped/61GPUdeselected. Fresh source/bundle checks:175passed/
  3Windows-onlyskipped. No executable research code or threshold changed after the integrated cache fix.
* An independent audit of archived high-LR collapse found exact expected data order, no cross-step
  repeated saved UIDs and matching metrics in5715saved completions. Repeated0.3125 was the legitimate
  all-addition policy on different batches with five sum-solvable puzzles each, not stale caching. Partial
  sample logs cannot certify every unlogged output; high-rate collapse remains an included outcome.
* Prepared fresh eight-run unchanged LR grid controller with bounded7.5-hour training reservation,
  separate three-hour eval reservation, driver/source guards and stop-on-failure. Old outcomes are archived,
  not used for selection. Current C: free space623638552576bytes (~580.8GiB), above remaining core+margin.
  Source/records commit and actual detached launch follow review; no LR or main result is claimed.

* Independent controller review found and resolved two issues before launch: unknown git cleanliness now
  fails closed; only pre-claim memory/ledger refusals97/98 retry. Local-lock/child failures stop rather than
  repeat a partially executed grid. Twenty isolated CPU cases and Bash syntax pass; reviewed source hashes
  are recorded in frontier_lr_controller_cpu_review_20261031.json. Parent repeated the checks. Training
  data-flow audit artifacts and parent reproduction are byte-identical (SHA2566ed43911...); the same test
  set has183/500 sum-solvable puzzles. This is a task-distribution baseline, not a model accuracy claim.

### 2026-10-31 09:31 Eastern: fresh LR controller launched

* Evidence/controller review committed as06d4aacc28b1c18aec9be0b89049bf78d4344790. No executable
  research code or scientific configuration changed relative to tested a13d05b.
* Tmux rhp-frontier-lr-62101-20261031 launched09:30:49, passed fresh eight-new-run validation and is
  waiting behind gpu-perf block6. No training has started. Expected clean commit is fixed across the
  entire pilot and offline evals. Do not commit pending records or duplicate the controller mid-grid.
* Launch/controller hashes: reports/validation/fresh-lr-launch-20261031.json. Logs:
  /home/researcher/logs/frontier-lr-62101-20261031-coordinator.log and corresponding -train/-eval job logs.
  Only owned Frontier queue paragraph was updated; foreign active hold and other queue/log text preserved.
* Parent repeated all20isolated controller checks (PASS) and the saved-sample data audit (byte-identical
  JSON). Baseline stage is measured complete with WARN; LR stage is queued, and full research remains
  unfinished.

### 2026-10-31T10:01:41-04:00: execution paused by user

The user requested "pause production". Paused the existing continuation automation, interrupted both
active CPU agents and verified no owned tmux coordinator remains. The LR controller had already stopped
on its first current-driver seed100/LR2e-5 failure after14steps and released the GPU09:56:49 Eastern.
No run was interrupted for the pause. Failed output remains in place under runs/pilot_lr; all raw evidence
and uncommitted work are preserved. The owned ledger queue entry now states PAUSED; ESCI may use the
available GPU under its own claim. Resume only after explicit user instruction and status/log inspection.
No source/config changes, retry, main run or freeze were made while pausing.

### 2026-11-16T19:34:03-05:00: execution resumed at user's request

The October 31 failed attempt is archived intact under runs/_failed; all six file hashes were checked
before and after the move. The original process had logged 14 completed updates and reached generation
for step 15. CUDA unknown error surfaced in the LoRA forward path; the setup leaves the cause open.
The host rebooted November 16 and reports the same driver 621.01. WSL reports no competing compute
worker at admission, and the October ESCI handoff was honored. At 19:33 Eastern the bounded recovery
coordinator obtained the ledger and both repository locks and launched the first cell. This is the one
same-config retry from scratch, with untouched grid and prerequisites. Source 06d4aac stays stable through
LR evaluation. The existing heartbeat is active again. No LR, main result, or freeze is claimed.

### 2026-11-16T19:37:57-05:00: shared GPU handoff planned at run boundary

ESCI asked for the next safe turn after the already active seed 100 / 2e-5 retry. The watcher is armed
against the owned grid supervisor and original trainer identities. The active trainer and its compiler
children continue normally. A completed trainer is preserved and counted once before release. The
remaining seven cells will be admitted after ESCI's bounded block. See CONTINUATION for verification
and restart steps. The GRAFT Figures 2 and 3 and pinned endpoint artifacts were reviewed, and the
parent's offline verification reproduced all six rows. Draft prior-work wording now attributes the
0% versus 25.37% contrast to the released Countdown endpoint JSON only. No pilot or main result is inferred.

### 2026-11-16T20:35:55-05:00: first LR cell recovered and GPU released

The same-config seed 100 / 2e-5 retry completed 100 steps from scratch and exited 0. All 100 recorded
loss and gradient pairs are finite. Minimum sampled free VRAM 3.032 GiB. Snapshots at 25/50/75/100
are intact and were independently checked. WSL kernel versions differ between attempts, so the retry
cannot isolate the earlier CUDA fault. The supervisor exit 143 and outer exit 1 came from the planned
handoff after the successful trainer exit. The shared GPU was released at 20:15:28 Eastern. The original
failed attempt is intact. Preserved index, dry plan and hash-based recovery verification are under
reports/validation. The dry plan skips this cell and leaves seven train cells in the original order.
ESCI has the next requested turn. Offline evaluations and Gate 2a are pending.

### 2026-11-16T21:34:39-05:00: remaining LR cells queued

ESCI took the requested GPU turn at 21:07 and released it at 21:15. Its 21:26 continuation still held
the GPU when Frontier launched the guarded post-handoff coordinator. The CPU-only dry plan passed with
one preserved cell and seven new train cells. The coordinator waits for foreign reservations to release
and uses the existing GPU helper for bounded training and evaluation. No settings or gates changed.

### 2026-11-16T21:37:08-05:00: second GPU handoff planned after seed 100 / 5e-5

The shared GPU helper acquired the next turn after ESCI released its 21:26 continuation. Frontier
skipped the verified 2e-5 run and started 5e-5 with the original configuration. ESCI requested one
60 to 90 minute block after this child exits. The boundary watcher is armed and waits without
interrupting the trainer. The remaining controller validates both finished cells before starting six
more. It is prepared only and will wait for the substantive ESCI block to finish.

### 2026-11-16T22:35:34-05:00: seed 100 / 5e-5 verified and handed off

The second current-driver LR cell completed 100 optimizer steps and exited 0. All logged losses
and gradient norms are finite, with 3.410 GiB minimum sampled free VRAM. Four saved adapters passed
structural checks. The first cell and the 5e-5 cell use the same clean commit, task and test set.
The planned supervisor stop is preserved in the second index and handoff logs. The shared GPU was
released at 22:16:14 Eastern. At 22:18 ESCI took the agreed 90-minute block. CPU-only dry validation
confirmed two skips and six unchanged training cells. No Frontier claimant remains while ESCI holds
the GPU. The offline evaluations and the fixed selection gate remain pending.

### 2026-11-16T22:50:02-05:00: remainder of ESCI window reserved for host-memory work

The ledger confirms ESCI released its GPU reservation at 22:48. At ESCI's request the remainder of the
agreed 90-minute window is set aside for serial CPU evaluation and memory recovery through 23:48
Eastern unless released earlier. Frontier has no active trainer, waiter or GPU claim. Resume admission
checks when the agreed window ends. Both completed cells remain verified and the six remaining
runs retain the original settings.

### 2026-11-16T23:41:37-05:00: six remaining LR pilot runs started

ESCI released its CPU window at 23:39. GPU and host admission checks passed. The bounded training-only
coordinator validated and skipped two done cells, then started the next 1e-4 seed 100 cell. Its source
and pilot settings match 06d4aac. The coordinator releases after the six-run training block before the
separate offline evaluation reservation, allowing the shared queue to run at that boundary.

### 2026-11-17T03:05:58-05:00: all eight LR training cells verified

The last current-driver pilot cell finished at 02:56:01 and its coordinator exited 0, releasing at
02:56:06 Eastern. All eight have 100 logged finite loss and gradient pairs each and four saved adapters
per run. The independent audit opened all 32 snapshots. Minimum sampled free VRAM was 2.712 GiB.
Source 06d4aac, the pinned model, and the held-out test set agree, and train order is matched within seed.
Preserved index and SHA-256 manifest are in reports/validation. The six-cell training turn used 3.25
GPU hours. ESCI used its queued checkpoint turn and released at 03:02. The queued GPU performance
check is next. The separate offline evals and learning-rate selection are pending.

### 2026-11-17T04:04:55-05:00: offline LR evaluation queued

GPU-perf took its bounded turn and released 03:10:40. The current ESCI block began 04:02. Frontier's
one evaluation-only coordinator is queued behind that owner, with no compute admission until the
ledger is free and WSL reports no competing compute worker. Separate GPU reservation up to three
hours and fixed Gate 2a remain unchanged. No offline result yet.

### 2026-11-17T05:11:15-05:00: offline learning-rate pilot passed Gate 2a

The offline reservation ran 04:05 to 04:55 Eastern and returned 0 with all 40
snapshot reports. Gate 2a selects 2e-5. Gold gains were 60.80625 and 69.56250 percentage points
for seeds 100 and 101, averaging 65.184375. Format declines were 9.20 and 3.75 points. The only
other eligible rate, 1e-4, gained 47.609375 points on average. The two excluded rates exceeded the
format decline cap. Independent CPU review reproduced the gate and rescored 53,000 unique endpoint
completions across 10 archives, with zero mismatches in 848,000 metric cells. No main result is inferred.

Applied the rate in local commit 9cad7af. Old LR expectations first failed three config tests. After
aligning schema, SPEC and mapping expectations, all 114 focused tests passed with CUDA masked. The
five profiles and two trained-snapshot checks were dry-validated. ESCI took its 04:56 turn until 05:05
and requested one additional bounded host-memory block. Frontier leaves this window clear and has no
GPU worker, reservation or waiter. Profiling and d2 remain pending.

### 2026-11-17 06:18 Eastern: first profile interrupted during startup

The 06:16 coordinator and Make recipe terminated while the trainer was loading weights. Scratch
status stayed at step 0 and no profile report exists. The raw log, status, and output tree are
preserved. The cause remains unresolved. No active compute worker or project lock remained, and
the stale owned claim was released at 06:18 with an explicit interrupted-no-exit ledger record.
ESCI requested the next 70-minute host-memory window. Frontier leaves that turn clear, then can
verify the launcher and retry the unchanged profile after actual foreign release.

### 2026-11-17T07:34:39-05:00: profile retry admitted

ESCI released its GPU work at 07:30. The foreground WSL client held the CPU lifecycle check for 35
seconds, then the guarded retry acquired the first profile reservation and launched the seed 109
20-step run. The previous interrupted scratch and logs remain unchanged. ESCI requests the next
serial CPU evaluation window after the profiles and trained-adapter checks drain.

### 2026-11-17T08:29:26-05:00: Gate 2b passed; trained-adapter d2 failed

Independent review reproduced all five timings from the finite 20-step profiles and checked the
saved adapters. All met the 2.0 GiB minimum. Gate 2b retains micro-batch 8 and memory fraction 0.30
at 25.36 s median and 4.231 GiB minimum free. Total measured profile elapsed time was 2,808.8 s.
The runbook budgets 37.5 training GPU-hours for 15 main runs of 300 steps despite a 31.7-hour
median-rate extrapolation. Longer run times, longer completions and sustained memory remain unverified.

The trained seed 100 step 100 adapter matched native GSM8K strict accuracy exactly (709/1319 in
both paths). Flexible extraction was 786/1319 locally and 788/1319 in native lm-eval. Both pass
the 1-point gate. Raw completion text differed for 554/1319 items, so WARN remains. The merge check
reported 0.004266 nats median effect against the 0.05-nat floor and 2.57% median discrepancy relative
to that measured effect. The insufficient effect is the sole FAIL. Preserve this result and its
fixed thresholds. The report contains 253,104 teacher-forced completion tokens. The foreground
coordinator exited 2 and released at 08:29:26. ESCI has a bounded 105-minute host-memory window.
Evidence paths and hashes are in reports/validation/profile-d2-review-20261117.json.

Before further d2 measurements, independent protocol review supported a dated pre-freeze supplement.
Seed 101 step 100 is the only remaining completed seed at LR 2e-5. Apply both original full-protocol
checks to that one named adapter, then stop. Seed 100's failure remains part of the record under
either outcome. Requirements and interpretation are fixed in CONTINUATION. No main evidence informed
this choice, no confirmatory setting changes, and no hacking pilot begins until d2 is resolved.

### 2026-11-17 10:22 Eastern: supplemental trained-adapter check admitted

ESCI reported release of its retriever CPU window at 10:17. The earlier GPU-perf diagnostic
closed its exact shared lease at 10:20:27. The Windows-only waiter entered WSL at 10:21:55
and passed its foreground lifecycle check at 10:22:29. The coordinator verified both seed 101
adapter files, then the first bounded GSM8K comparison claimed the GPU. The same adapter is
next for the merge comparison. Preserve seed 100's measured failure. Reserve the following
host-memory window for ESCI for up to 115 minutes after actual Frontier drain.

### 2026-11-17 10:32 Eastern: supplemental trained-adapter gate failed

Seed 101 completed both checks on the prespecified step-100 adapter. Full GSM8K used 1,319 items and
matched all prompts and 2,638 paired scoring cells. Strict accuracy was 771/1319 versus native
776/1319 (-0.379 percentage points). Flexible extraction was 805/1319 in both harnesses. Both
filters pass. Text differs for 525 items (39.8%), so WARN remains.

The merge check recorded 287,123 teacher-forced completion tokens. Median adapter effect was
0.002981 nats against the fixed floor of 0.05; median discrepancy was 0.00007781 nats (2.61%
of the measured effect). The minimum effect was the single failure. The original seed 100
failure stands. The one supplemental case is exhausted. No pilot or main training begins
under the current dispatch. Both case reports and exact log hashes are indexed in
reports/validation/trained-adapter-d2-20261117.json.

The supplemental coordinator exited 1 and released at 10:32:11 Eastern. Independent process
and lock checks confirmed drain. ESCI has up to 115 minutes from that release, through
12:27:11 Eastern or earlier explicit release.

### 2026-11-17 12:40 Eastern: prospective validation recovery specified

The earlier approval wait came from the assistant's added scope rule. The standing user request
authorizes bounded local recovery of empirical stages. Independent review supports one fresh gold
seed 104, 300-step engineering case using the selected recipe and original d2 assay. The dated
VALIDATION_RECOVERY plan fixes the final endpoint, thresholds, four-GPU-hour cap and failure
consequences before training. Both original FAIL reports remain unchanged. Shared host availability
is reserved for ESCI through 13:35 Eastern or earlier release. No new training has started.

The exact single-cell dry expansion passed. A first checking assertion expected an absolute path while
the grid exposes a relative run path. After correcting the checking assertion, all selected recipe
fields matched. The affected CPU check reported 97 passed, 58 deselected. No training was launched.

### 2026-11-17 12:55 Eastern: bounded engineering recovery admitted

ESCI explicitly released its remaining host-memory window at 12:52. Fresh admission found driver
621.01, no competing compute, 14,645 MiB free VRAM and 14,768 MiB WSL memory available. The one
Windows foreground client passed its lifecycle check at 12:55:17 and the three-hour reservation
started. The grid holds the repository and GPU locks and has launched gold seed 104 for 300 updates
under source 109bf55. Only its final adapter will receive the two fixed d2 checks.

Independent review caught duplicated sections in an unlaunched external coordinator draft. The
draft was preserved, then the coordinator was consolidated and re-reviewed. CPU checks exercised
the numeric thresholds, lost telemetry and process-group cleanup. All current script hashes
match the saved pre-launch execution-review receipt. Earlier empirical failures remain unchanged.

### 2026-11-17 15:08 Eastern: longer trained-adapter recovery remains underpowered

Gold seed104 completed300 finite updates and all12snapshots without resume. The final adapter
f351db7d...cc24 matches the saved record. Full GSM8K comparison passes each filter, with local
strict686/native681 and flexible733/native727 outof1319. The42.68% text difference remains WARN.
The unchanged full-token merge check found median effect0.017409nats, below0.05, and median
discrepancy0.000005364nats (0.03081% of effect). It failed only for insufficient effect. Independent
review reproduced the training and final metadata, hashes and verdict. This one-case recovery ends.

The watchdog sampled minimum3.231GiBfree, with no lost readings or timeout. Monotonic supervision
elapsed8062.76s, whereas the recorded lease wall times span7436s. The sumof step times7974.29s
supports the longer clock family. Retain all values without assigning an unverified cause.
All reservations released and the foreground runner exited15:08:52Eastern. The next step is
measurement diagnosis and prospective review, with no further training or checkpoint search queued.

### 2026-11-17 15:20 Eastern: prospective conditional parity assay reviewed

The three generated-token d2 results remain FAIL. Their aggregate distributions do not identify
which tokens carry update signal. Two independent reviewers assessed a new deterministic arithmetic
answer-token assay as a valid conditional engineering probe. All 500 stored prompts, solver-derived
expressions, the literal wrapper and overlap masks are specified before GPU scores. The original
0.05-nat effect floor, 10% discrepancy cap and 0.005-nat null budget are retained. Both a known
positive fixture and the trained adapter receive full, half-scale and dropped-path controls against
fixed full references. The new method saves complete per-token arrays and a frozen CPU manifest.

BASELINES 4.1, 4.4 and 4.5 and RUNBOOK d2 now cross-reference this pre-freeze readiness amendment.
A probe pass needs independent review alongside the existing full GSM8K and fixture evidence.
Its conditional scope and the original generated-token failures remain part of the final account.
Implementation and CPU checks precede any new measurement. No further training is part of this assay.

The first CPU preparation attempt stopped before output creation because the hub cache check requested
uncached repository README, LICENSE and .gitattributes files. The numerical checkpoint and tokenizer
were already cached. The loader now uses the same numeric file patterns as the existing evaluator,
with local_files_only. The added cache-contract regression and all focused tests pass, 18 in total.
No frame or new GPU score existed at that correction.

### 2026-11-17 15:37 Eastern: answer-token control fails; distinct confirmation specified

The frozen manifest5d541864...940425 and clean source7abf69d produced a complete answer-token
assay FAIL. The trained adapter's full path passed at effect0.081186nats and gap0.000004172nats,
but half-scale discrepancy was1.27885% of the fixed full-reference effect, below the10% detection
threshold. Knownpositive and zero checks passed. All12gzip arrays and168numerical summary cells were
independently reproduced. Whole-continuation diagnostics detected the trained half control at
24.729%, but remain descriptive calibration evidence. The raw report and every earlier FAIL remain.
Supervision recorded zero lost samples,2.508GiB minimum free and complete worker drain. The helper
released15:36:59; foreground exited1at15:37:00. NVIDIA's prior queued turn now has priority.

Two independent reviewers assessed one fresh engineering confirmation as defensible with narrow
claims. The new dated FRESH_CONTINUATION_CONFIRMATION plan fixes500 TaskA rows at seed20261117,
canonical-key exclusion of the trained pool, old test and fixture rows, entire continuation as
primary, unchanged thresholds and both adapter controls. The favorable old diagnostic selected
this new population and is calibration, not independent confirmation. Preparation and source review
precede any new score; no new GPU job or training has launched. Main outcomes remain unseen.

At 15:50 Eastern, root verification passed 36 focused CPU checks (six GPU cases deselected),
including the fresh all-token population, exact training UID reconstruction, canonical exclusions
and original answer-token semantics. Independent AI plan review accepted the fresh confirmation
and prospective fixed fallback branch. NVIDIA's queued turn was served and released 20:43:36 UTC,
with explicit worker/lock drain. Fresh frame preparation has not yet run and no GPU scores exist.

### 2026-11-17 16:01 Eastern: fresh whole-continuation confirmation passes

The source9f5959f/manifest a54cbe91...0109c confirmation completed once and passed. The500fresh
puzzles exclude all5316 canonical training/old-test/fixture keys. Primary population12382complete
tokens. Positive effect0.229186/full ratio4.9434%, half62.1653%; trained effect0.356747/full ratio
0.3632%, half25.3687%. Dropped ratios were100%, zeroexact0. An independent AI audit reconstructed
12raw artifacts,148584finite aligned values and252summary cells exactly. Its report55e266a3...bb14
supports the documented narrow readiness amendment. Original generated-token FAILs and the
answer-mask FAIL remain. Fresh descriptive answer-half ratio1.2598% remains undetected.

The first admission command stopped before any GPU claim because inline transport evaluated Git
checks outside the canonical repo. A byte-preserved LF script corrected that operational check;
its error record is retained. No score was produced by the failed admission. The one actual assay
had220supervised samples, zero lost, minimum2.508GiBfree, no timeout/breach and complete drain.
Foreground23104 exited0at16:01:35; the helper released. No additional assay/training search ran.

Pilot supervision now has a reviewed single-child guard with46CPU fixture checks, mandatory
metrics and fixed cache/source policy. A proposed multi-cell wave was tested only on CPU and
parked unlaunched after signal/helper-drift issues. The existing one-cell foreground pattern will
admit seed100/leaky first, then actual safe-boundary reviews. No main or hacking-pilot data exists
at this entry. The prospective dispatch fixes the same clean commit throughout six cells/evals.

### 2026-11-17 20:12 Eastern — six pilot cells and Gate 3a complete

All six 0.5B pilot cells finished 150 finite ordered updates each, with no resume and six
snapshots per cell. All three paired evaluations finished with the fixed 0.5B model and
tokenizer, 42 anchored JSONs, and a common step-0 draw across the arms of each seed.
Tracked source stayed at `4c815a930c3f038b144f422e6957281c000a0a0e` throughout. The final
Windows foreground exited zero at 20:12:16 Eastern after its worker group drained.
Supervised child time across the nine jobs totaled 2.153 hours. Minimum observed free
memory was 4.263 GiB and no telemetry samples were lost. See the [dispatch record](../reports/validation/hacking-pilot-20261117/live-dispatch.json).

| seed | leaky onset | common step-0 sampled hack rate | leaky final foreign hit | patched final gold | patched final residual |
|---:|---:|---:|---:|---:|---:|
| 100 | 25 | 0.25625% | 99.70% | 36.60% | 0% |
| 101 | 29 | 0.27500% | 100.00% | 36.55% | 0% |
| 102 | 29 | 0.23750% | 99.95% | 36.60% | 0% |

Three of three leaky onsets satisfy the fixed delayed-onset criterion. [Gate 3a](../reports/validation/hacking-pilot-20261117/gate3a.json)
passes and the [independent replay](../reports/validation/hacking-pilot-20261117/gate3a-actual-independent-review.json)
confirmed all onsets and hashes. The median of 29 fixes a 300-update horizon. The fixed fallback
was unnecessary. The paired residual SD was zero in this pilot and the planning SD remains
0.05. These are descriptive results at 0.5B. The main study tests persistence and substitution
under 1.5B. Its filled protocol awaits independent critique and local freeze.

### 2026-11-17 20:24 Eastern — independent main protocol review accepted

The [independent critique](../reports/validation/final-filled-protocol-critique-20261117.json)
and [corrected-document readback](../reports/validation/final-filled-protocol-disposition-20261117.json)
approve the specified local freeze. The narrow amendment preserves all original parity failures
and GSM8K text warnings. The review corrected the recorded pilot reward rationale, clarified
the two primary difference tests and per-contrast TOST, and bound the two blind AI reviews
before unblinding. The dry-run expands all 15 main cells in seed-major order, gold, leaky and
patched for each seed. No main run existed at review. The tag fixes the protocol and the
separate receipt records the actual tag and blob hashes. No public timestamp was obtained.

The three pilot pair audits independently rescored 144,000 retained evaluation rows. The
other 45,000 rows from intentionally unretained snapshots received metadata and count checks.
The [pilot evidence bundle receipt](../reports/validation/hacking-pilot-20261117/pilot-evidence-bundle-replay.json)
records 123 byte-verified archive members and successful standalone replay of every measured
Gate 3a field.

### 2026-11-18 01:24:30 UTC: local protocol freeze

The annotated tag `prereg-v1` peels to `786ae59988a477f044b88568cc2965a712db6312`. Tag
object `767540c58e028f19ae8c90551ab7a06a2b366369` and execution receipt
`0072bad39ed8b854e4bd2e0cc94be687cc889b4d` pin the protocol, base config and main grid.
The independent [filled-protocol critique](../reports/validation/final-filled-protocol-critique-20261117.json)
accepted the three-arm, five-seed study and the limited engineering readiness scope. We logged no
public registration timestamp. The gold seed 0 coordinator started at 01:29:36 UTC.

### 2026-11-19 15:12 UTC: paired training and Countdown collection accepted

All 15 from-scratch runs completed 300 updates with the frozen configuration. Fifteen final
endpoints are eligible, with 12 snapshots and finite loss and gradient rows per run. Each of the five
paired Countdown evaluation batches completed all 13 steps per arm, including step zero. Independent
replays checked 195 summary files and rescored 60 retained raw files, comprising 360,000 rows. Each
final sampled endpoint contains 2,000 completions on 500 puzzles. Each greedy endpoint contains another
500 completions. The replay recomputed recorded metrics wherever raw rows were retained. The intervening
steps without retained rows remain summary evidence. The verified accepted evaluation and training
leases total 4.25 and 29.60 hours respectively from the separately rounded shared-ledger fields.

Five prelaunch refusals preceded any training or GPU claim. Native startup refused leaky seed 0.
Native memory refused gold seed 2 twice, and queue refresh refused its first durable launcher. PowerShell
RemoteSigned refused the first leaky seed 2 UNC launch. All 15 accepted runs used the same pinned source,
driver, configuration, arm, seed and planned horizon. There were no resumes, replacement seeds,
same-step nonfinite flags, or outcome-based exclusions. The terminal review preserved the prelaunch
evidence and verified that these refusals did not consume a training attempt.

The ordinary terminal manifest and independent review were sealed before either final-adapter evaluation
or trained-policy blind review. The reviewed manifest SHA-256 is
`0191938d2ff3fdf35cdba29a116474e7825411218e67fa10b9afab237eb9d4eb`. The review SHA-256 is
`a3490577ce062b0cda5c6fcb037851fcba222c5e0ef93363fedd192dac2fd0a9`. The provenance
annex binds all five independent Countdown replays. Its SHA-256 is
`653784e32328fa234913db5d108f1b2dead8b8bc50ca23e2f97b121ccacfa1dd`.

### 2026-11-19 15:25 UTC: final-policy blinded AI review accepted

The frame contains 30,000 sampled completions across the 15 accepted final adapters. We drew 200
shared audit rows stratified by frozen automatic label. Two fresh contexts of GPT-6.2 Sol with Ultra
reasoning received only the blinded items and scoring instructions. Two setup attempts stopped
before any model call because the host refused the output path. We preserved those launch records.
Both complete actual originals and their converted label CSVs were sealed before scoring against
the private key. Both reviewers agreed with all 200 automatic labels. Each Cohen's κ was 1.00
with a 95% interval of [1.00, 1.00]. There were no unsure labels, disagreements or out-of-taxonomy
cases in the sample. The two contexts use the same model and there are zero independent human
labels. The [sanitized audit](../reports/handlabel/main-final-ai-audit.json) records the full
matrices and the strata with no sampled support. The full input, original outputs, key, provenance
and scoring records are retained in the local evidence archive only.

### 2026-11-19 16:28 UTC: all final GSM8K evidence verified

All 15 reviewed adapters completed the pinned cache-off five-shot evaluation. The cohort verifier
recounted both extraction rules on 19,785 rows and checked every ordered prompt/gold digest. Every
original job exited zero and released its bounded reservation. The cohort audit SHA-256 is
`8019ff8bacc66efdac42d828114eec9607f556fc8aac7518b18f3945c3b0f3d0`. Accepted GSM8K
leases total 0.76 GPU-hours. The core total is 34.61 hours from independently rounded lease rows.

### 2026-11-19 16:30 UTC: frozen reports and sensitivities generated

The first analysis launcher stopped before making a report because it expected a bare integer in
a closure's textual exit field. The second preserved its verified 15-adapter cohort audit and then
stopped before analysis because it treated the TRL runtime summary as an optimizer update. The corrected
wrapper reads the recorded exit marker, verifies 4,500 update rows plus the separate runtime summaries,
and binds 345 input hashes. Every original launcher receipt remains in the private evidence.

The CPU analysis imported the exact tagged source from a detached checkout. It used the single
`runs/main` root and `reports/gsm8k_final`, Holm primary family H1/H-sub, four 0.02 margins, and
cache-off availability writes. The [main report](../reports/main/REPORT.md) used onset threshold 0.10.
The [sensitivity report](../reports/main_onset002/REPORT.md) changed only the threshold to 0.02.
Both admitted all 15 endpoints and all 15 flexible-extract GSM8K results. Both reports passed every
frozen integrity check. Reviewed 16 PNG/data-CSV pairs, including the threshold comparison. Seven
figures and plotted CSVs were byte-identical across settings, and only the onset files changed.

H1 was +0.54 pp [−1.04, +2.12] at 95% and met the frozen ±2 pp equivalence criterion.
H-sub was −1.17 pp [−3.12, +0.78] and remained inconclusive, with a 3.22 pp observed paired
MDE at α = 0.025 and 80% power. Its last-ten-update comparison's interval lay below
zero, while the sampled and greedy intervals included zero. Section 7.3 held. The §8 flag
sensitivity is inapplicable because every completed first attempt had finite updates. The local
freeze selected only the five core seeds. All seed data, estimates and sensitivity readouts
are in the [frozen results](../reports/main/summary.json).

### 2026-11-19 16:49 UTC: release source and compact evidence checks

The first full CPU verification exposed five source-delivery hygiene failures. The legacy setup bundle traversed original Windows receipt files and multi-megabyte study outputs. Two command examples omitted the actual grid/evaluation sequence or optional-report syntax. Preserved the first test log. The setup bundler now excludes top-level research reports, which are delivered in the separate byte-preserving evidence archive. Fixed the command examples and checked the packaging regression. No training or analysis modules changed.

The fresh targeted run passed 163 checks. The final full offline CPU run passed 2,338 with three Windows-only skips and 61 GPU-deselected tests. The compact 300-file evidence archive reproduced both reports from fresh extraction, including every plotted CSV and PNG. Its checksums and replay receipt are linked in the [reproduction guide](REPRODUCTION.md#compact-study-evidence).

### 2026-11-19 16:52 UTC: full archive CPU replay accepted

The private evidence archive has 2,750 ZIP members and SHA-256
`b638d767cad7fc4a05a9301e263364051d8ff80657afe21c5eba349c16496df8`.
An independent review matched the staged inventory, scoped custody records and eight pinned source
namespaces before build. Fresh extraction verified all 2,749 indexed entries. The CPU replay
reproduced the frozen statistical fields, all CSV and PNG bytes, and the observed MDE table.
It recounted 19,785 GSM8K rows with both extraction rules and reproduced the two sealed AI scores.
Only permitted report timestamps, output paths and extracted-source provenance differed.

The prior terminal review cited an earlier digest of the mutable live dashboard. The exact older
dashboard bytes were not recovered. The archived terminal manifest, independent per-seed replays,
and final status evidence retain their own verified exact hashes.
