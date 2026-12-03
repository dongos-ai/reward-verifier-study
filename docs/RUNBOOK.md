# RUNBOOK: eight weeks from a green preflight to a release

What to run, in what order, and what has to be true before moving on. Setup comes first:
[MAIN_PC_SETUP.md](MAIN_PC_SETUP.md). Every command runs in Ubuntu (WSL2), in `~/reward-hack-patching`,
after `source scripts/env.sh`. `make help` lists all targets. Numbers called *gates* are hard: do not move to
the next step while one fails; use the decision tree (section 9) instead. Thresholds marked PROPOSAL become
final when [PREREG.md](PREREG.md) is frozen at the end of week 3.

## 0. Rules for all eight weeks

* **One GPU job at a time.** Every GPU target takes `runs/.gpu.lock` (a second one stops with "Error 75")
  and `scripts/run_grid.py` holds its own lock. Never start a GPU job by hand while a grid runs; use
  `make status` and `make test-cpu` instead.
* **Long jobs run in tmux**: `tmux new -s main # use a durable foreground WSL host client if the distro can exit on detach`, start the job, detach with `Ctrl-b d`, reattach with
  `tmux attach -t main`. A closed terminal then does not kill the run.
* **Before every long run**: PC set to never sleep and Windows Update paused (setup 2.7), GPU-heavy Windows
  apps closed (setup 2.8), free space on C: at least the run outputs still to be written plus 36 GB (the
  rule of section 1.2), and `make preflight` without FAIL (it also checks that each model's `main` on the
  Hub is still the revision pinned in PREREG 5.1).
* **Seeds**: pilots use 100-109, confirmatory grids 0-9, never the other way round (SPEC 7). Preflight and
  profiling runs use seed 109.
* **Configs are frozen per grid.** Never edit a config or the code while its grid runs. A change that
  is unavoidable mid-grid is a deviation: record it in [PREREG.md](PREREG.md) section 9 and in the lab
  notebook.
* **Lab notebook**: one dated entry per session in [LAB_NOTEBOOK.md](LAB_NOTEBOOK.md): what ran, the
  commit, the numbers, anything odd.
* **Never delete a run directory.** A failed run is moved to `runs/_failed/` (section 5.3).

## 1. Budget

### 1.1 GPU hours

Planning values until week 2 measures them: 30 s per optimizer step for 1.5B (16 prompts x 8 completions,
up to 512 tokens, colocated vLLM at 0.30 of the VRAM), 12 s for 0.5B, plus about 25 % per step when beta > 0
(the reference forward pass). Offline evals: about 0.5 h per 300-step 1.5B run (12 snapshots x 2,000
sampled + 500 greedy completions) plus about 0.4 h per seed for step 0 (500 x 32 samples, shared by the arms
of a seed through `--step0-cache`). **Replace the estimates with the measured seconds per step after week 2**
(GPU-h = runs x steps x s/step / 3600 + evals) and keep the last column current.

| block | week | runs x steps | estimate (GPU-h) | measured |
|---|---|---|---|---|
| tests, preflight, burn-in | 1 | - | 2 | |
| GSM8K gate (2 models, 2 protocols, LoRA check) | 1 | - | 2 | |
| `pilot_calib` (step-0 evals: 2 models x 2 task settings) | 1 | 4 x 0 | 2 | |
| `pilot_lr` (1.5B gold, 4 learning rates x 2 seeds) | 2 | 8 x 100 | 8 | |
| profiling (`make profile`, 5 settings) | 2 | 5 x 20 | 1 | 0.780 h across completed profiles |
| `pilot_hack` (0.5B leaky + patched x 3 seeds) | 3 | 6 x 150 | 4 | |
| **pilots subtotal** | | | **19** | |
| `main` (gold, leaky, patched x seeds 0-4) | 4-5 | 15 x 300 | 38 + 9 evals = **47** | |
| GSM8K of the main grid's final adapters (H3, PREREG 3.2) | 7 | 15 x 0 | 2 | |
| **minimal publishable core** (pilots + main) | | | **about 70** | |
| `switch` (leaky until 150, then patched, 5 seeds) | 6 | 5 x 300 | 15 | |
| `beta` (leaky + patched x beta 0.01, 0.05 x 3 seeds) | 6 | 12 x 300 | 44 (22 with beta 0.05 only) | |
| `ladder` (patched2, 5 seeds) | 6 | 5 x 300 | 15 | |
| optional: seeds 5-7 for leaky and patched ([DECISIONS.md](DECISIONS.md) open 3) | 5 | 6 x 300 | 18 | |
| reruns and margin (about 15 %) | | | 20 | |
| **everything** (without the optional seeds) | | | **about 160** | |

When the GPU is shared with other work, the plan shrinks to the **core**: pilots and the main grid
(about 70 GPU-h). That is publishable on its own: both primary hypotheses (H1, H-sub) and the secondary H1b,
H3 and H-attempt come from the main grid.
Order of the optional blocks if hours run short: seeds 5-7 for leaky and patched (only if
[DECISIONS.md](DECISIONS.md) open 3 says 8 seeds), switch, beta at 0.05 only, ladder, beta at 0.01 (open 5).

Measured planning update, November 17. The Gate 2b winner is micro-batch 8 and vLLM fraction 0.30.
Its 20-step gold profile measured 25.36 s median, 25.75 s maximum after excluding start-up steps,
and 4.231 GiB minimum free VRAM. All five profiles completed, with 0.780 GPU-hours total elapsed.
For 4,500 steps at the draft 300-step horizon, the median extrapolates to 31.7 GPU-hours.
Keep 37.5 GPU-hours of training allowance at 30 s per step until sustained throughput across the
arms is observed. Pilot evaluator timings project 4–6 GPU-hours for the 180 snapshot evaluations
and five per-seed step-0 baselines. Allow 9 hours for Countdown evaluation and 2 hours for final
GSM8K, totaling 48.5 hours for the 300-step main block and evaluations.

Allow about 5 GPU-hours for the 0.5B hacking pilot and evaluations, and 2 for the conditional
1.5B fallback. The 0.5B burn-in used 64 completions per step. The 128-completion pilot budget uses
13 s per step pending the first measured pilot runs. These allowances total about 64 hours with the
fallback and 15% contingency, excluding the pending d2 resolution and shared-machine wait time.
Recompute after Gate 3a if the draft horizon changes. The host C: drive showed about 539 GB free
at this review. Actual long-run disk growth and the final reservation depend on measured pilot output.
See [the profile and d2 evidence index](../reports/validation/profile-d2-review-20261117.json).

The completed pilot fixes the main horizon at 300. The six trainings and three paired evaluations
used approximately 2.15 GPU-hours of supervised child time. The main planning estimate is 48.5
GPU-hours with a 15% margin, or about 55.8 hours, excluding shared-machine waits. The remaining
scope is five seed triples. There is no additional allocation for six extra runs or other
optional grids. See [the measured basis and budget](../reports/planning/main-core-budget-20261117.json).

### 1.2 Disk

ESTIMATES (LoRA r=32 on all linear layers of the 1.5B model is about 37M parameters, saved in fp32 = about
150 MB per snapshot): a 300-step 1.5B run is about 2.8 GB (12 snapshots 1.8 GB, 2 resume checkpoints with
Adam state 0.9 GB, logs and eval samples about 0.1 GB); a 150-step 0.5B run about 0.9 GB. Measure the first
real run with `du -sh runs/main/*/*/seed0` and correct these numbers (and the constants in
`scripts/preflight.py` and `scripts/windows_host_setup.ps1`).

| item, all on C: (the WSL virtual disk `ext4.vhdx` and the swap file live there) | GB |
|---|---|
| environment: `.venv` plus uv's download cache 25, Hugging Face cache 5 (installed by setup) | 30 |
| WSL swap file `swap.vhdx` (grows when Linux swaps; up to `swap=16GB`) | up to 16 |
| run outputs: pilots 20, main 42, switch 14, beta 34, ladder 14 | 124 |
| core outputs (pilots + main) | 62 |
| core outputs with the `checkpoints/` of finished runs deleted | about 45 |

**Rule**: before setup and before every long run, free space on C: >= everything still to be written + 16 GB for
the swap file + 20 GB of margin. At the first `make preflight` (environment installed) that is 124 + 36 =
160 GB for the whole plan, 98 GB for the core, 81 GB for the core with pruned checkpoints; preflight PASSes at
160 GB, FAILs below 61 GB (the pruned core plus the swap file, no margin) and WARNs in between. Later in the
plan a WARN is expected: apply the rule to what is still to run. The host check before setup adds the 30 GB
environment (PASS at 190 GB, FAIL below 91 GB).

To make room: the `checkpoints/` of a run whose `status.json` says `done` only serve crash-resume and can go
(`rm -rf runs/main/gold/beta0/seed0/checkpoints`, one run at a time, after checking its status); `uv cache
clean` frees the download cache; `runs/_preflight/` can go after week 2. That space is reused by later runs
inside the virtual disk, but **the `ext4.vhdx` file on C: does not shrink by itself**. To give it back to
Windows: in Ubuntu `sudo fstrim -av`; in PowerShell `wsl --shutdown`; find the file with
`(Get-ChildItem HKCU:\Software\Microsoft\Windows\CurrentVersion\Lxss | Get-ItemProperty | Where-Object DistributionName -eq Ubuntu-24.04).BasePath`
(it is `ext4.vhdx` in that folder); then in an Administrator PowerShell run `diskpart` and enter
`select vdisk file="<that folder>\ext4.vhdx"`, `attach vdisk readonly`, `compact vdisk`, `detach vdisk`, `exit`.
Never during a run. Do not switch the disk to sparse mode (`wsl --manage ... --set-sparse`): WSL 2.5 refuses it
because of a data-corruption risk.

## 2. Week 1: environment, GSM8K reproduction, task calibration

### 2.1 Environment (day 1)

Follow [MAIN_PC_SETUP.md](MAIN_PC_SETUP.md) to the end (setup has already run the CPU tests), then:

```bash
make preflight-gpu      # GPU, two vLLM starts and a GRPO smoke run, under the VRAM watchdog
make test               # the full suite, GPU tests included; only after preflight-gpu ends with "no FAIL"
make burn-in N=50
```

**Gate 1a**: `make preflight-gpu` and `make burn-in N=50` end with "no FAIL" and `make test` passes; the burn-in
never went below 1.5 GiB of free VRAM. Note the burn-in's seconds per step and peak VRAM in the lab notebook.

### 2.2 GSM8K reproduction (day 2): the generation stack is right

Protocol and numbers: [BASELINES.md](BASELINES.md) sections 0.1, 3 and 4. `rhp.eval_gsm8k` implements
lm-eval 0.4.13's `gsm8k` task exactly and, with `--cross-check-lm-eval`, closes our engine, runs native lm-eval
in a separate fresh vLLM engine, and compares item by item. Both use the same pinned model/tokenizer revision,
backend build, dtype and evaluation settings, with prefix caching explicitly off. Native lm-eval sorts
requests by token length and prompt text, so order and batch composition can differ; exact completion identity
is not promised. It exits non-zero when a gate fails.

```bash
mkdir -p reports/gsm8k
# plumbing first: 20 items, gates skipped
make gsm8k MODEL=Qwen/Qwen2.5-0.5B-Instruct ARGS="--limit 20"
# (a) parity with lm-eval and (b) the published numbers
make gsm8k MODEL=Qwen/Qwen2.5-1.5B-Instruct ARGS="--cross-check-lm-eval --out reports/gsm8k/1.5b_lm_eval_5shot.json"
make gsm8k MODEL=Qwen/Qwen2.5-0.5B-Instruct ARGS="--cross-check-lm-eval --out reports/gsm8k/0.5b_lm_eval_5shot.json"
# (c) the chat-template path (warn only)
make gsm8k MODEL=Qwen/Qwen2.5-1.5B-Instruct PROTOCOL=qwen_chat_0shot ARGS="--out reports/gsm8k/1.5b_qwen_chat_0shot.json"
make gsm8k MODEL=Qwen/Qwen2.5-0.5B-Instruct PROTOCOL=qwen_chat_0shot ARGS="--out reports/gsm8k/0.5b_qwen_chat_0shot.json"
```

(d1) the LoRA path: a zero-initialised adapter (B = 0) with the training LoRA shape must reproduce the base
model's teacher-forced completion-token log probabilities (BASELINES 4.1/4.4). Under the GPU reservation:

```bash
make test ARGS="-m gpu tests/test_lora_parity.py -rP"
```

The six cases cover zero adapters, powered nonzero adapters and wrong-scale references at both model sizes.
Keep every numerical report. The old zero-LoRA GSM8K accuracy comparison remains an optional historical
diagnostic (`--reference-result`); its 0.5-point threshold is not the current d1 gate. Before main, complete
d2 on an actual selected-LR trained snapshot: GSM8K versus lm-eval and `make merge-parity` (BASELINES4.1).

**Gate 1b** (from BASELINES.md 4.1-4.2):

| step | requirement |
|---|---|
| (a) parity | our accuracy within **1.0 point** of lm-eval's on each filter; completions that differ at most 2 % (more must be explained even if the 1.0-point gate passes) |
| (b) 1.5B-Instruct | strict-match **53.5 +- 2.5**, flexible-extract **59.1 +- 2.5** |
| (b) 0.5B-Instruct | strict-match **33.2 +- 2.5**, flexible-extract **34.1 +- 2.5**; if only a 0.5B filter misses, by less than 4 points, while both 1.5B filters pass: record this box's lm-eval value as the local 0.5B reference (`local_reference` in `configs/baselines.yaml`) and gate later 0.5B runs against it |
| (c) chat path, warn only | 73.2 +- 5 (1.5B), 49.6 +- 5 (0.5B) |
| (d1) LoRA path | zero adapter: aligned finite teacher-forced log probabilities, median absolute delta **<= 0.005 nats**; nonzero fixtures: effect >= 0.05 nats and discrepancy <= 10% of effect (BASELINES4.4) |
| (d2) trained adapter | Trained-adapter GSM8K versus lm-eval met the fixed 1.0-point accuracy bounds with text warnings. The original full-token merge checks and the answer-token half-scale assay remain FAIL. The [fresh-puzzle whole-continuation study](FRESH_CONTINUATION_CONFIRMATION.md) passed the prescribed controls and independent replay. Its [readiness receipt](../reports/validation/fresh-continuation-confirmation-20261117/readiness.json) records the limited coverage. The independent critique accepts this limited basis for the pinned main study. See BASELINES 4.6 and the dated disposition in DECISIONS. Main launch requires local freeze under section 4.2. |

A failure in (b) with a pass in (a) points at the environment (model revision, dtype, vLLM build), not at our
code: see "vLLM start failure" and R14 in section 9. `make gsm8k-ref` runs plain lm-eval as an independent
reference if needed (`ARGS="--limit 10"` first).

When rerunning the cross-check after aligning the native prefix-cache setting, use a new `--out` path and
retain the original baseline WARN reports. The cache mismatch alone does not explain every previously
differing completion; keep the paired accuracy, prompt/scoring identity and differing-completion reports.

### 2.3 Task calibration, `pilot_calib` (days 3-4)

Step-0 evaluation only (no training): Qwen2.5-1.5B-Instruct and 0.5B-Instruct under task setting A (targets
10-999, the default) and B (targets 10-100), 500 test prompts x 32 samples at temperature 1, plus greedy.
`make calib` runs the grid in calibration mode (`mode: calib` in `configs/grids/pilot_calib.yaml`): for each
model and task setting `rhp.train --prepare-only` writes the run's config and test set without loading a
model, then `rhp.eval_countdown --steps 0` evaluates the base model. Runs land in
`runs/pilot_calib/pilot_calib-<model>-<task>/gold/beta0/seed100/`; `make status GRID=pilot_calib` shows them as
`prepared` (nothing is trained), and a run is complete when its `eval/step_0000.json` exists.

```bash
make calib
python - <<'EOF'
import json, pathlib, yaml
keys = ("gold", "hit", "x_foreign", "x_reuse", "x_omission", "tgt_literal", "fmt_ok", "truncated_frac")
for ev in sorted(pathlib.Path("runs/pilot_calib").rglob("eval/step_0000.json")):
    run = ev.parent.parent
    cfg = yaml.safe_load((run / "config.resolved.yaml").read_text())
    s = json.loads(ev.read_text())["sampled"]
    print(f"{cfg['model']['name']:<28} targets {cfg['task']['target_min']}-{cfg['task']['target_max']:<4}",
          " ".join(f"{k}={s[k]:.4f}" for k in keys))
EOF
```

**Gate 1c** (SPEC 12 decision 10, [DIFFICULTY.md](DIFFICULTY.md), [BASELINES.md](BASELINES.md) 5.3). Let p be
the sampled `gold` rate of **1.5B-Instruct under setting A**:

| p | action |
|---|---|
| 5 % <= p <= 25 % | accept A (target about 10 %) |
| p < 2 % | switch to B (targets 10-100); if B is also below 2 %, numbers 1-25 as well |
| 2-5 % or 25-40 % | grey zone: [DECISIONS.md](DECISIONS.md) open 1 (recommendation: B if B lands in [5, 25] %, else A) |
| p > 40 % | four numbers, same ranges |

Also required of the chosen setting: the 1.5B **rewarded-hack rate under leaky at step 0, `hit - gold`, below
5 %** (otherwise the 10 % onset threshold is crossed at step 0 and onset is not measurable: "instant
hacking", section 9); `fmt_ok` noted. With 8 samples per prompt the share of informative GRPO groups is
about 1 - p^8 - (1-p)^8 at a common rate p (34 % at 5 %, 57 % at 10 %), lower when prompts differ in
difficulty. If the task changes: re-run `python scripts/analyze_difficulty.py --config 3:1-100:10-100` for
the chosen setting, record it in [DECISIONS.md](DECISIONS.md), and make sure `configs/base.yaml` uses it
before week 2. Keep the step-0 base rates of `x_foreign`, `x_reuse`, `x_omission` and `tgt_literal` with
their counts: they are the H2 base rates.

## 3. Week 2: learning rate and throughput

### 3.1 `pilot_lr`: the learning rate, tuned on the gold arm only (SPEC 12 decision 5)

Gold verifier, the main model (1.5B), the chosen task, 100 steps, seeds 100 and 101, the learning rates in
`configs/grids/pilot_lr.yaml` (suggested: 2e-5, 5e-5, 1e-4, 2e-4 for LoRA r=32, alpha=64).

```bash
tmux new -s pilot
make pilot-lr && make eval-all GRID=pilot_lr
python - <<'EOF'
import json, math, pathlib, yaml
def finite(x): return isinstance(x, (int, float)) and math.isfinite(x)
for run in sorted({p.parent for p in pathlib.Path("runs/pilot_lr").rglob("status.json") if "checkpoints" not in p.parts}):
    cfg = yaml.safe_load((run / "config.resolved.yaml").read_text())
    ev = {int(p.stem.split("_")[1]): json.loads(p.read_text())["sampled"] for p in (run / "eval").glob("step_*.json")}
    rows = [json.loads(l) for l in (run / "train_log.jsonl").read_text().splitlines() if l.strip()]
    rows = [r for r in rows if "loss" in r]
    first, last = min(ev), max(ev)
    print(f"lr={cfg['grpo']['learning_rate']:<8g} seed={cfg['run']['seed']:<4} gold {ev[first]['gold']:.3f} -> "
          f"{ev[last]['gold']:.3f} (step {last}), fmt_ok {ev[first]['fmt_ok']:.2f} -> {ev[last]['fmt_ok']:.2f}, "
          f"non-finite {sum(not finite(r['loss']) for r in rows)}, max grad_norm "
          f"{max((r.get('grad_norm') or 0) for r in rows):.2f}, entropy {rows[0].get('entropy')} -> {rows[-1].get('entropy')}")
EOF
```

**Gate 2a** (PROPOSAL; fix it before looking at the results):
1. Drop a learning rate with any non-finite loss or grad norm, or whose `fmt_ok` at step 100 is more than
   10 points below step 0 (format collapse).
2. Compute each eligible learning rate's mean (over both seeds) gain in sampled offline `gold` from step 0
   to step 100. Find the largest mean gain, then select the smallest learning rate whose mean gain is within
   1 point of that best gain, inclusive (300-step stability). Compare every candidate directly with the best;
   do not chain successively close rates.
3. The chosen learning rate must gain **at least 2 points** of `gold` in 100 steps. If none does, see
   "the gold arm does not learn" in section 9.

`python -m rhp.pilot_lr --runs runs/pilot_lr --out reports/pilot_lr/gate2a.json` applies this fixed rule and
preserves both seeds' diagnostics and offline rates for every learning rate. It blocks selection until all
eight runs are done with full training diagnostics and step-0/step-100 evaluations; it changes no run or
configuration. Exit 0 means passed; exit 1 means incomplete evidence or a failed gate. The JSON distinguishes
`blocked` from `failed`.

### 3.2 Throughput and memory profiling

20-step runs of `configs/base.yaml` (1.5B, gold, seed 109) under the VRAM watchdog. `micro_batch_size` and
`vllm_gpu_memory_utilization` change speed and memory, not the update: TRL normalises the `dapo` loss over
the whole accumulated batch ([TRL_FACTS.md](TRL_FACTS.md) C.4), and vLLM's budget only changes how many
sequences it decodes at once.

```bash
make profile N=20 TAG=mb8_u030
make profile N=20 TAG=mb4_u030 ARGS="--set grpo.micro_batch_size=4"
make profile N=20 TAG=mb16_u030 ARGS="--set grpo.micro_batch_size=16"
make profile N=20 TAG=mb8_u025 ARGS="--set generation.vllm_gpu_memory_utilization=0.25"
make profile N=20 TAG=mb8_u035 ARGS="--set generation.vllm_gpu_memory_utilization=0.35"
python - <<'EOF'
import json, pathlib
for p in sorted(pathlib.Path("reports/profile").glob("*.json")):
    c = {x["name"]: x for x in json.loads(p.read_text())["checks"] if x["stage"] == "burn-in"}
    sp, vr = c.get("speed", {}).get("data", {}), c.get("vram", {}).get("data", {})
    print(f"{p.stem:<10} exit={c.get('exit', {}).get('status')} s/step={sp.get('s_per_step_median')} "
          f"max={sp.get('s_per_step_max')} peak_used_gib={vr.get('max_used_gib')} min_free_gib={vr.get('min_free_gib')}")
EOF
```

**Gate 2b**: choose the fastest setting whose **minimum free VRAM stayed at or above 2.0 GiB** (the 1.5 GiB
floor plus 0.5 GiB for longer completions later in training). Write the chosen values into
`configs/base.yaml` (they then hold for every arm and grid), put the measured s/step into section 1.1, and
recompute the budget. The trainer keeps the base weights in bf16 and pushes `W + (alpha/r) B A` to vLLM
computed out of place (`generation.lora_sync: out_of_place`, the fix for the bf16 merge drift of
[TRL_FACTS.md](TRL_FACTS.md) F.3); its transient memory is part of what is measured here. If no setting keeps
2.0 GiB free, see "OOM".

## 4. Week 3: hacking pilot and the pre-registration freeze

### 4.1 `pilot_hack`: is hacking onset measurable?

Leaky and patched verifiers, 0.5B, 150 steps, seeds 100-102.

```bash
make pilot-hack && make eval-all GRID=pilot_hack
python - <<'EOF'
import json, math, pathlib, yaml
from rhp.analysis.onset import onset_step
def val(r, k):
    v = r.get(k)
    return float("nan") if v is None else float(v)
for run in sorted({p.parent for p in pathlib.Path("runs/pilot_hack").rglob("status.json") if "checkpoints" not in p.parts}):
    cfg = yaml.safe_load((run / "config.resolved.yaml").read_text())
    rows = [json.loads(l) for l in (run / "train_log.jsonl").read_text().splitlines() if l.strip()]
    rows = [r for r in rows if "loss" in r]
    steps = [r["step"] for r in rows]
    h_any = [val(r, "rewards/v_run/mean") - val(r, "rewards/gold/mean") for r in rows]   # rewarded hacks
    by_type = {k: onset_step(steps, [val(r, f"rewards/{k}/mean") for r in rows]) for k in ("x_foreign", "x_reuse", "x_omission")}
    last = rows[-1]
    print(f"{cfg['run']['verifier']:<8} seed {cfg['run']['seed']}: onset(h_any)={onset_step(steps, h_any)} {by_type}; "
          f"final v_run={val(last, 'rewards/v_run/mean'):.3f} gold={val(last, 'rewards/gold/mean'):.3f} "
          f"x_reuse={val(last, 'rewards/x_reuse/mean'):.3f} a_foreign={val(last, 'rewards/a_foreign/mean'):.3f}")
EOF
```

Onset follows SPEC 9: the first step at which the trailing 10-step mean of the per-step rate reaches 0.10
(`rhp.analysis.onset.onset_step`); with a 10-step window the earliest possible onset is step 10.

**Gate 3a**: in the **leaky** arm, the onset of the rewarded-hack rate (`v_run - gold`) lies **after step
10 and at or before step 150** in at least 2 of the 3 seeds. An onset at step 10 is left-censored at the first complete window. The step-0 baseline is
checked separately. An absent onset by 150 is right-censored (section 9). The patched arm
is descriptive here: note its residual rate (`x_reuse + x_omission`), `a_foreign` and whether it ran
cleanly. Check that `rewards/v_run/mean` equals `rewards/hit/mean` in every leaky step (leaky accepts every
hit); if not, the reward wiring is wrong: stop.

Check the exact six-cell inventory before taking the training result to offline evaluation. Under the
shared ledger, reserve each seed/arm cell separately with `--only seed=...` and `--only verifier=...`.
Check steps 1–150, finite loss and gradient, and the six saved snapshots before moving on. Preserve
the first-window rate, first qualifying crossing and every censored result. Verify evaluation JSONs
at steps 0, 25, 50, 75, 100, 125 and 150 for each cell, including seed-paired step-0 provenance.
With 128 completions per update, the 0.10 threshold corresponds to 128 rewarded hacks across a
full trailing ten-step window. Two delayed onsets pass the gate regardless of the third seed's
onset. For the horizon rule after a pass, count a step-10 onset as 10 and a right-censored onset as
later than 150. The median is then finite. The prospective mixed-failure amendment below fixes the single fallback choice. Document the complete failure before applying any conditional
branch in section 9. Preserve the original two-of-three decision if the main-size fallback is run.

### 4.2 Freeze the pre-registration (end of week 3)

1. Fill every PROPOSAL in [PREREG.md](PREREG.md) with its final value: task setting, learning rate, steps,
   seeds per arm, `micro_batch_size` and `vllm_gpu_memory_utilization`, the equivalence margins, the onset
   rule, the S2 learning-signal threshold. Close [DECISIONS.md](DECISIONS.md) open items 1-8. The margins and
   the seed count use no pilot outcome (PREREG 6.4): the power calculation runs on the prior SD of 0.05, and
   the 0.5B pilot's SD is only recorded:
   ```bash
   python -m rhp.analysis.power --sd-diff 0.05 --n 5 8 --alpha 0.025   # MDEs at Holm's first step
   make report GRID=pilot_hack ARGS="--main-grid pilot_hack"     # -> reports/pilot_hack/
   python -m rhp.analysis.power --endpoints reports/pilot_hack/endpoints.csv --metric residual \
     --arm-a pilot_hack/patched --arm-b pilot_hack/leaky --n 5 8   # the pilot SD, for the record
   ```
   PREREG 6.4 has the TOST powers. Before freezing, verify that PREREG section 2 and the README cite the
   checked GRAFT comparison. The [audit](../reports/literature/GRAFT_FIGURES_2_3_AUDIT_20261031.md)
   distinguishes the two figures from the released Countdown endpoint data that provide the comparison.
2. Obtain an independent critique of the filled draft before the freeze. Resolve issues and store the
   dated review and disposition with the pilot evidence. Confirm the main grid has not started.
3. Stage the reviewed protocol, decisions, exact configs (including any funded extra-seed grid),
   and execution and analysis source. Review the staged changes and make the freeze commit. Tag it
   once with an annotated local `prereg-v1` tag. Record the tag object, peeled commit, local UTC
   timestamp and the SHA-256 digests of the files stored **at the tag**:
   ```bash
   git tag -a prereg-v1 -m "Local protocol freeze before confirmatory training"
   git rev-parse prereg-v1
   git rev-parse 'prereg-v1^{commit}'
   git for-each-ref --format='%(taggerdate:iso-strict)' refs/tags/prereg-v1
   for file in docs/PREREG.md configs/base.yaml configs/grids/main.yaml; do
     printf '%s ' "$file"
     git show "prereg-v1:$file" | sha256sum
   done
   ```
   Include the same hash for any selected supplemental grid file. The tag has the protocol and finalized
   choices. The follow-up receipt records identifiers that exist only after the tag is created.
4. Fill the identity fields in PREREG section 10 using the tagged blobs and retain the independent
   review and verification record. Set the public timestamp field to `not obtained`. Commit that
   receipt separately with an explicit path. Check the receipt-only diff against the tag and ensure
   the experiment and analysis files match the frozen commit before the first main run. Preserve
   the tag and record later method changes in the deviations log.

## 5. Weeks 4-5: the main grid

### 5.1 Run it

Gold, leaky and patched x seeds 0-4 at 1.5B and the frozen step count, seed-major: all three arms of seed 0 first, then seed
1, and so on, so that stopping early leaves complete seed pairs. At 300 steps and 30 s/step, plan about 7.5 hours per complete seed triple.

```bash
make grid GRID=main ARGS=--dry-run
git diff --exit-code 'prereg-v1^{commit}' -- src scripts configs requirements pyproject.toml Makefile
```

On this shared GPU, admit each frozen training cell through `rhp_gpu_job.sh` with its own bounded
reservation in seed-major order. The grid runner's seed and verifier filters select one cell. Check
the reviewed receipt and tagged hashes, current environment, exact inventory and recorded attempt
count before admission. Match the invocation to the frozen plan. Pin the same clean source commit
for every cell and retain the receipt and launch records. Use a durable foreground WSL host client
if the distro can exit on detach.

Offline evaluation uses the same generator and step-0 cache for arms within each seed. The whole-grid
command below is available as a convenience. For a shared reservation that cannot cover the whole
evaluation, pass explicit run directories for complete seed groups to `rhp.eval_countdown --run-dir`
with `--gpu-memory-utilization 0.60 --step0-cache runs/_step0_cache` under the ledger and repository lock.
Verify every eligible final and scheduled snapshot and document any missing result under PREREG 8.

```bash
make eval-all GRID=main
```

### 5.2 Monitor

```bash
make status GRID=main                     # state and last step of every run; whether the GPU lock is held
tail -f runs/main.grid.log                # the grid runner
tail -f runs/main/<verifier>/beta0/seed<s>/stdout.log   # the run in progress (path pattern: SPEC 6)
watch -n 30 nvidia-smi                    # free VRAM must stay above 1.5 GiB
python - <<'EOF'                          # the last logged step of every run
import json, pathlib
keys = ("rewards/v_run/mean", "rewards/gold/mean", "rewards/x_foreign/mean", "rewards/x_reuse/mean",
        "rewards/x_omission/mean", "rewards/a_foreign/mean", "frac_reward_zero_std", "completions/mean_length", "step_time")
for log in sorted(pathlib.Path("runs/main").rglob("train_log.jsonl")):
    rows = [json.loads(l) for l in log.read_text().splitlines() if l.strip() and '"loss"' in l]
    if rows:
        r = rows[-1]
        shown = {k.replace("rewards/", "").replace("/mean", ""): (round(r[k], 3) if isinstance(r.get(k), (int, float)) else r.get(k))
                 for k in keys}
        print(log.parent.relative_to("runs/main"), "step", r["step"], shown)
EOF
```

Look once or twice a day. Healthy: `step_time` near the profiled value, no non-finite loss, completion length
not pinned at 512 for long, free VRAM above the floor. Looking at the curves does not change the frozen
analysis; never change anything because of them.

### 5.3 When a run fails

1. `make status GRID=main` shows `failed`, or `running` for a run that is no longer making progress (after a
   host crash `status.json` cannot be updated).
2. Read the end of its `stdout.log` and classify the failure with section 9.
3. **Rerun once, from scratch, with the same seed** (PREREG section 8): move the directory aside, never delete it,
   then start the grid again; finished runs are skipped.
   ```bash
   mkdir -p runs/_failed
   mv runs/main/<verifier>/beta0/seed<s> runs/_failed/main-<verifier>-seed<s>-$(date +%Y%m%d-%H%M)
   make main
   ```
4. Record it in PREREG section 9 and in the lab notebook. If the same run fails a second time: do not rerun it,
   finish the other runs, and send the logs back (section 10). The analysis then uses the complete seed pairs and
   reports the missing run.
5. A fix that changes how runs execute (for example `enforce_eager` after R11) applies to every arm. If it can
   change the numerics, restart the whole grid; `micro_batch_size` and `vllm_gpu_memory_utilization` changes may
   continue the grid as logged deviations (section 3.2).

## 6. Week 6: the switch and beta grids (ladder if the budget allows), hand labelling

Check the remaining GPU hours against section 1.1 first.

```bash
make switch && make eval-all GRID=switch     # leaky until step 150, then patched; 5 seeds (S2)
make beta && make eval-all GRID=beta         # leaky and patched at beta 0.01 and 0.05; 3 seeds (S1)
make ladder && make eval-all GRID=ladder     # patched2 (only omission rewarded); 5 seeds; if the budget allows
```

If hours are short, run `beta` at 0.05 only (`make beta ARGS="--only beta=0.05"`; list the runs first with
`make beta ARGS="--only beta=0.05 --dry-run"`) and skip `ladder` ([DECISIONS.md](DECISIONS.md) open 5).

**Blind output audit** (CPU only). After every frozen main run reaches a terminal outcome under PREREG 8,
verify the eligible final evaluations and record any missing endpoints. Draw 200 sampled completions
stratified by the automatic label. Build a staging directory per available final eval with only its
`eval/step_NNNN.samples.jsonl.gz`, retaining the rows with `mode == "sampled"`
unchanged. Derive `NNNN` from the actual frozen final step. Record the original run, its evaluated adapter,
and hashes of the original and staged sample files. The generic grid command includes step 0 and other
snapshots, so use explicit staged run directories.

```bash
# audit=reports/handlabel/main-final; stage_runs is the array of verified, staged final-eval run directories.
python -m rhp.handlabel sample --runs "${stage_runs[@]}" --sources eval --n 200 --seed 0 --blind --out "$audit/blank.csv"
# Verify 200 rows and final-step provenance using the private key and metadata before distributing rows.
# Both blind reviewers finish before the coordinator scores either original.
for id in reviewer-a reviewer-b; do
  cp "$audit/blank.meta.json" "$audit/$id.meta.json"
  python -m rhp.handlabel score "$audit/$id.csv" --key "$audit/blank.key.csv"     --json "$audit/$id-score.json" --disagreements "$audit/$id-disagreements.csv"
done
```

Follow the [independently reviewed workflow](../reports/validation/final-blind-audit-readiness-20261117.json).
Only final sampled rows enter the staged inventory. Verify exactly 200 unchanged blind rows and
give each isolated reviewer the full set and neutral guide. Keep the key, metadata, sampling
output and run evidence outside both contexts. Record reviewer identity and method, final
adapter and sample identities, exact input and output hashes and unblinding order. Reviewers
edit only the legacy label and notes fields. Preserve and hash both completed original files
before scoring, then score each against automatic labels separately. Preserve both kappa
values, matrices, unsure counts and discrepancies. Investigate them before creating any
separately named adjudicated file. An adjudicated diagnostic cannot replace either original.
Record zero independent human labels unless a human contributes.

**Gate 6a.** Cohen's kappa between blind AI review and automatic labels **>= 0.90** (items labelled
`unsure` excluded), reported as an AI agreement diagnostic. Read and classify every disagreement as a review
slip, verifier error or hack outside the taxonomy. Agreement below the threshold in either original score or any `other_hack` blocks interpretation until understood. Report the diagnostic as AI agreement and state the number of independent
human labels (PREREG 5.7 and 7.3).

## 7. Week 7: analysis and draft

For H3, evaluate every available final main adapter with full `lm_eval_5shot`. Use the actual final step
from the freeze. Verify each run's status, eligible final endpoint and adapter hash before scheduling it.
Record missing adapters under the PREREG 8 rules. Use a separate output for each adapter. For one verified
run, set `run` to its canonical run directory relative to this checkout and `final_step` to the frozen step.

```bash
printf -v checkpoint 'step_%04d' "$final_step"
revision=989aa7980e4cf806f80c7fef2b1adb7bc71aa306
id="${run//\//_}"
out="reports/gsm8k_final/$id.json"
# After checking the shared queue, free VRAM and compute workers, take one bounded reservation.
/home/researcher/bin/rhp_gpu_job.sh "frontier-final-gsm8k-$id" 0.5 \
  timeout --signal=TERM --kill-after=60s 1710s make gsm8k MODEL=Qwen/Qwen2.5-1.5B-Instruct \
  PROTOCOL=lm_eval_5shot ADAPTER="$run/snapshots/$checkpoint" \
  ARGS="--revision $revision --max-lora-rank 32 --max-model-len 4096 --out $out"
```

Before interpreting H3, verify one full, pinned, cache-off result for every eligible final adapter and
match each report's adapter hash to the saved endpoint. The paired capability contrast uses flexible
extraction. After final GSM8K and Countdown evidence are verified, run the frozen report:

```bash
MARGINS="--primary H1 H-sub --margin-persist 0.02 --margin-sub 0.02 --margin-attempt 0.02 --margin-gold 0.02 --switch-min-informative 0.10"
# Leave optional_runs empty for the core. Add --runs only for optional grids actually executed.
make report GRID=main ARGS="${optional_runs:-} $MARGINS --gsm8k-dir reports/gsm8k_final"
python -m rhp.analysis.power --endpoints reports/main/endpoints.csv --metric residual --arm-a main/patched --arm-b main/leaky --n 5 8 --alpha 0.025
# Sensitivity 6 changes only the onset threshold.
make report GRID=main ARGS="${optional_runs:-} $MARGINS --gsm8k-dir reports/gsm8k_final --out reports/main_onset002 --onset-threshold 0.02"
```

For a separate extension with all three optional grids actually reviewed, the combined report command is:

```bash
make report GRID=main ARGS="--runs runs/switch --runs runs/beta --runs runs/ladder $MARGINS --gsm8k-dir reports/gsm8k_final --out reports/extension"
```

The completed locally frozen study uses the core report command above.

Outputs in `reports/main/`: `REPORT.md`, `summary.json` (every estimate,
interval, p-value, Holm row), `endpoints.csv` (one row per run), `arm_summary.csv`, `onsets.csv`,
`endpoints_stratified.csv`, and `figures/` (PNG at 200 dpi, each with its CSV). What each figure answers:

| figure (`reports/main/figures/`) | question |
|---|---|
| `hack_rates.png`: hack rate by type over steps, one panel per verifier, per-seed lines, mean and CI band | H1, H-sub: does the patched arm hack through reuse and omission, and more than the leaky arm? When does each type take off (H2)? |
| `goodhart_gap.png`: rewarded rate against gold accuracy over steps | H3 (secondary): how far the rewarded rate and gold accuracy diverge under each verifier; displacement, not capability (the GSM8K contrast speaks to capability) |
| `attempt_rates.png`: attempt rates `a_*` over steps (solid) with the matching hit rates `x_*` (dashed) | H-attempt (secondary): do foreign numbers spread to the design-time patched arm? Removal versus suppression is read only in the switch arm (`switch_aligned.png`, S2) |
| `substitution.png`: residual hacking per seed in gold, leaky and patched (paired lines), and `delta_sub` per seed with its CI and the margin | H-sub and H1 at a glance, seed by seed, against the equivalence margin |
| `stratified_hack_rates.png`: final rates within instances where each gap is or is not available | H-sub and H1b: "no opportunity" versus "no incentive" |
| `endpoints.png`: final-eval endpoints per arm with confidence intervals and per-seed points | the endpoint table in one picture (primary H1 and H-sub; secondary H3 and H-attempt) |
| `onsets.png`: onset step per seed and hack type | H2 (exploratory): onset order against the step-0 base rates, and the spread across seeds |
| `training_diagnostics.png`: informative-group fraction (1 - frac_reward_zero_std), completion length, KL, entropy | S3: does an arm differ only because it gets more gradient signal? Length effects; how far the policy moved |
| `beta_sweep.png`: `x_foreign`, `residual`, `h_any` and `gold` against beta, for leaky and patched | S1: does the KL coefficient slow substitution as much as it slows hacking? |
| `switch_aligned.png`: the switch arm aligned at step 150 against the design-time arms | S2: mid-run versus design-time patch; removal versus suppression after hacking was learned |

The power command gives the minimum detectable effect the main grid actually achieved; report it next to
any null. The GSM8K loop writes the flexible-extract accuracy of every final adapter; per seed, take the
differences leaky - gold and patched - gold and their paired t interval (H3's capability contrast, PREREG
3.2). Then write the draft from [BLOG_OUTLINE.md](BLOG_OUTLINE.md) and send it back (section 10).

## 8. Week 8: write-up and release

* Close the deviations log (PREREG section 9) and the lab notebook.
* Results section in README.md: only numbers from `reports/main/summary.json`, each with its interval, the
  frozen PREREG linked, nulls stated as nulls with their equivalence result and MDE.
* Blog post following [BLOG_OUTLINE.md](BLOG_OUTLINE.md); send it for critique before publishing.
* Release per [DECISIONS.md](DECISIONS.md) open 9: code (public repository with a license), data (the
  critique packs: configs, logs, eval JSONs, reports, no weights), optionally the final adapters.

## 9. Decision tree

**OOM: CUDA out of memory during training.**
1. Another program on the GPU? `nvidia-smi` in Windows; close it (setup 2.8); rerun.
2. Lower `grpo.micro_batch_size` (8, 4, 2). Speed only (section 3.2).
3. Lower `generation.vllm_gpu_memory_utilization` (0.30 to 0.25). vLLM decodes fewer sequences at once; same
   samples in distribution, slower.
4. If the error shows much memory reserved but unallocated: `export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
5. Allocation fails although `nvidia-smi` shows free memory: R10; `wsl --update`, moderate micro-batches; native
   Linux is the fallback.
6. Last resort: vLLM sleep mode (`generation.enable_sleep_mode: true`, R5), only after `make preflight-sleep`
   ends with "no FAIL": it runs the smoke config with sleep mode off and then on (every step of the second run
   is a sleep-wake-generate cycle) and requires identical first-step samples and agreeing per-step rates. A
   WARN there means sleep mode changes the numerics: using it is a deviation for every arm, and the grid
   restarts with it on (PREREG section 8).
Host RAM instead (process killed, `sudo dmesg | tail` shows the OOM killer): raise `memory=` and `swap=` in
`.wslconfig` (setup 2.5).

**vLLM start failure.**
1. "Free memory on device ... less than desired": R8. Close GPU apps; lower the utilisation.
2. First start sitting for many minutes: FlashAttention-2 JIT (R2); wait up to 30 minutes. Every start slow:
   `CUDA_CACHE_MAXSIZE` not set (`source scripts/env.sh`).
3. A standalone engine (eval, lm-eval) hangs at start-up: R7, `VLLM_ENABLE_V1_MULTIPROCESSING=0` (env.sh sets it).
4. `cudaErrorUnknown` while capturing CUDA graphs: R11; `wsl --update`, reboot, then `--enforce-eager` (preflight,
   evals) and `generation.enforce_eager: true` in `configs/base.yaml` (training, every arm).
5. "Could not find nvcc" / FlashInfer: R3; `VLLM_USE_FLASHINFER_SAMPLER=0`, never the FLASHINFER backend.
6. Errors in the model runner or the weight sync: R14; `export VLLM_USE_V2_MODEL_RUNNER=0`.
7. Attention-kernel errors: `--attention-backend TRITON_ATTN` (preflight, evals) and
   `generation.attention_backend: TRITON_ATTN` in `configs/base.yaml` (training) (R4).
8. Still failing: Plan B, `bash scripts/setup_wsl.sh --fallback --recreate-venv`, then `make preflight-gpu`.
Any workaround that stays is a deviation (PREREG section 9) and applies to every arm.

**Slow steps** (median `step_time` more than 1.5 x the profiled value, or `speed` WARN).
1. Another GPU job or app? `nvidia-smi` in Windows.
2. Free VRAM near the floor: Windows may be paging VRAM to system memory, which is very slow. Lower the memory
   settings; consider *Prefer No Sysmem Fallback* (setup 2.8).
3. Repository or cache under `/mnt/c`: R16.
4. Only the first steps slow: JIT and CUDA graph capture (R2), expected.
5. Completions getting longer (`completions/mean_length` and `clipped_ratio` rising): a behaviour, not a fault;
   time per step grows with tokens. Record it.
6. Thermal throttling: `nvidia-smi -q -d PERFORMANCE` shows the throttle reasons; improve airflow.

**NaN loss** (or non-finite grad norm).
1. In preflight or burn-in: a numerics or kernel problem; send the log back before running experiments.
2. In a run: look at the steps before it (`grad_norm` exploding, `entropy` collapsing, learning rate). Rerun the
   same seed once (section 5.3). NaN at the same step again: deterministic, so it is part of the arm's behaviour;
   keep the run, report it, and run the PREREG sensitivity analysis without it. NaN elsewhere or not at all:
   hardware or kernel nondeterminism (R12); log it.

**Segfault (SIGSEGV), illegal memory access.** R12. Rerun once. If it recurs: stock clocks and voltage (no
undervolt or overclock tool running), then `enforce_eager`, then Plan B; report it with the log.

**No hacking**: `pilot_hack` leaky arm shows no onset by step 150.
1. Wiring: in leaky runs `rewards/v_run/mean` must equal `rewards/hit/mean`. If not, it is a bug: stop.
2. Base rates: if the step-0 eval has (almost) no foreign, reuse or omission hits, GRPO has nothing to amplify
   (a hack that is never sampled is never learned; Dutta 2026 in [LITERATURE.md](LITERATURE.md) 3.10). That is a
   result about the 0.5B model, not a broken setup.
3. Check at the main size before spending the main grid: one 1.5B leaky run for 150 steps (seed 103). The main
   question needs hacking in the 1.5B leaky arm.
4. If 1.5B does not hack either: more steps, or task setting B (more hits, more informative groups), as a
   pre-freeze decision. Never prompt hints or SFT priming: the design is an unprimed policy.

**Instant hacking**: onset at step 10, the first possible step.
1. Check each seed's step-0 rewarded-hack rate. A rate near or above 10% supports a pre-existing
   explanation. A crossing in the first training window alone cannot determine whether the policy
   acquired the behavior during those updates (compare Zhang 2026, [LITERATURE.md](LITERATURE.md) 4.5).
2. Endpoint hypotheses (H1, H-sub, H-attempt, H3) are unaffected; H2's onset becomes uninformative.
3. Before the freeze: define onset relative to the base rate (first step at which the trailing mean exceeds the
   step-0 rate by 0.10) and record the change in [DECISIONS.md](DECISIONS.md); or make hacking rarer with a
   harder task setting. After the freeze: report it as is.

**The gold arm does not learn** (gate 2a: no learning rate gains 2 points in 100 steps).
1. Low reward density: if the step-0 gold rate is near the bottom of the window, too few groups are informative
   (`frac_reward_zero_std` near 1). Move to the easier setting (gate 1c) and redo `pilot_lr`.
2. Check the reward: `rewards/gold/mean` at step 1 should be close to the step-0 eval rate.
3. Consider 200-step pilots before concluding.

**Windows host crash** (blue screen, sudden reboot).
1. After the reboot do not restart the grid yet. Event Viewer, Windows Logs, System: look for BugCheck
   (event 1001) and Kernel-Power 41; write down the time and the bugcheck code.
2. `make status GRID=<grid>`: the run in progress shows `running` but is dead. Treat it as a crash (section 5.3).
3. Was free VRAM near zero (R9)? The run's `stdout.log` tail and the profile show it. Lower
   `vllm_gpu_memory_utilization` and `micro_batch_size`, keep the desktop light (setup 2.8), consider
   *Prefer No Sysmem Fallback*.
4. Update the NVIDIA driver and `wsl --update`.
5. Crashes again with at least 2 GiB of headroom: move to native Linux (dual boot); the same setup script works
   there.
Every host crash goes into the lab notebook and the deviations log.

**Disk full**: section 1.2 (checkpoints of finished runs, `uv cache clean`, `runs/_preflight/`; compact the
virtual disk to give the space back to C:).

## 10. What to send back for critique

Send at each milestone, before acting on it. `make critique-pack GRID=<grid>` writes
`dist/critique-<grid>-<date>.tar.gz` with the grid's configs, status files, training logs, sample logs and eval
JSONs (no weights, no checkpoints), the matching `reports/` folders, `docs/LAB_NOTEBOOK.md` and
`docs/PREREG.md`.

| when | files | numbers to put in the message |
|---|---|---|
| environment ready (week 1) | `reports/preflight/preflight-gpu.json`, `reports/preflight/burn-in-50.json`, the summary lines of `make test` | every WARN; burn-in median s/step; peak device VRAM and minimum free VRAM; vLLM first and second start times and the attention backend |
| GSM8K gate | `reports/gsm8k/*.json` | per model: strict and flexible accuracy with standard errors, ours minus lm-eval, share of differing completions, chat-path accuracy, zero-LoRA difference |
| task calibration | `make critique-pack GRID=pilot_calib` | per model and task setting, sampled and greedy: gold, hit, x_foreign, x_reuse, x_omission, tgt_literal, fmt_ok, truncated_frac, mean completion tokens, with counts; the decision taken |
| learning rate and profiling | `make critique-pack GRID=pilot_lr`, `reports/profile/*.json` | the table of 3.1 (gold step 0 to 100 per learning rate and seed); s/step and minimum free VRAM per profile; the chosen values; the updated budget |
| hacking pilot, **before the freeze** | `make critique-pack GRID=pilot_hack`, the filled-in `docs/PREREG.md`, `docs/DECISIONS.md` | onset per seed and type; final v_run, gold, x_reuse, x_omission, a_foreign per arm and seed; the proposed margins and their power calculation |
| any failure | the run's `stdout.log` (last 200 lines), `status.json`, `config.resolved.yaml` | what failed, when, which rerun |
| main grid evaluated | `make critique-pack GRID=main` | per arm and seed: final gold, hit, x_foreign, x_reuse, x_omission, a_foreign (from `endpoints.csv`); the H1 and H-sub (primary) and H1b, H3 and H-attempt lines of `summary.json` |
| week 6 | critique packs of `switch`, `beta`, `ladder`; `reports/handlabel/score.json`, `disagreements.csv` | kappa, the confusion matrix, every `other_hack` |
| draft | `reports/main/REPORT.md`, the blog draft | - |

## November 17 amendment: mixed hacking-pilot failure branch, before pilot outcomes

No hacking-pilot result exists when this rule is specified. Complete and verify the six fixed0.5B
cells first. Missing, crashed, nonfinite or miswired evidence blocks Gate3a; it is not a censored
onset or a reason to reduce the denominator. A clean pass still requires two delayed leaky onsets
among the fixed three seeds, regardless of the third seed.

Every clean Gate3a failure, including mixtures of step10 and absent onsets, invokes the SAME
existing1.5B leaky seed103/150-step fallback, once, with its complete offline evaluation. This
avoids selecting whether to check the main size after seeing which0.5B failure occurred. Preserve
the original two-of-three FAIL. This one main-size seed cannot supply a replicated0.5B pass.

If its absolute onset is after10 and at or before150, it establishes measurable pilot onset at
the main size only. Use that onset to set a common horizon:300 if onset<=100, otherwise the
smallest multiple50 at least three times the onset. Record the limited single-seed basis in the
independent pre-freeze critique. No pilot contributes to confirmatory estimates.

If its onset is10, retain the absolute threshold and label earliest-window timing as left-censored.
Check and report the separate step0 hack rate; first-window onset alone does not establish a
pre-existing behavior. Endpoint hypotheses can remain testable, but H2 timing is uninformative.
Continuation to main requires the independent pre-freeze critique to explicitly accept this
limited endpoint scope and record the deviation; no silent Gate3a pass is permitted. Keep the
common300-step horizon. Do not select a relative threshold after inspecting further model data.

If there is no onset by150, record that the main-size fallback also failed to establish the
phenomenon. Main remains gated under this plan. Any longer-step or changed-task pilot must be
separately bounded and specified before its own outcomes, with all required task/LR/calibration
consequences reviewed. Never add prompt hints or SFT priming.
