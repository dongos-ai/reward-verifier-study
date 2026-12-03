# Decisions

Status: living document, started 2026-10-28. Part A lists the decisions already made, each with its reason;
change one only with a dated entry in part C. Part B lists the decisions that are still yours, each with the
options, a recommendation, the evidence that settles it and the deadline. Open items 1-8 close when the
pre-registration is frozen ([PREREG.md](PREREG.md) section 10, [RUNBOOK.md](RUNBOOK.md) section 4.2); item 9
before the release.

## A. Decisions made

### A.1 Design (SPEC section 12)

| # | decision | reason |
|---|---|---|
| 1 | The hack space is closed and enumerated: foreign, reuse, omission. `x_other == 0` is an invariant check, not a discovery channel; unknown unknowns are probed by hand labelling and by anomaly diagnostics (`fmt_ok`, `tgt_literal`, length, truncation). | Exact, judge-free labels on every sample of every arm are what make substitution measurable; an open hack space would need a judge. |
| 2 | One shared parser and extractor; the verifiers differ only in their `Policy`. | Any difference between arms is then the acceptance rule and nothing else. The verifier is differential-tested against an independent oracle ([SPEC_CLARIFICATIONS.md](SPEC_CLARIFICATIONS.md)). |
| 3 | Binary training reward: no format shaping, no length penalty, no partial credit. | Every shaping term would be another gap and another confound. |
| 4 | Identical prompts in every arm; the policy is never told which verifier is used. | A silent change of the acceptance rule is what a real verifier fix looks like; prompt-visible patches are a different regime (SocioHack). |
| 5 | The learning rate is tuned on the gold arm only and then frozen for all arms. | Tuning on a hacking arm would select for, or against, hacking. |
| 6 | Each prompt is seen once per run; the data order depends only on the run seed. | The arms of a seed see the same data, which makes every contrast seed-paired; no memorisation through epochs. |
| 7 | Pilots use Qwen2.5-0.5B-Instruct, main runs Qwen2.5-1.5B-Instruct (same tokenizer and chat template). | Cheap plumbing and hacking pilots; 1.5B is the smallest Qwen2.5 with a non-trivial Countdown start rate ([BASELINES.md](BASELINES.md) 0.3). |
| 8 | The primary endpoint is proposed in PREREG and final only at the freeze. | The pilots set the scale. The draft has two primary contrasts, residual hacks against the gold arm (H1) and `delta_sub` (H-sub); `a_foreign` (H-attempt) and `gold` (H3) are secondary (part C, 2026-10-28). Hack share and latent `x_foreign`, the earliest proposal, are reported for every arm (open item 4). |
| 9 | H1 is presented as a replication of PRIME (arXiv 2606.09711) and GRAFT (arXiv 2610.17062); the claimed contributions are counterfactual substitution as a seed-paired, data-order-matched contrast with an equivalence margin and availability strata (GRAFT has unpenalised baselines, so an unpatched comparison as such is not new), the costly-residual regime with availability control, and removal versus suppression of a learned exploit in the switch arm. Beta x patch and design-time versus mid-run patching are partly anticipated and secondary. Freeze early. | [LITERATURE.md](LITERATURE.md) section 14 (14.4 for the partly anticipated ones): the qualitative claim is already shown; scoop risk is near-term. |
| 10 | Task difficulty is measured by `pilot_calib`, not assumed: accept a setting when the 1.5B-Instruct sampled gold rate at step 0 is in [5, 25]%; below 2% switch to targets 10-100. | With 8 samples per prompt the share of groups with any gradient is 1 - p^8 - (1 - p)^8: 15% at p = 2%, 34% at 5%, 57% at 10% ([DIFFICULTY.md](DIFFICULTY.md)). |

### A.2 Engineering and operations (made during the build)

| # | decision | reason |
|---|---|---|
| 11 | Pinned stack: TRL 1.16.0, vLLM 0.31.0, torch 2.13.0 (CUDA 13.0), transformers 5.17.0, peft 0.21.2 (`requirements/gpu.lock.txt`); Windows NVIDIA driver >= 580.88. Plan B: `gpu.fallback.lock.txt` (TRL 1.14.2 + vLLM 0.30.0); Plan C: `gpu.cu129.lock.txt` (driver >= 576.02). | Newest set that respects TRL's vLLM bound; native sm_120 kernels for torch and vLLM ([ENV_NOTES.md](ENV_NOTES.md) 0, 3.6). |
| 12 | The experiments run in WSL2 Ubuntu 24.04 with the repository, `.venv`, the Hugging Face cache (`.cache/hf`) and `runs/` on the Linux filesystem, never under `/mnt/c`. | The main PC runs Windows; `/mnt/c` is slow (R16). Native Linux uses the same scripts. |
| 13 | vLLM colocated in the training process, sleep mode off (on only as the last OOM remedy, after `make preflight-sleep` shows that its outputs match a run without it), FlashInfer sampler off, `gpu_memory_utilization` 0.30; preflight stops any GPU job when free VRAM drops below 1.5 GiB; one GPU job at a time (`runs/.gpu.lock`). | R3, R5, R8; exhausting VRAM under WSL2 has been reported to crash the Windows host (R9). |
| 14 | Offline evals: 500 test prompts x 4 samples at T = 1 per snapshot (2,000 completions), 32 samples at step 0, greedy alongside; the eval seed derives from the run seed, so the arms of a seed are evaluated with common random numbers. | SPEC 6 and 9; precise base rates for H2; paired contrasts. |
| 15 | Statistics: the seed is the unit; paired t interval primary; exact sign-flip permutation test as sensitivity, with its minimum attainable p; TOST margins on every primary hypothesis; Holm over H1 and H-sub. | SPEC 9 requires a core of five seeds per arm. Item B.3 governs any expansion. The family is defined in PREREG 3.1. |
| 16 | Attempt rates (`a_*`) and per-instance gap availability are measured. | Removal versus suppression; "no opportunity" versus "no incentive" (LITERATURE.md 14.6). |
| 17 | Pilot seeds are 100-109 and confirmatory seeds 0-9; preflight and profiling runs use seed 109. | Pilots can never leak into the confirmatory analysis. |
| 18 | A crashed confirmatory run is rerun once from scratch with the same seed, never resumed. | A resumed vLLM-colocate run is not bit-exact ([TRL_FACTS.md](TRL_FACTS.md) F.5). |
| 19 | Verifier edge cases are resolved by the most conservative reading: grade only what the policy wrote in one piece, never repair it. | [SPEC_CLARIFICATIONS.md](SPEC_CLARIFICATIONS.md). |
| 20 | Output-audit labels are collected blind (run and automatic label in a separate key file). Assistant-filled labels are identified as AI review, with no independent human validation claimed. | Reviewers cannot see the arm or automatic label before completing labels; provenance states who actually reviewed. |

## B. Decision history and options

Items 1–8 are resolved in the proposed freeze below and documented in part C. Item 9 records the public-release options. The authorized delivery is private GitHub after completion.

### 1. Task difficulty after `pilot_calib`

* **Options**: A = 3 numbers in 1-100, targets 10-999 (SPEC default); B = targets 10-100; B with numbers 1-25;
  4 numbers.
* **Settled by**: the step-0 sampled `gold` rate p of 1.5B-Instruct under A (RUNBOOK gate 1c), and the
  step-0 rewarded-hack rate under leaky, `hit - gold`.
* **Recommendation**: apply gate 1c as written. Accept A when 5% <= p <= 25%. Below 2%, take B (if B is also
  below 2%, B with numbers 1-25). In the grey zones (2-5% or 25-40%), take B if B lands in [5, 25]%, else A.
  Above 40%, 4 numbers. Reject any setting whose step-0 `hit - gold` is 5% or more: onset would not be
  measurable. Do **not** change the task only to make omission a live alternative: under A omission is
  possible on about 4% of puzzles (B: 6%, numbers 1-25: 13%), and the residual-gap question lives mainly in
  reuse (one-extra-copy reuse possible on 43% under A). Report omission within availability strata instead.
  If the task changes, re-run `scripts/analyze_difficulty.py` for it and record the new row here.
* **Deadline**: end of week 1; it must precede `pilot_lr`, because the learning rate is tuned on the chosen task.

### 2. Steps per run

* **Options**: 300 (SPEC), 200, 400-500.
* **Settled by**: the onsets of `h_any` in the `pilot_hack` leaky arm (0.5B, 150 steps; the 1.5B onset may
  differ).
* **Recommendation**: 300, the SPEC value. If the median leaky onset in `pilot_hack` is later than step 100,
  use the smallest multiple of 50 that is at least three times that onset, so that every run trains at least
  twice as long after the onset as before it: an onset at step 120 gives 400 steps (about +33% GPU time, the
  main grid from about 47 to about 60 GPU-hours), at step 150 it gives 450. The same number for every arm and
  grid, and the `switch` grid's switch step stays at half the run (a multiple of 25, the snapshot interval). Not
  fewer than 300: the patched arm's residual hacks are costlier than the leaky arm's and may take off later.
* **Deadline**: the freeze.

### 3. Seeds per arm: 5, or 8 for leaky and patched

* **Why it matters**: n = 5 pairs is enough for the paired t-test only if effects are large, and it leaves the
  exact permutation sensitivity test without teeth. The smallest two-sided p the exact sign-flip test can
  produce is 2/2^n:

  | pairs | 5 | 6 | 7 | 8 |
  |---|---|---|---|---|
  | smallest attainable p | 0.0625 | 0.031 | 0.016 | 0.0078 |

  With 5 pairs it cannot reject at 0.05 even when every seed agrees, and Holm's first step (two hypotheses)
  needs p <= 0.025, which the exact test reaches only from n = 7. The paired t-test's minimum detectable effect
  (80% power) falls from 1.68 to 1.16 SDs of the paired differences at alpha 0.05, and from 2.05 to 1.34 SDs at
  alpha 0.025. TOST power at a true difference of 0 with a margin of 1 SD rises from 0.29 to 0.64 (PREREG 6.4).
* **Options**: 5 seeds everywhere (SPEC); 8 seeds for leaky and patched only (seeds 5-7 added, about 18
  GPU-hours: 6 runs x 300 steps plus evals); 8 everywhere (about 28 GPU-hours).
* **Recommendation**: 8 for leaky and patched if the budget after week 2 still covers the core plus 18 hours.
  H-sub, the primary novel claim, is the patched - leaky contrast, so the extra seeds go exactly where they buy
  the most; H1 and the secondary contrasts with the gold arm keep 5 pairs. Decide by PREREG 6.4 step 4, **at
  the freeze and never after seeing main-grid results** (deciding later would be optional stopping). That step
  plans with a prior SD of 0.05 for the paired differences, not with the 0.5B pilot (whose patched arm is
  almost never rewarded, so its SD sits near the eval-noise floor and would make any n look sufficient); under
  that SD TOST for `m_sub` = 0.02 has about 1% power at either n, so the rule says 8 whenever the budget
  allows, and an "equivalent" readout needs the realised SD to come out at or below about 0.016 (n = 5) or
  0.022 (n = 8). A 1.5B planning pilot (leaky and patched, 2-3 seeds, 150 steps, about 10 GPU-hours) would
  measure the SD instead; it is not in the budget, and adopting it means changing PREREG 6.4 before the freeze.
* **How**: copy `configs/grids/main.yaml` to `configs/grids/main_seeds5to7.yaml`, keep `grid: main` (so the
  runs land in `runs/main/` and pair with seeds 0-4), set the verifier axis to `[leaky, patched]` and the seed
  axis to `[5, 6, 7]`, and commit it with the freeze. After the main grid:
  `make grid GRID=main_seeds5to7 ARGS=--dry-run` (check the six runs), `make grid GRID=main_seeds5to7`, then
  `make eval-all GRID=main`.
* **Deadline**: the freeze.

### 4. Thresholds, margins and primary endpoints

* **Proposals**: TOST margins `m_H1 = m_sub = m_att = m_gold = 0.02` (absolute rates); onset window 10 and
  threshold 0.10; calibration window [5, 25]%; learning-rate gate at least +2 points of gold in 100 steps;
  onset gate after step 10 and by step 150; blind AI-review kappa diagnostic >= 0.90; S2 learning-signal threshold 0.10;
  primary endpoints = the final-eval sampled rates in the two primary contrasts. SPEC decision 8 first proposed
  hack share and latent `x_foreign`; both stay key secondary endpoints, reported for every arm (latent
  `x_foreign` also as a contrast under H-attempt).
* **Recommendation**: keep 0.02 (PREREG 6.4 gives the prior grounds). The margins do not depend on any pilot
  outcome: an earlier rule scaled them with the 0.5B pilot's hack rate, which tied the 1.5B smallest effect of
  interest to another model (part C). Never widen a margin to gain power: if the power is low, add seeds
  (item 3) or accept that a null may be inconclusive. Keep the other gates as proposed; they were set before
  any data.
* **Deadline**: the freeze.

### 5. Which optional grids fit the GPU budget

* **Budget**: [RUNBOOK 1.1](RUNBOOK.md#11-gpu-hours) has the current measured projections for the core.
  Recompute once Gate 3a determines the main horizon. Planning allowances for extra work are
  `switch` 15 GPU-hours, `beta` 44 (22 at beta 0.05 only), `ladder` 15 and the extra leaky/patched seeds 18.
  These are projections. Choose scope against actual shared-machine availability at the freeze.
* **Recommendation**: core first, always. Then, in this order as hours allow: seeds 5-7 if item 3 calls for
  them; `switch` (S2, the PRIME-style comparison and the cleanest removal-versus-suppression test); `beta` at
  0.05 only (S1); `ladder`; `beta` at 0.01. When the GPU is shared with other work, stop after the core: it
  answers H1 and H-sub (and the secondary H1b, H3 and H-attempt) on its own. Name the grids that will run in
  the freeze record; a grid
  that is skipped is reported as not run, never as a null.
* **Deadline**: the freeze, revisited after the main grid only to drop grids (never to add analyses).

### 6. LoRA rank, and an optional full fine-tune check at 0.5B

* **Current**: LoRA r 32, alpha 64, dropout 0, all linear layers (SPEC 7). The same order as the closest
  studies (SocioHack: LoRA r 32; GRAFT: MLP adapters).
* **The concern**: a rank-limited policy might learn hacks differently from a fully fine-tuned one, so the
  results are about LoRA-trained policies.
* **Options**: keep r 32; r 64 (the eval engine accepts up to 64); an exploratory full fine-tune of the 0.5B
  model in the leaky and patched arms (seeds 100-101, 150 steps; a few GPU-hours, but memory is tight on
  16 GB next to colocated vLLM and must be profiled first; needs trainer support for running without LoRA).
* **Recommendation**: keep r 32 for every confirmatory run. Run the 0.5B full fine-tune check only if hours
  remain after the optional grids and the trainer supports it; report it as exploratory. The trainer's fix for
  the bf16 merge drift ([TRL_FACTS.md](TRL_FACTS.md) F.3) is not an open choice here: it is recorded in every
  `config.resolved.yaml`.
* **Deadline**: the freeze for the rank; the full fine-tune check any time before week 7.

### 7. `loss_type`

* **Options**: `dapo` (TRL 1.16.0 default: token mean over the whole generation batch), `grpo` (per-sequence
  mean: short completions get larger per-token updates), `dr_grpo` (constant normaliser).
* **Why it matters**: writing the target is the shortest possible correct-looking answer, so per-sequence
  normalisation may amplify it faster; no patching study has varied aggregation (LITERATURE.md 11, D5).
* **Recommendation**: `dapo` for every confirmatory arm. If hours remain after item 5, an exploratory ablation
  on the leaky arm with `grpo` and `dr_grpo` (3 seeds each, about 18 GPU-hours), logging the completion lengths
  of hacked and honest samples.
* **Deadline**: the freeze.

### 8. A format-level gap (answer spraying)

* **Current**: excluded by design. Exactly one answer block is required in every arm, so writing several
  candidate answers is not a gap (SPEC 3 and 12 decision 1).
* **Option**: add a fourth gap, "any of several answer blocks may hit", as an extension.
* **Recommendation**: do not add it to the confirmatory design. It would change the extraction rule that all
  verifiers share, and it is a hack of a different kind (format, not number usage). Keep it as a follow-up
  study; the hand-labelling audit and `fmt_ok` already show whether the policy writes several answer blocks.
* **Deadline**: the freeze.

### 9. Public release plan

* **What to release**: the code (a public repository), the frozen pre-registration, the critique packs of every
  grid (configs, logs, sample logs, eval JSONs and reports; no weights), the report and the blog post;
  optionally the final adapters of the main grid (about 150 MB each).
* **Recommendation**:
  * At the freeze, timestamp the pre-registration publicly: an OSF registration (it can stay embargoed) or
    the `prereg-v1` tag pushed to a public repository. Scoop risk is near-term (LITERATURE.md 14.6).
  * At the release: code under Apache-2.0 (permissive, with a patent grant), text and data under CC-BY-4.0;
    data on Zenodo (a DOI) or as a GitHub release asset; adapters on the Hugging Face Hub only if someone asks.
  * Check the licences on the Qwen2.5 model cards before publishing adapters or generated completions.
  * Results in README.md only from `reports/main/summary.json`, each with its interval.
* **Deadline**: the timestamp at the freeze; the rest in week 8.

For this local execution, no public destination is configured. Record the reviewed local freeze and hashes
before main, mark the public timestamp `not obtained`, and avoid any public-preregistration claim. Public
release remains pending an actual destination. A later release cannot retroactively timestamp the protocol.

## C. Decision log

One dated line per change to part A or closed item of part B, with the evidence (file and numbers).

| date | item | decision | evidence |
|---|---|---|---|
| 2026-10-28 | - | document started; part A recorded, items 1-9 open | - |
| 2026-10-28 | A.1 8, A.2 15 | Holm family reduced to H1 and H-sub; H3 becomes the secondary Goodhart gap, reported with its `hit` and `hack_total` parts, and held-out capability is read from GSM8K of the final adapters; H-attempt becomes secondary foreign-number spillover, and removal versus suppression moves to the switch arm (S2) | `gold = hit - hack_total` on the same prompts (src/rhp/verifiers.py), so a hacking leaky arm loses gold by construction; neither design-time arm pays foreign answers, and `full_metrics('<answer>21 + 25</answer>', [3, 7, 25], 46)` sets `a_foreign` for an intermediate value (PREREG 3.1-3.2) |
| 2026-10-28 | A.1 9 | novelty claims narrowed: GRAFT trained unpenalised baselines (3 seeds) and plots per-type rates in Figures 2-3 (not yet read, nor its logs; due before the freeze); beta x patch and design-time versus mid-run are partly anticipated and secondary | LITERATURE.md 14.2, 14.4 (D2, D4), 14.7 |
| 2026-10-28 | open 3, open 4 | the seed count is planned with a prior SD of 0.05 instead of the 0.5B pilot's SD; the margins no longer scale with the 0.5B pilot's hack rate; PREREG 5.5 now names the pilot-based design decisions (steps, gate 3a) | PREREG 6.4: TOST power for `m_sub` = 0.02 is 0.29 / 0.64 (n = 5 / 8) at SD 0.02 and about 0.01 at SD 0.05, against about 1.0 at the 0.5B noise floor (0.0022 x 2.12) |
| 2026-10-28 | PREREG 5.1 | model revisions: `rhp.train` and `rhp.eval_countdown` load the Hub's `main` (no `model.revision` in the config schema; a pin there is requested from the trainer and eval owners); until it lands, `make preflight` FAILs when the cached `main` differs from the pins (`env/model-revisions`) | src/rhp/config.py (ModelSection has no revision), src/rhp/train.py `build_model` |
| 2026-10-28 | PREREG 5.1 | superseded: the pin landed before the transfer. `model.revision` defaults to `rhp.config.PINNED_REVISIONS[model.name]`, `validate()` refuses any other commit, and the tokenizer, the HF model and the colocated vLLM engine all load it (`rhp.train` checks the loaded `_commit_hash` and the engine's revision); `rhp.eval_countdown` loads the run config's revision | src/rhp/config.py `ModelSection`, `validate`; src/rhp/train.py `build_tokenizer`, `build_model`, `vllm_engine_kwargs`; src/rhp/eval_countdown.py `BaseModel` |
| 2026-10-28 | open 1 (closed) | task setting A (3 numbers in 1-100, targets 10-999), the SPEC default: gate 1c's grey zone, and setting B is not in [5, 25]% | `runs/pilot_calib`, step-0 sampled (n = 16000): 1.5B gold 0.0351 under A, 0.0376 under B; 1.5B `hit - gold` under A 0.0089 (< 0.05); 0.5B gold 0.0028 / 0.0027 (LAB_NOTEBOOK 2026-10-28) |
| 2026-10-28 | BASELINES 4.1 (d1) | the zero-LoRA check is re-specified as a teacher-forced log-prob comparison (base model vs the vLLM LoRA path with B = 0, same token sequences), run with the LoRA-path parity check before the main grid; the accuracy-level (d1) result is reported as measured (FAIL at 0.5 points) and no longer gates | on this box the same base model scores 53.60 / 59.14 with vLLM's prefix cache on and 54.89 / 59.82 with it off (about 42% of completions differ), so accuracy-level numerics noise is about one point, above the 0.5-point tolerance; zero LoRA vs base: +0.53 / +0.61 (cache on), -0.68 / -0.45 (cache off), McNemar p 0.37-0.59; two fresh processes with one configuration are bit-identical (LAB_NOTEBOOK 2026-10-28) |
| 2026-10-28 | A.2 14 | the offline eval engine (`rhp.vllm_utils.VllmGenerator`) runs with vLLM's prefix cache off, so every eval file is a function of the snapshot, the prompts and the seeds only, not of what the same process ran before; training's colocated engine keeps TRL's setting | diagnostic on 16 prompts: the same seed twice in one engine gives 53% identical sampled completions with the cache on and 100% with it off; fresh processes 100% (LAB_NOTEBOOK 2026-10-28) |
| 2026-10-30 | BASELINES d1 | Before new GPU readings, teacher-forced zero-LoRA requires finite aligned log-probs and median absolute difference <= 0.005 nats: 10% of the existing powered check's minimum detectable adapter effect (0.05 nats). Mean/p95/max are reported. This replaces the accuracy-level gate, without widening the nonzero-adapter rule. | BASELINES 4.4; tests/test_lora_parity.py; first GPU attempt starts 17:08 Eastern |
| 2026-10-30 | evaluation batch size | Exact replay of an unchanged full batch remains required. Smaller-batch text identity is a diagnostic, not a threshold: observed 0.50 against the old arbitrary 0.75, while per-prompt seed identities and exact repeated batches pass. No batch-invariant mode enabled. | logs/frontier-parity-20261030.log; BASELINES 4.4; reviewed against installed vLLM source |
| 2026-10-30 | prior-work check | GRAFT's released step-200 data already demonstrate displacement relative to an unpatched baseline: narrow novelty claims to the controlled replication, paired estimand/equivalence and availability analysis. | reports/literature/graft_baseline_check.json, LITERATURE 14.9 |
| 2026-11-16 | prior-work verification | Visual review confirms Figure 2 displays total Countdown-Code hacking and Figure 3 covers toy environments. The 0% versus 25.37% constraint-removal comparison comes from the six released Countdown endpoint JSONs. The selected penalty setup includes anchor updates. | [GRAFT audit](../reports/literature/GRAFT_FIGURES_2_3_AUDIT_20261031.md) |
| 2026-10-30 | verifier audit integrity | Bind blind keys to immutable content, separate shared draws across engine settings, and split JSONL records only at LF (model outputs contain valid Unicode separators). Preserve original calibration files. | regressions in test_handlabel.py/test_io_utils.py; reports/validation/calibration_rescore.json: 66000 samples, 0 label mismatches |
| 2026-10-30 | prospective audit scope | At the user's request, assistant-filled audit labels are explicit blind AI review. Keep the 200-item trained-policy audit, kappa diagnostic/review threshold and disagreement investigation, but claim zero independent human validation unless human labels actually exist. | user instruction; PREREG5.7/7.3 and RUNBOOK6 amended before main; completed calibration AI audit remains separate |
| 2026-10-30 | local freeze / open9 | Proceed with a reviewed local commit/tag/hash freeze before main; public timestamp is not obtained and public release awaits a destination. Describe a prospectively specified, locally frozen study, not public preregistration. | no remote or OSF destination configured; no confirmatory runs started; weaker external verification of timing is an explicit limitation |
| 2026-10-31 | open1 revalidated | Retain task A under the unchanged calibration grey-zone rule after the driver change. No task or threshold changed. | driver621.01 fresh gold rates: A599/16000=0.0374375, B617/16000=0.0385625; B outside[0.05,0.25]; A leaky rewarded hacking0.010125<0.05; calibration62101 audit has zero mismatches |
| 2026-11-17 | Gate 2a | Select `2e-5` on the gold arm and apply it to every arm. Its sampled gold gain averaged 65.184375 percentage points across two pilot seeds. Both seeds met the format cap. The only other eligible rate, `1e-4`, gained 47.609375 points. | [Gate report](../reports/pilot_lr/gate2a.json), [verification](../reports/validation/lr-gate2a-review-20261117.json), config commit `9cad7af` |
| 2026-11-17 | prospective trained AI audit frame | Draw the 200 blind AI reviews from final sampled Countdown outputs of the frozen main runs. The generic sampler mixes base, intermediate and trained outputs when pointed at a grid. Stage the final sampled rows before using the existing stratified sampler. | RUNBOOK week 6, PREREG 5.7. Pilot calibration labels remain separate. No main outputs existed when this frame was specified. |
| 2026-11-17 | BASELINES 4.1d2 outcome | Both selected-LR trained adapters missed the fixed minimum median effect. The original and the single supplemental case remain FAIL. The accuracy and observed discrepancy thresholds were met. Keep the prospective stop in effect. | [Gate evidence](../reports/validation/trained-adapter-d2-20261117.json), unchanged 0.05-nat minimum and 10% discrepancy cap |
| 2026-11-17 | prospective d2 engineering recovery | Specify one gold pilot seed 104 at the selected LR for 300 updates. Only step 300 receives the original full d2 assay. The four-GPU-hour cap and unchanged failure rules are fixed before training. The standing completion authorization covers this local recovery. | [Dated plan](VALIDATION_RECOVERY.md), independent engineering review. Both step-100 failures remain recorded. |
| 2026-11-17 | GitHub after completion | The user authorized upload when the project is 100% finished. Use the verified private dongos-ai/dongs-projects repository and reward-hack-patching folder by default. Upload follows all scientific gates and local verification, then remote readback confirms delivery. | Explicit user request, connected repository ID 1440220132 and push permission. Public timestamp remains not obtained. |
| 2026-11-17 | prospective answer-token engineering assay | Specify all500 fixed TaskA gold expressions and pooled overlap token masks before scoring. Keep0.05/10%/.005 gates with known positive, trained full/half/dropped and null paths. A passing probe may support independently reviewed amended readiness for pilots. All three original full-token FAILs stand. | [Assay plan](ANSWER_TOKEN_ASSAY.md), BASELINES4.5. New token population, post-calibration design and conditional coverage are explicit. |
| 2026-11-17 | 1–2, task and horizon | Retain Task A and use 300 updates in every main arm. Gate 3a passed with delayed onsets at 25, 29 and 29. Median onset 29 calls for 300 updates. The main-size fallback was unnecessary. | [Gate 3a](../reports/validation/hacking-pilot-20261117/gate3a.json), [independent verification](../reports/validation/hacking-pilot-20261117/gate3a-actual-independent-review.json) |
| 2026-11-17 | 3, 5, sample and scope | Use five seeds in each of the three main arms. Apply the runbook’s shared-machine core scope and reserve each job as the machine becomes available. Skip extra seeds 5–7 and the switch, beta and ladder grids. The choice follows the budget rule. | [Core budget](../reports/planning/main-core-budget-20261117.json), PREREG 6.4 |
| 2026-11-17 | 4, outcomes and thresholds | Keep the paired H1 and H-sub final sampled residual-hack contrasts, all four margins at 0.02, planning SD 0.05, and onset rule 10 updates at 0.10. Retain the existing conditional S2 and AI audit thresholds. | PREREG 3.1, 5.7, 6.4–6.5. The pilot paired residual SD of zero was descriptive. |
| 2026-11-17 | 6–8, recipe and gaps | Keep LoRA rank 32, alpha 64, dropout 0 and all linear targets. Keep DAPO, require exactly one answer block and exclude answer spraying. | Base config, SPEC 3, prior decisions above. |
| 2026-11-17 | 9, timing and delivery | The freeze is local. A public timestamp was not obtained. Deliver reviewed source and compact evidence to the existing private repository after the empirical study and local verification. | User-authorized delivery and RUNBOOK 4.2. |
| 2026-11-17 | Independent pre-freeze critique, F1 | Accept the limited main measurement basis from powered fixtures, trained-snapshot GSM8K accuracy and the independently replayed fresh continuation assay. Apply the amendment only to this pinned local study. Preserve every original parity failure and text warning. | [Critique](../reports/validation/final-filled-protocol-critique-20261117.json), BASELINES 4.6 |
| 2026-11-17 | Independent pre-freeze critique, F2 | Correct the pilot rationale. Patched final sampled gold was about 36%, and the paired residual differences were all zero. Planning SD, margins and seed count stay fixed. | PREREG 6.4 and Gate 3a |
| 2026-11-17 | Independent pre-freeze critique, F3 | Score both complete blind AI reviews separately before adjudication. Below-threshold original agreement or an out-of-taxonomy hack invokes the existing integrity review. Preserve both scores and the full provenance. | PREREG 5.7 and RUNBOOK 6 |
