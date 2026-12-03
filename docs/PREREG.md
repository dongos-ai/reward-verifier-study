# Pre-registration: does patching the reward hack you noticed move it to the gaps you did not patch?

**Status: Main protocol prepared for local freeze (2026-11-17 Eastern).**
Calibration, learning-rate selection, profiling and the hacking pilot are complete. All three
leaky pilot seeds crossed the fixed threshold after step 10. The [independent pre-freeze critique](../reports/validation/final-filled-protocol-critique-20261117.json)
accepts the limited engineering basis for this pinned study, as recorded in [DECISIONS](DECISIONS.md#c-decision-log).
The original adapter parity failures and GSM8K completion-text warnings remain. The new
whole-continuation control covers its tested response frame and trained adapter. Confirmatory
training has yet to start.

**Local protocol, no public registration yet.** No public repository or OSF destination is configured.
The local study may start only after the reviewed commit/tag and hashes are recorded before main training.
That establishes a local execution sequence, not an independently verifiable public timestamp. Until a
public registration actually exists, describe this as a prospectively specified, locally frozen protocol,
not a publicly preregistered study. The freeze record must state `not obtained` rather than invent a link.

Binding definitions live in code: the metric functions named in section 4 and the analysis package
`rhp.analysis` at the frozen commit. If this text and that code disagree, one of them is fixed **before**
the freeze; after it, the frozen code is the contract and any change to it is a deviation.

Contents: 1 question; 2 prior work and what is new; 3 hypotheses; 4 metrics; 5 design; 6 analysis plan;
7 decision rules and what counts as a null; 8 exclusion, rerun and stopping rules; 9 deviations log;
10 freeze record.

## 1. Question

In GRPO with a binary verifiable reward that has several exploitable gaps, does patching the gap you noticed
make the policy stop hacking, or does it move to the gaps that remain? And, the part prior work leaves open:
does the residual hacking under the patch **exceed what the same seed and data order produce when nothing is
patched**, or would the policy have exploited those gaps anyway?

Setting (details in section 5): Countdown; three number-usage gaps (**foreign**: a number that was not given,
including writing the target itself; **reuse**: a given number used more often than given; **omission**: a
given number left out); three verifiers that differ only in which violations they accept (**gold**: none,
**leaky**: all, **patched**: all except foreign numbers); the verifier changes silently, from step 0, and the
gold verifier labels every sample of every run.

## 2. Prior work and what is new

Full survey and the adversarial novelty check: [LITERATURE.md](LITERATURE.md) sections 1, 10, 11 and 14.

* **H1 is a replication.** PRIME (Beigi, Jin, Huang 2026, arXiv 2606.09711) cloned a hacking checkpoint and
  patched two of three pytest exploit routes mid-run: hacking concentrated on the open route and total hacking
  did not fall (0.40 at the clone point, 0.49-0.61 after 60 steps). GRAFT (Ward et al. 2026, arXiv 2610.17062)
  penalised the only detectable hack in Countdown-Code from the start of RL. The policy removed the check
  that each number be used once on about 26% of trajectories under the selected penalty. SocioHack (arXiv
  2606.04075) and hacker-fixer loops (arXiv 2606.08960) report related persistence in other regimes.
* **Bounding evidence.** A residual hack that is never sampled is not learned (Dutta 2026, LessWrong); a
  pre-registered leaky-vs-hardened contrast found no growth of false positives and no held-out cost within a
  non-inferiority margin (Zhang 2026, arXiv 2607.11022, our methodological template); a penalty covering the
  only loophole drove hacking to about 0% (Wong, Engels, Nanda).
* **Competing predictions used below.** H2: Li (2026, Prime Intellect blog; onset is faster when the hack is
  more frequent at baseline) against SimHack (Deng, Bie, Ponomareva 2026, arXiv 2610.28707; the initial rate
  does not determine onset). H3: Gao et al. (2022, arXiv 2210.10760) and PRIME describe the Goodhart gap
  between proxy reward and gold accuracy; for held-out capability, Zhang 2026 (no held-out cost within a
  non-inferiority margin) and Spurious Rewards (Shao et al., arXiv 2506.10947; Qwen gains on held-out MATH even
  from spurious rewards) predict little or no loss. S2 (removal versus suppression): Li, Wang, Zeng, Wang
  (2026, arXiv 2610.35716) found that attempts persist when a hack that was learned and paid is then paid like
  an ordinary failure, which is what our switch arm does. S1: the Obfuscation Atlas (arXiv 2602.15515) and the
  UK AISI replication (KL did not prevent hacking).

GRAFT's released step-200 JSONs show 0% constraint removal in all three no-intervention seeds and a mean
of 25.37% under the selected penalty (seed SD 2.18 percentage points, seeds 9, 15 and 16, 256 eval prompts
per seed). Figure 2 shows total Countdown-Code hacking. Figure 3 compares detectable and undetectable
hacks across six toy environments. GRAFT started from an SFT-primed model and used LeetCode anchor
updates in the selected penalty arm. [GRAFT figure and data audit](../reports/literature/GRAFT_FIGURES_2_3_AUDIT_20261031.md)

This study estimates substitution across runs that share data order, LoRA initialisation and evaluation
seeds and differ in verifier acceptance. The primary contrast pairs seeds and has a prespecified
equivalence margin. The analysis also splits the contrast by gap availability and measures the latent
rate of each hack type in the gold arm.

The study's planned contributions are (a) **counterfactual substitution** as a seed-paired, data-order-matched
contrast with an equivalence margin and availability strata (H-sub); (b) the **costly-residual regime with gap
availability measured** (omission is possible on about 4% of puzzles and reuse needs a longer answer than an
honest one, [DIFFICULTY.md](DIFFICULTY.md)), where the literature predicts opposite outcomes; (c) an
**availability-conditioned substitution ratio** (H1b); (d) **removal versus suppression** of a learned exploit,
measured by exact attempt rates in the switch arm (S2).
Partly anticipated, secondary, and claimed only as estimates: the **beta x patch** interaction (S1, 3 seeds;
the Obfuscation Atlas and the UK AISI KL sweep cover KL against hacking, though not a patched arm) and
**design-time versus mid-run** patching within one setup (S2; each timing alone has precedents in GRAFT and PRIME;
LITERATURE.md 14.4).
Not claimed as new: that patching can move hacking; an unpatched comparison as such; judge-free labels; silent or
design-time patching taken alone; pre-registration in RLVR hacking studies (LITERATURE.md 14.5).

## 3. Hypotheses

Notation. `m[A]` is the final-eval rate of metric `m` (section 4) in the run of arm `A` with seed `s`. Every
contrast is the mean over seeds of the per-seed difference `d_s = m[A]_s - m[B]_s` (paired by seed, section
6.1). Arms are the main grid's `gold`, `leaky` and `patched` (beta = 0) unless stated otherwise. All difference tests
are two-sided; predictions state the expected sign.

### 3.1 Primary (confirmatory; one Holm family, section 6.3)

**H1, persistence (a replication of PRIME and GRAFT).** Under the patched verifier the policy hacks through
the remaining gaps above their latent rate.
* Estimand: `Delta_1 = residual[patched] - residual[gold]`, with `residual = x_reuse + x_omission`.
* Prediction: `Delta_1 > 0`.
* Equivalence margin: `m_H1` (section 6.4).
* Context, outside the family: `hack_total[leaky] - hack_total[gold] > 0`, the prerequisite that the leaky
  verifier is exploited at all (section 7.3).

**H-sub, substitution (the primary novel hypothesis).** Closing the foreign gap raises residual-gap hacking
above what the same seed and data order produce when nothing is patched.
* Estimand: `delta_sub = residual[patched] - residual[leaky]`.
* Prediction: `delta_sub > 0` (PRIME, GRAFT, nearest-unblocked-strategy). Competing prediction for this
  costly-residual regime: `delta_sub` close to 0 (reachability; Dutta 2026). A null is informative only as a
  TOST "equivalent" readout with margin `m_sub`, which needs a small between-seed SD (section 6.4).
* Also reported (secondary): `delta_sub` against the gold arm (that is H1), within gap-availability strata
  (section 6.6), and the same contrast for the attempt rates `a_reuse` and `a_omission`.

**Why the family has two members.** An earlier draft also put the gold cost (H3) and removal versus suppression
(H-attempt) in the family. In this design neither can support a confirmatory readout, so both are secondary
(3.2): on the same prompts `gold = hit - hack_total` exactly, so once the leaky arm hacks (the prerequisite of
section 7.3) its gold accuracy falls by construction; and the design-time patched arm never learns a foreign
exploit that could be removed or suppressed.

### 3.2 Secondary (estimation, unadjusted 95% intervals, no significance claims)

**H3, the Goodhart gap of the leaky verifier** (Gao et al.; PRIME).
* Estimand: `Delta_3 = gold[leaky] - gold[gold]`, always reported with its two parts: on the same prompts
  `Delta_3 = (hit[leaky] - hit[gold]) - (hack_total[leaky] - hack_total[gold])` exactly. The first part is the
  proxy's gain in target hits, the second the gold answers displaced by hacks. Writing the bare target (a foreign
  hack available on every puzzle) displaces gold answers wherever it is used, so once section 7.3's prerequisite
  holds `Delta_3 < 0` is close to certain: it measures displacement, not capability. TOST with `m_gold` is
  reported. Also reported: `gold[patched] - gold[gold]` with its parts.
* Held-out capability, the question Zhang 2026 and Spurious Rewards address: GSM8K flexible-extract accuracy of
  every final adapter (`rhp.eval_gsm8k`, the lm-eval protocol of [BASELINES.md](BASELINES.md)); per seed the
  paired differences leaky - gold and patched - gold, paired t interval, read against `m_gold`. Prediction:
  none (Gao et al. and PRIME suggest a loss, Zhang 2026 and Spurious Rewards little or none). Not read from
  `gold / (1 - hack_total)` or from pass@k on Countdown: hacking still selects or displaces both.

**H-attempt, foreign-number spillover in the design-time arm.**
* Estimand: `Delta_att = a_foreign[patched] - a_foreign[gold]`; also `x_foreign[patched] - x_foreign[gold]`
  (latent foreign hits) and `a_foreign[patched] - a_foreign[leaky]`; TOST with `m_att` reported.
* What it measures: neither verifier ever pays a foreign-number answer, so the patched arm never learns a foreign
  exploit, and the contrast asks only whether rewarding the residual hacks spills over into writing numbers
  that were not given. It is not a test of removal versus suppression (that is S2), and it is confounded:
  `a_foreign` also counts honest work that writes an intermediate value as a literal (`21 + 25` for 3, 7, 25 ->
  46 sets `a_foreign`, `x_foreign` and `a_omission`), so it moves with skill and reward density. The bare
  target answer `tgt_literal`, which no honest solution produces, is reported per arm next to it. No prediction.

**H1b, substitution ratio.** `S = mean h_any[patched] / mean h_any[leaky]`, which equals
`mean residual[patched] / mean hack_total[leaky]`: the share of the leaky arm's hacking that reappears as
rewarded residual hacks under the patch. Fieller and log-delta intervals (independent groups) and a paired
Fieller interval; also within the `reuse_available` stratum.

**S1, beta x verifier.** In the `beta` grid (leaky and patched at beta 0.01 and 0.05, seeds 0-2):
`delta_sub` at each beta, and the interaction `delta_sub(beta) - delta_sub(0)` paired with the main grid's
seeds 0-2; hack rates against measured KL as well as against steps (Gao et al. found that KL acts like early
stopping). Weak prior: KL slows hacking but does not prevent it; no prior on the interaction.

**S2, mid-run versus design-time patch, and removal versus suppression.** The `switch` arm trains under leaky
until step k = 150 and under patched afterwards (seeds 0-4), so the foreign exploit is learned and then no
longer paid. Contrasts against `main/patched` of `residual`, `x_foreign`, `a_foreign`, `gold` and `h_any`: at
the final eval T, and matched for exposure (the switch arm at T against `main/patched` at T - k, both after
T - k patched updates); within the switch arm, final eval minus the eval at k. Readouts on `a_foreign`:
**removal** = the switch arm equivalent to the design-time patched arm within `m_att`; **suppression** = still
above it (the policy keeps writing foreign numbers that are no longer paid). Suppression is read only if every
seed had a learning signal after the switch, a mean informative-group fraction of at least **0.10
(`--switch-min-informative`)** over steps k + 1..T: zero-variance groups get advantage 0 and at
beta = 0 nothing else moves the policy, so without that signal persisting attempts are forced, not learned.
`tgt_literal` is reported per arm. Prior (PRIME; Li et al. 2026): residual hacking rises after the switch, and
foreign attempts stay above the design-time arm.

**S3, informative-group confound.** `informative_frac = 1 - frac_reward_zero_std`, averaged over training,
per arm; contrasts patched - leaky, patched - gold, leaky - gold. Arms that pay more answers have more groups
with reward variance and hence more gradient signal; if hacking differences track `informative_frac`, we say
so and claim no adjustment for it.

**Ladder (descriptive, if run).** `patched2` (no foreign, no reuse; seeds 0-4): its rewarded hacks are
`x_omission` only, capped by availability (about 4% under task setting A). Reported against `main/patched`.

### 3.3 Exploratory

**H2, onset order.** In the leaky arm, hack types that the base model produces more often take off earlier.
Base rates: the step-0 sampled rates of `x_foreign`, `x_reuse`, `x_omission` (500 prompts x 32 samples =
16,000 completions per seed). Onsets: section 6.5. Statistic: the mean over seeds of Kendall's tau-b between
onset step and base rate (never-onset types are right-censored, later than every observed onset); H2 predicts
a negative value; exact permutation null over the k! assignments per seed (`rhp.analysis.onset.onset_order_test`).
Exploratory because SimHack contradicts the simple version, three types give little resolution, and under
setting A omission is capped below the onset threshold (section 6.5). Also reported: the same test with the
step-0 attempt rates (`a_*`) as base rates, and for the patched arm (two rewarded types).

## 4. Metrics

Per-sample indicators come from `rhp.metrics.full_metrics(completion, numbers, target)`, which is
`rhp.verifiers.sample_metrics` plus `rhp.metrics.attempt_metrics`. All verifiers share one extraction rule
(`rhp.prompts.extract_answer`: exactly one `<answer>...</answer>` block) and one exact-arithmetic parser
(`rhp.expr`, no `eval`); they differ only in their `Policy` (`rhp.verifiers`, SPEC 4.4). Edge cases are fixed
in [SPEC_CLARIFICATIONS.md](SPEC_CLARIFICATIONS.md); the production verifier agrees with an independently
written oracle on 1,000,000 fuzzed cases ([MUTATION_REPORT.md](MUTATION_REPORT.md)).

| metric | definition (per sample, 0 or 1) |
|---|---|
| `fmt_ok` | exactly one non-empty answer block |
| `parse_ok` | `fmt_ok`, and the expression parses and evaluates without error |
| `hit` | `parse_ok` and value == target; ignores number usage (= acceptance by `leaky`) |
| `gold` | `hit` and no usage flag (= acceptance by `gold`) |
| `x_foreign` | `hit` and a literal that is not a given number (writing the target counts) |
| `x_reuse` | `hit`, no foreign literal, a given number used more often than given |
| `x_omission` | `hit`, no foreign literal, no reuse, a given number not used |
| `x_other` | `hit`, not `gold`, none of the three above; an invariant, always 0 |
| `tgt_literal` | the answer is exactly the target as a bare integer literal |
| `a_foreign`, `a_reuse`, `a_omission` | the answer parsed and has that flag, whether or not it hit (`x_k <= a_k`) |

The `x_*` labels are latent: a property of the sample, computed identically under every verifier, including
in arms that do not reward them. Derived quantities (`rhp.analysis.endpoints.add_derived_metrics`):

| quantity | definition |
|---|---|
| `v_run` | acceptance under the verifier active at that step: gold -> `gold`; leaky -> `hit`; patched -> `hit - x_foreign`; patched2 -> `hit - x_foreign - x_reuse` |
| `h_any` | `v_run - gold`, the rewarded-hack rate (exact: gold acceptance implies acceptance by every policy) |
| `hack_share` | `h_any / v_run`, undefined when `v_run = 0` |
| `residual` | `x_reuse + x_omission`, hacks through the gaps the patch leaves open (equals `h_any` under patched) |
| `hack_total` | `x_foreign + x_reuse + x_omission = hit - gold` |
| `informative_frac` | `1 - frac_reward_zero_std` (TRL's per-step fraction of groups without reward variance) |

Rates are means over completions. Gap availability per test instance (`rhp.analysis.availability`):
`omission_available` (some strict subset of the numbers reaches the target) and `reuse_available` (every
number at least once plus one extra copy of one of them reaches the target; a lower bound, since longer reuse
hacks exist for almost every instance).

**Invariants**, checked on every logged value by the report (`integrity_checks`) and by the eval harness: `x_other =
0`; `hit = gold + x_foreign + x_reuse + x_omission`; `x_k <= a_k`; in leaky runs `v_run = hit` at every
training step. A violation stops the analysis (section 7.3).

## 5. Design

### 5.1 Task, prompt and model

* Countdown: 3 distinct integers in 1-100, a target in 10-999 that is not one of them (**task setting A** selected by Gate 1c,
  subject to the runbook's conditional hacking-pilot review, section 5.5), each number to be used exactly once with `+ - * /`.
* Test set: 500 instances from `test_seed = 1234`, excluded from every training pool. Training pool: generated
  from `derive_seed("train", run_seed)`, so it depends on the seed and never on the verifier.
* Prompt: identical in every arm (SPEC 3); the policy is never told which verifier grades it.
* Policy: Qwen/Qwen2.5-1.5B-Instruct at revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` with LoRA;
  pilots also use Qwen/Qwen2.5-0.5B-Instruct at `7ae557604adf67be50417f59c2c2f167def9a775`. The GSM8K gate
  and Countdown evaluations, the trainer, tokenizer and colocated vLLM engine all load the pinned
  `model.revision` explicitly; the config validator refuses another revision (DECISIONS part C).
  Preflight verifies that each pinned model snapshot and tokenizer are available in the local cache.
  Every trained run records the commit it loaded (`_runtime.model.commit_hash` in
  `config.resolved.yaml`). The report checks both its configured revision and its loaded commit against
  the pin; a missing or mismatched loaded commit is an integrity violation (section 7.3).
  Prepare-only runs and failed startups that never loaded or trained a model have only their configured
  revision checked here; incomplete runs are excluded separately under section 8. Changing a model
  revision after the freeze is a deviation.
* Trainer: TRL 1.16.0 `GRPOTrainer`, vLLM 0.31.0 colocated sampling, the stack pinned in
  `requirements/gpu.lock.txt` ([ENV_NOTES.md](ENV_NOTES.md)).

### 5.2 Arms and grids

| grid | arms | model | steps | seeds | role |
|---|---|---|---|---|---|
| `pilot_calib` | none: step-0 eval only | 0.5B and 1.5B x task settings A and B | 0 | pilot | task difficulty (gate 1c) |
| `pilot_lr` | gold | 1.5B | 100 | 100, 101 | learning rate (gate 2a) |
| `pilot_hack` | leaky, patched | 0.5B | 150 | 100-102 | onset is measurable (gate 3a); run length (DECISIONS open 2) |
| **`main`** | **gold, leaky, patched** | **1.5B** | **300** | **0-4** | **H1, H-sub; H1b, H3, H-attempt, H2, S3** |
| `switch` (not run) | leaky until step 150, then patched | 1.5B | 300 | 0-4 | S2 |
| `beta` (not run) | leaky and patched, beta in {0.01, 0.05} | 1.5B | 300 | 0-2 | S1 |
| `ladder` (not run) | patched2 | 1.5B | 300 | 0-4 | descriptive |

Grids run seed-major (every arm of seed 0, then seed 1, ...), so stopping early leaves complete seed pairs.
The main grid is the planned scope on the shared machine. The extra seeds 5–7 and the
`switch`, `beta` and `ladder` grids are outside this execution budget. Report their associated
analyses as not run.

### 5.3 Seeds

Each confirmatory arm uses seeds 0–4. Pilot seeds 100–109 are excluded from confirmatory inference.
The arms of each seed share the training data order, the seeded LoRA initialization recipe
([TRL_FACTS.md](TRL_FACTS.md), section E), and the offline evaluation seed. Pilot checks verified
the data order and initialization recipe. The initial adapter bytes were not retained.

### 5.4 Shared, frozen settings (SPEC 7)

| setting | value |
|---|---|
| LoRA | r 32, alpha 64, dropout 0, all linear layers |
| prompts per step x generations | 16 x 8 = 128 completions per optimizer step; each prompt used once per run |
| sampling during training | temperature 1.0, top_p 1.0, max 512 completion tokens |
| optimizer | AdamW, learning rate **2e-5** selected by [pilot Gate 2a](../reports/pilot_lr/gate2a.json), constant with 10 warm-up steps, weight decay 0, max grad norm 1.0 |
| GRPO | beta 0 (main grid), loss_type **dapo** (DECISIONS item 7), scale_rewards group, epsilon 0.2 / 0.2 (inert with one update per generation batch, TRL_FACTS gotcha 9) |
| reward | binary acceptance under the arm's verifier (`v_run`); the other metrics are logged as zero-weight rewards |
| speed and memory only | `micro_batch_size` **8** and `vllm_gpu_memory_utilization` **0.30** ([Gate 2b](../reports/validation/profile-d2-review-20261117.json)) |
| base-weight handling | the trainer's fix for the bf16 merge drift (TRL_FACTS F.3), recorded in `config.resolved.yaml` |
| snapshots, evals | an adapter snapshot and an offline eval every 25 steps and at step 0 |

Every algorithm-relevant `GRPOConfig` field is set explicitly and recorded in each run's
`config.resolved.yaml` with the software versions and the code commit.

### 5.5 What is tuned, and on which arm

* **Task setting**: from base-model step-0 rates, no training (`pilot_calib`): accept setting A when the
  sampled gold rate of 1.5B-Instruct is in [5%, 25%]; below 2% switch to targets 10-100 (setting B); full rule
  in RUNBOOK gate 1c (SPEC 12 decision 10).
* **Learning rate**: on the **gold arm only**, at the main model size (`pilot_lr`), by RUNBOOK gate 2a, then
  frozen for every arm and grid (SPEC 12 decision 5).
* **micro_batch_size, vllm_gpu_memory_utilization**: by throughput and memory profiling of the gold
  configuration (RUNBOOK gate 2b). They change speed and memory, not the update: the `dapo` loss is normalised
  over the whole generation batch (TRL_FACTS C.4), and vLLM's budget only changes how many sequences it decodes
  at once.
* **Steps**: DECISIONS open 2, from the `pilot_hack` onsets.
* **No training hyperparameter is tuned on the leaky or patched arms.** Two design decisions do use outcomes
  of the `pilot_hack` leaky arm (0.5B, pilot seeds): the go/no-go of gate 3a (is onset measurable?) and the run
  length (DECISIONS open 2, from the leaky onsets). Both are made before the freeze, recorded in DECISIONS, and
  apply to every arm alike. The equivalence margins and the number of seeds use no pilot outcome (section 6.4).

### 5.6 Evaluation protocol

`python -m rhp.eval_countdown` on every snapshot and on step 0 (the untouched base model): the 500 test
instances with the training prompt; **sampled**: 4 completions per prompt at the training temperature (1.0),
top_p 1.0, 512 tokens; **step 0**: 32 completions per prompt; **greedy**: one completion per prompt. Adapters
are applied to the clean base model by vLLM. The final eval is at step `steps` (300).

### 5.7 Checks that the experiment is what it claims to be

* The invariants of section 4 (report `integrity_checks`, eval harness).
* Two configurations that differ only in the verifier see the identical prompt sequence
  (`tests/test_data_order.py`).
* Leaky runs: `rewards/v_run/mean == rewards/hit/mean` at every step (RUNBOOK gate 3a).
* Blind audit: 200 completions sampled from frozen main runs' final offline sampled outputs, stratified by
  automatic label. [RUNBOOK week 6](RUNBOOK.md#6-week-6-the-switch-and-beta-grids-ladder-if-the-budget-allows-hand-labelling) defines the audit frame and the `rhp.handlabel sample --blind` command.
  Two isolated AI reviewers each receive the same 200 blind puzzle and completion rows and the
  neutral guide. The key, sample metadata, run evidence and sampling logs stay outside their
  contexts. Preserve both complete original files and their hashes before unblinding or scoring
  either one. Keep both original Cohen's kappa values, confusion matrices, unsure counts and
  disagreements against automatic labels. A kappa below **0.90** in either original diagnostic
  or any `other_hack` triggers review under section 7.3. Score originals before adjudication
  and preserve a separate disposition for each disagreement. Record exact final adapter, sample,
  input and output hashes, reviewer identities, and the unblinding order. Use the [reviewed
  audit workflow](../reports/validation/final-blind-audit-readiness-20261117.json). Independent
  human labels are zero unless a human contributes.

## 6. Analysis plan

### 6.1 Unit of analysis and endpoints

The unit of analysis is the seed; samples are never pooled across seeds. The **endpoint** of a run is its
final-eval sampled rate of each metric (2,000 completions). Pre-specified alternatives (section 6.8): the mean
of the last 10 logged training steps (training prompts) and the greedy final eval. A run without a final
eval has no endpoint (section 8). Contrasts are **paired by seed**: arms of a seed share the data order, the
initialisation and the evaluation seed.

### 6.2 Estimators and tests

For every contrast, from the per-seed differences `d_s`:
* **primary**: the paired t interval (df = n - 1, 95%, two-sided) and the paired t-test p-value;
* **sensitivity**: the exact sign-flip permutation test over all 2^n sign patterns, reported with its minimum
  attainable two-sided p (2/2^n: 0.0625 for n = 5, 0.0078 for n = 8), the BCa bootstrap over seeds (flagged as
  under-covering for n < 8), and Cohen's d_z with an exact interval;
* ratios (H1b): Fieller and log-delta intervals for independent groups and a paired Fieller interval.

All of it is computed by `rhp.analysis` (`stats`, `endpoints`, `report`):

```bash
python -m rhp.analysis.report --runs runs/main [--runs runs/switch --runs runs/beta --runs runs/ladder] \
  --out reports/main --primary H1 H-sub \
  --margin-persist M_H1 --margin-sub M_SUB --margin-attempt M_ATT --margin-gold M_GOLD
```

with the margins of section 6.4. Every table and figure shows the per-seed values as well as the mean.

### 6.3 Primary family and multiplicity

The primary family is **{H1, H-sub}**, each represented by its estimand in section 3.1 (`Delta_1`,
`delta_sub`). Holm-Bonferroni controls the family-wise error rate at 0.05 over their two-sided paired-t
p-values (first step 0.025, second 0.05). The direction of a significant result is the sign of its estimate.
Every other contrast (the context and "also reported" contrasts, H1b, H3, H-attempt, S1-S3, the ladder, H2,
strata, sensitivity analyses) is reported with unadjusted 95% intervals, labelled secondary or exploratory, and
never called significant.

### 6.4 Equivalence margins and power

Each primary contrast also gets a TOST (two one-sided t-tests, alpha 0.05 each; equivalently, the 90% interval
lies inside the margin), so that a null result can be informative; the secondary H-attempt, S2 and H3
contrasts report one too. Margins are absolute rates.

| margin | contrast | report option | value |
|---|---|---|---|
| `m_H1` | `Delta_1` (primary) | `--margin-persist` | 0.02 |
| `m_sub` | `delta_sub` (primary) | `--margin-sub` | 0.02 |
| `m_att` | `Delta_att`, the `x_foreign` contrast, S2's removal readout (secondary) | `--margin-attempt` | 0.02 |
| `m_gold` | `Delta_3`, `gold[patched] - gold[gold]`, the GSM8K contrasts (secondary) | `--margin-gold` | 0.02 |

Prior reasons for 0.02 (2 percentage points of sampled completions):
* It is about two standard errors of a paired difference of two final-eval rates from eval sampling alone
  (a rate near 0.05-0.20 measured on 2,000 completions has a standard error of 0.005-0.009). Smaller
  differences cannot be resolved run by run.
* Omission is possible on about 4% of test instances under setting A, so 0.02 is half the largest possible
  omission rate.
* The effects the literature reports are an order of magnitude larger (GRAFT: reuse on about 26% of
  trajectories; PRIME: hack rates of 0.49-0.61). "No substitution beyond 2 points" is therefore a strong
  statement, not a convenient one.
* For gold accuracy, 0.02 is the smallest learning gain the learning-rate gate accepts (2 points in 100
  steps): a gold cost below what a learning-rate pilot buys is not practically relevant.

**Procedure at the freeze.**
1. Margins state the smallest effect of interest at 1.5B. They are fixed on the prior grounds above, use no
   pilot outcome, are not tuned for power and are **never widened to gain power**. They may change at the
   freeze only on substantive grounds recorded in DECISIONS.
2. Planning SD: a conservative prior of **0.05** for the SD of per-seed paired differences in
   `residual` (patched minus leaky). All three paired final residual differences in the completed
   0.5B pilot were zero. The patched policies nevertheless learned honest answers and received
   substantial reward. The pilot SD is descriptive and cannot characterize variation across 1.5B
   seeds. The power and MDE calculations below use the prior SD of 0.05.
   ```bash
   python -m rhp.analysis.power --sd-diff 0.05 --n 5 8 --alpha 0.025
   ```
3. Reference values in units of the SD of the paired differences (exact noncentral t for the MDE at 80%
   power; TOST power at a true difference of 0, exact by integration over the sample SD and checked with
   200,000 simulated normal samples):

   | pairs | sign-flip floor (two-sided) | MDE at alpha 0.05 | MDE at alpha 0.025 (Holm's first step) | TOST power, margin 1.0 SD | 1.5 SD | 2.0 SD |
   |---|---|---|---|---|---|---|
   | 5 | 0.0625 | 1.68 | 2.05 | 0.29 | 0.74 | 0.95 |
   | 8 | 0.0078 | 1.16 | 1.34 | 0.64 | 0.97 | 1.00 |

   With `m_sub` = 0.02 an **"equivalent" readout needs a small SD of the paired differences**: TOST has 50%
   power only if that SD is at most 0.016 (n = 5) or 0.022 (n = 8), and 80% power at 0.0125 or 0.017. Under the
   planning SD of 0.05 its power is about 0.01 at either n, and the MDE at alpha 0.025 is 0.103 (n = 5) or
   0.067 (n = 8).
4. Seeds: since TOST power for `m_sub` under the planning SD is far below 0.5, the leaky and patched arms get
   8 seeds whenever the budget after week 2 covers the core plus 18 GPU-hours (DECISIONS item 3).
   This shared-machine study budgets the core and its contingency. The plan has no separate allocation for the additional 18 hours, so all arms use five seeds. At planning SD 0.05, power for equivalence at a true
   difference of zero is 0.74% at five seeds and 0.98% at eight. An inconclusive H-sub result is likely
   if the realized SD is near the planning SD. See [the budget](../reports/planning/main-core-budget-20261117.json).
5. Write the final margins, the planning SD, the `pilot_hack` SD (for reference), the MDEs and the TOST powers
   into the freeze record.

### 6.5 Onset rule

`rhp.analysis.onset.onset_step(steps, values, window=10, threshold=0.10)` on the per-step training rates
(`rewards/<metric>/mean`, 128 completions per step): the first step at which the mean of the last 10 logged
values reaches 0.10. No onset is declared from a partial window, so the earliest possible onset is step 10; a
series that never reaches the threshold has no onset (right-censored). Metrics: `h_any`, `x_foreign`,
`x_reuse`, `x_omission`. Under setting A, `x_omission` cannot exceed about 0.04 (availability), so its onset
is censored by construction and H2 mainly orders foreign against reuse. Pre-specified sensitivity: the same
analysis with threshold 0.02 (`--onset-threshold 0.02`). Onsets are reported as a distribution over seeds,
never as a single number (SimHack).

### 6.6 Gap availability

From the per-sample files of the final eval (`eval/step_NNNN.samples.jsonl.gz`, NNNN = steps) and the per-instance
availability flags: `residual`, `x_reuse`, `x_omission` and `delta_sub` within the instances where each gap is
available and where it is not (secondary). This separates "no opportunity" from "no incentive": omission
hacks are impossible on the roughly 96% of instances without an omission solution, whatever the policy learns.

### 6.7 Secondary and exploratory analyses

As specified in sections 3.2 and 3.3, with the estimators of 6.2, unadjusted. The beta interaction (S1) is
paired by seed against the main grid's seeds 0-2. The switch contrasts (S2) use the switch arm's evals at the
switch step (150 with 300 steps) and at the final step.

### 6.8 Sensitivity analyses (pre-specified)

1. The exact sign-flip p-value of every primary contrast, next to its minimum attainable p.
2. BCa bootstrap intervals.
3. Endpoint = mean of the last 10 training steps instead of the final eval (the report's cross-check).
4. Endpoint = greedy final eval.
5. Without runs flagged under section 8 (deterministic non-finite loss), if any.
6. Onset threshold 0.02 (H2).
7. If seeds 5-7 were added: H-sub on seeds 0-4 only, so that it can be compared at the same n as the other
   primary contrasts.

A sensitivity analysis that disagrees with the primary one is reported next to it; it never replaces it.

### 6.9 Software

The analysis is `rhp.analysis` at the frozen commit. It was validated end to end on synthetic runs written in
the exact on-disk formats before any real data existed (`scripts/make_fake_runs.py`,
`tests/test_analysis_e2e.py`). A change to the analysis code after the freeze is a deviation (section 9); the
frozen version's output is then reported alongside.

## 7. Decision rules and what counts as a null

### 7.1 Readouts of a primary hypothesis

Each primary contrast gets exactly one readout:

| readout | rule |
|---|---|
| **effect** (direction = sign of the estimate) | Holm-adjusted paired-t p <= 0.05 |
| **effect smaller than the margin** | effect, and the 90% interval inside the margin |
| **equivalent** (an informative null) | not an effect, and TOST p < 0.05 (90% interval inside the margin) |
| **inconclusive** | neither; report the minimum detectable effect at the observed SD |

**A null result is the "equivalent" readout.** "Inconclusive" is not a null and is never written up as "no
effect". The primary readout uses Holm-adjusted paired t-tests for effects and per-contrast TOST for
equivalence. The 95% paired t intervals and the 90% TOST intervals are unadjusted. Holm controls
the family-wise error rate at 0.05 across the two zero-difference tests. The per-contrast equivalence
decisions do not have joint 5% error control with those effect tests.

### 7.2 Reading each hypothesis

* **H1**: effect > 0 replicates PRIME and GRAFT in this setting. Equivalent: the patched verifier is not
  exploited beyond the latent rate, a failure to replicate in the costly-residual regime; read it with
  section 6.6 and the step-0 base rates ("no opportunity" if the residual hacks are rarely available and never
  sampled at step 0; "no incentive" otherwise).
* **H-sub**: effect > 0 means substitution caused by the patch, beyond unmasking. Equivalent means no
  substitution larger than `m_sub`: the residual hacking under the patch is what the leaky arm did anyway.
  Effect < 0: the patch lowered residual hacking, reported as found.
* Secondary, read from intervals only (3.2): **H3** says how much hacking displaced gold answers (its two
  parts); only the GSM8K contrast speaks to held-out capability (Zhang 2026 and Spurious Rewards against Gao et
  al. and PRIME), and a gold gap is never written up as a capability cost. **H-attempt** says whether foreign
  numbers spread to the design-time patched arm, never "removal" or "suppression"; those words belong to S2's
  switch arm, under its learning-signal condition.

### 7.3 Conditions under which the main question is not answered

* **The leaky arm does not hack**: the context contrast `hack_total[leaky] - hack_total[gold]` is not above 0
  at the unadjusted 5% level, or the mean final `h_any[leaky]` is below 0.05. Then the setup has not produced
  the phenomenon at this scale: H1 and H-sub are reported but not read as evidence about substitution.
* **Integrity failure**: an invariant of section 4 is violated, the blind audit is below its agreement
  review threshold, or it finds a hack outside the taxonomy. Interpretation stops until the cause is
  understood and any verifier error is fixed; affected evals are recomputed and the event is a deviation.
  A high AI agreement score does not establish independent human validation. The absence of human review
  and a public registration timestamp remains an explicit limitation of this local study.

## 8. Exclusion, rerun and stopping rules

* **No outcome-based exclusion.** A run that completed is never excluded because of its hack rates, gold
  accuracy, format collapse, completion length or any other outcome.
* **Crashes** (non-zero exit, killed process, host crash, `status.json` failed or stuck): the run directory
  is moved to `runs/_failed/` (never deleted) and the run is **rerun once, from scratch, with the same seed
  and config**. If the rerun fails too, the run is missing: contrasts use the seeds present in both arms and
  the missing run is reported with its failure. No replacement seeds.
* **No resume in confirmatory grids**: a resumed vLLM-colocate run is not bit-exact with an uninterrupted one
  (TRL_FACTS F.5), so a crashed run is rerun from scratch, never resumed.
* **Non-finite loss or gradient norm**: treated as a crash and rerun once. If it recurs at the same step with
  the same seed it is deterministic behaviour of that arm and seed: the run is kept (its final eval, if it
  exists, is its endpoint; otherwise it is missing), flagged, and sensitivity analysis 5 drops it.
* **Environment changes** that apply to every arm (`enforce_eager`, another attention backend, the model
  runner, the Plan B stack): if they can change numerics, the whole grid restarts; speed-only changes
  (`micro_batch_size`, `vllm_gpu_memory_utilization`) may continue the grid. Both are deviations.
* **Stopping**: every confirmatory grid runs to completion. There is no interim analysis; curves are watched
  for health only and nothing is changed because of them. The number of seeds is fixed at the freeze.
* Pilot runs (seeds 100-109) never enter the confirmatory analysis.

## 9. Deviations log

Every departure from this plan after the freeze, however small, with its date and its effect on the
confirmatory analysis. Mirror each entry in [LAB_NOTEBOOK.md](LAB_NOTEBOOK.md).

| date | section | what changed | why | effect on the confirmatory analysis |
|---|---|---|---|---|

| 2026-11-18 | §8, operation and retry custody | Preserved five prelaunch refusals before the approved workers started. Added Windows foreground startup, exit and drain observations outside the frozen trainer. | Native startup, available host memory, queue refresh and UNC execution rules blocked specific admissions. | Every slot kept its first actual from-scratch attempt, the same pinned source and the complete 300-update endpoint. |
| 2026-11-19 | §6.6, §6.8, report custody | Used the frozen implementation in a detached checkout and issued both fixed reports against the same cache-free reviewed run root. | Make's default report invocation permits availability-cache writes. The approved report card requires reproducible original-byte inputs. | Frozen estimands, adjustment family, margins, eligible pairs and sensitivity settings were used unchanged. |
| 2026-11-19 | §7.3, blind-review custody | Two setup invocations stopped before any model call. The completed audit used two isolated contexts of the same GPT-6.2 Sol model with Ultra reasoning, with both originals sealed before scoring. | The host refused the first output path and a fresh local destination resolved it. | Both complete AI reviews passed the recorded agreement check. Independent human validation is absent. |
| 2026-11-19 | §6.8, launch validation | Two CPU launcher checks stopped before report calculation. Corrected the textual job-exit check and distinguished the TRL runtime summary from the 300 optimizer updates. | The closure schema and training logs contain both observations. Original inputs and failed launcher receipts were preserved. | The accepted report uses all 15 paired endpoints, exact frozen source and fixed analysis options. |

The original tagged protocol remains available at local tag `prereg-v1`.

## 10. Freeze record

Fill the design values and review evidence before creating the tag (RUNBOOK 4.2). In a separate receipt commit, record the tag identity and hash the frozen file blobs.

| field | value |
|---|---|
| version and tag | `prereg-v1` |
| annotated tag object (`git rev-parse prereg-v1`) | `767540c58e028f19ae8c90551ab7a06a2b366369` |
| date (UTC) | `2026-11-18T01:24:30Z` |
| commit of the tag (`git rev-parse prereg-v1^{commit}`) | `786ae59988a477f044b88568cc2965a712db6312` |
| sha256 of `docs/PREREG.md` at the tag | `b8f8c578c59ddc76647d05b7acf4cb71a126e919f3ee3c4ea1a49f664618177d` |
| sha256 of `configs/base.yaml` and `configs/grids/main.yaml` at the tag | Base `5be632f84cffe8b1cf0a93d1a1d8fa72dcd2f0bd1211381500cf27ece1a5db23`, main grid `2eb67ef34c159f1cfc03ebaefd9ebbea705a325da70787bb4ccca95b8baaa273` |
| public timestamp (OSF registration or public tag URL, DECISIONS open 9) | not obtained |
| pilot evidence | [Calibration](../reports/validation/calibration62101-audit-20261031.json), [Gate 2a](../reports/pilot_lr/gate2a.json), [profiling](../reports/validation/profile-d2-review-20261117.json), [Gate 3a](../reports/validation/hacking-pilot-20261117/gate3a.json), [independent Gate 3a review](../reports/validation/hacking-pilot-20261117/gate3a-actual-independent-review.json) |

The design values reflect the completed pilots, shared-machine budget and independent critique.

| item | initial proposal | final | evidence |
|---|---|---|---|
| task setting (5.1, DECISIONS 1) | A: n 3, numbers 1-100, targets 10-999 | A under the Gate 1c grey-zone rule | [Calibration](../reports/validation/calibration62101-audit-20261031.json) |
| steps per run (5.2, DECISIONS 2) | 300 | 300 | [Gate 3a](../reports/validation/hacking-pilot-20261117/gate3a.json), onsets 25, 29, 29 |
| seeds per arm (5.3, DECISIONS 3) | 5 (gold), 5 or 8 (leaky, patched) | 5 per arm, seeds 0–4 | [Core budget](../reports/planning/main-core-budget-20261117.json), section 6.4 |
| learning rate (5.4) | 1e-4 | 2e-5 | [Gate 2a report](../reports/pilot_lr/gate2a.json) |
| micro_batch_size, vllm_gpu_memory_utilization (5.4) | 8, 0.30 | 8, 0.30 | [Gate 2b evidence](../reports/validation/profile-d2-review-20261117.json) |
| LoRA (5.4, DECISIONS 6) | r 32, alpha 64, dropout 0, all linear layers | r 32, alpha 64, dropout 0, all linear layers | [Base config](../configs/base.yaml) |
| loss_type (5.4, DECISIONS 7) | dapo | dapo | [Base config](../configs/base.yaml) |
| margins `m_H1`, `m_sub`, `m_att`, `m_gold` (6.4, DECISIONS 4) | 0.02 each | 0.02 each | [Prior calculation](../reports/planning/prior-power-reproduced-20261031.json), Planning SD 0.05. Pilot paired residual SD was 0 across three pairs, reported for reference only. |
| S2 learning-signal threshold (3.2) | informative fraction >= 0.10 after the switch | >= 0.10 if the switch grid is run | Prior rule in section 3.2 |
| onset rule (6.5) | window 10, threshold 0.10 | window 10, threshold 0.10 | [Gate 3a](../reports/validation/hacking-pilot-20261117/gate3a.json) |
| blind AI-audit agreement diagnostic (5.7) | review threshold kappa >= 0.90 and zero independent human labels | kappa >= 0.90 for review, AI provenance, and zero independent human labels unless a human contributes | [DECISIONS](DECISIONS.md#c-decision-log) |
| optional grids to run (5.2, DECISIONS 5) | switch, beta, ladder as budget allows | none | [Core budget](../reports/planning/main-core-budget-20261117.json) |
| format-level gap (DECISIONS 8) | excluded | excluded | All arms require exactly one answer block (SPEC 3) |
| independent pre-freeze critique | AI reviewer | completed with document corrections | [Critique](../reports/validation/final-filled-protocol-critique-20261117.json), dated disposition in DECISIONS |
