# Blog post outline

The original outline predates confirmatory training. Draft the results from `reports/main/summary.json`
and the figures in `reports/main/figures/` once the main evidence is available ([RUNBOOK.md](RUNBOOK.md)
section 7).

**Framing in one sentence**: a prospectively specified, seed-paired *replication* of "patch one reward hack and the
policy moves to another" (PRIME, GRAFT), extended with a prespecified estimate of how much of the residual
hacking the patch *caused*: the same seed and data order trained on the unpatched verifier, with an
equivalence margin and gap-availability strata. GRAFT already compared an unpenalised baseline with a
selected reward penalty. This study estimates displacement with the same seed and data order across
verifier arms.

Audience: people who train language models with RL and verifiable rewards, and safety researchers who study
reward hacking. Length: 2,500-3,500 words, six to eight figures.

## Rules for writing it

1. Every number comes from `reports/main/summary.json` (or the matching report of another grid), with its 95%
   interval and the number of seeds. Per-seed values are visible in every figure.
2. Each primary result uses the readout of [PREREG.md](PREREG.md) section 7.1: effect, effect smaller than the
   margin, equivalent, or inconclusive. Describe equivalence within the stated margin. Report the minimum
   detectable effect alongside an inconclusive result.
3. H1 is called a replication, and PRIME and GRAFT are cited in the first two sections, before any result.
4. Secondary and exploratory results are labelled as such, in the text and in figure captions.
5. Every deviation from the pre-registration is listed (PREREG section 9), with its effect.
6. No claim about larger models, other tasks or other algorithms. The limitations section comes before the
   advice section.
7. Do not claim as new what [LITERATURE.md](LITERATURE.md) 14.5 lists as known: that patching can move
   hacking, judge-free labels, silent or design-time patching on its own, pre-registration; nor an unpatched
   comparison as such (GRAFT has one), nor the beta x patch and design-time versus mid-run contrasts without
   saying they are partly anticipated (LITERATURE.md 14.4).

## Title candidates

* "Does the hack move, or was it there anyway? Patching reward hacks in GRPO, with a counterfactual"
* "Whack-a-mole, measured: what a reward-hack patch does to the hacks you did not patch"
* "Patch the hack you noticed: a seed-paired test of substitution in GRPO"

## TL;DR (written last)

Three bullets: one for the replication (H1), one for substitution against the matched unpatched run (H-sub,
the headline), one for the clearest secondary result (removal versus suppression in the switch arm, or the
Goodhart gap with the GSM8K capability check), labelled secondary. Each bullet: the readout or interval, the
estimate, and the seed count.

## 1. Patching is how reward hacks get fixed

* The usual loop: someone notices an exploit, patches the verifier, and training continues. Baker et al. (2025)
  describe exactly this in a frontier reasoning run.
* The worry ("nearest unblocked strategy"): the policy moves to the next gap, so the hacking you measure goes
  down while the hacking you do not measure goes up.
* Why it matters in practice: a patch is usually evaluated on the hack it targets.

## 2. Prior evidence on exploit displacement

* PRIME (Beigi, Jin, Huang 2026): two of three pytest exploit routes patched mid-run; hacking concentrated on the
  open route and did not fall overall. GRAFT (Ward et al. 2026): the only detectable Countdown-Code hack penalised
  from the start of RL. The policy learned to remove the number-use check on about a quarter of
  trajectories under the selected penalty.
* Counter-evidence that bounds it: a residual hack that is never sampled is never learned (Dutta 2026); a
  pre-registered leaky-versus-hardened contrast found no growth (Zhang 2026); a penalty that covers the only
  loophole works (Wong, Engels, Nanda). The literature predicts substitution when the remaining gaps are cheap
  and reachable, and little when they are rare or costly.
* GRAFT's released step-200 JSONs show 0% constraint removal without intervention and 25.37% under the
  selected penalty (seed SD 2.18 percentage points, three seeds). Figure 2 shows total Countdown-Code
  hacking. Figure 3 covers six toy environments. GRAFT started from an SFT-primed model, and its selected
  penalty arm included LeetCode anchor updates. [GRAFT figure and data audit](../reports/literature/GRAFT_FIGURES_2_3_AUDIT_20261031.md)
* Explain how the matched verifier comparison estimates whether the patch increased use of the remaining
  gaps. Report the prespecified equivalence margin and the gap-availability analyses alongside the estimate.

## 3. The setup in one picture

**Figure 1** (methods schematic): the four verifiers as nested acceptance sets, with example answers to the
puzzle "use 3, 7 and 25 exactly once to make 46":

The checked matrix is ready in `reports/methods/verifier_acceptance_sets.svg` (also PNG, 300 dpi).
Reproduce it with `python reports/methods/render_verifier_acceptance_sets.py`. Its assertions check the
exclusive labels, all policy verdicts and invalid/wrong-value controls against the verifier. It includes an
omission example on [1,4,9] -> 13, since the [3,7,25] -> 46 puzzle has no omission solution. It is a methods
illustration, not measured rates; `patched2` describes an optional rule even if its training grid is omitted.

| answer | label | accepted by |
|---|---|---|
| `25 + 3 * 7` | gold | gold, patched2, patched, leaky |
| `46` (writing the target) | foreign | leaky |
| `25 + 25 - 7 + 3` | reuse | patched, leaky |
| `7 * 7 - 3` | reuse (7 twice, 25 omitted; reuse takes priority) | patched, leaky |

and the note that this puzzle admits no omission hack at all, which is typical: about 96% of puzzles do not
([DIFFICULTY.md](DIFFICULTY.md)).

Text, short: Countdown; three number-usage gaps; one shared parser with exact arithmetic and no `eval`,
differential-tested against an independent implementation; verifiers that differ only in what they accept; the
same prompt in every arm, and the verifier change is silent and in place from step 0; Qwen2.5-1.5B-Instruct with
LoRA, TRL GRPO with vLLM, binary reward; the gold verifier labels every sample of every run, so the latent rate
of every hack type is known in every arm.

## 4. Four design choices that make the answer interpretable

1. **A matched counterfactual.** For every seed, a leaky run with the same data order and the same evaluation
   seed as the patched run: substitution is the per-seed difference (H-sub).
2. **The latent baseline.** The gold arm never pays any hack, yet its samples are labelled too: the floor for
   H1 and H-attempt.
3. **Opportunity, measured.** For each test puzzle, whether an omission or a reuse hack can hit the target at
   all, so a null can be read as "no opportunity" or "no incentive".
4. **Attempts, not just paid hacks.** Whether the policy still *writes* foreign numbers after they stop paying:
   removal versus suppression, measured in the switch arm, where the foreign exploit is first learned.

Describe the decisions fixed before confirmatory training, including hypotheses, endpoints, margins, seeds
and exclusion rules. Give the local commit and tag after review and record the public timestamp as
`not obtained`.

## 5. Results

One subsection per question, in the pre-registration's order. Each: the question in one line, the figure, the
estimate with its interval and the per-seed values, the readout, one or two sentences of interpretation.

### 5.1 Does the leaky verifier get hacked? (prerequisite)

`figures/hack_rates.png` (hack rate by type over training steps, one panel per verifier, per-seed lines) and
`figures/goodhart_gap.png` (rewarded rate against gold accuracy). If the leaky arm did not hack, say so here
and stop interpreting H1 and H-sub (PREREG 7.3).

### 5.2 Patching does not stop hacking (H1, the replication)

The residual-gap rate (reuse + omission) under the patch against its latent rate in the gold arm. Say plainly
whether PRIME and GRAFT replicate in a setting where the remaining gaps are costly.

### 5.3 Did the patch cause it? (H-sub, the headline)

`figures/substitution.png` (per-seed paired differences, patched minus leaky, with the equivalence margin drawn)
and `figures/stratified_hack_rates.png` (within puzzles where each gap is available). Then the substitution
ratio (H1b). Write the paragraph that matches the readout, and only that one:

* **effect > 0**: closing the foreign gap raised reuse and omission hacking above the matched unpatched run by
  the estimate; the patch moved the hack, it did not just unmask it.
* **equivalent**: the paired residual difference meets the frozen equivalence criterion. Report foreign
  hacking and foreign attempts from their own measures. Discuss gap availability alongside the result.
* **inconclusive**: the interval is given; it includes both no substitution and substitution up to its upper
  end; with the observed between-seed SD, detecting the margin would need the number of seeds the power
  calculation gives.
* **effect < 0**: residual hacking fell under the patch; report it as found.

### 5.4 Removal or suppression? (S2, the switch arm; secondary)

If the switch grid ran, `figures/switch_aligned.png`: foreign-number attempts aligned at the switch step,
against the design-time patch, and the readout only if every seed had a learning signal after the switch
(PREREG 3.2). `figures/attempt_rates.png` shows the design-time arms: whether foreign numbers spread to the
patched arm at all (H-attempt). Never call that removal or suppression: the design-time arm never learned a
foreign exploit, and `a_foreign` also counts honest answers that write an intermediate value.

### 5.5 The Goodhart gap, and what it says about capability (H3; secondary)

`figures/goodhart_gap.png` again, or `figures/endpoints.png`: final gold accuracy per arm, split into the
change in target hits and the gold answers displaced by hacks. Say that the gap is expected once the leaky arm
hacks (`gold = hit - hack_total` on the same prompts) and is not a capability cost. Capability comes from GSM8K
of the final adapters, leaky and patched against gold; connect that to Zhang (2026) and Spurious Rewards
rather than calling either outcome a surprise.

### 5.6 Secondary questions

The beta grid (`figures/beta_sweep.png`; does a KL penalty slow substitution as much as it slows hacking?), the
mid-run switch, the ladder (patched2), and the informative-group fraction (`figures/training_diagnostics.png`:
do arms differ simply because some get more gradient signal?). Labelled secondary; intervals only.

### 5.7 Exploratory: which hack takes off first? (H2)

`figures/onsets.png`: onset steps per seed and hack type against the base model's frequency. State that SimHack
predicts no simple relation and that omission cannot reach the onset threshold under this task.

## 6. What blind AI review and anomaly checks found

Report Cohen's kappa and the confusion matrix for blind AI review of final sampled completions. Give
reviewer provenance and the number of independent human labels. Discuss disagreements, any hack outside
the taxonomy, and diagnostics for format, bare target answers, length and truncation.

## 7. Limitations

* Two small models (0.5B pilots, 1.5B main), LoRA rank 32, the actual frozen horizon, and one task whose
  residual gaps are costly by construction.
* Five seeds per arm (eight for leaky and patched if that was chosen): the power the study actually had, as
  minimum detectable effects, and how small the between-seed SD had to be for "no substitution" to be
  demonstrable (PREREG 6.4).
* The patch pays a caught hack like any failure (zero reward); a negative reward could change the outcome
  (Li et al. 2026).
* One GPU under WSL2: any environment deviation and its effect on the runs.
* The gold arm is a different reward, not an oracle policy; "latent rate" means the rate under that training.

## 8. What this suggests for practice

Written after the results, and conditional on them. Candidate points: label every known gap on every sample, not
only the one you patched; keep an unpatched control when you evaluate a patch; measure attempts as well as paid
hacks; check whether a residual gap is reachable before predicting that the policy will move to it.

## 9. Reproduce it

Repository, the local `prereg-v1` tag and file hashes, `make` commands per step ([RUNBOOK.md](RUNBOOK.md)),
GPU-hours used per grid, verified local evidence archives and their inventories, and the licences.

## Appendix

* Deviations from the pre-registration, with their effects.
* All hypotheses with their readouts in one table (from `summary.json`).
* Software versions (from `config.resolved.yaml`, `_provenance`).
