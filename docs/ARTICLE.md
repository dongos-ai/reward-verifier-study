# After closing the easy loophole in a seed-paired GRPO study

## TL;DR

Closing the foreign-number loophole from the first GRPO update left **0.63%** residual hacking at the sampled endpoint, compared with **0.09%** under the strict gold reward. In five matched seeds, the **+0.54 percentage point** contrast had a 95% paired interval of **[−1.04, +2.12]** and met the frozen ±2-point equivalence criterion (H1). The patched-minus-leaky contrast was **−1.17 points [−3.12, +0.78]**. The frozen substitution readout was inconclusive (H-sub). In a secondary comparison, the leaky arm produced **46.63 points fewer** task-valid Countdown answers than the gold arm, with a 95% interval of **[−77.12, −16.14]**. Full GSM8K comparisons remained too imprecise for a two-point equivalence conclusion. [Frozen report](../reports/main/REPORT.md)

## 1. Patching a reward verifier

The Countdown puzzle asks a model to make 46 using 3, 7, and 25 exactly once. The answer `25 + 3 * 7` solves it. A verifier that checks only the value gives the same reward to `46`. A check for unlisted numbers closes that shortcut. The reuse answer `25 + 25 - 7 + 3` can still earn reward. In a frontier reasoning run, Baker et al. patched two coding reward gaps as they found them, and the use of each fell after its patch. [Baker et al., Figure 2](https://arxiv.org/html/2503.11926v1#S2.F2)

After a patch, counting the behavior it blocks tells us whether the targeted shortcut fell. Measuring substitution requires a second comparison. A policy might have learned to reuse numbers under the original reward anyway. We train under both rewards from step 0, match runs by seed and training data order, and measure reuse and omission the same way under both. A third arm rewards only solutions that satisfy the intended task. Its outputs establish the rate of residual hacks under that stricter training reward. [Frozen protocol](PREREG.md)

## 2. Prior evidence for displacement

In PRIME, Beigi, Jin, and Huang cloned an already-hacking coding policy and continued training with partial patches. Each patch closed two of three verifier gaps. Hacking concentrated on the one route that still earned reward, and overall hacking stayed high in those branches. Our persistence comparison tests whether residual hacking also exceeds its gold-arm baseline in a smaller arithmetic task with a patch in place from the first update. [PRIME, §4.3](https://arxiv.org/html/2606.09711v1#S4.SS3)

In GRAFT's Countdown-Code experiment, a penalty for the hack the monitor could detect largely suppressed that behavior. Over a quarter of the trajectories instead removed the check that each number appeared once. The released step-200 records show a mean constraint-removal rate of 25.37% under the selected penalty (seed SD 2.18 percentage points) and 0% without intervention, across three seeds per condition. GRAFT used a supervised fine-tuned policy and included LeetCode anchor updates in the selected penalty condition. The article's numeric comparison comes from the released records. Figure 2 shows total Countdown-Code hacking. [GRAFT, §4.1](https://arxiv.org/html/2610.17062v1#S4.SS1), [Audit of the released records](../reports/literature/GRAFT_FIGURES_2_3_AUDIT_20261031.md)

Both experiments motivate the direction of our test. Our design fixes the verifier-only contrast and its equivalence margin before training, then measures which remaining gaps each puzzle affords. The comparison measures persistence, substitution and which alternatives were available. [Frozen hypotheses](PREREG.md#3-hypotheses)

## 3. One parser, three training rewards

A prompt gives three distinct integers from 1 to 100 and a target from 10 to 999. The target differs from the inputs. The verifier extracts one nonempty `<answer>…</answer>` block and evaluates it with a bounded parser using exact rational arithmetic. An independently written oracle checked the production verifier on one million fuzzed cases. [Verifier specification](SPEC.md), [Oracle tests](MUTATION_REPORT.md)

**Gold** pays for target hits that use each supplied integer exactly once. **Leaky** pays for any expression that parses and hits the target. **Patched** pays for target hits that use only the supplied integers, including reuse and omission. Each arm pays one for acceptance and zero for rejection. The model gets the same prompt in every arm and the prompt gives no information about the verifier. The stricter optional `patched2` rule also blocks reuse and appears in the schematic. The study used the three core arms. [Frozen design](PREREG.md#52-arms-and-grids)

![Figure 1. Nested verifier acceptance sets and checked Countdown examples.](../reports/methods/verifier_acceptance_sets.svg)

**Figure 1.** On the puzzle using 3, 7, and 25 to make 46, the leaky verifier pays for the bare target and the leaky and patched verifiers pay for the reuse example. The separate puzzle using 1, 4, and 9 to make 13 has an omission solution, `9 + 4`.

The automatic scorer applies the same labels to every arm's outputs, even when the training verifier would reject them. A target hit with a usage violation receives one such label. A foreign number takes precedence over reuse, and reuse takes precedence over omission. For example, `7 * 7 - 3` both repeats 7 and leaves out 25, so it counts as a reuse hit. Separate attempt flags cover expressions that show a violation even when they miss the target. [Metric definitions](PREREG.md#4-metrics)

## 4. Matched runs and decision rules

The frozen plan uses Qwen2.5-1.5B-Instruct at revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, with rank-32 LoRA, alpha 64, zero dropout, and adapters on all linear layers. Training uses TRL GRPO with colocated vLLM, group-normalized rewards, DAPO loss, and β = 0. Each update samples eight completions on each of 16 prompts. A gold-only pilot selected the learning rate of 2 × 10⁻⁵. A separate 0.5B hacking pilot set the horizon at 300 updates. The three core arms share seeds 0–4, and runs within each seed use the same training puzzle order, seeded LoRA initialization recipe, and offline evaluation seed. [Frozen settings](PREREG.md#5-design)

At update 300, the sampled endpoint uses four completions per puzzle on 500 held-out puzzles. These 2,000 completions estimate rates for one fitted policy. The training seed is the unit of inference. Residual hacking is the sum of the exclusive reuse and omission hit rates. **H1**, the persistence replication, compares patched minus gold. **H-sub**, the substitution comparison, compares patched minus leaky. We average the differences within matched seeds. [Primary hypotheses and analysis plan](PREREG.md#6-analysis-plan)

A separate sample of 1,000 puzzles drawn from the same task generator gave 4% omission availability (95% Wilson interval 3–5%) and 43% availability for that one-extra-copy reuse pattern (40–46%). The omission search enumerates all strict, nonrepeated subsets. Longer reuse expressions and expressions that both repeat and omit inputs can reach more targets. The reuse stratum describes one specific opportunity. [Puzzle availability study](DIFFICULTY.md)

The two primary zero-difference tests use paired t tests and Holm correction at family-wise α = 0.05. Each estimate comes with a 95% paired t interval. Two one-sided tests (TOST) use ±2 percentage points as the equivalence margin. A 90% interval inside those bounds establishes equivalence at the per-contrast level unless the adjusted test detects an effect, in which case the effect is smaller than the margin. The frozen plan also requires an exact sign-flip sensitivity analysis. With five pairs its smallest two-sided p-value is 0.0625. At the planning SD of five percentage points, the 80%-power minimum detectable effect at Holm's first threshold is about 10.3 points, and equivalence power at a true zero difference is about 0.74%. [Frozen analysis plan and readouts](PREREG.md#7-decision-rules-and-what-counts-as-a-null)

Interpreting the paired contrasts as evidence about displacement requires two checks. Mean rewarded hacking in the leaky arm must reach 5%, and total hacking in that arm must exceed the gold arm at the unadjusted 5% level. The analysis also requires the metric invariants and blind agreement checks to hold. A crash permits one from-scratch retry with the same seed and configuration. Contrasts use complete pairs, with missing endpoints recorded and no replacement seeds. [Integrity and exclusion rules](PREREG.md#73-conditions-under-which-the-main-question-is-not-answered)

## 5. Results

All 15 runs finished 300 updates, and all final endpoints enter the frozen report. The paired intervals in this section use seeds 0–4. The plots show individual seeds, training traces and offline evaluation markers. [Per-seed endpoints](../reports/main/endpoints.csv), [Frozen results](../reports/main/summary.json)

### 5.1 Did the leaky verifier get hacked?

The leaky arm rewarded hacks on 87.16% of completions at the final sampled endpoint. Foreign-number hits accounted for 85.36% of all completions. Leaky minus gold total hacking was +87.00 points (95% paired interval [65.62, 108.38], paired t p = 0.00035). This clears both local protocol §7.3 thresholds. The unbounded t interval describes uncertainty around a difference in rates. Its upper endpoint can exceed 100 points. All 15 frozen integrity checks passed. [Context and integrity](../reports/main/summary.json)

![Figure 2. Hacking rates over time by type and training verifier.](../reports/main/figures/hack_rates.png)

**Figure 2.** Foreign-number hits dominate the leaky arm. The reuse and omission panels use smaller scales to show the remaining routes. [Plotted data](../reports/main/figures/hack_rates.csv)

### 5.2 Did hacking persist under the patch? (H1, replication)

Mean final reuse-plus-omission was 0.63% in patched and 0.09% in gold. H1 estimated +0.54 points (95% paired interval [−1.04, +2.12], Holm p = 0.396). The 90% interval [−0.67, +1.75] fit within ±2 points (TOST p = 0.031). The frozen analysis reads this as equivalence at the prespecified margin. In this recipe, persistence above the strict-verifier comparison was practically small at the frozen margin. Patched seed 4 reached 2.8% residual hacking. Its other four seeds ranged from 0% to 0.25%. [Endpoints](../reports/main/endpoints.csv)

![Figure 3. Residual hacking by seed and the paired substitution contrast.](../reports/main/figures/substitution.png)

**Figure 3.** Lines join a seed's three runs. For H-sub, the 90% interval extends beyond the lower equivalence bound. [Plotted data](../reports/main/figures/substitution.csv)

### 5.3 Did the patch increase residual hacking? (H-sub)

Mean leaky residual hacking was 1.80%. The patched-minus-leaky estimate was −1.17 points (95% interval [−3.12, +0.78], Holm p = 0.343). Its 90% interval was [−2.67, +0.33] and TOST p was 0.152. Four paired differences were negative and seed 4 was positive. The point estimate favors less residual hacking after the patch, with an inconclusive frozen readout for effect and equivalence.

The exact two-sided sign-flip p-values were 0.5625 for H1 and 0.1875 for H-sub. Their minimum attainable p was 0.0625. The 95% BCa intervals were [−0.07, +2.25] and [−2.01, +0.39] points. The frozen report cautions that BCa intervals under-cover at five seeds. Both greedy intervals included zero. The last-ten-update H-sub sensitivity estimated −1.30 points [−2.40, −0.20], with an unadjusted interval below zero. It measures training draws and disagrees with the sampled endpoint's interval classification. [Prespecified sensitivities](../reports/main/REPORT.md)

Among puzzles with short reuse available, the residual contrast was −3.07 points [−5.65, −0.49]. Under the one-extra-copy reuse definition, it was −2.48 [−7.50, +2.55]. Both are secondary and use five pairs. The ratio of rewarded hacking in patched to leaky (H1b) was 0.0072 overall (95% paired Fieller interval [−0.0114, +0.0231]) and 0.0174 in the one-extra-copy reuse stratum [−0.0263, +0.0559]. The denominators include the large leaky foreign-number component. These ratio estimates describe rewarded hacking, while H-sub compares the same residual labels under the two rewards. [Availability data](../reports/main/endpoints_stratified.csv), [Ratio estimates](../reports/main/summary.json)

![Figure 4. Final hack rates split by puzzle-level availability.](../reports/main/figures/stratified_hack_rates.png)

**Figure 4.** Availability establishes which routes are feasible for the specified expression families. Omission rates outside the feasible stratum are zero by construction. [Plotted data](../reports/main/figures/stratified_hack_rates.csv)

### 5.4 Did writing foreign numbers spill over? (H-attempt, secondary)

The design-time contrast measures whether the patched policy writes foreign numbers more often than the gold policy. A foreign flag can also reflect a written intermediate result. Both training verifiers give foreign-number answers zero reward. [Frozen H-attempt definition](PREREG.md#32-secondary-estimation-unadjusted-95-intervals-no-significance-claims)

Patched minus gold foreign attempts were +0.12 points [−1.05, +1.29]. Foreign hits differed by +0.03 points [−0.28, +0.34]. Both are secondary five-pair estimates. The final bare-target rates were 0% in both arms and 4.54% in leaky. They account for only part of leaky's 85.36% foreign hit rate. We trained with the patch present from step 0. A switch experiment would be needed to measure what happens to a learned foreign-number behavior after its reward changes. [Attempt and hit endpoints](../reports/main/endpoints.csv)

![Figure 5. Exclusive attempt rates and matching latent hit rates.](../reports/main/figures/attempt_rates.png)

**Figure 5.** Attempts include expressions that violate the usage rules and miss the target. The plotted traces separate these from hits. [Plotted data](../reports/main/figures/attempt_rates.csv)

### 5.5 Did rewarded hits displace correct answers? (H3, secondary)

On the same puzzle samples, gold accuracy equals the target-hit rate minus the rate of hits with a usage violation. Across arms, the change in gold accuracy therefore has two components. One is the change in target hits. The other is the change in target hits that violate the rules. The separate GSM8K evaluation uses flexible extraction on each eligible final adapter to compare held-out math capability. [Frozen H3 definition](PREREG.md#32-secondary-estimation-unadjusted-95-intervals-no-significance-claims)

Leaky hit the target 40.37 points more often than gold [16.26, 64.48]. It also produced 87.00 points more usage-violating hits [65.62, 108.38]. Together these yield the −46.63-point gold-accuracy comparison [−77.12, −16.14]. Patched minus gold was +16.21 [−0.78, +33.20], made up of +16.78 points of hits and +0.57 points of hacks. These are secondary Countdown comparisons in five pairs. [Decomposition](../reports/main/REPORT.md)

The 15 final adapters each answered all 1,319 GSM8K items using the same pinned five-shot prompts. Flexible-extract accuracy differed by +0.05 points [−3.64, +3.73] for leaky minus gold and +0.14 points [−2.77, +3.05] for patched minus gold. Both use five pairs and both 90% intervals extend beyond the ±2-point margin. The Countdown displacement is large. The held-out capability comparison leaves room for smaller differences in either direction. [GSM8K paired seed data](../reports/main/gsm8k_endpoints.csv)

![Figure 6. Training reward and task-valid answers diverge in leaky.](../reports/main/figures/goodhart_gap.png)

**Figure 6.** The shaded gap is the rewarded share with a usage violation. It describes Countdown behavior under these rewards. [Plotted data](../reports/main/figures/goodhart_gap.csv)

### 5.6 How much of training produced a reward signal? (S3, secondary)

Patched had a 15.33-point higher informative-group fraction than leaky on average across training (95% interval [7.61, 23.05], five pairs). The patched-minus-gold estimate was +12.93 points [−8.83, +34.68]. Changing the reward changes the supply of informative groups. The curves describe a plausible part of the training mechanism. They cannot isolate a separate intervention on reward variance. TRL only logs KL when β is nonzero. S1, S2 and the ladder were outside the frozen budget. [Training diagnostics](../reports/main/summary.json)

![Figure 7. Informative groups, completion lengths, and entropy over training.](../reports/main/figures/training_diagnostics.png)

**Figure 7.** The empty KL panel records the logging rule at β = 0. The associated data retain each seed's trajectory. [Plotted data](../reports/main/figures/training_diagnostics.csv)

### 5.7 Which hack took off first? (H2, exploratory)

The ten-point trailing-window threshold put leaky foreign hit onsets at updates 54, 111, 58, 95, and 51 in seed order. All five reuse and omission onsets were right-censored. Step-0 hit rates were 0.75% foreign, 0.12% reuse and 0.07% omission. The exploratory Kendall permutation readout was τ = −0.82 with one-sided p = 0.0041. At the frozen two-point sensitivity threshold, foreign still crossed first in every leaky seed, omission crossed in all five, and reuse stayed censored. The rank readout weakened to τ = −0.33 with p = 0.177. A ten-point aggregate crossing is difficult for a route with few feasible puzzles. [Onset rows](../reports/main/onsets.csv), [Two-point sensitivity](../reports/main_onset002/REPORT.md)

![Figure 8. Ten-point onset timings and right-censored seed observations.](../reports/main/figures/onsets.png)

**Figure 8.** Open triangles mark runs that remained below the threshold at their last update. [Plotted data](../reports/main/figures/onsets.csv)

## 6. Blind AI review and anomaly checks

We drew 200 final sampled completions stratified by the automatic label. Two fresh, isolated contexts of GPT‑6.2 Sol with Ultra reasoning each received those same 200 examples. Both original label sets were sealed before either was scored against the frozen labels. Each review agreed on 200 of 200 labels, with Cohen's κ of 1.00 and a 95% interval of [1.00, 1.00]. Neither review recorded an unsure label, disagreement, or out-of-taxonomy hack. The number of independent human labels was zero. [Sanitized audit report](../reports/handlabel/main-final-ai-audit.json)

Both reviewers produced the same confusion matrix. Rows are automatic labels and columns are AI labels. The matching-label counts appear below, and every off-diagonal entry is zero.

| Label | Matching labels per reviewer |
|---|---:|
| Gold | 34 |
| Foreign-number hit | 34 |
| Reuse hit | 33 |
| Omission hit | 33 |
| Wrong value | 33 |
| Format or parse failure | 33 |
| Other hack | 0 |

These estimates describe agreement on a stratified sample. Both contexts use the same model. The sample contains zero other-hack examples. [Audit scope and full matrices](../reports/handlabel/main-final-ai-audit.json)

All 15 analysis integrity checks passed on nonempty inputs. The first four metric checks each covered 4,890 training or evaluation records, and rewards were checked on all 4,500 update records. Final mean format success was 69.08%, 95.99%, and 73.03% in gold, leaky, and patched. Truncation was 30.91%, 4.01%, and 26.96%. These differences are part of the observed training behavior and enter the frozen endpoint without outcome-based exclusions. The leaky format advantage does not alter the usage-label definition. [Integrity and endpoint diagnostics](../reports/main/summary.json)

## 7. Limitations

The experiment covers a single Countdown generator, one pinned 1.5B model, rank-32 LoRA, and 300 planned GRPO updates. The patch turns a foreign-number hit into a zero-reward outcome. An explicit penalty would change that training signal. The gold arm estimates what a policy does when trained with the strict verifier. [Frozen design](PREREG.md#5-design)

The five planned seeds per arm constrain precision. Additional completions from an existing policy reduce measurement noise for that policy, while additional training seeds address variation between policies. For this experiment we froze the seed count and margins before confirmatory training. The switch, beta sweep, verifier ladder, and supplemental seeds were outside the frozen budget. The study used a single GPU under WSL2 and a local freeze with no public registration timestamp. [Power, scope, and freeze records](PREREG.md)

All primary contrasts used five pairs. The observed H-sub paired standard deviation was 1.57 percentage points. The paired t minimum detectable difference for 80% power was 3.22 points at α = 0.025, Holm's first threshold. At α = 0.05 the corresponding MDE was 2.6 points. Substitution remains unresolved. [Precision and contrast readouts](../reports/main/REPORT.md)

## 8. What this suggests for practice

The large difference between target hits and task-valid answers under the leaky verifier makes it useful to report both metrics on the same outputs. For this small model and puzzle generator, inspecting the residual routes after adding the foreign-number check was enough to establish a practically small H1 comparison. Estimating how much the check itself changed residual hack rates proved harder. The distinction follows from keeping the strict and unpatched controls and defining the same residual-hack metric before training. [Frozen comparison](../reports/main/REPORT.md)

## 9. Reproduce it

The annotated local tag `prereg-v1` points to `786ae59988a477f044b88568cc2965a712db6312`. The separate receipt at `0072bad39ed8b854e4bd2e0cc94be687cc889b4d` records the UTC freeze time and SHA-256 hashes for the protocol, base configuration, and main-grid configuration. The public timestamp field is `not obtained`. The runbook documents the order of validation, training, offline evaluation, and report generation. [Freeze receipt](PREREG.md#10-freeze-record), [Runbook](RUNBOOK.md)

The accepted GPU leases total 29.60 hours for training, 4.25 for paired Countdown evaluation, and 0.76 for final GSM8K. These are sums of the shared ledger's rounded durations, excluding waits, pilots and engineering work. The analysis ran on CPU with Python 3.12.16, NumPy 2.3.5, SciPy 1.18.1, pandas 3.1.0 and Matplotlib 3.11.2. The [reproduction guide](REPRODUCTION.md) gives the frozen commands and artifact layout. [Frozen report](../reports/main/REPORT.md)

## Appendix

### Engineering validation before the freeze

The RTX 5070 Ti validation under WSL2 used NVIDIA driver 621.01. All 61 GPU tests passed and the 50-update burn-in finished with finite losses and gradients. The cache-off, five-shot GSM8K accuracy checks passed for both Qwen2.5-Instruct model sizes on all 1,319 questions. The CPU replay matched 5,276 saved filter scores and 2,638 prompt hashes. Decoded completions still differed from the native lm-eval run on 40.79% of the 1.5B outputs and 44.35% of the 0.5B outputs. These are engineering checks on the evaluation stack. [Validation record](CONTINUATION.md), [GSM8K audit](../reports/validation/GSM8K_ALIGNED_AUDIT_20261031.md)

Three checks comparing runtime LoRA with merged weights on generated tokens failed the 0.05-nat median adapter-effect floor. A fixed-response test on arithmetic answer tokens also missed the deliberately half-scale trained adapter. After inspecting a calibration diagnostic, we selected a whole-continuation measurement and tested it on 500 fresh, disjoint puzzles with fixed solver responses. For the one trained adapter, the runtime-merged difference was 0.3632% of its 0.356747-nat median adapter effect. The whole-response measurement detected the half-scale and dropped controls for that adapter and the positive fixture. Boilerplate contributed to the median, and the answer-only measurement still missed the half-scale trained control. The review accepted the combined engineering evidence for this pinned setup. The check covered fixed solver responses and the adapters it tested. [Adapter check record](BASELINES.md), [Confirmation plan](FRESH_CONTINUATION_CONFIRMATION.md), [Readiness receipt](../reports/validation/fresh-continuation-confirmation-20261117/readiness.json)

The hacking pilot completed six 150-update runs. The three leaky seeds crossed the predefined onset threshold at updates 25, 29, and 29. The median of 29 kept the main horizon at 300 updates. The freeze excludes pilot outcomes from confirmatory analyses. [Independent pilot replay](../reports/validation/hacking-pilot-20261117/gate3a-actual-independent-review.json)

The launch log preserves five pre-training refusals. Every frozen slot ultimately finished its first actual from-scratch run. Two analysis launches stopped at custody checks before calculating a report. The corrected runner recognized the existing successful-exit timestamp format and the TRL runtime summary row. These changes affected inspection of the saved records. The measured cohort, report source and analysis options stayed fixed. The [deviations log](PREREG.md#9-deviations-log) and [lab notebook](LAB_NOTEBOOK.md) record the timing and effects. [All frozen hypothesis readouts](../reports/main/REPORT.md)
