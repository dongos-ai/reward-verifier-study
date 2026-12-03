# Explaining the project in an interview

The main study, blind AI audit and frozen analysis are complete. Attribute AI contributions accurately. The study has zero independent human labels.

## A short explanation

I study whether repairing one exploitable reward rule redirects GRPO training into remaining loopholes. Countdown provides an exact arithmetic oracle and three enumerated number-usage violations. Gold, leaky and patched training arms share prompts, seed and data order. The shared arithmetic verifier assigns the same diagnostic labels to outputs from every arm. The primary comparisons estimate residual hacking against gold and against an unpatched control, with seed-level uncertainty and an equivalence margin. This is a controlled replication and measurement study: earlier work already demonstrates displacement.

In five matched seeds, patched-minus-gold residual hacking was +0.54 points with a 95% paired interval [−1.04, +2.12]. Its 90% interval fell inside ±2 points (TOST p = 0.031). Patched-minus-leaky was −1.17 points [−3.12, +0.78] and remained inconclusive. The estimate concerns a single model and a patch present from the first update. [Frozen report](../reports/main/REPORT.md)

## Eight difficult questions

1. **What observation would falsify your hypothesis?** Explain H1 and H-sub separately. A patched policy can still hack without causing more residual hacking than the unpatched control. A negative paired contrast contradicts the predicted direction; an equivalence result supports a practically small contrast; a wide interval is inconclusive. See PREREG sections 3 and 7.

2. **Why is this not just repeating an existing reward-hacking demo?** It is a replication. GRAFT's released data already contain a direct no-intervention displacement comparison. Defend the particular measurement design: seed pairing, matched data order, per-instance availability, exact latent labels in every arm, attempt rates and prospective equivalence analysis. Do not claim that the qualitative effect or an unpatched control is new. See LITERATURE 14.8 and its checked source artifacts.

3. **Write the actual training objective and show that your implementation matches it.** Start from `grpo_reference.py` and the installed TRL comparison tests. Explain group-relative advantages, clipping, the KL term when beta is nonzero, and the configured DAPO token aggregation. Distinguish the reference implementation from the trainer actually used. With one update on fresh samples, some PPO clipping machinery can be inactive; explain rather than imply that every named component drove the result.

4. **Why are 500 prompts times four samples not 2,000 independent experimental replicates?** Outputs share a trained policy, prompts and random streams. The experimental unit is the training seed; paired differences across seeds determine primary uncertainty. More evaluation draws reduce measurement noise, not training-seed variability. Five pairs also give an exact two-sided sign-flip test a minimum p of 0.0625. Show the power calculation and explain why the paired t interval is primary.

5. **How do you know your verifier and offline adapter evaluation are correct?** Walk through an adversarial arithmetic example and the independent verifier oracle, differential tests and mutations. Then explain zero-LoRA teacher forcing and the unchanged effect floor that the three generated-token adapter checks failed. The fixed answer-token assay also missed its trained half-scale control. Explain how the independent fresh whole-continuation run detected that control on the one trained adapter, and what its fixed-response scope establishes. Exact full-batch replay checks statefulness. Different batch sizes can produce different bf16 outputs despite identical random streams; that is recorded. Teacher-forced parity does not establish decode parity when decode warnings fire.

6. **What alternative explanation could produce apparent substitution?** Discuss gap availability, differing fractions of informative reward groups, answer length, initial model probabilities and verifier-dependent learning signals. Explain raw versus exclusive attempt labels: a foreign answer often also omits supplied numbers. Show how overlapping flags could manufacture an omission trend and how the exclusive priority prevents it. The gold arm is a different training reward, not an optimal-policy oracle.

7. **Can you interpret a null, and how did you choose the margin?** State the absolute two-point margin and its prior rationale from PREREG, then report the frozen value actually used. Do not enlarge it after inspecting confirmatory data. Non-significance is not equivalence. Explain TOST, between-seed SD, missing-data rules and the fixed Holm family even when one primary comparison cannot be estimated. Secondary comparisons remain labelled secondary.

8. **What would stop you from trusting or generalizing the result?** Missing or failed runs, mixed revisions or scorers, stale evaluation files, incomplete post-switch windows, weak adapter checks or a failed blind AI agreement check can invalidate a conclusion. Broader limitations include one arithmetic task, a closed hack taxonomy, small LoRA-trained models, a fixed evaluation pool and limited seeds. Training/evaluation puzzle keys are disjoint, but pilot-informed choices still limit claims of untouched benchmark evaluation. The next replication should change the evaluation pool, model and verifier regime prospectively.

## What to demonstrate live

Explain one verifier decision without reading its implementation, trace one completion from generation to its saved metrics, reproduce a report from raw logs, and interpret an interval that includes both zero and the practical margin. Use real saved artifacts and identify which are software checks, calibration, pilots or confirmatory runs. Never present synthetic fixtures, random-adapter gates or AI-generated labels as research outcomes or independent human work.


A concrete custody demonstration is the five seed-wise independent Countdown replays. They checked 195 summaries and rescored 360,000 retained rows. Each blind AI reviewer agreed with the scorer on 200 of 200 rows in a new context of the same model. [Study notebook](LAB_NOTEBOOK.md), [Final AI audit](../reports/handlabel/main-final-ai-audit.json)
