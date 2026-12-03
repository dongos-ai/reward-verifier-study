# Prospective fresh-puzzle continuation confirmation

Specified November 17, 2026, before generation or GPU scoring of the new frame. This is one
held-out engineering confirmation of a criterion selected using prior calibration evidence.
It does not replace a scientific experiment or rehabilitate any earlier failed check.

## Evidence that motivates this amendment

All three generated-completion d2 tests remain FAIL at their original 0.05-nat median-effect
floor. The answer-token assay also remains FAIL: its trained half-scale control produced only
1.27885% discrepancy relative to the fixed full-reference effect, so the 10% rule did not detect
that deliberately incorrect path. Its full runtime adapter did pass, but the control failure
prevents an overall pass. The complete fixed-continuation diagnostic detected that control
(24.729% discrepancy). That diagnostic is calibration evidence only; it is not a primary pass.

The new primary population is every token in the complete fixed solver continuation. This choice
was made after inspecting the favorable calibration diagnostic. New puzzles test generalization
of that calibrated measurement, not independence of the population choice. Boilerplate contributes
to its pooled median. A pass will not erase the demonstrated answer-token control weakness.

## Fixed dataset and exclusion rule

Use TaskConfig(n_numbers=3, num_min=1, num_max=100, target_min=10, target_max=999). Reconstruct
seed104's training pool and original calibration test using make_train_test(train_n=4800,
test_n=500, train_seed=9170021371950443526, test_seed=1234). Verify their ordered UID hashes
against the saved seed104 configuration and the original test file hash. Exclude every canonical
instance_key(numbers,target) from both splits and all 16 rows in the retained positive fixture's
test_set.jsonl. Freeze the sorted canonical exclusion list and its hash.

Call make_split with n=500, seed=20261117 and exactly that exclusion set, then to_records.
Require 500 unique canonical keys, zero overlap with each excluded source and the fixed TaskA
bounds. No output, score, difficulty or solution length may filter rows. Save complete fresh
records and raw-byte hash before GPU scoring. A naive unexcluded seed20261117 draw overlapped
four training puzzles; those diagnostic CPU draws were not scored and do not define the frame.

For each stored row use solve_exact(numbers,target,max_solutions=1)[0], require gold acceptance,
and set the continuation exactly to:
`<think>Use the given numbers.</think><answer>{expression}</answer>`.
Use the same pinned chat template/tokenizer and no continuation special tokens. Freeze all prompt
and continuation token IDs, expressions, offsets, answer masks, row order, tokenizer files,
source hashes, adapter files and manifest hash before any new GPU score. Preparation is CPU-only
and independently reconstructed. Stop on any reconstruction or integrity mismatch.

## Measurement and controls

Reuse the exact model revision, trained seed104 step300 adapter, positive fixture and zero adapter
pinned in ANSWER_TOKEN_ASSAY.md. Runtime full, half-scale alpha32 and dropped paths are measured
against each adapter's same full merged reference and base arrays. Use training's actual merge
implementation. Identical teacher-forced complete continuations are scored in fresh serial vLLM
engines with bf16, prefix cache off, GPU fraction0.60, max_model_len2048 and rank cap64.

The primary population is every complete continuation token, excluding prompt tokens and the
extra discarded next-token prediction. Require aligned, finite, complete arrays for every row.
Save every per-token score. The expression-overlap answer mask remains descriptive only.

For BOTH the known positive and trained adapter require:

- Full-reference median absolute merged-minus-base effect >=0.05 nats.
- Full runtime median absolute discrepancy <=10% of that same fixed full-reference effect.
- Half-scale and dropped runtime paths each have discrepancy >10% against that fixed reference;
  an underpowered reference or unrelated failure does not count as control detection.
- The zero adapter has median absolute discrepancy from base <=0.005 nats on the same primary
  population. Report its complete distribution as well as the median.

Thresholds, engine settings, input adapters and the literal continuation are fixed. No checkpoint,
seed, wrapper, token subset or threshold search follows this confirmation under this plan.

## One bounded attempt and decision

Commit the reviewed source and this plan, prepare the new frame, and independently verify it.
Run once, in a new output namespace, under the shared GPU helper with a 30-minute reservation,
1,680-second internal supervision,1,740-second outer timeout and30-second termination grace.
Require continuous telemetry, >=1.5 GiB free and complete worker drain. Respect NVIDIA's prior
queued 25-minute turn and all actual foreign holds before admission. There is no training here.

Every required case and control must pass. Preserve every outcome and all previous artifacts.
If a numerical requirement fails, the new confirmation is FAIL and engineering readiness remains
unresolved. Do not launch the hacking pilot or main study and do not tune another population
under this plan. Record the failure and its implications. Infrastructure interruption also remains
a failed attempt for review, never an automatic scientific pass or hidden retry.

If every requirement passes, independent reconstruction of the raw arrays, integrity checks and
controls is required before declaring amended engineering readiness for hacking-pilot collection.
Combine it with the existing full GSM8K accuracy comparison and fixture evidence. The resulting
claim covers teacher-forced runtime-LoRA/training-merge agreement and control sensitivity on this
fresh fixed-continuation frame. It does not establish original generated-completion d2 success,
decoded-text identity, long-reasoning/invalid-output tail bounds or universal future-adapter validity.

Record this post-failure design change and all four earlier assay failures before the scientific
local freeze. No confirmatory main outcome exists or informed this amendment. The study remains
incomplete until the actual pilots, freeze, main experiments, audits, analysis and deliverables finish.

Pre-score review provenance: two independent AI reviewers, /root/review_eval and
/root/audit_evidence, assessed the new design. The first reviewed this exact written plan,
fixed pilot fallback branch and bounded external guard before preparation. Their review is AI
engineering review, not independent human validation. Root also reviewed the implementation and
ran 36 focused CPU checks successfully before committing the source. Frame reconstruction and
post-score review remain separate requirements.
