# GSM8K aligned-baseline audit, 2026-10-31

Fixed numerical gates PASS for both full-test-set baselines; overall WARN is retained for completion-text differences. This is a CPU-only audit of saved outputs, with no new generation.

| Model | Strict accuracy | Flexible accuracy | Ours minus native, strict / flexible | Different completions |
|---|---:|---:|---:|---:|
| 1.5b | 53.8287% (710/1319) | 58.9083% (777/1319) | -0.1516 / -0.6823 pp | 538/1319 (40.79%) |
| 0.5b | 31.6907% (418/1319) | 34.4958% (455/1319) | -0.1516 / -0.3033 pp | 585/1319 (44.35%) |

Reproduced all 2,638 saved responses against cached GSM8K revision 740312add88f781978c0658806c59bc2815b9866: 5,276 filter cells and 2,638 prompt hashes, zero mismatches. Exact successes, accuracies, standard errors, Wilson intervals, native paired-count totals, difference estimates, McNemar p-values, dataset hashes and published anchor-gate decisions agree with the saved JSON.

Both runs record clean source a13d05b003f3057bd3c4c3c581c279d14b3e90a0, pinned model and tokenizer revisions, driver 621.01, no adapter and no subset. The raw job log confirms four fresh engines, all enable_prefix_caching=False, and successful payload completion/JOB_EXIT=0 at 09:22:25 EDT. Native prompt/scoring parity is recorded as 1319/1319 prompts and 2638/2638 cells for each model.

Completion mismatch exceeds the fixed 2% warning threshold after cache alignment. Request sorting/batching and floating-point execution remain plausible causes; this audit does not isolate causality or claim text-level parity. Native reference responses were not separately persisted, so the independent rescore covers our saved raw responses; native score parity is verified through the original cross-check records and consistency of paired counts. This is not a statistical equivalence test.

Evidence: `gsm8k-aligned-cpu-audit-20261031.json`; reproducible helper: `verify_gsm8k_aligned_cpu_20261031.py`. Both are under reports/validation. The JSON retains source SHA-256 hashes. Original baseline WARN reports and items were not modified.

Reproduce from the project root:

```bash
source scripts/env.sh
CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python reports/validation/verify_gsm8k_aligned_cpu_20261031.py --out NEW_AUDIT_PATH.json
```
