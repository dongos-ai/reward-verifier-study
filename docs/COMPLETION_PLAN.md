# Frontier lab project completion plan

Date: 2026-10-30. Implements `SPEC.md`, `RUNBOOK.md`, `PREREG.md`, and the measured decisions in `DECISIONS.md`.

The active repository is `/home/researcher/projects/dongs-projects/reward-hack-patching` in Ubuntu-24.04 WSL. The Windows checkout is a transfer copy. Preserve all real runs and the unfinished fixes in `/home/researcher/projects/rhp-worktrees/`.

## Execution

- [x] Verify and integrate the existing analysis, eval, ops, plots, and preflight/handlabel patches. Latest full CPU verification: 2321 passed, three Windows-only skipped. Fresh driver 621.01 GPU verification: all 61 passed; preflight 34 PASS, one smoke-timing WARN, zero FAIL. Fresh 50-step burn-in passed all13checks. Calibration retains task A. Cache-aligned full GSM8K baselines pass fixed accuracy gates; overall WARN remains for completion differences. Independent and parent CPU audits reproduce5276scores and2638prompt hashes with zero mismatches. See `../reports/validation/VERIFICATION.md`.
- [x] Re-run the GPU generation and LoRA checks. Explicit cache settings, teacher-forced log-prob differences, powered adapter checks and incorrect-scale controls are recorded, including the failed underpowered fixture and its calibration.
- [x] Train and evaluate all eight `pilot_lr` runs. Fixed [Gate 2a](../reports/pilot_lr/gate2a.json) selects `2e-5` after independent verification of the paired endpoint gains and format eligibility.
- [x] Profile the main model and recompute the remaining GPU budget. Gate 2b retains micro-batch 8 and vLLM fraction 0.30 at 25.36 s median per step and 4.231 GiB minimum free. See [measured evidence](../reports/validation/profile-d2-review-20261117.json).
- [x] Resolve amended trained-adapter engineering readiness. The original BASELINES4.1d2 generated-token checks remain FAIL. Both permitted cases passed the GSM8K accuracy checks with text warnings and failed the unchanged median adapter-effect floor (0.004266 and 0.002981 versus 0.05 nats). Both results remain recorded as FAIL. The dated [engineering recovery](VALIDATION_RECOVERY.md) completed its300-step case and also failed solely below the fixed0.05-nat median-effect floor. The conditional answer-token assay also failed because it did not detect the trained half-scale control. One prospectively fixed [fresh-puzzle whole-continuation confirmation](FRESH_CONTINUATION_CONFIRMATION.md) passed all fixed controls and independent raw-array reconstruction. [The narrow readiness receipt](../reports/validation/fresh-continuation-confirmation-20261117/readiness.json) preserves every failure and limitation; it does not pass the original d2 assay. See [both prior results](../reports/validation/trained-adapter-d2-20261117.json).
- [x] Complete the six-run hacking pilot and all 42 evaluations. [Gate 3a](../reports/validation/hacking-pilot-20261117/gate3a.json) passes with delayed leaky onsets at steps 25, 29 and 29. The median of 29 sets a common 300-step horizon. The fixed main-size fallback was unnecessary. [Independent gate verification](../reports/validation/hacking-pilot-20261117/gate3a-actual-independent-review.json) reproduced the decision and audited the complete cohort.
- [x] Review GRAFT Figures 2 and 3 and independently reproduce the pinned released baseline JSON comparison. See `../reports/literature/GRAFT_FIGURES_2_3_AUDIT_20261031.md`.
- [x] Resolve the remaining draft choices using pilot-independent margins and seed-count rules. Critique the filled draft, record its hashes, then freeze before any confirmatory run. Never label local commits as a public timestamp.
- [x] Run the primary three-arm seed-paired grid, offline snapshots, final-adapter GSM8K checks, and blind trained-policy AI audit with explicit provenance. Independent human validation is absent unless actual human labels are collected. Optional grids remain subordinate to the core and the recorded budget.
- [x] Generate the frozen reports, inspect the figures, finish the article and interview guide, and verify the full evidence archive by fresh extraction and CPU replay. README outcomes use the recorded paired estimates and uncertainty.
- [x] Verify the separate source-only archive and write the [local delivery receipt](../dist/frontier-final-20261119/README.md).

- [x] Uploaded the finished source and compact evidence to the private `dongos-ai/dongs-projects` repository after local completion. Read back all 205 published files and confirmed their exact bytes, with the repository visibility and sibling project tree preserved. [Verified private upload](https://github.com/dongos-ai/reward-verifier-study/tree/991ca08ae66625bd0172efe580a698c99a2721cc/reward-hack-patching)

## Constraints and review focus

One GPU job at a time across projects, with the shared GPU ledger and at least 1.5 GiB free VRAM (2.0 GiB for selecting profile settings). Use existing pinned dependencies and model revisions. No fabricated results or synthetic runs presented as measurements. The two primary hypotheses are H1 and H-sub; seed is the inference unit. Preserve the predeclared exclusion, rerun, and stopping rules. Keep human labels distinct from automatic or AI audit labels. Publication and a public preregistration timestamp require an actual destination and explicit authorization.

Check failures during startup, stale locks, changed configs, repeated evaluation draws, incomplete label files, missing seeds, cache-dependent generation, and ineffective adapter tests. A passing CPU suite establishes software behavior; the main scientific question is complete only after real confirmatory evidence and the audit exist.

The frozen [main report](../reports/main/REPORT.md), [onset sensitivity](../reports/main_onset002/REPORT.md), [article](ARTICLE.md), and [reproduction guide](REPRODUCTION.md) are present. The 2,750-member local evidence archive passed fresh extraction and reproduced both reports, the GSM8K item recount, and both blind AI scores.

## Local archives

Build the source bundle from the reviewed tracked commit and record the freeze tag and analysis commit.
Build a separate evidence archive with explicit file inventory and byte-preserving hashes. Include
the necessary step-0 and final per-completion samples, final GSM8K results, pilot and failed-attempt
records, blind AI input and labels with post-review key and provenance, reports, and figure data.
The compact critique-pack target omits some of these inputs. Verify archive and member hashes and
reproduce the CPU report into a fresh output directory before mirroring validated local deliverables.
