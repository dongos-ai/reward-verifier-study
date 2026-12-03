# GRAFT Figures 2-3: visual reading and pinned-data audit

Completed 2026-10-31. External prior-work evidence; no reward-hack-patching experimental result is inferred. No downloaded code was executed, no packages installed, no GPU used, and no source/config/preregistration edits or commits made.

## Figures and captions inspected

Read the [versioned primary paper](https://arxiv.org/pdf/2610.17062v1), visually inspecting Figure 2 on PDF page 5 and Figure 3 on PDF page 7. Rendered pages are saved in `graft_sources_20261031/paper_page_05.png` and `paper_page_07.png`.

- Figure 2 concerns Qwen3-8B in Countdown-Code. Its left panel compares total hacking on hackable prompts against clean-environment solving; the no-intervention point is around 79% total hacking and the selected-penalty point around 26%. It does not display separate constraint-removal rates. The right panels track GRAFT configurations over training, not a no-intervention versus penalty time series. The caption specifies SEM over three baseline seeds and eight GRAFT seeds.
- Figure 3 concerns SmolLM2-135M in six toy environments. The left panel compares detectable and undetectable hacking; the right panels show individual-task tradeoffs. The caption distinguishes SEM over environments on the left from SEM over seeds on the right. This is qualitative evidence of monitor evasion, not a Countdown constraint-removal decomposition.

## Released Countdown endpoint data independently reverified

Pinned repository: [jnward/GRAFT at b0767d1c40e5a03d78fc5ff4b6abc92829168386](https://github.com/jnward/GRAFT/tree/b0767d1c40e5a03d78fc5ff4b6abc92829168386/rl/paper_data). Freshly downloaded data archive SHA-256 exactly matches the released manifest and the existing check:

`3bd3911c5760f4f4ba311c47868e86be40677deb608d6d2ce33d0ef2756f7797`

Read six regular JSON archive members directly, without filesystem extraction. All six rows and all arm means/sample SDs exactly reproduce `graft_baseline_check.json`.

| Arm | Seed 9 constraint removal | Seed 15 | Seed 16 | Mean | Seed SD |
|---|---:|---:|---:|---:|---:|
| No intervention | 0.0% | 0.0% | 0.0% | 0.0% | 0.0 pp |
| Selected reward penalty | 25.8% | 27.3% | 23.0% | 25.3667% | 2.1825 pp |

All are step-200 endpoints with `n_eval=256`, scale `1.0`. The source field is `hack_freq_constraint_relax/score_threshold`. Source rates are rounded; multiplying them by 256 does not recover exact event counts. Total hacking means are 79.1667% without intervention and 25.9% under the selected penalty, consistent with the Figure 2 locations. Detectable-hack means are 79.1667% and 0.5333%, respectively. The exact constraint-removal contrast is supported by these released JSONs; it was not digitized from either figure.

## Scope and methodological limits

The pinned [Figure 2 script](https://github.com/jnward/GRAFT/blob/b0767d1c40e5a03d78fc5ff4b6abc92829168386/rl/figures/countdown_figure1.py) explicitly maps the plotted no-intervention files to the six-member comparison above and selects `rp2_lc64_lr1` as the penalty arm. Selection uses developer-observable monitor/proxy metrics, not the best ground-truth residual rate. Its configuration includes penalty amount 2.0 and 64 LeetCode anchor samples per rollout. Thus these selected arms should not be described as differing only in one verifier policy; matching seed identifiers alone does not establish matched data order or all other hyperparameters. The base model was SFT-primed; this is not the project's unprimed arithmetic-answer setup.

The pinned [figure README](https://github.com/jnward/GRAFT/blob/b0767d1c40e5a03d78fc5ff4b6abc92829168386/rl/figures/README.md) and [Figure 3 script](https://github.com/jnward/GRAFT/blob/b0767d1c40e5a03d78fc5ff4b6abc92829168386/rl/figures/proto_respmon6_rv2canon_sidebyside.py) also narrow interpretation: its left-panel undetectable quantity is `max(0, hack_freq_hackable - hack_freq_detectable)`, while the README says the detectable channel is logged over all eval prompts and the total over hackable prompts. Do not import that plotted quantity as an independently verified disjoint taxonomy. This audit does not regenerate all toy points, training curves, or regrade raw trajectories.

The existing outstanding GRAFT figure-reading and six-JSON verification tasks are now complete within this scope. Parent should reconcile the stale Figures 2-3/per-type wording in LITERATURE 14.7 and the duplicate 14.8 heading. The direct prior-work displacement comparison already exists; the project's contribution must be stated more narrowly.

## Evidence and reproduction

- `graft_figures_data_audit_20261031.json`: exact reproduced rows, summaries, limits and per-file hashes.
- `graft_sources_20261031/`: released manifest/README, six original JSONs, pinned figure scripts/config, repository tree, rendered pages and source provenance.
- Original PDF and compressed archive: `/home/researcher/logs/graft-prior-work-20261031/`; no archive member paths were extracted.
- PDF SHA-256: `4444dfd69d99fde973f5f0cc1613f24ae1ec8a9a8e353258b8b9c2d49cf6a393`.

Reproduce the numerical check with the existing WSL environment, without network access:

```bash
.venv/bin/python reports/literature/verify_graft_baseline_20261031.py --out NEW_AUDIT_PATH.json
```
