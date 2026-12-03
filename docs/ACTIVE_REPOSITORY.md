# Active repository and current work

The canonical checkout is `/home/researcher/projects/dongs-projects/reward-hack-patching` on
`finish/frontier-20261030` in Ubuntu-24.04 WSL. [CONTINUATION.md](CONTINUATION.md) carries current
dispatch and [COMPLETION_PLAN.md](COMPLETION_PLAN.md) tracks the remaining research milestones.

The eight-run learning-rate pilot and its offline evaluation are complete. The fixed gate selected
`2e-5` and the config change is committed as `9cad7af`. Gate 2b retains micro-batch 8 and vLLM memory fraction 0.30.
Both trained-adapter GSM8K accuracy gates pass with text warnings. Both trained merge checks failed
the minimum effect condition. The single supplemental case is consumed. [D2 evidence](../reports/validation/trained-adapter-d2-20261117.json)

## Historical dispatch — November 16 at 20:33 Eastern

The one permitted same-config retry (seed 100, LR 2e-5) completed all 100 steps at 20:15:12 Eastern.
The trainer exited 0 with snapshots at steps 25, 50, 75, and 100. All 100 logged loss and gradient
pairs are finite. Minimum sampled free VRAM was 3.032 GiB. The original attempt's six archived file
hashes still match. The retry used the same scientific config, clean 06d4aac source, model pin and test
set. WSL reported kernel 6.18.58.1 for the retry versus 6.18.54.1 in the original attempt. The cause of
the earlier CUDA error remains unidentified.

The boundary watcher waited for the trainer and its compute children, then stopped the supervisor and
confirmed release at 20:15:28. The grid journal says `state=done` and `result=terminated` for this cell.
Supervisor exit 143 and wrapper exit 1 record the intentional handoff after the trainer exited 0.
The verified snapshot hashes, status, and raw-log hashes are in
`reports/validation/lr-seed100-recovery-verified-20261116.json`. The first grid index is preserved in
`reports/validation/lr-handoff-index-20261116.json`. The dry plan in
`reports/validation/lr-after-handoff-dry-plan-20261116.log` shows one preserved done cell and seven new cells.

At this check the GPU ledger was free and ESCI still had the requested next turn. No Frontier coordinator
or claimant is running. Wait for the ESCI block to claim and release, or check for a clear decline or
change in that plan. Do not launch ahead of it. Once the turn is returned and actual GPU use is clear,
repeat the seven-cell dry validation and start the post-handoff coordinator documented below. Maintain
clean HEAD 06d4aac and all executable settings until offline evaluation finishes. The LR selection gate
still needs seven trained cells and offline evaluation of all eight. No LR selection or main result exists.

## Historical execution record — resumed November 16, 2026

The user requested full completion on November 16, superseding the October 31 pause. The existing
30-minute continuation is active again. Inspect the actual coordinator, run statuses, and job logs first.

The October 31 driver 621.01 LR attempt (seed 100, 2e-5) failed after 14 logged optimizer steps.
Generation for step 15 reached sample logging before a CUDA unknown error in the trainer forward pass.
There was no logged memory-floor breach or nonfinite loss/gradient. The cause of the CUDA error remains
unconfirmed. Preserved original: `runs/_failed/pilot_lr-lr2e-5-gold-seed100-driver62101-attempt1-20261031-0956/`.
The archive's six file hashes and launch provenance are in `reports/validation/lr-recovery-launch-20261116.json`.

Windows rebooted November 16. Same driver 621.01, no foreign active GPU reservation or compute worker
at admission, AC sleep disabled, and about 540 GiB free on C:. ESCI's yielded turn was used October 31 and
November 1. At 19:33 Eastern the owned coordinator `rhp-frontier-lr-62101-recovery-20261116` acquired a
bounded GPU reservation and started the one identical-config rerun from scratch. ESCI later requested
the next safe turn. The original trainer continues through its normal exit, and the handoff watcher
prevents the supervisor from starting the next cell. If the trainer succeeds, the remaining seven
cells will run in the original order after ESCI's bounded turn. This retry is the only one for that seed/rate/config. If it
fails, preserve the attempt, record the gate cannot select with that missing cell, and use the RUNBOOK's
failure guidance. Do not relaunch the same cell automatically. Inspect remaining authorized work.

Log prefix: `/home/researcher/logs/frontier-lr-62101-recovery-20261116`, with `-coordinator.log`, `-train.log`
and `-eval.log`. The coordinator uses the existing pilot payload and code guard at clean
`06d4aacc28b1c18aec9be0b89049bf78d4344790`. Preserve this HEAD and executable config through offline
evaluations. One training reservation up to 7.5 hours, then a separate offline evaluation reservation up to
3 hours. The existing fixed Gate 2a evaluator runs only after both stages succeed. Review the resulting
JSON before selecting a learning rate or launching the main-model profiles. No main run or local freeze has
started. The older dated entries below are historical.

**Historical handoff dispatch.** The watcher was `rhp-frontier-lr-esci-handoff-20261116`.
Its log is `/home/researcher/logs/frontier-lr-esci-handoff-20261116.log`. It holds only the grid supervisor at
its wait for the seed 100, 2e-5 trainer. After verifying the trainer and tracked compiler children exited,
the final adapter exists, and WSL compute is clear, it asks the supervisor to exit and checks for release.
`BOUNDARY_ARMED` only means waiting. Expect `TRAINER_COMPLETE` and `GPU_HOLD_RELEASED` for a successful
handoff, and an intentionally stopped coordinator/grid with the trainer independently recorded `done`.
On a trainer failure the original supervisor handles its natural failure. Do not launch a second job or
resume the supervisor mid-run. Preserve HEAD 06d4aac and the original/retry artifacts.

After verified release, give the requested next GPU turn to ESCI. Observe the ledger for its bounded
claim and release. Then, if the live cell is confirmed done and there are no other current pilot cells,
verify the preserved index evidence and run the archived dry plan again with
`/home/researcher/bin/frontier_lr_62101_after_handoff_payload_20261116.py validate 06d4aacc28b1c18aec9be0b89049bf78d4344790`
under the existing CPU-masked project environment. Confirm the seed 100/2e-5 row is skipped and exactly
seven are new. Start tmux `rhp-frontier-lr-62101-after-handoff-20261116` with the paired script
`/home/researcher/bin/frontier_lr_62101_after_handoff_20261116.sh` and the same exact commit. There is no
post-handoff LR claimant yet. Use the bounded train/eval/selection workflow and stop on an actual failure.

## Historical pause — 2026-10-31T10:01:41-04:00

The user said "pause production". Stop project execution and keep automation
finish-frontier-research-project PAUSED until the user explicitly resumes. Do not restart any coordinator,
queue a GPU claim, train, evaluate, edit research content or advance gates while paused. Owned GPU work
is already stopped and its reservation released. The first fresh LR attempt failed after14logged steps;
its directory/logs remain preserved in place. Do not misreport the stopped pilot as completed.
Independent CPU agents were interrupted; inspect uncommitted changes and saved evidence on resumption.
The GPU handoff to ESCI is recorded in the shared ledger. Historical current-work records below are
superseded by this pause. No new research setting, rerun, freeze or public action was performed.

Updated 2026-10-31 09:31 Eastern. Authoritative repository:
Ubuntu-24.04 `/home/researcher/projects/dongs-projects/reward-hack-patching`, branch `finish/frontier-20261030`.
The Windows folder mirrors source and compact evidence; raw runs, checkpoints and caches remain in WSL.

Completed under driver621.01: all61GPU tests, preflight34PASS/one timing WARN/no FAIL, four fresh
Countdown calibrations and50-step stability burn-in (13PASS/no FAIL). Task A retained. Full masked CPU
suite:2321passed, three Windows-only skips; source/bundle checks:175passed, three Windows-only skips.

Cache-aligned GSM8K baselines finished09:22:25 with all fixed accuracy/dataset/prompt/scoring gates PASS.
Overall WARN remains for40.79%/44.35% completion differences. Independent CPU rescoring and parent
reproduction verify5276filter cells and2638prompt hashes with zero mismatches. See
`reports/validation/GSM8K_ALIGNED_AUDIT_20261031.md`; original reports remain preserved.

The live owned controller is `rhp-frontier-lr-62101-20261031`, launched09:30:49 for the fresh eight-run LR pilot
then offline evaluations and the fixed read-only selection gate. It waits for the shared GPU and guards
the clean launch commit/driver. Training uses a7.5-hour maximum reservation (7h20m command deadline),
then releases before the separate three-hour evaluation reservation. Failures stop for review; there
is no automatic retry or resume. Inspect actual tmux/log state; prepared work is not completed evidence.

```powershell
wsl -d Ubuntu-24.04 -- tail -15 /home/researcher/logs/frontier-lr-62101-20261031-coordinator.log
wsl -d Ubuntu-24.04 -- tmux list-sessions
```

Current clean launch commit:06d4aacc28b1c18aec9be0b89049bf78d4344790. It is waiting behind gpu-perf
block6 as of09:31; no fresh training started. Do not duplicate it. Preserve this exact HEAD and source/config
across training and evaluations; launch bookkeeping is intentionally uncommitted. Old driver616.92 pilots remain
archived and cannot select LR. Profiling, actual trained-adapter checks, hacking pilot/fallback, independent
critique/local freeze, main paired grid, all final capability checks, trained-policy AI audit, analysis,
article and reproducibility bundles remain pending. No public timestamp, human validation or release is
claimed. The30-minute continuation advances this work and stays quiet on normal queue/running states.
`CONTINUATION.md` is the durable handoff.
