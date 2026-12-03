# Prospective trained-adapter validation recovery

Recorded November 17, 2026, before the new engineering run. The user authorized completion of the
local project and recovery of empirical gates. The earlier permission request came from an
assistant-added scope restriction. This dated plan supersedes that restriction and specifies one
bounded engineering case. Both step-100 d2 failures keep their original verdicts and hashes.

## Existing evidence and question

The selected-rate gold pilot seeds 100 and 101 passed the full GSM8K accuracy comparison, each with
a completion-text warning. Their median merged-versus-base log-probability effects were 0.004266
and 0.002981 nats, below the fixed 0.05-nat sensitivity floor. Discrepancy-to-effect ratios were
2.57% and 2.61%. These outputs leave trained-adapter validation unresolved.

The new case asks whether the unchanged full measurement protocol provides powered agreement on
one longer-trained gold adapter at the selected rate. Longer training can still yield insufficient
median effect. The present proposal was independently reviewed against the fixed d2 thresholds.

## Fixed design

- Use configs/grids/pilot_d2_long.yaml. Run one fresh gold policy, pilot seed 104, for 300 updates.
- Inherit the pinned Qwen2.5-1.5B revision, Task A, LR 2e-5, DAPO, r32/alpha64, 16 prompts times
  eight completions, 512-token cap, micro-batch 8 and vLLM fraction 0.30 from the reviewed base.
- Preserve all scheduled snapshots and logs. The only validation endpoint is step 300.
- Run the full 1,319-item lm_eval_5shot GSM8K cross-check and the original 500-prompt Countdown
  LoRA-versus-merged teacher-forced comparison on that same adapter.
- Keep cache settings, decoding, token population and thresholds from the original d2 protocol.
  GSM8K differences must be within 1.0 percentage point on each filter with exact prompt and
  scoring checks. Keep the text warning above 2% difference. The merge check requires median
  effect at least 0.05 nats and median discrepancy at most 10% of that effect.
- Pilot seed 104 remains outside the confirmatory experiment. No interim checkpoint supplies
  the endpoint and this case contributes no row to the later primary analysis.

## Execution and evidence

- Dry-expand the grid, verify exact settings and run the affected configuration/grid checks.
  Commit the grid and dated plan before training. Pin that source commit in the coordinator.
- Honor the shared host-memory window through 13:35 Eastern or explicit early release. Recheck
  actual GPU ownership, no competing compute, available host memory and unchanged environment.
- Use one training reservation capped at three hours, followed by two separately bounded
  30-minute measurement reservations. Include termination grace within each cap. Total claimed
  time under this plan is capped at four GPU-hours.
- Reuse the preflight supervisor's VRAM sampling and 1.5 GiB floor for the training child. Save
  the watchdog outcome, exact command, source commit, raw logs, resolved config and adapter hashes.
- Require all 300 distinct finite loss/gradient updates, status done, no resume, and final snapshot.
  Preserve any partial failure. This plan has one training attempt.
- Run the two checks once each with unique outputs. Evaluate the JSON verdicts and original
  numeric gates explicitly. A software process exit alone cannot close d2.
- Leave ESCI's and other projects' active reservations intact. The coordinator requests no main run.

## Consequences fixed before measurement

If the final adapter passes both protocols with sufficient merge effect, close the broad one-trained-
snapshot engineering criterion for this case. Report both earlier failures alongside it and keep
completion-text warnings. Then continue the hacking pilot and independent pre-freeze critique.

Insufficient effect remains FAIL and ends this recovery plan. A powered discrepancy also ends this
plan and requires diagnosis. A crash or timeout preserves the failed attempt. Further seeds,
checkpoints or lengths require a separately reasoned prospective plan. The local protocol remains
draft until all scientific gates and independent critique permit the local freeze.

## Execution checklist

- [x] Verify the single-cell dry plan and exact config.
- [x] Verify affected existing tests and reviewed source commit. Source 109bf55, 97 selected CPU checks passed.
- [x] Run the one bounded training attempt after the shared window. Completed300updates, noresume.
- [x] Verify 300 updates and final adapter provenance.
- [x] Complete both original d2 measurements.
- [x] Review actual verdicts, index hashes, and record the consequence. The full-token merge check failed solely at the0.05-nat effect floor. The plan is exhausted. See reports/validation/pilot-d2-long-review-20261117.json.
