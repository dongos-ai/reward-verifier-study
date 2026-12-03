# Prospective answer-token parity assay

Recorded November 17, 2026, after the three full generated-token checks failed their sensitivity gate.
All three original results retain FAIL. This engineering assay uses a new, deterministic token frame.
The scientific protocol remains draft pending validation and independent review.

## Question and fixed frame

The seed 104 step 300 full-token effect had median 0.017409 nats, mean 0.440303 and p95 2.243239.
The aggregates show heterogeneity. They do not identify which tokens carry the effect.

Use all 500 original Task A test rows from
`runs/pilot_d2_long/gold/beta0/seed104/test_set.jsonl` in stored order. Pin its raw SHA-256 to `a8ff7de6ce3ec242cf5da5354c23215fcd51e13bdb365d14679b99f59342344a`. Take
`solve_exact(numbers, target, max_solutions=1)[0]` and verify gold acceptance for every row.
An unsolved instance stops preparation.

Fix the full continuation to
`<think>Use the given numbers.</think><answer>{expression}</answer>`.
Tokenize it with the pinned Qwen2.5-1.5B tokenizer, `add_special_tokens=False` and offset mapping.
Include every token whose character span overlaps the expression interval. Include a boundary-overlap
token in full. Freeze prompt IDs, full continuation IDs, expressions, offsets, masks and row order with
hashes before new GPU readings. No model output or probability selects rows or tokens.

## Inputs and measurement

The trained input is gold seed 104 step 300, SHA-256
`f351db7deca45dd44a05873133aab12d0a4d4421963e9e8cdc0c01c30008cc24`.

The known positive input is the retained 1.5B seed 0 random training-shaped adapter at
`reports/validation/gpu-driver62101-20261030/parity1/runs/parity/leaky/beta0/seed0/snapshots/step_0002`.
That run's step 0001 supplies the zero adapter. Pin original weight and config hashes in the manifest.
The positive weight SHA-256 is 20451d086abed1b73deb1634d807f029f8591def639a6583455eda5616e68927.
Both use rank 32, alpha 64 and model revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`.

Teacher-force the same complete continuations through base, full runtime LoRA and the full merged
reference from `write_merged_checkpoint` and `iter_merged_named_params`. Use one vLLM engine at a
time with bf16, prefix cache off, GPU fraction 0.60, max_model_len 2048 and LoRA rank cap 64.
Save all aligned per-token log probabilities and the mask, including scores outside the mask.

For each adapter, compute the pooled-token median absolute merged-minus-base log-probability effect
over all frozen answer tokens. Every row must contain at least one scored token. Keep the 0.05-nat minimum effect and 10% maximum median discrepancy.
Report masked and full-token distributions and token counts. These full-token distributions use the
fixed continuation and remain distinct from the original generated-completion assay.

## Positive, negative and null controls

For both the known positive and the trained adapter, keep the full merged reference and base arrays
fixed across full, half-scale and dropped runtime paths. The half-scale adapter uses a distinct
directory with copied weights and alpha 32. Record its hashes. The dropped path uses
`lora_path=None`. Token IDs and engine settings are identical.

The full path must meet the 0.05-nat and 10% rule. Each half-scale and dropped path must fail
specifically because its discrepancy exceeds 10% of the powered full-reference effect.
Underpowered control rejection is insufficient. The zero adapter must have aligned, finite arrays
and median absolute difference from base at most 0.005 nats on the same answer frame.
Retain every result even when a control fails.

## Execution and consequences

CPU preparation and focused tests precede an exact source commit and independent review.
Run the fixed assay once under the shared ledger in a reservation capped at 30 minutes, including
termination grace. Preserve hashes, manifests, arrays, logs and any failed attempt.

All positive, negative, null and trained-adapter requirements must pass for this assay to pass.
A failure ends this assay without trying a different mask, wrapper, prompt set, checkpoint or adapter.
A successful result supports conditional teacher-forced agreement on this frame. It accompanies
all original full-token failures and the completed full GSM8K cross-check. Independent review must
decide engineering readiness before hacking-pilot or main training begins. This assay provides
no additional policy training and contributes no confirmatory endpoint.

## Recorded outcome, November 17 after execution

This assay completed as FAIL. The trained full path passed at median effect0.0811858177nats and
median gap0.0000041723nats, but its half-scale control was not detected: discrepancy was1.27885%
of the fixed full-reference effect. Knownpositive and null cases passed. All12per-token artifacts
and168numerical summary cells were independently reproduced. The retained
[review index](../reports/validation/answer-token-assay-review-20261117.json) pins the complete
evidence. Favorable full-continuation diagnostics remain calibration only. No prior verdict was
changed. The later prospective fresh confirmation is separately specified and cannot pass this assay.
