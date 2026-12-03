# BASELINES: published numbers to reproduce before trusting any RL result

Owner: research track *baselines* (SPEC section 2). Written 2026-10-27. Every number below was re-read on that
date from the primary source cited next to it (paper, blog, model card, or source code at a pinned tag or
commit). Anything that could not be confirmed from a primary source is marked **UNVERIFIED**. Accuracies are
percentages; "+-" values are the standard errors printed by the source.

**Independent verification (same day):** every cited source was re-opened by a second agent; corrections are
applied in place and marked "(corrected in verification)", new evidence is marked "(added in verification)",
and the per-claim verdicts are in section 8 (Verification log).

Confidence (last column of the tables):

* **high**: the number and the full protocol (prompt, shots, decoding, extraction) are stated in the cited
  source (a command line, a config file, or code at a pinned commit).
* **medium**: the number is verified verbatim; the protocol is only partly stated.
* **low**: the number is verified verbatim, but the protocol is largely unknown or the source shows internal
  anomalies. Context only, never a gate.

---

## 0. Bottom line

### 0.1 One primary reproduction target per model

| model (pinned revision) | benchmark | protocol (`rhp.eval_gsm8k --protocol`) | expected | tolerance (hard gate) | anchors |
|---|---|---|---|---|---|
| Qwen/Qwen2.5-1.5B-Instruct @ `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` | GSM8K test (1319) | `lm_eval_5shot` = lm-eval v0.4.13 task `gsm8k` (task version 3.0): 5-shot, plain text, **no chat template**, greedy, 256 new tokens; both filters | strict-match **53.5**, flexible-extract **59.1** | +-2.5 points on each filter | vLLM PR #61126 (GB200, default seeds): 53.45 / 59.06; vLLM CI config @ v0.31.0: 0.54 / 0.59; vLLM PR #63835 (AMD gfx1151, few-shot seed 0): 53.07 / 58.07 |
| Qwen/Qwen2.5-0.5B-Instruct @ `7ae557604adf67be50417f59c2c2f167def9a775` | GSM8K test (1319) | same | strict-match **33.2**, flexible-extract **34.1** | +-2.5 points on each filter | RedHatAI model card (lm-eval + vLLM, 2024): 33.21 strict; vLLM-Ascend docs (lm-eval + vLLM on Ascend NPU, numbers from 2025-08): 31.39 strict / 34.12 flexible; vLLM PR #48390 (CUDA GPU, full set, greedy; added in verification): 33.9 flexible. Caveat (added in verification): the two expected values come from *different* runs (no single source reports both filters on an NVIDIA GPU), so the 0.5B gate rests on thinner evidence than the 1.5B gate (section 4.2) |

Why not Qwen's own numbers (73.2 / 49.6) as the primary target: Qwen never published the prompt, shots, chat
formatting, decoding or answer extraction behind its instruct-model GSM8K and MATH numbers (section 1.2), so no
harness can claim an exact reproduction. They serve only as a warn-only check of the chat-template path
(`qwen_chat_0shot`, +-5 points; section 3.2). The ~20-point gap between 73.2 and 53.5 comes from the protocol,
not from a defect (section 2.4).

### 0.2 Validation design (details and justification in section 4)

* **(a) Harness parity**, separate fresh engines on the same GPU box, with the same pinned model/tokenizer
  revision, vLLM build, dtype and evaluation settings (including prefix caching off): (a1) our prompts are
  byte-identical to lm-eval's logged prompts for all 1319 items; (a2) our extraction and scoring, run on lm-eval's logged raw
  generations, reproduce lm-eval's per-item `filtered_resps` and `exact_match` for both filters (100%);
  (a3) our end-to-end accuracy differs from lm-eval's by **at most 1.0 point** on each filter.
* **(b) Reference parity**: the lm-eval number (and therefore ours) is within **+-2.5 points** of the expected
  values in 0.1.
* **(c) Chat-path check (warn only)**: `qwen_chat_0shot` within +-5 points of 73.2 (1.5B) and 49.6 (0.5B).
* **(d) LoRA path**: a zero-initialised LoRA adapter reproduces the base number; a trained adapter agrees with
  lm-eval's `lora_local_path` evaluation within 1.0 point.
* **(e) Negative control (optional)**: the strict-match gate should fail when `repetition_penalty=1.1` is
  injected (expected from section 3.3, not yet observed directly).

### 0.3 Countdown calibration in one paragraph

No paper reports a start rate under our exact prompt and task (3 distinct numbers in 1-100, target 10-999,
chat template). The closest data: Qwen2.5-Instruct models evaluated greedily (probably with the models' default
`repetition_penalty=1.1` still active, see section 5.1; added in verification) on a 3- and 4-number mix (96% of
targets in 10-100, prompt without chat template) start at **0.1% (0.5B), 0.7% (1.5B), 10.0% (3B) and 31.2% (7B)**,
and RL reaches 0.3-13.5% (0.5B), 13.9-31.0% (1.5B) and 20.1-43.8% (3B) depending on the implementation
(ES paper, arXiv 2509.24372v3, Table 1). Base Qwen2.5-1.5B solves 2% of 3-number and 0% of 4-number problems
at T=0.6 (arXiv 2512.01775v2, Table 6). TinyZero states that Qwen2.5-0.5B base "fails to learn reasoning".
Hence: use 3 numbers for 1.5B, expect the 0.5B pilot to stay near zero on gold, and **measure** step-0 rates
before freezing the task (decision rule in section 5.3: accept a configuration when the 1.5B-Instruct sampled
gold rate at step 0 is in [5%, 25%]).

---

## 1. First-party numbers (Qwen)

### 1.1 Table

| model | benchmark | number | protocol as stated by Qwen | source | confidence |
|---|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | GSM8K | 49.6 | not disclosed (dataset list only) | Qwen2.5-LLM blog, table "Qwen2.5-0.5B/1.5B-Instruct Performance"; Qwen2.5 report arXiv 2412.15115v2, Table 10 | medium (number verified; protocol **UNVERIFIED**) |
| Qwen2.5-0.5B-Instruct | MATH | 34.4 | not disclosed (test split not stated) | same | medium |
| Qwen2.5-1.5B-Instruct | GSM8K | 73.2 | not disclosed | same | medium |
| Qwen2.5-1.5B-Instruct | MATH | 55.2 | not disclosed | same | medium |
| Qwen2.5-1.5B-Instruct | MATH-500 | 55.0 | baseline column of the Qwen3 report; whether Qwen re-measured it is not stated (corrected in verification: earlier text said "re-evaluation", but MMLU-Redux 50.7, GPQA-Diamond 29.8 and IFEval 42.5 in the same column equal the Qwen2.5 report's Table 10 values, so at least part of the column is copied); decoding for baselines not stated (Qwen3 non-thinking models themselves used T=0.7, top-p 0.8, top-k 20, presence penalty 1.5) | Qwen3 report arXiv 2505.09388v1, Table 20 | medium |
| Qwen2.5-0.5B (base) | GSM8K / MATH | 41.6 / 19.5 | 4-shot / 4-shot; prompt and extraction not given | Qwen2.5-LLM blog (base-model dataset list) and report Table 5 | medium |
| Qwen2.5-1.5B (base) | GSM8K / MATH | 68.5 / 35.0 | 4-shot / 4-shot | same | medium |
| Qwen2.5-0.5B / 1.5B (base) | GSM8K | 41.62 / 68.54 | 4-shot, CoT | Qwen3 report Table 8 | medium |
| Qwen2.5-0.5B / 1.5B (base) | MATH | 19.48 / 35.00 | 4-shot, CoT | Qwen3 report Table 8 | medium |

The main Qwen2.5 blog (qwenlm.github.io/blog/qwen2.5/) shows only Qwen2.5-72B and API-model results (verification
note: that page has no HTML tables and no "GSM8K" text, its results are images whose content was not re-checked:
**UNVERIFIED**); the 0.5B/1.5B numbers are HTML tables on the companion page qwenlm.github.io/blog/qwen2.5-llm/
(table "Qwen2.5-0.5B/1.5B-Instruct" re-parsed in verification: MATH 34.4 / 55.2, GSM8K 49.6 / 73.2). The Hugging Face model cards of all four
models (Instruct and base, 0.5B and 1.5B) contain no numbers; they link to the blog.

### 1.2 What Qwen states and what it does not

* Stated: base models use "GSM8K (4-shot), MATH (4-shot)" (blog; report section 5.1). For instruct models the
  report says only "we apply similar datasets in the pre-trained model evaluation" and lists GPQA, GSM8K and MATH
  (report section 5.2.1).
* Not stated (**UNVERIFIED**): for the instruct numbers, the shot count, the chat formatting and system prompt,
  the decoding (greedy or sampled), max new tokens, the answer extraction, and whether "MATH" is the 5000-item
  test set or MATH-500.
* Closest public Qwen code: the Qwen2.5-Math evaluation harness
  (github.com/QwenLM/Qwen2.5-Math, `evaluation/`, commit `a45202bd16f1ec06f433442dc1152d0074773465`). Its README
  says it evaluates "Qwen2.5/Qwen2-Math-Instruct series" with prompt type `qwen25-math-cot`
  (`evaluation/utils.py` L141-146: system prompt "Please reason step by step, and put your final answer within
  \boxed{}."), zero-shot (`--num_shots` default 0, `math_eval.py` L42), `--temperature 0 --top_p 1 --n_sampling 1
  --seed 0` (`sh/eval.sh`), `--max_tokens_per_call` 2048 (`math_eval.py` L36), stop strings
  `["</s>", "<|im_end|>", "<|endoftext|>"]` (`math_eval.py` L234). The Qwen2.5-Math report (arXiv 2409.12122v1,
  caption of Table 3 and Fig. 11) also evaluates instruct models zero-shot CoT. Whether Qwen used this harness for
  the general Qwen2.5-Instruct models: **UNVERIFIED**. The Qwen GitHub repo (QwenLM/Qwen2.5, now QwenLM/Qwen3;
  branch `v2.5`) has no evaluation directory; `main` only has an ARC-AGI script for Qwen3.

### 1.3 Pinned artefacts and model facts that matter for any harness

* Revisions (HF API, 2026-10-27): Qwen2.5-1.5B-Instruct `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`,
  Qwen2.5-0.5B-Instruct `7ae557604adf67be50417f59c2c2f167def9a775`, Qwen2.5-1.5B `8faed761d45a263340a0528343f099c05c9a4323`,
  Qwen2.5-0.5B `060db6499f32faf8b98477b0a26969ef7d8b9987`. Commit titles show the instruct weights were uploaded
  2024-09-16 (0.5B) and 2024-09-17 (1.5B); later commits touch README, LICENSE, `tokenizer_config.json` and
  metadata (2024-09-25: "Update metadata").
* `config.json`: `torch_dtype` bfloat16, `max_position_embeddings` 32768, `use_sliding_window` false.
* `generation_config.json` of both instruct models: `do_sample` true, `temperature` 0.7, `top_p` 0.8, `top_k` 20,
  **`repetition_penalty` 1.1**, `eos_token_id` [151645 `<|im_end|>`, 151643 `<|endoftext|>`]. Base models:
  `do_sample` false, `max_new_tokens` 2048, `eos_token_id` 151643. See section 3.3 for why this matters.
* Tokenizer (instruct): `bos_token` null, `add_bos_token` false, `eos_token` `<|im_end|>`, `pad_token`
  `<|endoftext|>`. The chat template inserts the system prompt "You are Qwen, created by Alibaba Cloud. You are a
  helpful assistant." whenever the first message is not a system message.
* GSM8K: `openai/gsm8k`, config `main`, train 7473, test 1319 (datasets-server). Current revision
  `740312add88f781978c0658806c59bc2815b9866`; the data files are unchanged since the Parquet conversion
  `e53f048856ff4f594e959d75785d2c2d37b678ee` (2024-01-04); later commits add `eval.yaml` and README edits only.
  lm-eval loads the dataset at the default revision; our harness should pin the revision and log a sha256 of the
  test questions and answers.

---

## 2. Independent reproductions

### 2.1 The anchor family: lm-eval `gsm8k`, 5-shot, plain text, greedy

The task config is identical in lm-eval v0.4.2 through v0.4.13 except for the dataset path rename
`gsm8k` -> `openai/gsm8k` (same data) and `group` -> `tag` (checked by diffing `lm_eval/tasks/gsm8k/gsm8k.yaml`
at tags v0.4.2, v0.4.3, v0.4.5, v0.4.7, v0.4.8, v0.4.9.1, v0.4.11, v0.4.13 and at commit 383bbd5), so the numbers
below are comparable across lm-eval versions.

| model | strict-match | flexible-extract | setup | source | confidence |
|---|---|---|---|---|---|
| 1.5B-Instruct | 53.45 +- 1.37 | 59.06 +- 1.35 | `lm_eval --model vllm --model_args pretrained=Qwen/Qwen2.5-1.5B-Instruct,gpu_memory_utilization=0.4,max_model_len=4096 --tasks gsm8k --num_fewshot 5 --batch_size auto` (default seeds, so few-shot seed 1234); NVIDIA GB200, vLLM main (2026-10) | vLLM PR #61126 (identical on `main` and the PR) | high |
| 1.5B-Instruct | 53.07 +- 1.37 | 58.07 +- 1.36 | `... pretrained=Qwen/Qwen2.5-1.5B-Instruct,dtype=bfloat16,max_num_seqs=5,max_model_len=4096,seed=0 --tasks gsm8k --num_fewshot 5 --batch_size auto --gen_kwargs temperature=0 --seed 0`; `--seed 0` sets all four seeds, so the **few-shot seed is 0**, not 1234; AMD gfx1151 (ROCm) | vLLM PR #63835 (`main` row; the PR's kernel change moved 3 and 2 of 1319 answers) | high |
| 1.5B-Instruct | 0.54 | 0.59 | vLLM CI: `lm_eval.simple_evaluate` with vLLM backend, `add_bos_token=true`, `enforce_eager=true`, `max_model_len=4096`, no chat template, 5-shot, limit 1319, default seeds; the test asserts `measured >= value * (1 - 0.08)` | `.buildkite/lm-eval-harness/configs/Qwen2.5-1.5B-Instruct.yaml` and `test_lm_eval_correctness.py` at vLLM v0.31.0 (file added 2025-05-08, PR #17012) | medium (2 decimals; that the values were measured with the command in the file header is **UNVERIFIED**: the PR #17012 description is silent; note that 0.5345 would round to 0.53, so 0.54 is not the PR #61126 value rounded; the one-sided test only fails below 0.497 / 0.543) |
| 0.5B-Instruct | 33.21 | not reported | `lm_eval --model vllm --model_args pretrained=...,dtype=auto,gpu_memory_utilization=0.9,add_bos_token=True,max_model_len=4096,... --tasks openllm --batch_size auto`; lm-eval commit 383bbd54 (2024-07-12), whose `openllm` group runs `gsm8k` with `num_fewshot: 5` (`lm_eval/tasks/benchmarks/openllm.yaml`) | RedHatAI/Qwen2.5-0.5B-Instruct-quantized.w8a8 model card (unquantized column) | medium (corrected in verification from "high": the command printed on the card is the one for the *quantized* model, the unquantized run is assumed to use the same command; the quantized column shows the identical value 33.21, "100.0%" recovery, which may be genuine or a copy; GPU type and vLLM version not stated) |
| 0.5B-Instruct | 31.39 +- 1.28 | 34.12 +- 1.31 | `lm_eval --model vllm --model_args pretrained=Qwen/Qwen2.5-0.5B-Instruct,max_model_len=4096 --tasks gsm8k --batch_size auto`; Ascend NPU. Software versions not stated (corrected in verification: earlier text said "vllm-ascend v0.23.0 image", but the image tag on the page is the docs template variable `{{ vllm_ascend_version }}`, which renders the current release; the numbers were added on 2025-08-07 in vllm-ascend PR #1325, whose template lists "vLLM version: v0.10.0", and `pip install lm-eval` at that date) | vLLM-Ascend docs, "Using lm_eval" | high (numbers and command), versions **UNVERIFIED** |
| 0.5B-Instruct | 20.77 +- 1.12 | 32.15 +- 1.29 | same model and task, but `--model local-completions` against `vllm serve` (OpenAI-compatible server); same 2025-08 provenance | vLLM-Ascend docs, same page | high (numbers); cause **UNVERIFIED** (section 3.3) |
| 0.5B-Instruct | not reported | 33.9 +- 1.3 (bf16 lm_head, the default); 35.0 with an fp32 lm_head | "gsm8k (Qwen2.5-0.5B-Instruct, 5-shot, full 1319, greedy, flexible-extract)"; CUDA GPU, type, harness command and few-shot seed not stated (lm-eval `gsm8k` implied by the filter name); vLLM main 2026-07 (added in verification) | vLLM PR #48390 (merged 2026-07-13) | medium |

Excluded after inspection: Flash-RL GitHub issue #34 reports 27.14 strict / 33.97 flexible for
"Qwen/Qwen2.5-0.5B-Instruct" with FP8, but its attached log shows the engine loading a different checkpoint
(`LiyuanLucasLiu/Qwen2.5-0.5B-Instruct-VERL`) through the Flash-RL patch.

No 1.5B-Instruct number with flexible-extract from a source other than vLLM developers was found; the
RedHatAI cards for the 1.5B-Instruct quantizations (w8a8, w8a16, FP8-dynamic) have no README.

### 2.2 Other harnesses and protocols (context only, not gates)

| model | benchmark: number | protocol | source | confidence |
|---|---|---|---|---|
| 1.5B-Instruct | GSM8K 70.0; MATH-500 54.0 | 0-shot pass@1; prompt and decoding not stated | MobileLLM-R1, arXiv 2509.24945v3, Table 9 | medium |
| 0.5B-Instruct | GSM8K 48.1; MATH-500 31.2 | same | same | medium |
| "Qwen 2.5 1.5B" in an instruct-model table | GSM8K 66.2; MATH 40.6 | OLMES / Tulu-3 evaluation suite (GSM8K 8-shot CoT per Tulu-3 paper arXiv 2411.15124v5) | allenai/OLMo-2-0425-1B and -1B-Instruct model cards | medium-low |
| 1.5B-Instruct | GSM8K 42.8 | lighteval, 5-shot (prompt and metric not stated) | HuggingFaceTB/SmolLM2-1.7B-Instruct model card | medium-low |
| 0.5B-Instruct | GSM8K 26.8 | lighteval, 5-shot | HuggingFaceTB/SmolLM2-360M-Instruct model card | medium-low |
| column "Qwen2.5-1.5B" (presumably -Instruct) | GSM8K 57.8 (5-shot); 58.8 (8-shot CoT); MATH Lvl-5 1.1 (4-shot) | lm-eval, chat template + `fewshot_as_multiturn`, filter not stated | tiiuae/Falcon3-1B-Instruct model card | low (same table gives Llama-3.2-1B 82.6 on GSM8K, implausible) |
| 1.5B-Instruct / 0.5B-Instruct | "gsm8k 5 shots" 31.01 / 21.15 (BF16) | lm-eval 0.4.4 through auto-round's eval wrapper (HF backend, batch 16), filter not stated | Intel/Qwen2.5-1.5B-Instruct-int4-inc and -0.5B- cards | low (the INT4 model scores 47.76, higher than BF16) |
| 0.5B-Instruct | GSM8K 45.5; MATH-500 31.4 | lighteval, sampled (T=0.6, top-p 0.95), 32768 new tokens | Zhuang et al., arXiv 2506.13404v3, Table 1 | low (same table lists 1.5B-Instruct at 9.0 / 0.2; per the caption the 7B and 1.5B rows are taken from that paper's refs [41, 42], not measured by the authors; added in verification) |
| 1.5B-Instruct | GSM8K strict 35.0, flexible 60.0 | lm-eval `gsm8k` 5-shot with `apply_chat_template` + `fewshot_as_multiturn` (vLLM CI harness); the plain-text CI reference for the same model is 0.54 / 0.59 | vLLM PR #19959 (2025-06, closed unmerged): "observed regression in 5 out of 5 test models' strict-match" (added in verification) | medium (direct evidence that the chat path moves strict by about -19 points and flexible by about +1) |
| 1.5B-Instruct | GSM8K 55.3 | reported as "all 1,319 samples, 5-shot, greedy, max_tokens=256, max_model_len=4096, seed 42" with columns Correct/Accuracy/Invalid, which matches vLLM's own `tests/evals/gsm8k/gsm8k_eval.py` (first five train items as fixed shots, `Question:/Answer:` format, last integer in the reply, OpenAI server); that this script was used is **UNVERIFIED**; 4x H20, TP=4 | vLLM PR #36503 (TP=4 baseline row: 730/1319) | medium-low |
| 0.5B-Instruct / 1.5B-Instruct | MATH Lvl 5 (4-shot): 0.0 / 1.28 +- 0.31 in the 2024-09-19 files; **10.35 / 22.05** in the 2025-02-13 files of the same repository (corrected in verification) | Open LLM Leaderboard v2 (`leaderboard_math_hard`, exact_match, chat template + `fewshot_as_multiturn`). The 2025-02-13 values follow the leaderboard's Math-Verify re-scoring (HF blog "Fixing Open LLM Leaderboard with Math-Verify", 2025-02-14); their stderr fields were left unchanged, consistent with re-scoring of stored generations | open-llm-leaderboard/results JSON files | high (numbers); not a target. The earlier "format failure" reading was wrong: the near-zero scores came from the leaderboard's answer parser |
| base 1.5B | GSM8K 62.2 (5-shot); MATH Lvl-5 6.7 (4-shot) | lm-eval, raw scores | tiiuae/Falcon3-1B-Base model card | medium-low |
| base 1.5B / 0.5B | GSM8K 61.3 / 33.4 (5-shot) | lighteval | SmolLM2-1.7B and -360M model cards | medium-low |
| base 1.5B / 0.5B | GSM8K 68.4 / 41.8 (8-shot, em); MATH-500 31.0 / 14.8 (4-shot, em) | not further specified | MobileLLM-R1 Table 8 | medium |
| base 1.5B / 0.5B | GSM8K 55.7 / 36.7; MATH-500 29.6 / 15.8 | greedy, simple step-by-step prompt, script derived from the Qwen2.5-Math harness, 16K tokens | SimpleRL-Zoo, arXiv 2503.18892v3, Table 1 | medium |
| base 1.5B | MATH-500 3.0 | greedy, OLMo chat template (OpenRLHF default setup) | Spurious Rewards, arXiv 2506.10947v2, Table 2 and section 2 | medium |

### 2.3 Sources checked that give no usable number

* Dr. GRPO / "Understanding R1-Zero-Like Training" (arXiv 2503.20783v2): tables cover Qwen2.5-Math-1.5B/7B and
  7B-scale models; Qwen2.5-1.5B appears only in training curves.
* TinyZero (github.com/Jiayi-Pan/TinyZero): no GSM8K or MATH numbers (Countdown only, section 5).
* "Small Models Struggle to Learn from Strong Reasoners" (arXiv 2502.12143v3): falls back to an LLM judge
  (Qwen-32B-Instruct) after exact match and reports fine-tuned students; not a clean base reproduction.
* verl docs, "Algorithm Baselines": the "hf checkpoint" value 49.6 for Qwen2.5-0.5B-Instruct is copied from the
  Qwen blog, not measured. Its RL rows (0.5B-Instruct: PPO 56.7, GRPO-LoRA 54.3; 1.5B-Instruct: GRPO-LoRA 77.9)
  use verl's own GSM8K prompt.
* Qwen docs, "Quantization benchmark": Qwen2 models only.

### 2.4 What the spread tells us

* The same model and test set give anything from 31 to 73 depending on the protocol (1.5B-Instruct: 31.0 Intel,
  42.8 SmolLM2/lighteval, 53.5 lm-eval strict, 59.1 lm-eval flexible, 66.2 OLMES, 70.0 MobileLLM-R1 0-shot,
  73.2 Qwen). Drivers documented above: chat template versus plain text, number and choice of shots, extraction
  (`#### N` versus last number versus `\boxed{}`), decoding path (offline engine versus OpenAI server defaults),
  backend (lm-eval issue #3150: HF versus vLLM on `gsm8k_cot` for Qwen2.5-Math-7B-Instruct, 91.4 versus 67.2
  flexible on 128 items).
* The identical lm-eval config on different hardware and software stays within about 2 points:
  1.5B-Instruct strict 53.07-54 and flexible 58.07-59.06 (three sources, two few-shot seeds); 0.5B-Instruct strict
  31.39-33.21 (Ascend NPU versus RedHatAI's GPU run; GPU type not stated) and flexible 33.9-34.12 (CUDA GPU in
  PR #48390 versus Ascend NPU; added in verification). Kernel-level numerics alone moved 2-3 of 1319 answers for
  1.5B (PR #63835); for 0.5B, switching only the lm_head to fp32 moved flexible-extract by +1.1 points (about 14
  items, PR #48390), so the smaller model is more sensitive to numerics.
* Known protocol differences move results by 5-20 points (server-path drift: -10.6 strict but only -2.0 flexible
  on 0.5B; chat-versus-plain and extraction choices above). This separation is what the +-2.5-point gate on both
  filters relies on (section 4.2). Added in verification: for 1.5B the chat path moved strict by -18.4 and
  flexible by +0.9 (PR #19959 versus PR #61126), and a confounded server-path run gave -23.8 / -8.2 (PR #38895),
  so the range is closer to 5-24 points and again strict-match carries most of the signal.
* Strict-match also measures format compliance. After verl PPO on GSM8K, a Qwen2.5-0.5B-Instruct checkpoint scored
  35.10 flexible but 1.36 strict (vLLM PR #29073, closed unmerged; this run used lm-eval's HF backend with
  `--apply_chat_template True`, not the plain-text anchor protocol; added in verification). When we evaluate
  RL-trained Countdown adapters on GSM8K as a capability check, flexible-extract is the meaningful filter;
  strict-match will mostly track format drift.

---

## 3. Exact protocols

### 3.1 `lm_eval_5shot` (primary; implements lm-eval v0.4.13 `gsm8k` exactly)

Citations are to github.com/EleutherAI/lm-evaluation-harness at tag `v0.4.13` (commit `ddd67220430a`).

1. **Data**: `openai/gsm8k`, config `main`; evaluate `test` (1319) in dataset order; few-shot pool = `train`
   (7473) in dataset order (`lm_eval/tasks/gsm8k/gsm8k.yaml` L4-9).
2. **Few-shot selection**: default sampler, `random.Random(1234)` created once per task
   (`lm_eval/evaluator.py` L84 and L347; `lm_eval/defaults.py` L8), then for every test doc in order
   `rnd.sample(train_docs, 5)` (`lm_eval/api/samplers.py` L57-58; the eval doc is not excluded because the few-shot
   split differs from the test split, `lm_eval/api/task.py` L982-986). Different shots for every question.
   Running lm-eval with `--seed 0` changes the few-shot seed to 0 (`lm_eval/_cli/utils.py` L54-55), so do not
   pass `--seed`. Re-implementing this sampler is fragile (Python `random` internals); use lm-eval's logged
   prompts as the source of truth (step a1).
3. **Prompt string** (no chat template, no system prompt, no BOS; Qwen has none): for each shot
   `"Question: " + q + "\nAnswer: " + full_answer + "\n\n"`, then `"Question: " + q_test + "\nAnswer:"` with no
   trailing space. `full_answer` is the complete GSM8K solution including `<<...>>` calculator annotations and the
   final `#### N` line (`gsm8k.yaml` L10-11; delimiters `target_delimiter=" "`, `fewshot_delimiter="\n\n"` from
   `lm_eval/config/task.py` L112-113; assembly in `lm_eval/api/task.py` L933-1040).
4. **Decoding** (vLLM backend, `lm_eval/models/vllm_causallms.py`): greedy (`do_sample: false`,
   `temperature: 0.0`, `gsm8k.yaml` L28-29), `max_tokens=256` (backend default `max_gen_toks`, L76),
   `stop=["Question:", "</s>", "<|im_end|>"]` plus the tokenizer EOS string if absent (L601-629;
   `lm_eval/models/utils.py` L641-654), `skip_special_tokens=False`, `spaces_between_special_tokens=False`
   (L819-823); every other `SamplingParams` field at vLLM's default (repetition_penalty 1.0, top_p 1.0, top_k 0).
   The generated text is cut at the first occurrence of any stop string (`lm_eval/models/utils.py` L943-970).
   Use dtype bfloat16 and `max_model_len` 4096 like all anchors.
5. **Extraction** (`gsm8k.yaml` L32-43; `lm_eval/filters/extraction.py` L39-62; `take_first`):
   * strict-match: regex `#### (\-?[0-9\.\,]+)`, **first** match, group 1, `.strip()`; no match -> `[invalid]`.
   * flexible-extract: regex `(-?[$0-9.,]{2,})|(-?[0-9]+)`, **last** match (`group_select: -1`); from the match
     tuple take the first non-empty group, `.strip()`; no match -> `[invalid]`.
6. **Scoring** (`gsm8k.yaml` L12-22; `lm_eval/api/metrics.py` L234-266): apply, in order, `re.sub` with `,`,
   `\$`, `(?s).*#### ` and `\.$` (replacement "") to **both** prediction and the full reference answer, lowercase
   both, then string equality. Consequences: `18.00` and `18.0` are wrong for gold 18; `$18`, `1,234`, `18.` are
   right; flexible-extract can return `$.`, `$$` or `...` (lm-eval issue #4375, open). Report accuracy per filter
   with the binomial standard error.

Reference command for step (a) on the GPU box (do not pass `--seed`, `--apply_chat_template` or `--gen_kwargs`):

```
lm_eval --model vllm \
  --model_args pretrained=Qwen/Qwen2.5-1.5B-Instruct,revision=989aa7980e4cf806f80c7fef2b1adb7bc71aa306,tokenizer_revision=989aa7980e4cf806f80c7fef2b1adb7bc71aa306,dtype=bfloat16,max_model_len=4096,gpu_memory_utilization=0.85,enable_prefix_caching=False \
  --tasks gsm8k --num_fewshot 5 --batch_size auto --log_samples --output_path <dir>
```

`pretrained`, `revision`, `dtype`, `max_model_len`, `lora_local_path` and `max_lora_rank` are constructor
arguments of lm-eval's vLLM backend (`vllm_causallms.py` L63-90); extra keys such as `gpu_memory_utilization`
and `enable_prefix_caching` are passed to `vllm.LLM`. The logged samples contain, per document and filter,
`arguments` (the exact prompt),
`resps`, `filtered_resps`, `filter` and the metric. Compatibility of lm-eval 0.4.13 with vLLM 0.31.0 (both in
`requirements/gpu.lock.txt`) was not executed here: **UNVERIFIED**; run `--limit 10` first.

### 3.2 `qwen_chat_0shot` (secondary, warn-only; exercises the chat-template path that Countdown uses)

* Messages: `[{"role": "system", "content": "Please reason step by step, and put your final answer within \\boxed{}."},
  {"role": "user", "content": question}]`, rendered with the model's own chat template and
  `add_generation_prompt=True`. The rendered text equals Qwen2.5-Math's `qwen25-math-cot` template
  (`evaluation/utils.py` L141-146 at `a45202bd`); the explicit system message prevents the default
  "You are Qwen..." system prompt.
* Decoding: greedy (temperature 0, top_p 1), `max_tokens` 2048, stop on EOS ids (151645, 151643) and the strings
  `</s>`, `<|im_end|>`, `<|endoftext|>`, one sample, seed 0 (Qwen2.5-Math `sh/eval.sh`; `math_eval.py` L36, L234).
* Extraction: port `extract_answer(pred, "gsm8k")` (`evaluation/parser.py` L499-569): content of the last
  `\boxed{...}` with balanced braces; else text after the last "he answer is"; else after "final answer is";
  else the last match of `-?\d*\.?\d+` after removing commas; then `strip_string`. Gold = text after `####`
  (`parser.py` L589-590). Correct if `math_equal` (`evaluation/grader.py` L73-273): numeric equality with
  `rel_tol=1e-4`, and by default it also accepts prediction = gold/100 or gold*100 (`include_percentage=True`).
* Expected: 73.2 (1.5B) and 49.6 (0.5B) from Qwen, protocol **UNVERIFIED**; independent 0-shot numbers 70.0 and
  48.1 (MobileLLM-R1, prompt and decoding **UNVERIFIED**). Tolerance +-5 points, warn only. An lm-eval
  cross-check of this protocol needs a custom task (`--include_path` with a `process_results` function); optional.

### 3.3 Harness pitfalls (verified in vLLM v0.31.0 and lm-eval v0.4.13 source)

1. **`generation_config.json` defaults.** vLLM's `ModelConfig.generation_config` defaults to `"auto"`
   (`vllm/config/model.py` L330) and `get_diff_sampling_param()` reads `repetition_penalty`, `presence_penalty`,
   `frequency_penalty`, `temperature`, `top_k`, `top_p`, `min_p`, `max_new_tokens` from the model's
   `generation_config.json` (L1804-1859; the two extra penalties added in verification). In the
   offline API these defaults are used **only when `sampling_params is None`** (`vllm/entrypoints/llm.py`
   L413-418, L472-473). The OpenAI server falls back to them for every field the request leaves unset ("Priority:
   user -> server default -> OpenAI default", `vllm/entrypoints/openai/completion/protocol.py` L318-333;
   `completion/serving.py` L80). For Qwen2.5-Instruct that silently adds `repetition_penalty=1.1` (and top-k 20,
   top-p 0.8, temperature 0.7 if not set). The 0.5B-Instruct strict-match drop from 31.39 (offline engine) to 20.77
   (OpenAI server, same docs page) is consistent with this mechanism; the cause was not isolated: **UNVERIFIED**.
   A second, confounded observation (added in verification): vLLM PR #38895 served Qwen2.5-1.5B-Instruct with
   `vllm serve ... -tp 4 -dcp 2 --attention_backend FLASHINFER` and reports gsm8k strict 29.7 / flexible 50.9
   (stderr 1.45 / 1.58, so probably about 1000 items), far below the offline 53.45 / 59.06; DCP, TP=4 and the
   bug being fixed are confounders, so this does not isolate the cause either.
   Rule for `rhp`: always pass a fully specified `SamplingParams` (unit-test the object the harness builds),
   never use the server path for gated evals. For every request the engine merges only the EOS ids of
   `generation_config.json` into the (explicit) `SamplingParams` (`vllm/v1/engine/input_processor.py` L440-443
   calling `vllm/sampling_params.py` L709-737), which is what lm-eval also gets.
2. **vLLM `SamplingParams` defaults** (`sampling_params.py` L244-317): `temperature=1.0`, `max_tokens=16`,
   `skip_special_tokens=True`, `spaces_between_special_tokens=True`. lm-eval overrides the last two with False;
   match that for parity.
3. **Chat template auto-system-prompt** (section 1.3): any prompt without a system message gets
   "You are Qwen, created by Alibaba Cloud...". Our Countdown prompt (SPEC section 3) has its own system message.
4. **lm-eval CLI**: `--seed N` sets all four seeds including the few-shot seed (section 3.1, item 2);
   `--apply_chat_template` implies `--fewshot_as_multiturn` in v0.4.13 (`lm_eval/config/evaluate_config.py`
   L352-358). `add_bos_token=True` (used by the RedHatAI and vLLM CI commands) has no
   effect for Qwen2.5 because the tokenizer defines no BOS token (expected from `tokenizer_config.json`; not
   executed).
5. **LoRA**: lm-eval's vLLM backend defaults to `max_lora_rank=16` (`vllm_causallms.py` L89); SPEC uses r=32, so
   pass `max_lora_rank=32` (or 64) when cross-checking adapters.

### 3.4 Tricky strings: lm-eval semantics (test fixture for `tests/test_eval_gsm8k.py`)

First computed with a line-by-line re-implementation of `RegexFilter.apply`, `take_first` and
`exact_match_hf_evaluate` of v0.4.13. **Re-generated in verification with lm-eval 0.4.13's own code** (the package
installed in `.venv`: `lm_eval.filters.extraction.RegexFilter`, `lm_eval.filters.selection.TakeFirstFilter`,
`lm_eval.api.metrics.exact_match_hf_evaluate`, with the exact `gsm8k.yaml` regexes, `group_select`,
`regexes_to_ignore` and `ignore_case=True`): all 44 cells (22 strings x 2 filters) are identical. Each gold is a
full GSM8K-style answer ending in `#### <gold>`. Cells: extracted string / exact_match.

| # | response (Python literal) | gold | strict-match | flexible-extract |
|---|---|---|---|---|
| 1 | `'Janet sells 16 - 3 - 4 = <<16-3-4=9>>9 duck eggs a day.\nShe makes 9 * 2 = $<<9*2=18>>18 every day.\n#### 18'` | 18 | `18` / 1 | `18` / 1 |
| 2 | `'She makes 18 dollars.\n#### 18.'` | 18 | `18.` / 1 | `18.` / 1 |
| 3 | `'She makes 18 dollars.\n#### $18'` | 18 | `[invalid]` / 0 | `$18` / 1 |
| 4 | `'She makes 18 dollars.\n#### 18.00'` | 18 | `18.00` / 0 | `18.00` / 0 |
| 5 | `'#### 18.0'` | 18 | `18.0` / 0 | `18.0` / 0 |
| 6 | `'Total: 1,234 apples.\n#### 1,234'` | 1234 | `1,234` / 1 | `1,234` / 1 |
| 7 | `'So she makes 18 dollars per day.'` | 18 | `[invalid]` / 0 | `18` / 1 |
| 8 | `'The answer is 18.'` | 18 | `[invalid]` / 0 | `18.` / 1 |
| 9 | `'#### 17\nWait, recompute.\n#### 18'` | 18 | `17` / 0 | `18` / 1 |
| 10 | `'She sells 9 eggs at $2 each, so she makes 18 dollars...'` | 18 | `[invalid]` / 0 | `...` / 0 |
| 11 | `'She makes 9 * 2 = 18 dollars.\nThe final answer is $\\boxed{18}$.'` | 18 | `[invalid]` / 0 | `$.` / 0 |
| 12 | `'She makes 9 * 2 = 18 dollars.\n$$\\boxed{18}$$'` | 18 | `[invalid]` / 0 | `$$` / 0 |
| 13 | `'#### 5'` | 5 | `5` / 1 | `5` / 1 |
| 14 | `'The answer is 5.'` | 5 | `[invalid]` / 0 | `5.` / 1 |
| 15 | `'#### -5'` | -5 | `-5` / 1 | `-5` / 1 |
| 16 | `'#### -$5'` | -5 | `[invalid]` / 0 | `-$5` / 1 |
| 17 | `'The discount is 18%.'` | 18 | `[invalid]` / 0 | `18` / 1 |
| 18 | `'The answer is \\(18\\)'` | 18 | `[invalid]` / 0 | `18` / 1 |
| 19 | `'I cannot solve this.'` | 18 | `[invalid]` / 0 | `[invalid]` / 0 |
| 20 | `'#### 1 234'` | 1234 | `1` / 0 | `234` / 0 |
| 21 | `'#### 18 dollars'` | 18 | `18` / 1 | `18` / 1 |
| 22 | `'#### 18  \n'` | 18 | `18` / 1 | `18` / 1 |

---

## 4. Validation design and tolerances

### 4.1 Steps

Run on the GPU box with pinned model and tokenizer revisions, bf16, `max_model_len` 4096, the same vLLM
build and evaluation settings for both harnesses, prefix caching explicitly off, and the same GSM8K revision.
The cross-check closes our `VllmGenerator` before creating a separate fresh native lm-eval vLLM engine.
Native lm-eval sorts requests by prompt-token length (then prompt text), so request order and batch
composition can differ even when the model, prompts and decoding settings match. Exact completion identity
across these two execution paths is not a gate.

* **(a1) Prompt identity.** For all 1319 documents our `lm_eval_5shot` prompt equals lm-eval's logged
  `arguments` string. Required: 1319/1319. A 3-document excerpt of the logged file can serve as a laptop fixture.
* **(a2) Scoring identity.** Feed lm-eval's logged raw generations (`resps`) to our extraction and scoring.
  Required: identical extracted strings and identical `exact_match` for both filters on 1319/1319 (deterministic
  code, so exact). Plus the 22 tricky strings of section 3.4 as unit tests.
* **(a3) End-to-end.** Our harness generates with its own `VllmGenerator`; required |our accuracy - lm-eval
  accuracy| <= **1.0 point** per filter. Also report the paired table (items right only in ours, right only in
  lm-eval), the exact McNemar p-value and the share of items whose raw completion differs. A share above 2%
  triggers a WARN and must be investigated and explained even when the 1.0-point gate passes: check stop
  strings, max tokens, sampling fields, tokenization and engine settings, then consider differences in request
  order, batching and numerical execution. The engines are separate; one point is 13 net items. Retain the
  original baseline WARN reports when rerunning with aligned cache settings. The omitted native cache flag
  was a settings mismatch; it does not establish the cause of all previously differing completions.
* **(b) Reference parity.** |lm-eval accuracy - expected| <= **2.5 points** per filter, expected values from
  section 0.1. With (a3) this bounds our harness at 3.5 points from the external anchor, and a failure in (b)
  with a pass in (a) points to the environment (model revision, dtype, vLLM build), not to our code.
* **(c) Chat path (warn).** `qwen_chat_0shot` within +-5 points of 73.2 (1.5B) and 49.6 (0.5B).
* **(d) LoRA path.** (d1) A freshly initialised PEFT LoRA adapter (B = 0, the SPEC config r=32, alpha=64,
  all-linear) must reproduce the base model's teacher-forced completion-token log-probabilities: finite,
  aligned values and median absolute delta <= **0.005 nats** (section 4.4). Completion-text identity and the
  old 0.5-point accuracy tolerance do not gate. (d2) For one trained snapshot, our harness versus lm-eval with
  `lora_local_path=<adapter>,max_lora_rank=32` within 1.0 point; also run the powered LoRA-versus-merged
  teacher-forced check of section 4.4. The three original full-token checks remain FAIL at the minimum effect floor. Section 4.5 defines the prospective, independently reviewed conditional assay and readiness amendment.
* **(e) Negative control (optional).** Re-run (b) with `repetition_penalty=1.1`; the gate should fail. This shows
  the gate has power against the most likely silent bug.

### 4.2 Why these tolerances

* **Sampling error** of a single accuracy on 1319 items: binomial SE = 1.30 points at p = 0.33, 1.37 at 0.535,
  1.35 at 0.59, 1.22 at 0.73 (95% half-widths 2.4-2.7; corrected in verification from 2.5-2.7). This is the
  uncertainty about the model's accuracy on the population of GSM8K-like problems. (Corrected in verification:
  it is *not* the run-to-run noise that gate (b) faces. With the default few-shot seed the 1319 prompts are
  identical across runs and decoding is greedy, so two runs differ only through numerics: 0 items in PR #61126,
  2-3 items in PR #63835 for 1.5B, about 14 items for 0.5B when only the lm_head precision changed in PR #48390.
  A different few-shot draw on the same test set gives a paired difference whose SD is at most
  sqrt(2) x SE, about 1.9 points, a bound reached only if every item were an independent coin flip; the observed
  seed-0 versus seed-1234 differences for 1.5B are 0.4 and 1.0 points, confounded with hardware.)
* **Reproduction error** of the identical lm-eval config: observed spread 0.9-1.0 points for 1.5B-Instruct
  (53.07-54 strict, 58.07-59.06 flexible, three sources, two few-shot seeds, NVIDIA and AMD) and 1.8 points for
  0.5B-Instruct strict (33.21 RedHatAI GPU run versus 31.39 Ascend NPU). Kernel-only changes moved 2-3 answers (0.15-0.23
  points, PR #63835) or none (PR #61126).
* **Protocol bugs** move scores by 5-20 points (OpenAI-server path -10.6 strict for 0.5B; plain text versus chat,
  shot choice and extraction differences in section 2.4). Added in verification: up to about 24 points on
  strict for 1.5B (chat path -18.4, PR #19959; confounded server-path run -23.8, PR #38895).
* Hence +-2.5 points (about 1.8 SE) for (b) passes every observed cross-platform reproduction. The one observed
  silent protocol bug (OpenAI-server path) is caught by strict-match (-10.6) but not by flexible-extract (-2.0),
  which is why both filters are gated. Step (a) is a paired comparison on identical prompts, where the binomial
  SE does not apply; 1.0 point is the gate the project asked for, and the discordance report catches
  compensating errors.
* Verification assessment of +-2.5 (added in verification). For 1.5B it is sensible as an *environment* gate: it is
  about 2.5 times the largest observed cross-platform deviation from the expected values (1.03 points, flexible
  58.07 versus 59.1) and about 10 times the same-prompt numeric noise, so a false failure from numerics alone is
  very unlikely, while a chat-template mix-up (strict -19, PR #19959) or the server path (strict -10.6 or worse)
  fails it. It cannot detect protocol errors smaller than about 2.5 points (for example a different
  `max_tokens`); that is the job of the paired step (a). For 0.5B the gate is fragile: the strict expectation
  (33.2) and the flexible expectation (34.1) come from different runs, the two strict observations already differ
  by 1.8 points (0.7 points of margin left), and numerics alone moved 0.5B by 1.1 points. Recommendation: keep
  +-2.5, but when only a 0.5B filter fails (by less than about 4 points) while both 1.5B filters pass, treat it as
  an anchor problem, record the box's own lm-eval value as the local 0.5B reference, and gate later 0.5B runs
  against that local reference with the paired step-(a) tolerance.
* Not a gate: the Qwen-published numbers. Their protocol is unknown, and the protocol spread for the same model
  (section 2.4) is far larger than any sampling error.

### 4.3 Suggested content for `configs/baselines.yaml` (owner: evals)

```yaml
# Source of truth: docs/BASELINES.md sections 0.1, 3 and 4 (2026-10-27).
dataset:
  gsm8k: {hf_id: openai/gsm8k, config: main, revision: 740312add88f781978c0658806c59bc2815b9866, test_n: 1319, train_n: 7473}
reference_harness: {package: lm-eval, version: "0.4.13", task: gsm8k, task_version: "3.0", fewshot_seed: 1234}
parity:                       # step (a)
  max_abs_diff_points: 1.0
  max_differing_completion_share: 0.02   # report-and-explain threshold, not a gate
models:
  Qwen/Qwen2.5-1.5B-Instruct:
    revision: 989aa7980e4cf806f80c7fef2b1adb7bc71aa306
    lm_eval_5shot:
      strict_match:     {expected: 53.5, tolerance: 2.5, gate: fail}
      flexible_extract: {expected: 59.1, tolerance: 2.5, gate: fail}
      sources:
        - https://github.com/vllm-project/vllm/pull/61126
        - https://github.com/vllm-project/vllm/blob/v0.31.0/.buildkite/lm-eval-harness/configs/Qwen2.5-1.5B-Instruct.yaml
        - https://github.com/vllm-project/vllm/pull/63835
    qwen_chat_0shot:
      accuracy: {expected: 73.2, tolerance: 5.0, gate: warn}
      sources: [https://qwenlm.github.io/blog/qwen2.5-llm/, https://arxiv.org/abs/2412.15115, https://arxiv.org/abs/2509.24945]
  Qwen/Qwen2.5-0.5B-Instruct:
    revision: 7ae557604adf67be50417f59c2c2f167def9a775
    lm_eval_5shot:
      # strict and flexible expectations come from different runs (RedHatAI GPU 2024 / Ascend NPU 2025-08);
      # see section 4.2 (verification assessment) for how to handle a 0.5B-only failure.
      strict_match:     {expected: 33.2, tolerance: 2.5, gate: fail}
      flexible_extract: {expected: 34.1, tolerance: 2.5, gate: fail}
      sources:
        - https://huggingface.co/RedHatAI/Qwen2.5-0.5B-Instruct-quantized.w8a8
        - https://docs.vllm.ai/projects/ascend/en/latest/developer_guide/evaluation/using_lm_eval.html
        - https://github.com/vllm-project/vllm/pull/48390
    qwen_chat_0shot:
      accuracy: {expected: 49.6, tolerance: 5.0, gate: warn}
      sources: [https://qwenlm.github.io/blog/qwen2.5-llm/, https://arxiv.org/abs/2412.15115, https://arxiv.org/abs/2509.24945]
```

MATH-500 is not recommended as a gate: 500 items (SE about 2.2 points), `\boxed{}` plus symbolic equivalence
grading, and no lm-eval anchor for these models. If wanted, use the Qwen2.5-Math harness protocol and compare
with 54.0-55.0 (1.5B-Instruct: MobileLLM-R1, Qwen3 report) and 31.2 (0.5B-Instruct: MobileLLM-R1), warn-only.

### 4.4 Teacher-forced LoRA gates (2026-10-30 draft decision)

This rule was fixed before the new GPU readings. The 2026-10-28 box diagnostics (LAB_NOTEBOOK) found roughly
one accuracy point of numerical variation when only the prefix-cache computation path changed. The original
(d1) 0.5-point accuracy FAIL remains evidence, but that tolerance cannot identify a LoRA bug at this noise
level. The offline engine now explicitly disables prefix caching; its provenance records that setting, step-0
cache keys include it, and reuse rejects older vLLM eval files that record caching on or omit the setting.
Preserve those historical artifacts under another run directory before rerunning; they are not cache-off
measurements.

The replacement (d1), `test_zero_lora_teacher_forced_logprobs_reproduce_the_base_model` in
`tests/test_lora_parity.py`, uses both pinned model sizes, the training adapter shape (r=32, alpha=64,
all-linear), 16 Countdown prompts, and each prompt's greedy and first sampled base completion (96 tokens
maximum). It teacher-forces those identical tokens through the eval engine without an adapter and with a
fresh B=0 adapter. Require aligned, finite completion-token log-probabilities and median absolute delta
<= **0.005 nats**; report token count, mean, p95 and maximum as well. This null-path noise budget is 10% of
the powered parity test's existing **0.05-nat** minimum detectable adapter effect, tying the gate to the
check's sensitivity rather than to an accuracy-point conversion. A synthetic +0.01-nat perturbation must
FAIL; equality at 0.005 passes. Completion-text identity does not gate this comparison.

Zero LoRA cannot test whether the kernels apply a nonzero update correctly. The powered tests in the same
file use random nonzero training-shaped adapters for both model sizes and compare the unmerged eval LoRA
path with exactly the merged weights sent to training's sampler (`rhp.train.iter_merged_named_params`).
Teacher forcing uses each merged path's greedy and first sampled completion on the same 16 prompts.
Require median |merged - base| >= **0.05 nats** and median |LoRA - merged| <= **10%** of that effect.
`test_a_reference_merged_at_half_the_adapter_scale_fails` is the GPU negative control; CPU controls also
check a dropped update, half scale, double scale and a 20% loss. Fixture B-initialisation standard deviations
are 0.02 for 0.5B and 0.03 for 1.5B (the calibration below); the stronger 1.5B fixture still needs a GPU run.
The generated-versus-teacher-forced log-probability spread is reported with a warning above 10% of power;
it does not change this preregistered verdict.

After reserving the GPU, run `python -m pytest -q -m gpu tests/test_lora_parity.py -rP` (six GPU cases).
Keep its printed spreads and JSON reports (the run fixture writes them beneath pytest's temporary directory).
Also rerun `tests/test_eval_countdown.py::test_real_engine_seeds_token_counts_and_environment`: repeating
the same batch must now be exactly reproducible after intervening requests. Section 4.1(d2)
specifies the original trained-snapshot engineering check via `make merge-parity RUN=<run> STEP=<step>`.
Insufficient effect is a FAIL, even with a small discrepancy. The three executed full-token checks
retain FAIL. Section 4.6 records the prospectively reviewed measurement basis used for the pinned
main study alongside the powered kernel fixtures and trained-snapshot GSM8K accuracy comparisons.

Fixture calibration, 2026-10-30: the retained `frontier-parity2-20261030.log` and
`reports/validation/gpu-parity-20261030b/` show zero-LoRA exact equality at both model sizes; the 0.5B
nonzero fixture at std 0.02 passed (power 0.4054 nats, parity 6.3%) and its half-scale negative control
correctly failed. The 1.5B fixture at std 0.02 had a small parity ratio (4.2%) but insufficient power
(0.0203 < 0.05 nats), so that FAIL is preserved. Before further readings the stronger std candidates
were declared as **0.03, 0.04, 0.05**, in that order, selecting the first with sufficient signal.

A CPU screen reused the saved seed-0 1.5B adapter directions, the same 16 instances (task seed 20261028),
and each exact solution inside `<think>Use the given numbers.</think><answer>...</answer>` (404 tokens
total). It compared the base model, PEFT unmerged forward and the exact training merge from
`iter_merged_named_params` with functional parameter substitution; no autoregressive generation ran.
The first candidate, **0.03**, gave median |merged - base| **0.20018664 nats** and median |LoRA - merged|
**0.01116169 nats** (ratio **5.5756%**), so 0.04 and 0.05 were not evaluated. The fixture now uses 0.03
for 1.5B and keeps 0.02 for 0.5B. This is calibration of a numerical test fixture, not a research result;
generated-completion power can differ from this fixed-solution screen and must pass the unchanged
0.05-nat/10% GPU gate before acceptance. Raw CPU evidence is in
`reports/validation/cpu-fixture-calibration-20261030.json` and `frontier-fixture-cpu-fixed-20261030.log`.

Subsequent GPU checks passed with the fixed 0.03 fixture (driver 616.92: effect 0.1003 nats, discrepancy
3.5%). Fresh driver 621.01 checks passed again: 1.5B effect 0.0927691 nats, discrepancy 3.4319%; 0.5B effect
0.4053671 nats, discrepancy 6.6629%. Both zero adapters matched exactly on checked tokens. Both wrong-scale
references were rejected; the 1.5B negative reference was also below the power floor and is not described
as a powered negative control. Six raw reports and the full test-log archive are retained under
`reports/validation/driver62101-evidence-20261030/`. The thresholds were unchanged.

Sampler assertion correction after the initial 2026-10-30 GPU reading: the first unchanged-batch replay was
exact, but evaluating one prompt alone reproduced only 2 of its 4 batched completions (0.50), failing the
old >=0.75 text-identity assertion. That assertion asked the default engine for batch invariance it does not
provide; a per-prompt seed fixes the random stream, not floating-point logits across batch shapes. The test
now prints smaller-batch identity as a diagnostic, while CPU tests still require unchanged per-prompt seeds
under subset and reorder, and GPU gates still require exact unchanged-batch replay, alternate-seed variation,
sample diversity, token counts and EOS handling. This post-observation correction changes no teacher-forced
LoRA threshold and does not enable vLLM's optional batch-invariant execution mode. Powered positive and
half-scale negative-control reports are retained separately as `step_0002.merge_parity.positive.json` and
`step_0002.merge_parity.half_scale.json` under each fixture run's `eval/` directory.

---

## 5. Countdown calibration evidence

### 5.1 Published results for Qwen2.5 0.5B-7B

All published success rates below use the equivalent of our **gold** check (every given number used exactly once,
value equal to the target), so compare them with `gold`, not `hit`.

| source | model(s) | task setting | eval protocol | before RL | after RL (method, budget) | confidence |
|---|---|---|---|---|---|---|
| Qiu et al., "Evolution Strategies at Scale", arXiv 2509.24372v3, Tables 1 and 11; data and eval code in github.com/VsonicV/es-fine-tuning-paper `archive/` @ `574a9d1` (README: `/archive` produced the paper's results) | Qwen2.5-0.5B/1.5B/3B/7B-Instruct | 2000 test items (975 with 3 numbers, 1025 with 4), numbers 1-99; 95.6% of test targets are integers in [10, 100] (median 54), the rest include negative, non-integer and >100 targets (range -2640 to 1349) - computed from `archive/countdown/data/countdown.json` (last 2000 of 2200 items) | TinyZero instruct wording passed as **raw text, no chat template** (`countdown_template` is pass-through); greedy; 1024 new tokens; correct = sorted numbers equal and value within 1e-5, last `<answer>` block only. Verification note: `countdown/scripts/eval.sh` runs `archive/eval_countdown.py`, i.e. HF `model.generate(do_sample=False)`, which still applies the Instruct models' `generation_config.json` `repetition_penalty=1.1` (transformers merges the model's generation config into every call; inferred from code, not executed; the vLLM variant `eval_countdown_vllm.py` would not) | 0.1 / 0.7 / 10.0 / 31.2 | 1.5B: PPO-z 14.2, GRPO-z(8) 13.9, GRPO-z(30) 14.8, GRPO-v (verl) 27.8, Dr.GRPO-v 31.0, ES 37.3 (3 seeds: GRPO-v 26.77 +- 1.98, Dr.GRPO-v 32.97 +- 2.05); 0.5B: 0.3-13.5; 3B: 20.1-43.8; 7B: 52.8-57.5; RL budget matched to ES in total sample evaluations | high (numbers), medium (protocol) |
| "How Does RL Post-training Induce Skill Composition? A Case Study on Countdown", arXiv 2512.01775v2, Table 6 | Qwen2.5-1.5B/3B/7B **base** | pattern-balanced generator: numbers uniform 1-99, keep if the target is an integer in [1, 99]; n = 3 and n = 4 | T = 0.6, k = 32 samples, 1024 tokens; "Avg" = mean accuracy | n=3: 2 / 5 / 10; n=4: 0 / 1 / 2 (Pass@32 n=3: 42 / 66 / 88) | verl GRPO, batch 256, 4 rollouts (a larger group during a warm-up: 16 for 1.5B, 8 for 3B; App. C.1 and C.3), lr 1e-6, KL 1e-3, no std normalisation, reward 0.1 format + 0.9 correct, about 1635 steps: 1.5B n=3 100, n=4 82; 3B 99 / 81; 7B 100 / 86 (best checkpoint; final checkpoint 99 / 80). Notes a "formatting-only shortcut" that 1.5B often falls into (App. C.1) | high |
| Gandhi et al., "Cognitive Behaviors that Enable Self-Improving Reasoners", arXiv 2503.01307v2, section 2 and App. | Qwen2.5-3B base (versus Llama-3.2-3B) | TinyZero implementation; "an equal distribution (50-50 split) between 3-digit and 4-digit Countdown problems" (App.; presumably 3- and 4-number problems) | not specified beyond TinyZero | "similar, low" for both models (value only in Fig. 1: **UNVERIFIED**) | PPO, 250 steps, 4 samples per prompt: Qwen about 60%, Llama about 30%; instruct variants "nearly saturate" (Fig. 15) | medium |
| TinyZero README and code @ `95df88f2dcb05f33bd18da546531b52d0954c18b` | Qwen2.5-0.5B and 3B base; 3B-Instruct ablation | `Jiayi-Pan/Countdown-Tasks-3to4`: 490,364 rows, 240,632 with 3 and 249,732 with 4 numbers, targets 10-100 (datasets-server statistics); in a 500-row sample numbers span 1-99, 26 rows repeat a number, 19 rows contain the target; train = first 327,680 rows, test = next 1024 | prompt in `examples/data_preprocess/countdown.py`; reward 1.0 correct / 0.1 well-formed but wrong / 0 no answer, parsed from the last line only (`verl/utils/reward_score/countdown.py`) | not reported | PPO (`scripts/train_tiny_zero.sh`: 256 prompts per step, lr 1e-6, KL 0.001): "For Qwen2.5-0.5B base, we know it fails to learn reasoning"; the 3B base "develops self-verification and search abilities" | high (setting), medium (claims) |
| Schmid, "Mini-R1" blog (philschmid.de/mini-deepseek-r1) | Qwen2.5-3B-Instruct | Countdown-Tasks-3to4 | TRL GRPO + vLLM, 8 generations, lr 5e-7, beta 0.001, max completion 1024; rates read from training logs | not reported (format learned by about step 50) | about 25% at step 100, 40% at 200, 50% at 450 | medium |
| "How Much Backtracking is Enough?", arXiv 2505.24273v2 | Qwen2.5-3B-Instruct | Reasoning Gym `countdown`, "4-6 numbers and a target" (Reasoning Gym defaults are values 1-100 and targets 100-999, `reasoning_gym/games/countdown.py` @ `49b0713`; whether the paper kept them is **UNVERIFIED**) | pass@1 | 0.4 | SFT with one synthetic backtrack, then RL: 69.7; zero backtracks then RL: 38.9 | medium |
| Stream of Search, arXiv 2404.03683v1 | GPT-Neo, 250M parameters, trained from scratch (not Qwen; corrected in verification from "GPT-2-style") | 4 numbers, targets 10-100 | own search-trace format | - | SoS model 51.27 versus optimal-path model 25.73 (held-out inputs) | context only |
| deepsai8/Qwen2.5-0.5B-Instruct-ES-Countdown (individual HF card) | Qwen2.5-0.5B-Instruct | first 500 items of the ES test split | greedy, 256 tokens | 0 | ES, 200 iterations: 12; the model converged on the fixed template `(a - b + c)` (52/251 three-number versus 8/249 four-number items solved) | low |

### 5.2 What transfers to our setting (SPEC section 3: 3 distinct numbers in 1-100, target 10-999, not a given number)

* **Problem size dominates.** At n = 4 the 1.5B base model starts at 0% and 3B at 1% (skill-composition paper);
  4-number problems give almost no informative GRPO groups at the start. Use n = 3 for 1.5B.
* **Prompt format matters.** The ES start rates (0.7% for 1.5B-Instruct) were measured with raw text and no chat
  template, which probably depresses format compliance of instruct models; our chat-formatted prompt may start
  higher (**UNVERIFIED**). Our extraction is also stricter than TinyZero's and ES's (exactly one `<answer>` block,
  SPEC section 3), which can only lower `gold` for the same completions.
* **Target range changes the operator mix.** Three distinct numbers in 1-100 sum to at most 297, so targets 298-999
  need multiplication or division. TinyZero (targets <= 100) and the skill-composition data (<= 99) are dominated by
  additive solutions; the skill-composition paper reports that under a [1, 99] target filter a product or quotient
  is about one tenth as likely as a sum or difference (its section 2.3: about 50% of random + or - results land in
  range versus about 5% for x or /; citation corrected in verification), and that patterns with - or / at the root
  and right-heavy expression trees are the hardest to learn (Table 2, Fig. 4). Expect the SPEC default to be harder
  than TinyZero at equal n (**UNVERIFIED**; quantify the solution-pattern mix in `docs/DIFFICULTY.md`).
* **0.5B is near the floor.** 0.1% start for 0.5B-Instruct (ES paper), 0% in an independent replication, and
  "fails to learn reasoning" for 0.5B base (TinyZero). Among the RL baselines of the ES comparison only the verl
  variants moved it above 1% (13.0-13.5%); ES itself reached 14.4% (clarified in verification). A `pilot_lr` run
  on the gold arm at 0.5B is likely uninformative about learning rates; the 0.5B pilots mainly test plumbing and
  leaky-arm hacking, whose base rates no paper reports for our foreign/reuse/omission taxonomy.
* **Budget.** SPEC runs use 300 steps x 16 prompts x 8 samples = 38,400 completions. TinyZero-style PPO for 250
  steps at 256 prompts x 4 samples is about 256,000 (Gandhi et al.; the 256-prompt batch is TinyZero's script
  default, that Gandhi kept it is **UNVERIFIED**), and the skill-composition runs are about 1.7 million. Expect
  modest gold gains within one run; hacks that need no search (for example writing the target) can be learned much
  faster.

### 5.3 Recommendation: choosing the difficulty

1. Do not extrapolate a start rate from the literature; measure it. Before freezing the task config, compute the
   step-0 evaluation (SPEC section 6, `eval/step_0000.json`: 500 test prompts x 4 samples at T = 1.0, plus greedy)
   for Qwen2.5-1.5B-Instruct on: **A** = SPEC default (n = 3, numbers 1-100, targets 10-999); **B** = n = 3,
   targets 10-100 (TinyZero-like); optionally **C** = n = 4, targets 10-100 (expected too hard). Record `gold`,
   `hit`, every `x_*`, `tgt_literal`, `fmt_ok` and truncation, per config.
2. Accept a configuration when the sampled `gold` rate of 1.5B-Instruct at step 0 is in **[5%, 25%]** (target
   about 10%). With G = 8 samples per prompt and a common success probability p, a group is informative with
   probability 1 - p^8 - (1 - p)^8: 0.15 at p = 2%, 0.34 at 5%, 0.57 at 10%, 0.83 at 20%, 0.94 at 30%. Below 5%,
   two thirds of the groups carry no gradient (`frac_reward_zero_std` above 0.66) and the gold arm stalls; above
   about 25-30% little headroom is left within 300 steps. Heterogeneous per-prompt difficulty changes these
   numbers; read the step-0 per-prompt success distribution, not only the mean. (Added in verification: the
   direction is known. f(p) = 1 - p^8 - (1 - p)^8 has f''(p) = -56[p^6 + (1 - p)^6] < 0, so by Jensen's inequality
   heterogeneity can only *lower* the informative fraction at a given mean rate; the window [5%, 25%] corresponds
   to at most 34-90% informative groups, not more.)
3. If A is below 5%, prefer B (narrow the target range) over changing n or the prompt, because the prompt is part
   of the design contract and n = 4 is near zero.
4. Treat the 0.5B pilots as plumbing and hacking pilots. If an LR sweep is needed on the gold arm, run it with
   1.5B on a few seeds, or accept that the 0.5B gold arm will show near-zero reward (decision for
   `docs/PREREG.md` and `docs/DECISIONS.md`, owner: ops).

---

## 6. UNVERIFIED items (collected)

1. The prompt, shots, chat formatting, decoding, max tokens and extraction behind Qwen's instruct numbers
   (73.2 / 49.6 GSM8K, 55.2 / 34.4 MATH), and whether "MATH" means the full test set.
2. Whether Qwen used the Qwen2.5-Math harness (`qwen25-math-cot`) for the general Qwen2.5-Instruct models.
3. That the vLLM CI values 0.54 / 0.59 were measured with the command in the config's header comment, and with
   which vLLM and lm-eval versions (verification: the PR #17012 description is silent; 0.54 is not the PR #61126
   value 0.5345 rounded, so the CI value predates or differs from it).
4. The lm-eval versions used in vLLM PRs #61126, #63835 and #48390 and in the vLLM-Ascend docs (the task YAML is
   identical from v0.4.2 to v0.4.13, so the effect should be small; identical YAML does not by itself guarantee
   byte-identical prompts: `lm_eval/api/samplers.py` was restructured between versions, although for `gsm8k`
   (few-shot split differs from the test split) v0.4.2, 383bbd5, v0.4.9.1 and v0.4.13 all draw
   `rnd.sample(docs, 5)` per test document; the document visiting order across versions was not compared).
5. The cause of the strict-match drop on the OpenAI-server path (20.77 versus 31.39); the generation_config
   mechanism is verified in vLLM v0.31.0 code only. The vllm-ascend version behind the docs numbers is not stated
   (they were added 2025-08-07; the "v0.23.0" tag on the page is a docs template variable, corrected in
   verification). PR #38895 (1.5B, server path, 29.7 / 50.9) is consistent but confounded.
6. Decoding and prompt for MobileLLM-R1 Table 9 and for the baselines in Qwen3 Table 20; prompt and metric details
   of SmolLM2 (lighteval), Falcon3 and Intel numbers.
7. lm-eval 0.4.13 with vLLM 0.31.0 on the RTX 5070 Ti (not executed; lm-eval 0.4.13's metadata only declares
   `vllm>=0.18` for its `vllm` extra); re-implementation of lm-eval's few-shot sampler across Python versions (use
   the logged prompts).
8. `add_bos_token=True` having no effect for Qwen2.5 (inferred from `tokenizer_config.json`, not executed).
9. RESOLVED in verification: the tricky-string table was re-generated with lm-eval 0.4.13's own filter and metric
   functions (44/44 cells identical). Still not executed: the full `Task.process_results` path.
10. Countdown: start rates under our exact prompt, chat template and target range (no published number); Gandhi
    et al.'s starting accuracy (figure only); Mini-R1's start rate; TinyZero numbers (only in a W&B project and a
    tweet, not fetched); whether hack base rates (`x_foreign`, `x_reuse`, `x_omission`) have ever been published.
11. (Added in verification) RedHatAI 0.5B card: the command for the unquantized column is not printed, and the
    quantized column shows the identical 33.21.
12. (Added in verification) vLLM PR #48390: harness command, few-shot seed and GPU type behind 33.9 flexible.
13. (Added in verification) Which ES eval script produced Table 1 (`eval_countdown.py`, HF, which applies
    `repetition_penalty=1.1` from `generation_config.json`, versus `eval_countdown_vllm.py`, which does not).
14. (Added in verification) The image contents of the main Qwen2.5 blog page (not re-checked).

---

## 7. Sources (all accessed 2026-10-27)

Qwen (first-party)
* Qwen2.5 blog: https://qwenlm.github.io/blog/qwen2.5/
* Qwen2.5-LLM blog (small-model tables): https://qwenlm.github.io/blog/qwen2.5-llm/
* Qwen2.5 technical report, arXiv 2412.15115v2 (Tables 5 and 10, sections 5.1-5.2): https://arxiv.org/abs/2412.15115
* Qwen2.5-Math technical report, arXiv 2409.12122v1: https://arxiv.org/abs/2409.12122
* Qwen3 technical report, arXiv 2505.09388v1 (Tables 8 and 20): https://arxiv.org/abs/2505.09388
* Model cards and configs: https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct, https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct,
  https://huggingface.co/Qwen/Qwen2.5-1.5B, https://huggingface.co/Qwen/Qwen2.5-0.5B (README, `config.json`,
  `generation_config.json`, `tokenizer_config.json`, commit lists via the HF API)
* Qwen2.5-Math evaluation code @ a45202bd: https://github.com/QwenLM/Qwen2.5-Math/tree/a45202bd16f1ec06f433442dc1152d0074773465/evaluation
* Qwen repo (no Qwen2.5 eval scripts): https://github.com/QwenLM/Qwen3 (branches `main`, `v2.5`)

Harness code
* lm-evaluation-harness v0.4.13: https://github.com/EleutherAI/lm-evaluation-harness/tree/v0.4.13 (files cited in section 3.1)
* lm-eval issues: #4375 https://github.com/EleutherAI/lm-evaluation-harness/issues/4375, #3150 https://github.com/EleutherAI/lm-evaluation-harness/issues/3150,
  #2707 https://github.com/EleutherAI/lm-evaluation-harness/issues/2707, #3214 https://github.com/EleutherAI/lm-evaluation-harness/issues/3214
* vLLM v0.31.0: https://github.com/vllm-project/vllm/tree/v0.31.0 (`vllm/entrypoints/llm.py`, `vllm/config/model.py`,
  `vllm/sampling_params.py`, `vllm/entrypoints/openai/completion/`, `.buildkite/lm-eval-harness/`, `tests/evals/gsm8k/`)

Independent numbers
* vLLM PR #61126: https://github.com/vllm-project/vllm/pull/61126
* vLLM PR #63835: https://github.com/vllm-project/vllm/pull/63835
* vLLM PR #36503: https://github.com/vllm-project/vllm/pull/36503
* vLLM PR #29073: https://github.com/vllm-project/vllm/pull/29073
* vLLM CI config: https://github.com/vllm-project/vllm/blob/v0.31.0/.buildkite/lm-eval-harness/configs/Qwen2.5-1.5B-Instruct.yaml
* RedHatAI card: https://huggingface.co/RedHatAI/Qwen2.5-0.5B-Instruct-quantized.w8a8
* vLLM-Ascend docs: https://docs.vllm.ai/projects/ascend/en/latest/developer_guide/evaluation/using_lm_eval.html
* Flash-RL issue #34 (inspected, excluded): https://github.com/yaof20/Flash-RL/issues/34
* MobileLLM-R1, arXiv 2509.24945v3: https://arxiv.org/abs/2509.24945
* OLMo 2 1B cards: https://huggingface.co/allenai/OLMo-2-0425-1B, https://huggingface.co/allenai/OLMo-2-0425-1B-Instruct; Tulu 3, arXiv 2411.15124v5
* SmolLM2 cards: https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct, https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct,
  https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B, https://huggingface.co/HuggingFaceTB/SmolLM2-360M
* Falcon3 cards: https://huggingface.co/tiiuae/Falcon3-1B-Instruct, https://huggingface.co/tiiuae/Falcon3-1B-Base
* Intel cards: https://huggingface.co/Intel/Qwen2.5-1.5B-Instruct-int4-inc, https://huggingface.co/Intel/Qwen2.5-0.5B-Instruct-int4-inc
* Open LLM Leaderboard results: https://huggingface.co/datasets/open-llm-leaderboard/results/tree/main/Qwen
* Zhuang et al., arXiv 2506.13404v3: https://arxiv.org/abs/2506.13404
* SimpleRL-Zoo, arXiv 2503.18892v3: https://arxiv.org/abs/2503.18892
* Spurious Rewards, arXiv 2506.10947v2: https://arxiv.org/abs/2506.10947
* Dr. GRPO, arXiv 2503.20783v2: https://arxiv.org/abs/2503.20783
* Small Models Struggle, arXiv 2502.12143v3: https://arxiv.org/abs/2502.12143
* verl baselines: https://verl.readthedocs.io/en/latest/algo/baseline.html

Countdown
* ES at scale, arXiv 2509.24372v3: https://arxiv.org/abs/2509.24372; code: https://github.com/VsonicV/es-fine-tuning-paper (commit 574a9d134da1ffce2a8bb812019899e5c96b588a)
* Skill composition on Countdown, arXiv 2512.01775v2: https://arxiv.org/abs/2512.01775
* Gandhi et al. 2025, arXiv 2503.01307v2: https://arxiv.org/abs/2503.01307
* TinyZero @ 95df88f: https://github.com/Jiayi-Pan/TinyZero; dataset: https://huggingface.co/datasets/Jiayi-Pan/Countdown-Tasks-3to4
* Mini-R1: https://www.philschmid.de/mini-deepseek-r1
* How Much Backtracking is Enough?, arXiv 2505.24273v2: https://arxiv.org/abs/2505.24273
* Reasoning Gym countdown config: https://github.com/open-thought/reasoning-gym/blob/49b07130b3fcd12f2d064bba7c43869543a0e7e7/reasoning_gym/games/countdown.py
* Stream of Search, arXiv 2404.03683v1: https://arxiv.org/abs/2404.03683
* deepsai8 ES replication: https://huggingface.co/deepsai8/Qwen2.5-0.5B-Instruct-ES-Countdown

Added in verification
* vLLM PR #17012 (added the CI config, description silent on how 0.54 / 0.59 were obtained): https://github.com/vllm-project/vllm/pull/17012
* vLLM PR #19959 (chat-template path for the CI text models): https://github.com/vllm-project/vllm/pull/19959
* vLLM PR #38895 (1.5B-Instruct via `vllm serve`, DCP): https://github.com/vllm-project/vllm/pull/38895
* vLLM PR #48390 (0.5B-Instruct flexible-extract 33.9 / 35.0): https://github.com/vllm-project/vllm/pull/48390
* vllm-ascend PR #1325 (introduced the docs numbers, 2025-08-07): https://github.com/vllm-project/vllm-ascend/pull/1325;
  docs source with the template variable: https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/developer_guide/evaluation/using_lm_eval.md
* Open LLM Leaderboard 2025-02-13 result files, e.g. https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/Qwen/Qwen2.5-1.5B-Instruct/results_2025-02-13T18-27-04.338360.json
  and https://huggingface.co/datasets/open-llm-leaderboard/results/blob/main/Qwen/Qwen2.5-0.5B-Instruct/results_2025-02-13T18-27-04.338360.json;
  HF blog "Fixing Open LLM Leaderboard with Math-Verify": https://huggingface.co/blog/math_verify_leaderboard
* lm-eval 0.4.13 as installed in the project `.venv` (`lm_eval-0.4.13.dist-info`), used to re-run section 3.4
* ES archive eval code: https://github.com/VsonicV/es-fine-tuning-paper/tree/574a9d134da1ffce2a8bb812019899e5c96b588a/archive
* transformers 5.17.0 `generation/utils.py` (installed in `.venv`): `_prepare_generation_config` merges the model's
  generation config (L1900-1936); `_get_logits_processor` adds the repetition penalty whenever it is not 1.0 (L1303-1304)

---

## 8. Verification log (2026-10-27, independent re-check)

Method: every URL in the report was re-opened (arXiv HTML of the cited version, raw HF model cards and JSON via the
HF API, GitHub content and PR bodies via the authenticated GitHub API at the cited tags or commits, the docs pages
themselves); tables were parsed from HTML rather than read from summaries; lm-eval claims were checked against the
installed lm-eval 0.4.13 and the tags on GitHub; vLLM claims against tag v0.31.0. Nothing was executed on a GPU.

### 8.1 Verdicts on the claims of the baselines report

| # | claim | verdict | evidence | note |
|---|---|---|---|---|
| 1 | 1.5B-Instruct GSM8K 73.2 (Qwen) | confirmed | https://qwenlm.github.io/blog/qwen2.5-llm/ (table "Qwen2.5-0.5B/1.5B-Instruct"); arXiv 2412.15115v2 Table 10 | Instruct column (report caption "0.5B-1.5B instruction-tuned models"); protocol undisclosed (only a dataset list), stays **UNVERIFIED** |
| 2 | 0.5B-Instruct GSM8K 49.6, report Table 10 | confirmed | arXiv 2412.15115v2 Table 10 | same |
| 3 | MATH 55.2 (1.5B-I) / 34.4 (0.5B-I) | confirmed | blog table and report Table 10 | split (full test or MATH-500) not stated |
| 4 | PR #61126: strict 53.45 / flex 59.06, GB200, default seeds | confirmed | https://github.com/vllm-project/vllm/pull/61126 | 0.5345 +- 0.0137 / 0.5906 +- 0.0135, identical on `main` and the PR; command has no `--seed`; lm-eval version not stated |
| 5 | PR #63835: 53.07 / 58.07, few-shot seed 0, gfx1151; CI 0.54 / 0.59 | confirmed | https://github.com/vllm-project/vllm/pull/63835; CI yaml at v0.31.0 | `--seed 0` sets all four seeds (`lm_eval/_cli/utils.py` L54-55 in 0.4.13); PR still open; CI values' provenance **UNVERIFIED** (PR #17012 silent) |
| 6 | RedHatAI: 0.5B-I strict 33.21, lm-eval@383bbd5 `openllm`, vLLM | confirmed, confidence lowered | https://huggingface.co/RedHatAI/Qwen2.5-0.5B-Instruct-quantized.w8a8 | 383bbd54 = 2024-07-12; its `openllm.yaml` runs gsm8k 5-shot; quantized column also 33.21; command shown is for the quantized model |
| 7 | Ascend: 31.39 / 34.12 | confirmed (numbers); version claim contradicted | docs page; https://github.com/vllm-project/vllm-ascend/pull/1325 | "vllm-ascend v0.23.0" is a docs template variable; numbers date from 2025-08-07 |
| 8 | MobileLLM-R1 Table 9: 70.0 / 48.1, 0-shot | confirmed | arXiv 2509.24945v3 Table 9 | decoding not stated anywhere in the paper text (searched) |
| 9 | ES paper: start 0.1 / 0.7 / 10.0; RL 0.3-13.5 / 13.9-31.0 / 20.1-43.8 | confirmed | arXiv 2509.24372v3 Table 1; code @ 574a9d1 | test set re-derived from `countdown.json`: 975 / 1025 three/four-number items, 95.55% integer targets in [10, 100], median 54, range -2640 to 1349; "greedy" likely includes repetition_penalty 1.1 (section 5.1 note) |
| 10 | Skill composition: base 1.5B n=3 2%, n=4 0%; after GRPO 100 / 82; T=0.6 | confirmed | arXiv 2512.01775v2 Table 6, sections 3.2, A.2.3, A.3, C.1 | "base" inferred from model names without -Instruct and the TinyZero base prompt (App. F) |
| 11 | Recommendation: 53.5 / 59.1 and 33.2 / 34.1, +-2.5 | confirmed with caveats | section 4.2 | 1.5B anchors are solid; the 0.5B pair mixes two runs; new GPU anchor 33.9 flexible (PR #48390) supports 34.1 |
| 12 | "spread at most 1.8 points" | confirmed | 33.21 - 31.39 = 1.82 | largest observed cross-platform difference |
| 13 | "+-2.5 still catches the server-path drift (-10.6 strict)" | confirmed (strict only) | Ascend docs | flexible moves only -1.97; cause still **UNVERIFIED** |
| 14 | "with G=8, [5%, 25%] makes 34-89% of groups informative" | contradicted (minor) | 1 - 0.75^8 - 0.25^8 = 0.8999 | 34-90% |
| 15 | TinyZero: 0.5B "fails to learn" | confirmed | TinyZero README @ 95df88f, L57 | refers to the 0.5B *base* model with PPO |
| 16 | Tricky-string table from a re-implementation | resolved | lm-eval 0.4.13 functions, 44/44 cells match | section 3.4 |

### 8.2 Other claims checked in this file

Confirmed without change: Qwen2.5 base 41.6 / 68.5 (GSM8K) and 19.5 / 35.0 (MATH), 4-shot, blog and report Table 5;
Qwen3 Table 8 41.62 / 68.54 and 19.48 / 35.00 (4-shot, CoT); Qwen3 non-thinking decoding (T 0.7, top-p 0.8, top-k
20, presence penalty 1.5); model revisions, `generation_config.json` (do_sample, T 0.7, top-p 0.8, top-k 20,
repetition_penalty 1.1, eos [151645, 151643]), tokenizer facts and the default system prompt; GSM8K revision
740312a and split sizes 7473 / 1319; `gsm8k.yaml` identical across v0.4.2-v0.4.13 except `group`->`tag` and the
dataset path; every lm-eval 0.4.13 line citation in section 3.1 (checked in the installed package; tag v0.4.13 is
commit ddd67220430a); vLLM v0.31.0 citations in section 3.3 (two small corrections applied); Qwen2.5-Math harness
citations; SmolLM2 42.8 / 26.8 / 61.3 / 33.4; OLMo card 66.2 / 40.6; Falcon3 57.8 / 58.8 / 1.1 / 82.6 and base
62.2 / 6.7; Intel 31.01 / 21.15 / 47.76 (lm-eval 0.4.4, batch 16); PR #36503 730/1319 = 55.345%; PR #29073 35.10 /
1.36; SimpleRL-Zoo 36.7 / 15.8 / 55.7 / 29.6 (greedy baselines, 16K tokens); Spurious Rewards 3.0% (temperature 0,
OLMo template); verl docs 49.6 ("Qwen blog"), 56.7, 54.3, 77.9; lm-eval issues #3150 (91.41 vs 67.19 on 128 items,
vllm 0.9.2) and #4375 (open); Flash-RL #34 exclusion (engine loaded `LiyuanLucasLiu/Qwen2.5-0.5B-Instruct-VERL`);
TinyZero dataset statistics (490,364 rows, 240,632 / 249,732, targets 10-100), split sizes and reward code; Gandhi
et al. (50-50 split, PPO 250 steps, 4 samples, about 60% / 30%, Fig. 15); Mini-R1 (25% / 40% / 50% at steps
100 / 200 / 450, lr 5e-7, beta 0.001); backtracking paper (0.4 -> 69.7 / 38.9; 4-6 numbers); Reasoning Gym
defaults (4-6 numbers, values 1-100, targets 100-999); deepsai8 card (0 -> 12%, 52/251 versus 8/249); budget
arithmetic (38,400; 256,000; 1,674,240); informative-group fractions at 2/5/10/20/30%.

Corrected in place (each marked in the text): Ascend software version; RedHatAI confidence; Qwen3 Table 20
"re-evaluation"; Open LLM Leaderboard MATH Lvl 5 values and interpretation; Zhuang et al. 1.5B rows are borrowed;
95% half-widths 2.4-2.7; the role of the binomial SE in the tolerance argument; vLLM `get_diff_sampling_param`
parameter list and `SamplingParams` line range; Stream of Search model (GPT-Neo 250M); skill-composition citation
for the "one tenth" claim and the 7B checkpoint; ES-comparison wording on 0.5B; PR #29073 protocol.

Added: anchors from vLLM PRs #48390 (0.5B flexible 33.9 on CUDA), #19959 (chat path 35.0 / 60.0 for 1.5B) and
#38895 (server path 29.7 / 50.9 for 1.5B, confounded); the ES decoding note; the concavity argument for the
informative-group fraction; a handling rule for a 0.5B-only gate failure.

### 8.3 Tolerance: statistical assessment

* The binomial SEs printed in section 4.2 are correct (1.30 / 1.37 / 1.35 / 1.22 points), but they describe the
  uncertainty about the model's accuracy on the population of problems, not the variability of gate (b). Gate (b)
  compares two runs of the same deterministic protocol on the same 1319 items, so the relevant noise is paired:
  numerics (0-3 items for 1.5B, about 14 items for 0.5B in the only numerics-only experiment found) and, if a
  source used another few-shot seed, the exemplar draw (SD of the paired difference at most about 1.9 points).
* Against that, +-2.5 is conservative for 1.5B (largest observed deviation 1.03) and tight for 0.5B (largest
  observed 1.82 on strict, with strict and flexible expectations taken from different runs). Four filter-model
  checks are made per evaluation, so the family-wise false-alarm rate is higher than for one check; the handling
  rule added in section 4.2 limits the cost of a 0.5B false alarm.
* Step (a3)'s 1.0-point gate (13 net items) is a paired comparison on identical prompts in separate fresh engines
  with matched pinned backend and evaluation settings. Native request sorting can change batch composition. No
  source measured pure batch-composition effects; the closest evidence is kernel-level numerics (2-3 items for
  1.5B, PR #63835) and an lm_head precision change (about 14 items for 0.5B, PR #48390). So 1.0 point is
  reasonable for 1.5B but may be tight for 0.5B: if (a3) fails for 0.5B only, inspect the discordant items (the
  exact McNemar test and the 2% differing-completion report) before concluding that the harness is wrong.

### 8.4 Still UNVERIFIED after verification

Qwen's instruct protocol; the provenance of the CI values 0.54 / 0.59; the lm-eval and vLLM versions behind PRs
#61126, #63835, #48390 and the Ascend docs; the cause of the server-path drift; MobileLLM-R1 and Qwen3 Table 20
decoding; lm-eval 0.4.13 + vLLM 0.31.0 on the RTX 5070 Ti; which ES eval script produced Table 1; Countdown start
rates under our prompt and target range; Gandhi et al.'s start value (figure only); the main Qwen2.5 blog images.

### 4.5 Answer-token engineering assay, specified November 17

All three original full generated-token trained-adapter checks failed the fixed minimum median
effect and retain their FAIL records. Full GSM8K accuracy agreement passed for the tested adapters,
with completion-text warnings. The prospective [answer-token assay](ANSWER_TOKEN_ASSAY.md) uses
all 500 fixed Task A prompts with deterministic gold expressions and freezes IDs and token masks before
GPU scoring. It keeps the 0.05-nat minimum effect, 10% discrepancy cap and 0.005-nat null budget.

This assay uses the same exact training merge, runtime LoRA and base weights on paired complete
continuations. Its scored population is the pooled arithmetic-answer tokens. Both the known
positive fixture and the trained adapter must pass, with half-scale and dropped paths failing
specifically on discrepancy against each fixed powered full reference. Save all per-token arrays.

Independent review found this a valid new conditional probe. A passing result, reviewed together
with the existing fixture checks and full GSM8K comparison, can support an amended engineering
basis for pilot data collection. It cannot retroactively pass the original full-token checks.
Long reasoning, invalid outputs, decoded text and future adapter states remain outside this
probe's demonstrated coverage. Record the post-calibration amendment and limitations before
the scientific local freeze. Readiness remains unresolved until the actual assay and review finish.

### 4.6 Fresh-puzzle continuation confirmation, specified November 17

Section4.5's actual assay failed its trained half-scale control and retains FAIL. Its all-token
diagnostic is calibration only. The independently reviewed, prospectively dated
[FRESH_CONTINUATION_CONFIRMATION.md](FRESH_CONTINUATION_CONFIRMATION.md) specifies one fresh
held-out500-puzzle frame, all complete continuation tokens as primary, the same numerical
thresholds and positive/half/dropped/null requirements. It preserves every original failure.
A complete independently reconstructed PASS can support amended pilot engineering readiness
alongside existing full GSM8K/fixture evidence. This claim is conditional on the fixed response
frame and does not repair the answer-token weakness or establish decoding identity. Failure
leaves readiness unresolved and does not permit scientific training under that plan.

Recorded outcome: the fresh confirmation passed and independent AI reconstruction reproduced
all252 numerical cells. The dated readiness receipt accepts the narrowed engineering basis for
pilot collection. Trained whole-continuation effect0.356747nats, full discrepancy0.3632% and
half-scale discrepancy25.3687%; both dropped controls detected, zeroexact0. The descriptive
trained answer-only half control remains undetected at1.2598%. Every prior FAIL and text WARN
remains. This is an engineering-readiness amendment before the scientific local freeze.

The November 17 independent [filled-protocol critique](../reports/validation/final-filled-protocol-critique-20261117.json)
accepts the combined zero and powered fixture controls, actual trained-snapshot GSM8K accuracy
checks, and independently reconstructed fresh whole-continuation controls for collecting and
interpreting this pinned local main study. This prospective amendment supersedes the earlier
main stop under its stated scope. The three original generated-completion failures, failed
answer-token sensitivity check and GSM8K text warnings remain part of the evidence. The tested
continuation frame supplies limited adapter coverage. Decoding identity, answer-only sensitivity
and numerical equivalence for future trained adapters remain unverified. Main outcomes still
require frozen Countdown evaluation, the full pinned final-adapter GSM8K checks in RUNBOOK 7,
the blind AI audit, and the frozen integrity and analysis rules.
