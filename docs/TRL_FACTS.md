# TRL facts: the installed GRPO implementation (trl 1.16.0)

Status: research track `trl-api`, written 2026-10-27. Binding for library behaviour (SPEC.md header). Every claim
cites the **installed** source as `package/path.py:line`, relative to `.venv/Lib/site-packages/` on the laptop
(`.venv/lib/python3.12/site-packages/` on the GPU box). The wheels are pure Python, so the line numbers are the same
there. Versions: trl 1.16.0, transformers 5.17.0, peft 0.21.2, accelerate 1.15.0, torch 2.13.0+cpu, datasets 5.1.0,
Python 3.14.2. The GPU lock has the same trl/transformers/peft/accelerate pins. Short names:
* `grpo_trainer.py`, `grpo_config.py`, `base_config.py`, `base_trainer.py` and `utils.py` are in `trl/trainer/`.
* `vllm_generation.py` is `trl/generation/vllm_generation.py`; `kernels/...` and `data_utils.py` are under `trl/`.
* `trainer.py`, `training_args.py` and `modeling_utils.py` are in `transformers/`.
* `peft/...`, `accelerate/...` and `vllm/...` (the vLLM 0.31.0 GitHub tag) keep their package prefix.

A bare `:N` means the file named last in the same paragraph or table cell. In sections B-D and in code comments it
means `grpo_trainer.py`.

Evidence tags:
* **[V]** verified by running `scripts/trl_cpu_smoke.py` (64 checks) or `scripts/trl_loss_probe.py` (88 checks) on
  this laptop's CPU.
* **[S]** read in the installed source.
* **[W]** primary web source (GitHub tag, release notes or docs; URLs in "Sources").
* **UNVERIFIED**: could not be checked here (no GPU, no vLLM on the laptop).

## 0. Ten things that bite (summary)

1. **Defaults changed a lot between versions** (table in A.1). In 1.16.0: `beta=0.0`, `loss_type="dapo"`,
   `scale_rewards="group"`, `max_completion_length=512`, `use_bias_correction_kl=True`, `vllm_mode="colocate"`,
   `vllm_importance_sampling_correction=True` (mode `sequence_mask`, cap 3.0), `bf16=True`,
   `gradient_checkpointing=True`, `logging_steps=10`, `learning_rate=1e-6`. `max_prompt_length` **no longer exists**:
   passing it raises `TypeError`, and prompts are never truncated [V].
2. **`model_init_kwargs` without `dtype` loads float32**, even from a bf16 checkpoint (`trl/trainer/utils.py:1332`).
   `torch_dtype="bfloat16"` is silently ignored and also gives float32 [V]. Use `dtype`.
3. **On a CPU-only machine `GRPOConfig()` raises `ValueError`**, because `bf16` defaults to True, unless you pass
   `use_cpu=True` (`transformers/training_args.py:1744-1750`) [V]. Also pass `bf16=False` for fp32 CPU runs.
4. **Reward-function names:** a `functools.partial` is logged under the *wrapped* function's `__name__`, and setting
   `.__name__` on the partial is ignored (`trl/trainer/utils.py:236-244`). Two functions that share a name share one
   metric key, and their values are silently averaged [V]. Use nested `def`s with an explicit `__name__`.
5. **`trainer_state.global_step` inside a reward function is one less than the `step` under which TRL logs that
   batch** [V]. Join `samples.jsonl` and `train_log.jsonl` on `global_step + 1`.
6. **With vLLM colocate and a bf16 base model, every weight sync changes the frozen base.** TRL merges the LoRA into
   the base weights in place, pushes them, and unmerges them, and bf16 rounding does not cancel. Measured on TRL's own
   sync path over 300 syncs: the base drifts by **10-38 % of the norm of the learned LoRA delta** (bf16), against
   1.6e-6 to 7e-6 with an fp32 base [V]. This is an open upstream issue [W]. See F.3.
7. **vLLM colocate re-seeds the trainer's global RNGs to 0** at engine start: python, numpy, torch and CUDA, whatever
   `args.seed` is. Per-request sampling seeds are then drawn from numpy's global RNG [W, source of vLLM 0.31.0;
   runtime UNVERIFIED]. Call `set_seed(run_seed)` after building the trainer. **Never put `seed` in
   `generation_kwargs`**: in colocate mode TRL sends the G copies of a prompt as G separate requests, so identical
   seeds give G identical completions and zero advantage [W].
8. **Validation is lazy.** `loss_type`, `scale_rewards`, `importance_sampling_level`, `multi_objective_aggregation` and
   `vllm_importance_sampling_mode` are not checked by `GRPOConfig`. A typo surfaces only after the first generation
   [V for loss_type]. Validate them in `config.py`.
9. **In our configuration the PPO clip is inert.** With `steps_per_generation == gradient_accumulation_steps` and
   `num_iterations=1` the ratio is exactly 1 (HF path) or about 1 (vLLM path), so `epsilon` and `epsilon_high` never
   bind and `clip_ratio/*` stays about 0. The update is a token-level policy gradient with the per-`loss_type`
   normalizer (C.2).
10. **`scale_rewards="batch"` breaks `frac_reward_zero_std`**: it becomes a 0/1 flag of the whole batch's std, not the
    fraction of zero-variance groups [V]. The SPEC's informative-group fraction `1 - frac_reward_zero_std` is valid
    only with `scale_rewards` set to `group` or `none` and `multi_objective_aggregation="sum_then_normalize"`.

## A. GRPOConfig (trl/trainer/grpo_config.py, base class trl/trainer/base_config.py)

`GRPOConfig(_BaseConfig)` and `_BaseConfig(TrainingArguments)` (`grpo_config.py:22-23`, `base_config.py:20-21`).
`scripts/trl_cpu_smoke.py --checks config` asserts every default below [V].

### A.1 Defaults that differ from older TRL (all [W] except the 1.16.0 column, which is [V])

| field | v0.14.0 | v0.19.0 | v0.23.0 | v0.29.1 | v1.0.0 | v1.9.0 | **1.16.0** |
|---|---|---|---|---|---|---|---|
| `beta` | 0.04 | 0.0 | 0.0 | 0.0 | 0.0 | - | **0.0** |
| `loss_type` | absent | "bnpo" | "dapo" | "dapo" | "dapo" | - | **"dapo"** |
| `scale_rewards` | absent | True | "group" | "group" | "group" | - | **"group"** |
| `max_prompt_length` | 512 | 512 | 512 | absent | absent | - | **absent** |
| `max_completion_length` | 256 | 256 | 256 | 256 | 256 | 256 | **512** |
| `temperature` | 0.9 | 1.0 | 1.0 | 1.0 | 1.0 | - | **1.0** |
| `top_k` | absent | None | None | 0 | 0 | - | **0** |
| `vllm_mode` | absent | "server" | "server" | "server" | "colocate" | - | **"colocate"** |
| `vllm_gpu_memory_utilization` | 0.9 | 0.3 | 0.3 | 0.3 | 0.3 | - | **0.3** |
| `vllm_importance_sampling_correction` | absent | absent | True (cap 2.0) | True | True | - | **True** |
| `vllm_importance_sampling_mode` | absent | absent | absent | "sequence_mask" (cap 3.0) | "sequence_mask" | - | **"sequence_mask"** (clip_max 3.0) |
| `use_bias_correction_kl` | absent | absent | absent | False | False | False | **True** |
| `gradient_checkpointing` | (TrainingArguments: False) | absent (False) | True | - | - | - | **True** |

Changelog anchors [W]: `max_prompt_length` was deprecated in v0.26.0 (default None, "filter your dataset") and is
absent from v0.28.0. `vllm_mode` became "colocate" in v1.0.0 (PR #5255). v1.10.0 raised `max_completion_length` from
256 to 512 (#6264), set `use_bias_correction_kl=True` (#6503), and fixed the dapo/cispo/vespo normalizer when
`steps_per_generation != gradient_accumulation_steps` (#6024). `vllm_importance_sampling_cap` was renamed
`vllm_importance_sampling_clip_max` in 1.6.0 (deprecation note at `grpo_config.py:398-405`). "-" means that tag was
not checked for that field.

### A.2 Field reference (1.16.0)

| field | default | notes (cite) |
|---|---|---|
| `num_generations` | 8 | G. Must be >= 2 (`grpo_config.py:1137-1141`). `generation_batch_size % num_generations == 0` (`:1131-1135`). |
| `per_device_train_batch_size` | 8 | Micro-batch, counted in **completions** (not prompts). |
| `gradient_accumulation_steps` | 1 | GA. |
| `steps_per_generation` | None, which becomes GA | `:1098-1100`. Mutually exclusive with `generation_batch_size` (`:1113-1116`). |
| `generation_batch_size` | None, which becomes `per_device * world_size * steps_per_generation` | `:1096-1112`. Completions generated per generation round (all processes). |
| `max_prompt_length` | **does not exist** | `TypeError` [V]. TRL never truncates prompts. Countdown prompts are 110-114 tokens (3 numbers) or 114-118 tokens (4 numbers) with the Qwen2.5 template [V, measured]. |
| `max_completion_length` | 512 | HF `max_new_tokens` / vLLM `max_tokens` (`grpo_trainer.py:1156`, `vllm_generation.py:669`). Also the `dr_grpo` constant. |
| `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty` | 1.0, 1.0, 0, None, 1.0 | `grpo_config.py:532-580`. They override the model's `generation_config.json` (Qwen2.5 ships 0.7 / 0.8 / 20 / 1.1): HF path `grpo_trainer.py:1155-1175` [V], vLLM path explicit `SamplingParams` (`vllm_generation.py:662-683`). The trainer's log-probs model **only the temperature** (C.6), so keep the other four neutral. |
| `generation_kwargs` | None | Merged last, so it overrides everything (HF `grpo_trainer.py:1171-1172`, vLLM `vllm_generation.py:672`). **No `seed`** with vLLM (gotcha 7). |
| `chat_template_kwargs` | None | Forwarded to `apply_chat_template` (`grpo_trainer.py:1745`). |
| `loss_type` | "dapo" | Allowed: grpo, dr_grpo, dapo, bnpo, cispo, sapo, luspo, vespo (`grpo_trainer.py:3109-3184`). Not validated by the config [V]. |
| `scale_rewards` | "group" | "group" (= True), "batch", "none" (= False). Mapping at `grpo_config.py:1078`. Other strings fail at the first scoring (`grpo_trainer.py:2780-2783`). |
| `beta` | 0.0 | 0 means no reference model and no `kl` metric (`grpo_trainer.py:983-986`). |
| `epsilon` / `epsilon_high` | 0.2 / None (None becomes `epsilon`) | `grpo_trainer.py:945-946`. **cispo uses `epsilon_high` as an absolute ratio cap** (`:3110`), so its default is 0.2 and not 1.2. The docstring recommends 5.0 for cispo. |
| `delta` | None | Two-sided clip, an upper cap on the unclipped ratio (`grpo_trainer.py:3115-3116`). |
| `importance_sampling_level` | "token" | "token" or "sequence" (GSPO, a masked mean of the log-ratios). Checked in `_compute_loss` (`grpo_trainer.py:3084-3093`). |
| `num_iterations` | 1 | mu. Generations are reused `num_iterations` times (`grpo_trainer.py:1538-1546`). |
| `mask_truncated_completions` | False | See C.5. |
| `reward_weights` | None (all 1.0) | Length must equal the number of functions (`grpo_trainer.py:568-576`). 0 is allowed. |
| `multi_objective_aggregation` | "sum_then_normalize" | or "normalize_then_sum" (C.1). |
| `top_entropy_quantile` | 1.0 | 1.0 keeps all tokens. |
| `entropy_coef`, `use_adaptive_entropy` | 0.0, False | The entropy bonus is off. |
| `off_policy_mask_threshold` | None | OPSM off (C.6). |
| `use_bias_correction_kl` | True | Multiplies the KL by the (differentiable) ratio (C.3). |
| `use_vllm` | False | |
| `vllm_mode` | "colocate" | "colocate" or "server". |
| `vllm_gpu_memory_utilization` | 0.3 | Colocate only. Passed to `LLM(gpu_memory_utilization=)` (`vllm_generation.py:350`). |
| `vllm_enable_sleep_mode` | False | Level-2 sleep (F.2). |
| `vllm_max_model_length` | None (vLLM infers it: 32768 for Qwen2.5) | `LLM(max_model_len=)` (`vllm_generation.py:351`). **Set it to about 1024** (prompt <= 118 + 512). |
| `vllm_tensor_parallel_size` | 1 | |
| `vllm_model_impl` | "vllm" | |
| `vllm_importance_sampling_correction` | True | Mode, clip_max and clip_min below (C.6). |
| `vllm_importance_sampling_mode` | "sequence_mask" | The docstring at `grpo_config.py:331` calls `token_truncate` the "(default)", but the field default is `sequence_mask` (`:934-946`) [V]. |
| `vllm_importance_sampling_clip_max` / `_clip_min` | 3.0 / None | `*_truncate` needs at least one bound (`grpo_config.py:1162-1171`). |
| `use_liger_kernel` | False | Deprecated for GRPO (FutureWarning). `fused_linear_cross_entropy` is rejected (`grpo_trainer.py:1051-1064`). |
| `log_completions` | False | True writes `output_dir/completions/completions_{step:05d}.parquet` at each log (`grpo_trainer.py:3323-3357`). |
| `shuffle_dataset` | True | False gives dataset order (E). |
| `remove_unused_columns` | False | **Keep False.** True keeps only prompt/image(s) (`grpo_trainer.py:1243-1249`), and then reward functions lose `numbers`/`target`. |
| `seed` / `data_seed` | 42 / None | Only `seed` matters for the GRPO train sampler (E). |
| `report_to` | "none", stored as `[]` | transformers 5 default (`training_args.py:1041`, `:1566-1567`). |
| `logging_steps` | 10 | TRL override (`base_config.py:55-61`). 1 works [V]. |
| `save_strategy` / `save_steps` / `save_total_limit` / `save_only_model` | "steps" / 500 / None / False | `save_only_model=True` drops optimizer, scheduler and RNG, so no exact resume (`trainer.py:3250-3255`). |
| `bf16` | None, which becomes `not fp16`, i.e. True | `base_config.py:68-75`, `:107-108`. Mixed precision (autocast). Weight dtype comes from `model_init_kwargs`. |
| `gradient_checkpointing` | True (TRL override) | `base_config.py:62-67`. transformers 5 uses `{"use_reentrant": False}` when `gradient_checkpointing_kwargs` is None (`modeling_utils.py:3131-3132`). TRL adds `enable_input_require_grads()` for PEFT (`grpo_trainer.py:527-530`). |
| `model_init_kwargs` | None | Only used when `model` is a string (`grpo_trainer.py:334-355`). Without `dtype` it loads **float32** (`utils.py:1332-1341`). `device_map` is None on CPU and "auto" otherwise (`utils.py:1350-1351`). Use `dtype`, never `torch_dtype` [V]. |
| `learning_rate` | 1e-6 | TRL override (`grpo_config.py:423-426`). |
| `optim`, `lr_scheduler_type`, `warmup_steps`, `weight_decay`, `max_grad_norm` | adamw_torch_fused, linear, 0, 0.0, 1.0 | [V]. transformers 5.17 has **no `warmup_ratio`**: `warmup_steps < 1` is read as a ratio (`training_args.py:2122-2129`). There is also no `save_safetensors`. |
| `auto_find_batch_size` | False | True is rejected (`grpo_config.py:1089-1094`). |
| `pad_to_multiple_of` | "auto", which becomes None off Neuron | `grpo_config.py:1050-1057`. |
| `cast_lm_head_to_fp32`, `disable_dropout` | False, False | LoRA dropout is a PEFT setting, not affected. |

### A.3 Batch geometry for SPEC section 7 (`prompts_per_step=16`, `num_generations=8`, `micro_batch_size=8`)

`per_device_train_batch_size=8`, `gradient_accumulation_steps=16`, `steps_per_generation` left None (so 16) gives
`generation_batch_size=128` = 16 prompts x 8 completions, generated once per optimizer step [V,
`--checks config`]. Every optimizer step uses one fresh generation batch, split into 16 shuffled micro-batches of 8
completions each (`grpo_trainer.py:1537-1546`; the shuffle is `utils.py:1092-1121`, using the *global* torch RNG).

### A.4 Suggested explicit GRPOConfig for the single-GPU LoRA run (not run on the GPU)

Every algorithm-relevant field set explicitly, as SPEC section 7 demands:

```python
GRPOConfig(
    output_dir=str(run_dir / "checkpoints"), seed=run_seed, max_steps=300,
    per_device_train_batch_size=8, gradient_accumulation_steps=16, num_generations=8, num_iterations=1,
    shuffle_dataset=False,                # feed exactly 300*16 rows already in run-seed order (E)
    max_completion_length=512, temperature=1.0, top_p=1.0, top_k=0, min_p=None, repetition_penalty=1.0,
    generation_kwargs=None, chat_template_kwargs=None,
    loss_type="dapo", scale_rewards="group", multi_objective_aggregation="sum_then_normalize",
    beta=0.0, use_bias_correction_kl=True, epsilon=0.2, epsilon_high=0.2, delta=None,
    importance_sampling_level="token", mask_truncated_completions=False, top_entropy_quantile=1.0,
    entropy_coef=0.0, off_policy_mask_threshold=None, reward_weights=[1.0] + [0.0] * n_metric_funcs,
    learning_rate=1e-4, lr_scheduler_type="constant_with_warmup", warmup_steps=10, weight_decay=0.0,
    max_grad_norm=1.0, optim="adamw_torch_fused",
    bf16=True, gradient_checkpointing=True,
    model_init_kwargs={"dtype": "float32", "attn_implementation": "sdpa"},   # or bf16 + a drift fix (F.3)
    use_vllm=True, vllm_mode="colocate", vllm_gpu_memory_utilization=0.30, vllm_max_model_length=1024,
    vllm_enable_sleep_mode=False, vllm_tensor_parallel_size=1,
    vllm_importance_sampling_correction=True, vllm_importance_sampling_mode="sequence_mask",
    vllm_importance_sampling_clip_max=3.0, vllm_importance_sampling_clip_min=None,
    logging_steps=1, report_to="none", log_completions=False,
    save_strategy="steps", save_steps=25, save_total_limit=2, save_only_model=False,
    remove_unused_columns=False, dataloader_num_workers=0,
)
```

## B. Reward functions

### B.1 Call site and keyword arguments [S + V]

`GRPOTrainer._calculate_rewards` (`grpo_trainer.py:1578-1682`) calls each custom function once per **generation
batch** per process. That is once per optimizer step in our geometry, with all 128 completions, inside the first
micro-step's `training_step` [V: one call per step]:

```python
reward_func(prompts=prompts, completions=completions, completion_ids=completion_ids_list, **reward_kwargs)  # :1626-1628
```

`reward_kwargs` (`:1583-1598`):
* **every dataset column except `prompt`, `completion`, `completion_ids`**, as lists aligned with the completions
  (each prompt row is repeated G times). A column named `completion` or `completion_ids` is silently dropped (`:1584`).
  A column named `prompts`, `completions`, `trainer_state`, `log_extra`, `log_metric` or `environments` collides with a
  TRL argument and must be avoided.
* `trainer_state`: the live `transformers.TrainerState`. **Its `global_step` is the number of completed optimizer
  steps**, so it is 0 while the batch that TRL logs as step 1 is scored [V].
* `log_extra(column, values)`: extra columns for the completions table (`:1553-1563`). That table exists only with
  `log_completions=True`.
* `log_metric(name, value)`: a scalar that is averaged over calls and processes and logged under `name` at the next log
  (`:1565-1576`, `:2847-2855`) [V: `probe/custom_metric`].
* `environments`: only with `environment_factory`.

Exact kwargs observed in the smoke run [V]: `completion_ids, completions, log_extra, log_metric, numbers, prompts,
target, trainer_state, uid`. Types: `numbers` is a `list` of `list[int]`, `target` a `list[int]`, `completion_ids` a
`list[list[int]]` (unpadded, **ending with the EOS token when generation stopped**), `prompts` the dataset's
`prompt` values. Use `**kwargs` for forward compatibility.

### B.2 What `completions` is [V, `--checks decode`]

* **Conversational dataset** (`prompt` = list of `{"role", "content"}` messages, detected by `data_utils.py:126-164`):
  TRL renders the prompt with `apply_chat_template(..., add_generation_prompt=True, **chat_template_kwargs)`
  (`grpo_trainer.py:1737-1746`). Each completion is
  `[{"role": "assistant", "content": tokenizer.batch_decode(ids, skip_special_tokens=True)}]` (`:2243-2245`), because
  the Qwen2.5 tokenizer has neither `response_template` nor `response_schema` under transformers 5.17 [V: both None].
  The `parse_response` branch (`:2229-2242`) is taken only when one of them is set, which TRL does itself only when
  `tools` are given (`:762-773`). The content is the **exact generated text, `<think>...</think>` included**;
  `<|im_end|>` is stripped from the text but kept in `completion_ids` [V]. This answers the open item in
  SPEC_CLARIFICATIONS ("[MSG]" / trainer smoke assertion). If the dataset has no system message, the Qwen2.5 template
  injects "You are Qwen, created by Alibaba Cloud. You are a helpful assistant." [V].
* **Plain-text dataset** (`prompt` is a str): the prompt is tokenized as-is, with no chat template
  (`grpo_trainer.py:1757-1760`), and each completion is a `str` (`:2246-2247`) [V].

### B.3 Return values, None/NaN, weights, logging [S + V]

* Return one value per completion. A wrong length raises `ValueError` (`:1631-1636`, new in v1.10.0 [W]).
  **Exceptions raised inside a reward function are not caught**, so they stop training.
* `None` becomes NaN (`:1630`). A returned `float("nan")` is treated the same way.
* Aggregation (`:2761-2764`): `reward = nansum_k(w_k * r_k)`. A completion where **every** function returned
  None/NaN is *unscorable*: its reward is NaN, it is excluded from its group's mean/std, and its advantage is forced to
  0 (`:2756-2759`, `:2810`, warning at `:1664-1677`) [V]. **Caveat** [V]: if only the weighted function returns None
  while a zero-weight metric function returns a number, the row is *not* unscorable. `nansum` makes its reward 0 and it
  competes in its group. SPEC's `v_run` never returns None, so keep it that way.
* **Weight 0 is allowed** and changes nothing in the advantages [V]. The function is **still logged** as
  `rewards/<name>/mean` and `rewards/<name>/std` (unweighted nanmean/nanstd over the gathered batch, `:2820-2825`) [V:
  `rewards/zero_probe/mean == 1.0`]. A function that returns None for every sample is logged as `None` (NaN is
  filtered in `GRPOTrainer.log`, `:3307-3312`) [V].
* `reward` / `reward_std` = nanmean / nanstd of the weighted sum (`:2826-2829`) [V: `reward == rewards/<train>/mean`
  with weights [1, 0, ...]].
* Names: `get_callable_name` (`utils.py:236-244`) unwraps `functools.partial` to the wrapped function and otherwise
  uses `__name__`, or the class name for callable instances. Model reward functions use the last component of
  `config._name_or_path` (`grpo_trainer.py:561-564`). Duplicates are **not** rejected [V: two partials of one function
  are logged once, with the average of their values].
* Async: `async def` functions, async partials and async `__call__` (`utils.py:247-258`) run **concurrently** via
  `asyncio.gather` on a daemon event-loop thread after all sync functions, which run sequentially in list order
  (`grpo_trainer.py:749-758`, `:1600-1662`) [V].
* Rewards are gathered across processes before normalisation (`:1679-1681`).

## C. Algorithm (quoted from `grpo_trainer.py`; formulas checked against TRL by `trl_loss_probe.py`, test 7) [S + V]

Notation: per micro-batch, `B` completions, `T` padded completion length, `M[i,t]` the loss mask
(`completion_mask * tool_mask`, after truncation masking), `A[i]` the advantage, `lp` the current policy log-probs,
`old` the log-probs at generation time, `ref` the reference log-probs, `GA` = `current_gradient_accumulation_steps`
(the number of micro-batches in this optimizer step, `trainer.py:1813`), `spg` = `steps_per_generation`, `P` the
number of processes.

### C.1 Advantages (`:2754-2818`)

`sum_then_normalize` (default), with `r` the weighted sum, groups = consecutive blocks of G in the gathered batch:

```python
rewards = (rewards_per_func * reward_weights).nansum(dim=1); rewards[unscorable] = nan    # :2763-2764
mean_g  = nanmean(rewards.view(-1, G), dim=1).repeat_interleave(G)                         # :2765-2766
std     = nanstd(rewards.view(-1, G), dim=1).repeat_interleave(G)   # "group" and "none"     :2767-2773
std     = nanstd(rewards).expand_as(rewards)                        # "batch" (global batch) :2774-2779
A = rewards - mean_g                                                                       # :2785
if scale_rewards != "none": A = A / (std + 1e-4)                                           # :2786-2787
is_std_zero = isclose(std, 0)  -> frac_reward_zero_std = mean(is_std_zero)                 # :2788, :2830
A = nan_to_num(A, nan=0.0)                                                                 # :2810
```

* `nanstd` is the **Bessel-corrected (n-1)** std ignoring NaNs (`utils.py:1020-1054`). With a single valid value it is
  NaN, which yields advantage 0.
* **The epsilon is 1e-4, added to the std** (not inside the sqrt). Zero-variance groups give A = 0 exactly.
* `"batch"`: the group mean is still per group, and only the std is global.
* `normalize_then_sum` (`:2790-2800`): per function `(r_k - mean_g) / (std_g + 1e-4)`, a weighted nansum, then a
  batch-level `(x - mean) / (std + 1e-4)`. `scale_rewards` is **ignored** in this mode [V].
* Each process keeps its slice of the global advantages (`:2812-2818`).

### C.2 Per-token surrogate, clipping, importance-sampling level (`:3020-3147`)

```python
old = lp.detach() if inputs.get("old_per_token_logps") is None else inputs["old_per_token_logps"]  # :3065-3066
log_ratio = lp - old                                                                 # :3083
log_w = log_ratio                       # "token"                                    # :3084-3085
log_w = (log_ratio*M).sum(-1)/M.sum(-1).clamp(min=1)  -> (B,1)   # "sequence" (GSPO) # :3086-3088
coef_1 = exp(log_w)                                                                  # :3095
# grpo / bnpo / dr_grpo / dapo / luspo:
coef_2 = clamp(coef_1, 1 - epsilon, 1 + epsilon_high)                                # :3113
if delta is not None: coef_1 = clamp(coef_1, max=delta)                              # :3115-3116
L = -min(coef_1 * A, coef_2 * A)                                                     # :3118-3120
# cispo:  L = -clamp(coef_1, max=epsilon_high).detach() * A * lp                     # :3109-3111
# sapo:   tau = tau_pos if A > 0 else tau_neg;  L = -(sigmoid(tau*(coef_1-1)) * 4/tau) * A   # :3121-3124
# vespo:  L = -phi * A * lp, phi = gamma weight of the summed log-ratio, no grad     # :3125-3136, :2970-3018
L = L * off_policy_mask   (if off_policy_mask_threshold)                             # :3140-3141
L = L * entropy_mask      (if top_entropy_quantile < 1)                              # :3143-3144
L = L * importance_sampling_ratio   (if use_vllm and IS correction and not vespo)    # :3146-3147
L = L + beta * kl         (if beta != 0)                                             # :3149-3150
```

**On-policy note.** `old_per_token_logps` exists only if `GA % (spg * num_iterations) != 0`, or if vLLM with IS
correction is used (`:2642-2657`). In our geometry (`spg == GA`, `num_iterations=1`, HF path) `old = lp.detach()`, so
`coef_1 == 1` in value, clipping never binds, and the gradient per token is `-A * dlp` times the normalizer. With vLLM,
`old` is recomputed by the same weights before any update, so `coef_1` is about 1 as well.

### C.3 KL estimator and where beta enters (`:3097-3105`, `:3149-3150`)

```python
per_token_kl = exp(ref - lp) - (ref - lp) - 1      # k3 estimator of KL(pi_theta || pi_ref), >= 0
if use_bias_correction_kl: per_token_kl = per_token_kl * coef_1   # default True since v1.10.0
L = L + beta * per_token_kl                         # after the IS / entropy / OPSM multiplications
```

* `coef_1` is **not detached**. Even on-policy (value 1) it adds `kl * dlp` to the gradient: d/dlp equals
  `(1 - exp(ref - lp)) + kl` instead of `(1 - exp(ref - lp))` [V, probe 5b]. With `"sequence"` level the (B,1) weight
  is broadcast.
* The KL is **not** multiplied by the vLLM IS ratio, the entropy mask or the OPSM mask. It is aggregated with the same
  normalizer as the policy term.
* `ref`: with LoRA, the same model with adapters disabled (`use_adapter(model, None)`, `:2722-2737`;
  `utils.py:1414-1451`), computed once per generation batch under `no_grad` (`:2709-2739`). No second model is loaded.
  Without PEFT a reference model is created (`:991-1003`). With a pre-built `PeftModel` and `beta != 0`, TRL copies
  the adapter into a frozen "ref" adapter (`:478-506`).
* The logged `kl` is the masked token mean of `per_token_kl` (after the bias-correction factor) (`:3267-3268`). It is
  exactly 0.0 at step 1 for a fresh LoRA, because B = 0 [V].

### C.4 Aggregation and normalizer for each `loss_type` (`:3152-3184`)

`GA_t` = GA in train mode and 1 in eval. `N_gen = num_items_in_batch` = **the number of mask-1 completion tokens in
the whole generation batch, summed over processes** (`:2497-2498`). This is not the micro-batch.

| loss_type | loss returned per micro-batch | length/normalisation property |
|---|---|---|
| `grpo` | `mean_i( sum_t L*M / max(sum_t M, 1) ) / GA_t` | per-sequence token mean, then mean over sequences: short completions weigh more per token (length bias) |
| `sapo` | same as `grpo` | same as `grpo` |
| `bnpo` | `sum L*M / max(sum M, 1) / GA_t` | token mean over the **local micro-batch** only |
| `dr_grpo` | `sum L*M / (B * max_completion_length) / GA_t` | constant normalizer (`B` = micro-batch rows) |
| `dapo` (default) | `sum L*M / ( max(N_gen, 1)/P * GA/spg )` in train, `sum L*M / (max(N_gen,1)/P)` in eval | token mean over the **whole generation batch**. With `spg == GA` the normalizer is `N_gen/P` |
| `cispo` | same normalizer as `dapo` | |
| `vespo` | same normalizer as `dapo` | |
| `luspo` | `mean_i( sum_t L*M ) / GA_t` | per-sequence token **sum** (longer sequences weigh more) |

* transformers does **not** divide again. `GRPOTrainer.loss_is_scaled_for_ga = True` (`:285`). With transformers
  < 5.19, `_BaseTrainer.__init__` sets `model_accepts_loss_kwargs=False` and a non-None `compute_loss_func`
  (`base_trainer.py:75-79`), which disables `loss / current_gradient_accumulation_steps` in
  `Trainer.training_step` (`trainer.py:2034-2037`) [V, probe 4b]. The `num_items_in_batch` argument passed by
  transformers is None for GRPO batches (`trainer.py:2234-2247`: the batch has no "labels") and is ignored by
  `compute_loss` (`grpo_trainer.py:2938-2942`).
* Worked example for A.3 (one process, `spg == GA = 16`): dapo gives per step
  `sum over all 128 completions and tokens of L*M / N_gen`, the exact token mean over the step. grpo gives
  `(1/128) * sum_i mean_t(L_i)`. dr_grpo gives `sum L*M / (128 * 512)`. bnpo averages 16 micro-batch token means.
* Optional terms: the entropy bonus subtracts `coef * sum(H*M_eff)/max(sum M_eff, 1) / GA_t` (`:3186-3211`). MoE
  aux loss (`:3247-3251`).
* `L` is masked by `M` in every branch, so an all-masked micro-batch gives loss 0 and gradient 0 for every type [V].
* Log-prob inputs: TRL patches the model with a fused LM head (`grpo_trainer.py:1066-1077`, `utils.py:1548-1698`).
  `lp[t] = log_softmax(logits / temperature)[label]` with fp32 accumulation (`kernels/chunked_logprob.py:332-337`,
  `:378-380`). It is 0 at masked positions (`utils.py:1655-1660`). Equal to an independent
  `log_softmax(logits/T)` to 1e-5, and entropies likewise to 1e-4 [V, probe 1]. On CUDA the Triton kernel is used
  (`chunked_logprob.py:48-49`); the laptop uses the torch fallback.

### C.5 Truncated completions (`:2487-2495`)

Default `mask_truncated_completions=False`: truncated completions are trained on like any other. With True, a
completion whose **last token is not in `eos_token_ids` or the pad id** gets its whole `completion_mask` zeroed, which
removes it from the loss, from `num_items_in_batch`, and from the forward attention mask. Its reward still enters the
group mean/std and it keeps its advantage [V]. `eos_token_ids` = the model's `generation_config.eos_token_id` plus the
tokenizer's eos (`:408-416`); for Qwen2.5 that is [151645 `<|im_end|>`, 151643 `<|endoftext|>`], and pad = 151643 [V].
HF path: the completion is cut after the first EOS, EOS included (`:1880-1888`) [V, `--checks eos`].
`completions/clipped_ratio` uses the same truncation test (`:2300-2304`) [V].

### C.6 vLLM-vs-trainer log-prob mismatch (`:2659-2707`, `:2860-2896`)

With `use_vllm=True` and `vllm_importance_sampling_correction=True` (default), TRL computes `old` with the training
model (an extra no-grad forward pass per generation batch) and compares it with vLLM's sampled-token log-probs. vLLM is
started with `logprobs_mode="processed_logprobs"` (`vllm_generation.py:361`) and `logprobs=0`, i.e. sampled token
only (`grpo_trainer.py:1137`):

```python
d = nan_to_num((old - sampling_logps) * M, nan=0)                    # :2661-2665
rho = exp(d)                      # token modes, (B,T)               # :2672-2674
rho = exp(d.sum(-1, keepdim=True))# sequence modes, (B,1): a SUM of log-ratios, i.e. a product of token ratios
*_truncate: rho = clamp(rho, clip_min, clip_max)                     # :2680-2685
*_mask:     rho[(rho < clip_min) | (rho > clip_max)] = 0             # :2686-2703 (None bound = no bound)
L = L * rho   (policy term only; vespo instead folds log(rho) into phi)   # :3146-3147
```

Default `sequence_mask`, `clip_max=3.0`, `clip_min=None`: a sequence whose product of `pi_train/pi_vllm` exceeds 3 is
dropped (weight 0). Every other sequence is weighted by its ratio, with **no lower bound**. Logged:
`sampling/sampling_logp_difference/{mean,max}` (`|old - vllm|` over masked tokens) and
`sampling/importance_sampling_ratio/{min,mean,max}` (after clipping/masking, over tokens or over sequences).
`off_policy_mask_threshold` (OPSM, off) would additionally drop negative-advantage sequences whose mean
`sampling - lp` exceeds the threshold (`:2944-2968`, `:3068-3081`). The trainer-side log-probs implement temperature
only, so `top_p < 1`, `top_k > 0`, `min_p` or `repetition_penalty != 1` make the sampling distribution differ from
the one the loss and the IS ratio assume.

## D. Logged metrics (exact keys) [S + V]

Emission: `GRPOTrainer` appends to `self._metrics[mode][key]` during generation and loss computation, and
`GRPOTrainer.log` averages each list (NaN dropped; all-NaN becomes `None`), merges them into the `logs` dict and calls
`Trainer.log` (`grpo_trainer.py:3302-3321`). `Trainer.log` adds `epoch` and calls
**`callback_handler.on_log(args, state, control, logs)`** (`trainer.py:4041-4051`). A `TrainerCallback.on_log`
therefore receives every key below, and the dict equals the `state.log_history` entry minus `"step"` [V].
**`logging_steps=1` works**: one entry per optimizer step [V]. Buffers are cleared after each log (`:3321`).

Logged at every step of our configuration (exact key set observed [V]):

| key | definition (cite) |
|---|---|
| `loss` | Sum of the micro-batch losses of the step (already GA-scaled; includes beta*KL), averaged over the steps since the last log (`trainer.py:1856`, `:2174-2180`) |
| `grad_norm` | Pre-clip global L2 norm of the trainable (LoRA) grads (`trainer.py:1861-1865`, `:2181-2182`) |
| `learning_rate` | LR used for this step (`trainer.py:1871-1872`) |
| `epoch` | Fractional epoch |
| `num_tokens` | Cumulative prompt+completion tokens over all completions, so prompts count G times (`grpo_trainer.py:2291-2293`) |
| `completions/mean_length`, `completions/min_length`, `completions/max_length` | Completion lengths in tokens (EOS included) over the generation batch (`:2295-2298`) |
| `completions/clipped_ratio` | Fraction whose last token is not EOS/pad (`:2300-2304`) |
| `completions/mean_terminated_length`, `completions/min_terminated_length`, `completions/max_terminated_length` | Over completions that are not truncated; 0 if none (`:2305-2310`) |
| `rewards/<name>/mean`, `rewards/<name>/std` | Per function, unweighted nanmean/nanstd (`:2820-2825`) |
| `reward`, `reward_std` | Weighted sum (`:2826-2829`) |
| `frac_reward_zero_std` | C.1 (`:2830`) |
| `entropy` | Masked token mean of the policy entropy at the sampling temperature (`:3270`) |
| `clip_ratio/low_mean`, `clip_ratio/high_mean`, `clip_ratio/region_mean`, `clip_ratio/low_min`, `clip_ratio/high_max` | grpo/bnpo/dr_grpo/dapo/luspo only (`:3272-3283`) |
| `step_time` | Seconds of the step's micro-steps, including generation and scoring (`:1510-1519`) |
| any `log_metric` name | e.g. `probe/custom_metric` (`:2847-2855`) |

Conditional: `kl` (beta != 0, `:3267-3268`); `cispo_clip_ratio` (`:3284-3286`); `vespo/phi_seq_mean` (`:3287-3288`);
`policy_loss` and `entropy_coef` (entropy bonus on, `:3213`, `:3244-3245`); `aux_loss` (MoE); the five
`sampling/...` keys (vLLM with IS correction, C.6); `tools/call_frequency` and `tools/failure_frequency` (tools);
`num_input_tokens_seen` (only if `include_num_input_tokens_seen` is set; default "no"); `eval_*` (evaluation). The
last event of `train()` carries `train_runtime`, `train_samples_per_second`, `train_steps_per_second`,
`total_flos`, `train_loss` and `epoch` [V].

Aggregation subtlety: generation-side metrics are appended once per generation batch. Loss-side metrics (`entropy`,
`clip_ratio/*`, `kl`) are appended once **per micro-batch** (GA times per step) and logged as the unweighted mean of
the micro-batch values.

## E. Data order and seeds [S + V]

* Sampler: `RepeatSampler(dataset, mini_repeat_count=G, batch_size=generation_batch_size//G,
  repeat_count=num_iterations*steps_per_generation, shuffle=shuffle_dataset, seed=args.seed)`
  (`grpo_trainer.py:1280-1316`). It has its **own `torch.Generator` seeded with `args.seed`** at construction
  (`utils.py:925-928`) and draws one `randperm` per epoch (`:933`). Incomplete chunks are dropped (`:943`), so the
  dataset length should be a multiple of the prompts per step. The dataloader batch is one generation batch
  (`grpo_trainer.py:1258-1278`). Repeated copies of a batch inside a generation block are ignored, because the
  buffered completions are used (`:1537-1546`).
* `data_seed` is **ignored**: accelerate swaps in its seedable sampler only for `RandomSampler`
  (`accelerate/data_loader.py:1196-1210`) and does not shard or re-seed in a single process [V: a different
  `data_seed` gives the same order].
* **Same `seed`, different reward functions: identical prompt sequence** [V], identical LoRA init [V], and identical
  step-1 completions on the HF path [V]. A different `seed` changes both the order and the init [V].
* `shuffle_dataset=False` gives dataset order regardless of seed [V]. For SPEC 8.2: feed exactly
  `steps * prompts_per_step` rows, already ordered by the run seed, with `shuffle_dataset=False`.
* LoRA init: `set_seed(args.seed)` (`grpo_trainer.py:333`) runs before `get_peft_model` (`:476`). `lora_A` is
  kaiming-uniform from the global torch RNG and `lora_B` is zero. Later seeding: `Trainer.__init__` calls
  `set_seed(seed)` again (`trainer.py:409`), then TRL calls `set_seed(seed, device_specific=True)`, i.e. seed +
  process index (`grpo_trainer.py:1103`). `Trainer.train()` does not reseed (only with `model_init`, `trainer.py:1442-1444`).
* Global-RNG consumers after init: the micro-batch shuffle (`utils.py:1110`, torch), HF sampling (torch), vLLM sampling
  (numpy, see F.4). Prompt order does not depend on them.
* With vLLM colocate the engine re-seeds everything to 0 at construction (gotcha 7, F.4). The trainer agent should call
  `transformers.set_seed(run_seed)` after `GRPOTrainer(...)` and before `train()`.

## F. PEFT + vLLM colocate [S; runtime UNVERIFIED except where marked]

### F.1 Engine and weight sync

* Engine (`vllm_generation.py:347-364`): `LLM(model=model.name_or_path, tensor_parallel_size, gpu_memory_utilization,
  max_model_len=vllm_max_model_length, max_num_seqs=per_device_bs * tp * steps_per_generation (=128),
  enable_sleep_mode, model_impl, distributed_executor_backend="external_launcher",
  seed=process_index // tp (=0), max_num_batched_tokens=4096, logprobs_mode="processed_logprobs", quantization,
  trust_remote_code)`. It sets no `dtype`, no `enable_lora` and no `enforce_eager`, so vLLM's defaults apply. For
  `dtype` that is presumably the checkpoint dtype, bf16 for Qwen2.5 (UNVERIFIED for 0.31.0). vLLM loads its **own copy
  of the base checkpoint** from `model.name_or_path`, i.e. from the Hub cache.
* `external_launcher` makes vLLM 0.31.0 set `VLLM_ENABLE_V1_MULTIPROCESSING=0` (`vllm/config/parallel.py`) [W], so the
  engine runs in the trainer process. That is what makes
  `llm.llm_engine.model_executor.driver_worker.model_runner.model.load_weights` reachable [W: `model_executor` exists
  only in-process (`vllm/v1/engine/llm_engine.py`), `driver_worker` is set by `UniProcExecutor`, and the default V2
  `GPUModelRunner` has `self.model`]. Runtime: UNVERIFIED.
* Sync, once per optimizer step, the first time `global_step` changes (`grpo_trainer.py:1767-1772`;
  `_last_loaded_step=-1` makes step 0 sync too, `:1140`). `sync_weights()` (`vllm_generation.py:481-517`) iterates
  `_iter_named_params()`. For a PEFT model (`:443-469`): `model.merge_adapter()` (in place), then yield every
  base parameter as `(name.removeprefix("base_model.model.").replace(".base_layer", ""), param.data)` skipping
  `lora_*`, then `model.unmerge_adapter()`. Each tensor goes to vLLM's `load_weights` (`:509-511`), and then
  `reset_prefix_cache()`. Verified by driving TRL's own generator on the tiny model [V, `--checks vllm_sync`]: the
  pushed names are exactly the base model's parameter names, the pushed tensor is `W + (alpha/r) B A`, and with tied
  embeddings (Qwen2.5 0.5B and 1.5B) `lm_head.weight` is not pushed separately.
* Constraints: no adapter on `lm_head` (raises, `grpo_trainer.py:836-843`); PEFT's `"all-linear"` already excludes
  the output layer (`peft/tuners/tuners_utils.py:2463-2469`). Since merged weights are pushed, **no vLLM LoRA rank
  limit applies during training**. vLLM's `max_lora_rank` matters only for the evals' adapter loading (SPEC 8.3
  asks for >= 64; vLLM 0.31.0's default not checked here).
  Adapter dtype: PEFT upcasts LoRA weights to fp32 by default (`peft/mapping_func.py:110`) [V: fp32]. Quantized (bnb)
  bases are pushed with `quantization="bitsandbytes"`; 8-bit is rejected (`vllm_generation.py:337-344`).

### F.2 GPU memory

* Sleep mode off (default, recommended by ENV_NOTES): vLLM keeps about `vllm_gpu_memory_utilization *
  total_memory` for the whole run (its bf16 weights, CUDA graphs and a KV cache sized to fill the budget). With
  `vllm_max_model_length=None` the engine is configured for the model's full 32768-token context. Whether vLLM
  0.31.0 refuses to start when the KV cache cannot hold one such sequence is UNVERIFIED; setting 1024 avoids the
  question.
* Sleep mode on: `sleep(level=2)` right after init and after every generation (`vllm_generation.py:365-368`,
  `:750-752`) discards weights and KV cache. `sync_weights()` wakes the weights (`:489-492`) and `generate()` wakes
  the KV cache (`:704-705`); if the weights are still asleep they are re-pushed (`:586-590`).
* Estimates (arithmetic, not measured): Qwen2.5-1.5B (28 layers, 2 KV heads, head_dim 128, tied 151936x1536
  embedding [W: config.json]) needs about 3.1 GB of bf16 weights, or 6.2 GB in fp32. Its KV cache costs
  2 * 28 * 2 * 128 * 2 B = 28 KiB per token. At 0.30 x 16 GB = 4.8 GB, after vLLM's own 3.1 GB weight copy, about
  1-1.5 GB is left for KV, i.e. about 35-55k tokens, while a generation batch needs up to 128 x 630 = 80k tokens.
  vLLM then runs fewer sequences concurrently. Correctness is unaffected, but throughput is lower. LoRA r=32
  all-linear on 1.5B is about 37M fp32 params (about 0.15 GB, plus 0.3 GB of Adam state). Qwen2.5-0.5B: about 1 GB of
  weights and 12 KiB per token of KV. **All of this must be measured by the GPU preflight.**

### F.3 The frozen base is modified by every sync with a bf16 base [V + W]

PEFT merges with `weight.data += delta` (`peft/tuners/lora/layer.py:1005-1008`) and unmerges with
`weight.data -= delta.to(orig_dtype)` (`:1021-1036`). In bf16 these two roundings do not cancel. Measured by driving
TRL's `VLLMGeneration._iter_named_params` on one 1536x1536 Linear (W ~ N(0, 0.02), r=32, alpha=64), with LoRA-B
random-walking over 300 syncs [V, `--checks vllm_sync`]:

| base dtype | final delta rms | base drift rms | drift / delta (norm) | entries changed |
|---|---|---|---|---|
| bf16 | 1.7e-4 | 6.4e-5 | **0.38** | 41 % |
| bf16 | 1.7e-3 | 1.6e-4 | **0.098** | 59 % |
| fp32 | 1.7e-4 | 1.2e-9 | 7.0e-6 | (fp32 rounding only) |
| fp32 | 1.7e-3 | 2.7e-9 | 1.6e-6 | (fp32 rounding only) |

The issue is open upstream: TRL #7423 (filed against 1.15.0.dev0, open, fix PR #7427 not merged), TRL #6688, and PEFT
PR #4062 `temporarily_merge_adapter` (open, not in peft 0.21.2) [W]. Consequences: the "frozen" base of a bf16 run
random-walks; the reference policy (beta > 0, adapters disabled) drifts with it; offline evals load the clean base
plus the adapter, which is not exactly the policy that was trained; and a resumed run reloads a clean base. Options
for the trainer agent:
(a) load the policy in fp32 (`model_init_kwargs={"dtype": "float32"}`, TRL's own default) and keep `bf16=True`
autocast. The drift becomes negligible, at the cost of about 3 GB more for 1.5B.
(b) override the sync so that it pushes `(W.float() + s*B@A).to(W.dtype)` out of place and never mutates `W`.
(c) snapshot and restore the targeted bf16 weights around each sync.
Whichever is chosen, add a test that the base weights are bit-identical after N syncs.

### F.4 vLLM sampling RNG [W: vLLM 0.31.0 source; runtime UNVERIFIED]

`Worker.init_device` and `compile_or_warm_up_model` call `set_random_seed(model_config.seed)`
(`vllm/v1/worker/gpu_worker.py`), which seeds python `random`, `np.random`, `torch` and every device
(`vllm/utils/torch_utils.py`). In-process (above) this re-seeds the trainer, which vLLM itself warns about in
`vllm/engine/arg_utils.py`. TRL passes `seed=0` on one GPU. The default V2 runner gives each request without an
explicit seed a seed drawn from `np.random.randint` (`vllm/v1/worker/gpu/sample/states.py`). Its Gumbel noise is a
hash of (request seed, position, vocab id) (`vllm/v1/worker/gpu/sample/gumbel.py`), so **equal explicit seeds on
equal prompts give equal tokens**. Colocate sends each of the G copies as its own request with `n=1`
(`vllm_generation.py:663`). Hence: never set `generation_kwargs={"seed": ...}`, and call `set_seed(run_seed)` after
building the trainer (E).

### F.5 Checkpoints and resume [V on the HF path]

* `save_steps` writes `checkpoint-N/` with `adapter_model.safetensors`, `adapter_config.json` (adapter only, no base
  weights), `optimizer.pt`, `scheduler.pt`, `rng_state.pth` (python, numpy, torch CPU and CUDA RNG,
  `trainer.py:3322-3335`), `trainer_state.json`, `training_args.bin`, the tokenizer files, `chat_template.jinja` and a
  `README.md` model card [V].
* `train(resume_from_checkpoint=...)` reloads the adapter (`trainer.py:1508`, `:3462-3469`), the optimizer and
  scheduler, and the trainer state. It skips the consumed dataloader batches; since the `RepeatSampler` is re-seeded
  identically, the skipped prefix is the same permutation. It then restores the RNG states right before the next step
  (`trainer.py:1776-1785`, `:1815-1818`). **Verified on CPU: resuming from `checkpoint-1` reproduces the step-2
  prompts, the step-2 completions and the final adapter weights bit for bit** [V].
* Not restored: TRL's `_buffered_inputs` are regenerated (`grpo_trainer.py:1539-1540`), which is exact only when the
  checkpoint falls on a generation boundary. That always holds with `spg == GA` and `num_iterations=1`. vLLM state is
  rebuilt, and weights are re-pushed at the first generation. With a bf16 base the uninterrupted run's drifted base is
  not reproduced (F.3), so a bit-exact resume of a vLLM run is UNVERIFIED and unlikely.

## G. CPU smoke test (`scripts/trl_cpu_smoke.py`) [V]

Run: `.venv/Scripts/python.exe scripts/trl_cpu_smoke.py --checks all --offline --output-dir <scratch> --report r.json`.
Result on this laptop (6 torch threads): **64/64 checks pass**. Wall time about 60 s: imports about 14 s, checks
about 45 s. One 2-step training run takes 0.2-0.3 s to build and 4-4.5 s to train. Exit code 2 if the tokenizer is
missing; `--offline` never downloads.

Recipe:
* Model: `Qwen2ForCausalLM` from the real Qwen2.5-0.5B `config.json` with `hidden_size=64`,
  `intermediate_size=128`, `num_hidden_layers=2`, `num_attention_heads=4`, `num_key_value_heads=2`,
  `max_window_layers=2`. Build it with `AutoConfig.for_model(model_type, **config_dict)`, because
  `from_pretrained(..., num_hidden_layers=2)` keeps the 24-entry `layer_types` and `save_pretrained` then refuses it.
  Random fp32 weights, vocabulary 151936 (9.7M embedding params). Copy the real `generation_config.json` so that both
  EOS ids stop generation. Point `config._name_or_path` at a local dir so PEFT's save never queries the Hub.
* Tokenizer: the six small files of Qwen/Qwen2.5-0.5B-Instruct (`tokenizer.json`, `tokenizer_config.json`,
  `vocab.json`, `merges.txt`, `config.json`, `generation_config.json`, about 11 MB) in `HF_HOME=.cache/hf`.
* GRPOConfig on CPU: `use_cpu=True, bf16=False, fp16=False, report_to="none", dataloader_num_workers=0`;
  `per_device_train_batch_size=4, gradient_accumulation_steps=2, num_generations=4` (generation batch 8 = 2 prompts
  x 4), `max_completion_length=16`, `logging_steps=1`, `max_steps=2`, LoRA r=8 all-linear,
  `gradient_checkpointing=True`.
* Rewards: a toy training reward (ASCII fraction: continuous, so groups have variance) plus zero-weight probes.

Gotchas found:
1. `GRPOConfig()` raises on a machine without a bf16 GPU unless `use_cpu=True` (A.2). Use `bf16=False` for fp32.
2. `generation_batch_size % num_generations` and `num_generations >= 2` are enforced at config time [V].
3. Pad: Qwen2.5's pad token `<|endoftext|>` (151643) is also an EOS id. TRL mirrors the tokenizer pad id onto the
   model config (`grpo_trainer.py:400-406`). The tokenizer's own `padding_side` ("right") is irrelevant, because TRL
   pads prompts left and completions right itself (`:2441-2462`).
4. Chat template: TRL applies it (A.2, B.2), so do not pre-render prompts to strings.
5. A random tiny model never emits EOS, so `completions/clipped_ratio` = 1. The `eos` check therefore biases the
   `<|im_end|>` logit with `generation_kwargs={"sequence_bias": [[[151645], 9.5]]}` to exercise both paths.
6. A digit-based toy reward is always 0 on a random model, so every group has zero variance and the gradient is 0.
   Use a continuous toy reward.
7. Set `HF_HUB_DISABLE_TELEMETRY=1`: `_BaseTrainer` sends a telemetry ping at init (`base_trainer.py:80-144`; it
   honours that variable and `HF_HUB_OFFLINE`).
8. In transformers 5.17 `tokenizer.apply_chat_template(..., tokenize=True)` returns a `BatchEncoding`, not a list
   (note for code outside TRL).

What the smoke test proves, each with its check name: defaults (A); kwargs, types, formats, names, None, async,
partials, weight 0, `log_metric`, `on_log`, the off-by-one step, checkpoint files (B, D, F.5); decoding (B.2); order
and seed (E); resume (F.5); `kl` with LoRA (C.3); EOS cutting and truncation metrics with
`mask_truncated_completions=True` (C.5); vLLM sync names and drift (F.1, F.3).

## H. Loss probe for the reference-loss test (`scripts/trl_loss_probe.py`) [V]

Import: `sys.path.insert(0, str(REPO_ROOT / "scripts")); import trl_loss_probe as P` (`scripts/` is not a package).
The probe builds real `GRPOTrainer`s on a tiny random Qwen2 (vocab 64, hidden 32, 2 layers, untied) with an in-memory
word-level tokenizer, so it needs no download and no internet. Trainers are cached per configuration. The saved tiny
model and every trainer's `output_dir` live in one `tempfile.TemporaryDirectory` per process (prefix
`trl_loss_probe_`). `P.close()` drops the cached trainers and deletes that directory; it is registered with `atexit`,
so a run leaves nothing in the temp directory.

* `P.trl_loss_from_logps(per_token_logps, completion_mask, advantages, **kw) -> LossProbeResult(loss, grad, ...)`:
  TRL's `_compute_loss` with the policy log-probs given as a leaf tensor. `grad` = d loss / d `per_token_logps`
  (plus `grad_entropies` when the entropy bonus is on).
* `P.trl_loss_from_model(prompt_ids, prompt_mask, completion_ids, completion_mask, advantages, **kw)`: the same with
  TRL computing the log-probs from the tiny model. `grad` = {parameter name: gradient}. Also returns the
  `per_token_logps` and `entropies` TRL used.
* `P.trl_advantages(rewards (N,) or (N,K), num_generations, completion_lengths=None, truncated=None, **cfg)`: TRL's
  `_generate_and_score_completions` with fixed completions. NaN means the function returned None. Returns
  `advantages`, `completion_mask`, `num_items_in_batch` and the logged metrics.
* `**kw`: probe keywords `old_per_token_logps`, `ref_per_token_logps`, `importance_sampling_ratio` (turns on TRL's
  vLLM-IS multiplication for the call), `sampling_per_token_logps`, `num_items_in_batch` (default
  `completion_mask.sum()`), `entropies`, `tool_mask`, `current_gradient_accumulation_steps` (default 1),
  `steps_per_generation` (default 1), `train_mode` (default True). Everything else is a GRPOConfig field: pass
  `loss_type`, `beta`, `epsilon`, `epsilon_high`, `delta`, `importance_sampling_level`, `max_completion_length`,
  `use_bias_correction_kl`, `scale_rewards`... explicitly.
* Results come back on CPU in float32. `RHP_TRL_PROBE_DEVICE=cuda` builds the trainers on the GPU, which exercises the
  Triton log-prob kernel: **UNVERIFIED** (never run here).

Input contract of `_compute_loss` (identical for all loss types; what each type reads):

| key | shape, dtype | required by |
|---|---|---|
| `prompt_ids`, `prompt_mask` | (B, P) int64, left padded | all (concatenated before the completion) |
| `completion_ids`, `completion_mask` | (B, T) int64, right padded; mask 1 on real tokens incl. EOS | all |
| `advantages` | (B,) float32 (or (B, T)) | all |
| `num_items_in_batch` | 0-dim int64: mask-1 tokens of the whole generation batch, all processes | dapo, cispo, vespo |
| `old_per_token_logps` | (B, T) float32, optional (absent = on-policy) | all (ratio) |
| `ref_per_token_logps` | (B, T) float32 | all, iff `beta != 0` |
| `importance_sampling_ratio` | (B, T) token modes or (B, 1) sequence modes, float32 | all except vespo, iff `use_vllm` and IS correction; vespo whenever present |
| `sampling_per_token_logps` | (B, T) float32 | only with `off_policy_mask_threshold` |
| `tool_mask` | (B, T) int64, optional | all (multiplies the mask) |

Run-time state read by `_compute_loss`: `self.current_gradient_accumulation_steps`, `self.args.steps_per_generation`,
`self.model.training` (train vs eval scaling), `self.use_vllm`, `self.accelerator.num_processes`.

Self-test (`python scripts/trl_loss_probe.py`): **88/88 pass in about 13 s** (about 18 s with imports). Coverage:
fused log-probs and entropies equal `log_softmax(logits/T)` at T = 1.0 and 0.7. Model mode and logps mode agree in
value, and the chain rule holds for the parameter gradients, for all 8 loss types x beta in {0, 0.04}. On-policy dapo
is checked by hand. The dapo normalizer (`num_items * GA / spg`), the GA division (train only) and the absence of a
second GA division by transformers are checked. All-masked batches give 0 for every type. KL value and gradient are
checked with and without bias correction. Unknown `loss_type` raises. **The C.2-C.4 formulas reproduce TRL's value
and gradient to 1e-6** in 35 scenarios: off-policy with clipping active, GA=2, spg=4, `num_items != local tokens`,
a zero-length row, A=0 rows, token and sequence IS level, vLLM IS ratios (B,T) and (B,1), delta, eval mode, and
non-default sapo/vespo parameters. Advantages are checked for group, batch and none (Bessel, 1e-4),
`frac_reward_zero_std`, weight 0, NaN/unscorable rows, the None-plus-zero-weight caveat, `normalize_then_sum`, and
`mask_truncated_completions`. For SPEC 8.1's `tests/test_trl_loss_match.py`, compare against
`trl_loss_from_logps` for the aggregation (exact, no model) and `trl_loss_from_model` for end-to-end gradients.

## Requested changes / notes for other owners (not edited here)

* trainer (`config.py`, `train.py`): use `dtype` in `model_init_kwargs`; decide F.3 (fp32 base or a drift fix) and
  test it; call `set_seed(run_seed)` after constructing `GRPOTrainer`; validate `loss_type` / `scale_rewards` /
  `importance_sampling_level` yourself; set `vllm_max_model_length`; keep `remove_unused_columns=False`; build reward
  functions as named closures, not partials, with unique names; write `samples.jsonl` with
  `step = trainer_state.global_step + 1`.
* analysis: TRL logs `completions/clipped_ratio`, not a "hit max_completion_length" fraction. They are equal on the HF
  path; on vLLM it depends on EOS being returned in `token_ids` (UNVERIFIED). `frac_reward_zero_std` is only
  meaningful with group/none scaling.
* SPEC section 7 proposes `loss_type: dapo`, `scale_rewards: group`, `epsilon_high: 0.2` and `beta: 0.0`; all exist in
  1.16.0 with those meanings.

## UNVERIFIED (could not be checked on the CPU laptop)

* Every vLLM runtime behaviour: the colocate `load_weights` path on vLLM 0.31.0, the global-RNG re-seed (F.4), the
  identical-completions effect of an explicit `seed`, whether vLLM's `token_ids` include the EOS (needed for
  `clipped_ratio` and truncation masking), sleep-mode memory, and the memory estimates in F.2.
* Bit-exact resume of a vLLM run (F.5); the probe's CUDA mode; the Triton log-prob kernel's agreement with the CPU
  fallback at 1e-5.
* Whether the bf16 drift measured on a synthetic layer has a measurable effect on Countdown training (F.3 quantifies
  the weight change only).

## Sources

* Installed packages (primary): `.venv/Lib/site-packages/{trl,transformers,peft,accelerate}` as cited inline.
* Older TRL defaults: `https://raw.githubusercontent.com/huggingface/trl/<tag>/trl/trainer/grpo_config.py` for tags
  v0.14.0, v0.19.0, v0.23.0, v0.26.0, v0.27.0, v0.28.0, v0.29.1, v1.0.0, v1.8.0, v1.9.0, v1.10.0, v1.11.0, v1.14.0
  (read 2026-10-27).
* TRL releases: https://github.com/huggingface/trl/releases/tag/v1.10.0 (#6264, #6503, #6024, #6534),
  https://github.com/huggingface/trl/releases/tag/v1.0.0 (#5255).
* TRL docs 1.16.0: https://huggingface.co/docs/trl/v1.16.0/en/grpo_trainer (logged metrics, reward kwargs),
  https://huggingface.co/docs/trl/v1.16.0/en/vllm_integration ("supports vLLM versions from 0.22.0 to 0.31.0").
* Merge drift: https://github.com/huggingface/trl/issues/7423, https://github.com/huggingface/trl/issues/6688,
  https://github.com/huggingface/peft/pull/4062.
* vLLM v0.31.0 source (`https://raw.githubusercontent.com/vllm-project/vllm/v0.31.0/...`): `vllm/config/parallel.py`,
  `vllm/v1/executor/uniproc_executor.py`, `vllm/v1/engine/llm_engine.py`, `vllm/v1/worker/gpu_worker.py`,
  `vllm/utils/torch_utils.py`, `vllm/engine/arg_utils.py`, `vllm/v1/worker/gpu/model_runner.py`,
  `vllm/v1/worker/gpu/sample/states.py`, `vllm/v1/worker/gpu/sample/gumbel.py`, `vllm/sampling_params.py`.
* Qwen2.5-1.5B-Instruct config: https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/raw/main/config.json.
