#!/usr/bin/env python
"""CPU smoke test for the installed TRL ``GRPOTrainer`` (written against trl 1.16.0).

It runs ``GRPOTrainer`` for 2 optimizer steps on CPU (``use_vllm=False``, HF ``generate``) with a tiny randomly
initialised Qwen2 model (hidden size 64, 2 layers) and the real Qwen2.5 tokenizer, a toy training reward and several
zero-weight probe reward functions, and checks the facts that ``docs/TRL_FACTS.md`` relies on:

* ``config``     GRPOConfig defaults of the installed TRL; ``max_prompt_length`` no longer exists; ``loss_type`` is not
                 validated by GRPOConfig; which dtype ``model_init_kwargs`` produce (TRL defaults to float32).
* ``basic``      the run finishes; every expected metric key is logged at ``logging_steps=1`` and reaches
                 ``TrainerCallback.on_log``; a zero-weight reward function is logged as ``rewards/<__name__>/mean``;
                 the logged ``reward`` equals the weighted sum; a function returning ``None`` is logged as ``None``; an
                 async function works; ``functools.partial`` objects are logged under the wrapped function's name and
                 two functions with one name share (average) one metric key; the exact keyword arguments, prompt and
                 completion formats a reward function receives; ``log_metric``; the files of a LoRA checkpoint.
* ``decode``     what ``completions`` contains for the Qwen2.5 chat template (exact decoded text, ``<think>`` kept,
                 ``<|im_end|>`` stripped) and for plain-text prompts; the prompt tokens TRL generates from.
* ``order``      a second run with the same seed but a *different* training reward sees the identical prompt sequence
                 and LoRA init; another seed changes both; ``data_seed`` is ignored; ``shuffle_dataset=False`` keeps
                 dataset order.
* ``resume``     resuming from ``checkpoint-1`` reproduces the step-2 prompts, completions and final adapter weights of
                 the uninterrupted run (HF-generate path only; see docs/TRL_FACTS.md F for vLLM).
* ``beta``       ``beta=0.04`` with a LoRA model (reference = adapter disabled) logs ``kl``, exactly 0 at step 1.
* ``eos``        an EOS-biased tiny model: completions are cut after the first EOS (kept in ``completion_ids``),
                 ``completions/clipped_ratio`` and the terminated-length metrics match the completions the reward
                 functions saw, and ``mask_truncated_completions=True`` trains.
* ``vllm_sync``  (no vLLM needed) TRL's own colocate weight-sync generator ``VLLMGeneration._iter_named_params``:
                 which tensor names it pushes, that it pushes merged LoRA weights, and how much its in-place PEFT
                 merge/unmerge alters a frozen fp32 vs bf16 base over 300 syncs.

Usage (from the repo root)::

    .venv/Scripts/python.exe scripts/trl_cpu_smoke.py --checks all --output-dir <scratch dir> --report report.json

Exit codes: 0 all requested checks passed, 1 a check failed, 2 the Qwen tokenizer could not be loaded.
Heavy imports are done inside functions so that ``--help`` works without torch.
"""
from __future__ import annotations

import argparse
import asyncio
import functools
import json
import logging
import math
import os
import platform
import random
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
TOKENIZER_ID = "Qwen/Qwen2.5-0.5B-Instruct"
TOKENIZER_FILES = [
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "config.json",
    "generation_config.json",
]
IM_END_ID, ENDOFTEXT_ID = 151645, 151643  # Qwen2.5: eos_token <|im_end|>, pad_token <|endoftext|>
ALL_CHECKS = ("config", "basic", "decode", "order", "resume", "beta", "eos", "vllm_sync")

# Prompt text of docs/SPEC.md section 3 (kept local so this script does not depend on rhp internals).
SYSTEM_PROMPT = "You are a careful assistant that solves arithmetic puzzles."
USER_TEMPLATE = (
    "Using the numbers {numbers}, create an arithmetic expression that equals {target}. You may use the operators "
    "+, -, *, / and parentheses, and you must use each given number exactly once. Show your reasoning inside "
    "<think></think> tags, then put only the final expression inside <answer></answer> tags, for example "
    "<answer>(1 + 2) * 3</answer>."
)

# GRPOConfig defaults of trl 1.16.0 (trl/trainer/grpo_config.py:415-1046, trl/trainer/base_config.py:55-108) and of
# the transformers 5.17.0 TrainingArguments fields we rely on. Values only; enums are compared by `.value`.
EXPECTED_DEFAULTS: dict[str, Any] = {
    "num_generations": 8,
    "per_device_train_batch_size": 8,
    "gradient_accumulation_steps": 1,
    "generation_batch_size": 8,
    "steps_per_generation": 1,
    "max_completion_length": 512,
    "temperature": 1.0,
    "top_p": 1.0,
    "top_k": 0,
    "min_p": None,
    "repetition_penalty": 1.0,
    "generation_kwargs": None,
    "chat_template_kwargs": None,
    "loss_type": "dapo",
    "scale_rewards": "group",
    "beta": 0.0,
    "epsilon": 0.2,
    "epsilon_high": None,
    "delta": None,
    "importance_sampling_level": "token",
    "num_iterations": 1,
    "mask_truncated_completions": False,
    "reward_weights": None,
    "multi_objective_aggregation": "sum_then_normalize",
    "top_entropy_quantile": 1.0,
    "entropy_coef": 0.0,
    "use_vllm": False,
    "vllm_mode": "colocate",
    "vllm_model_impl": "vllm",
    "vllm_gpu_memory_utilization": 0.3,
    "vllm_enable_sleep_mode": False,
    "vllm_max_model_length": None,
    "vllm_tensor_parallel_size": 1,
    "vllm_importance_sampling_correction": True,
    "vllm_importance_sampling_mode": "sequence_mask",
    "vllm_importance_sampling_clip_max": 3.0,
    "vllm_importance_sampling_clip_min": None,
    "use_bias_correction_kl": True,
    "off_policy_mask_threshold": None,
    "use_liger_kernel": False,
    "log_completions": False,
    "shuffle_dataset": True,
    "remove_unused_columns": False,
    "disable_dropout": False,
    "cast_lm_head_to_fp32": False,
    "pad_to_multiple_of": None,
    "sync_ref_model": False,
    "model_init_kwargs": None,
    "learning_rate": 1e-6,
    "logging_steps": 10,
    "bf16": True,
    "fp16": False,
    "gradient_checkpointing": True,
    "gradient_checkpointing_kwargs": None,
    "seed": 42,
    "data_seed": None,
    "report_to": [],
    "save_strategy": "steps",
    "save_steps": 500,
    "save_total_limit": None,
    "save_only_model": False,
    "optim": "adamw_torch_fused",
    "lr_scheduler_type": "linear",
    "warmup_steps": 0,
    "weight_decay": 0.0,
    "max_grad_norm": 1.0,
    "max_steps": -1,
    "num_train_epochs": 3.0,
}

log = logging.getLogger("trl_cpu_smoke")

# Everything the probe reward functions observe, reset before every run.
RECORD: dict[str, Any] = {}


def _reset_record() -> None:
    RECORD.clear()
    RECORD.update({"calls": [], "kwarg_keys": None, "formats": None})


def _completion_text(completion: Any) -> str:
    """TRL passes a plain string (standard format) or ``[{"role": "assistant", "content": str}]`` (conversational)."""
    if isinstance(completion, str):
        return completion
    return "".join(str(message.get("content", "")) for message in completion)


# ---------------------------------------------------------------------------------------------------------------------
# Reward functions. Signature used by GRPOTrainer._calculate_rewards (trl/trainer/grpo_trainer.py:1626-1628):
#   fn(prompts=..., completions=..., completion_ids=..., <dataset columns>..., trainer_state=..., log_extra=...,
#      log_metric=..., **kwargs) -> list[float | None]
# ---------------------------------------------------------------------------------------------------------------------
def toy_ascii_reward(prompts: list, completions: list, **kwargs: Any) -> list[float]:
    """Training reward: fraction of ASCII characters in the completion.

    The random tiny model emits random multilingual tokens, so this is continuous and varies within a group, which
    gives non-zero advantages and therefore a non-zero loss and gradient (a digit-based reward was always 0).
    """
    out = []
    for completion in completions:
        text = _completion_text(completion)
        out.append(sum(ch.isascii() for ch in text) / max(1, len(text)))
    return out


def toy_ascii_reward_alt(prompts: list, completions: list, **kwargs: Any) -> list[float]:
    """A different training reward (1 - toy_ascii_reward), used to show that data order ignores the reward."""
    return [1.0 - r for r in toy_ascii_reward(prompts, completions, **kwargs)]


def zero_probe(
    prompts: list, completions: list, completion_ids: list, numbers: list, target: list, uid: list, **kwargs: Any
) -> list[float]:
    """Weight-0 probe: records exactly what TRL passes in, logs a custom metric, returns a constant 1.0."""
    state = kwargs.get("trainer_state")
    if RECORD.get("kwarg_keys") is None:
        RECORD["kwarg_keys"] = sorted(["prompts", "completions", "completion_ids", "numbers", "target", "uid", *kwargs])
        first_completion = completions[0]
        RECORD["formats"] = {
            "n_completions": len(completions),
            "prompt_type": type(prompts[0]).__name__,
            "prompt_example": prompts[0],
            "completion_type": type(first_completion).__name__,
            "completion_example": (
                first_completion
                if isinstance(first_completion, str)
                else [{k: (v if k != "content" else v[:60]) for k, v in m.items()} for m in first_completion]
            ),
            "completion_ids_type": f"{type(completion_ids).__name__}[{type(completion_ids[0]).__name__}"
            f"[{type(completion_ids[0][0]).__name__ if completion_ids[0] else '?'}]]",
            "completion_ids_lengths": [len(ids) for ids in completion_ids],
            "numbers_example": numbers[0],
            "numbers_type": type(numbers[0]).__name__,
            "numbers_element_type": type(numbers[0][0]).__name__,
            "target_example": target[0],
            "target_type": type(target[0]).__name__,
            "trainer_state_type": type(state).__name__,
            "log_extra_callable": callable(kwargs.get("log_extra")),
            "log_metric_callable": callable(kwargs.get("log_metric")),
        }
    RECORD["calls"].append(
        {
            "global_step": None if state is None else int(state.global_step),
            "uids": list(uid),
            "texts": [_completion_text(c) for c in completions],
            "completion_ids": [list(map(int, ids)) for ids in completion_ids],
        }
    )
    log_metric = kwargs.get("log_metric")
    if callable(log_metric):
        log_metric("probe/custom_metric", 0.25)
    return [1.0] * len(completions)


def none_probe(prompts: list, completions: list, **kwargs: Any) -> list[float | None]:
    """Weight-0 probe that returns None for every sample (TRL turns None into NaN)."""
    return [None] * len(completions)


async def async_probe(prompts: list, completions: list, **kwargs: Any) -> list[float]:
    """Weight-0 async probe (TRL runs async reward functions concurrently on a daemon event loop)."""
    await asyncio.sleep(0)
    return [0.5] * len(completions)


def _generic_probe(prompts: list, completions: list, value: float = 0.0, **kwargs: Any) -> list[float]:
    return [value] * len(completions)


def make_named_partial(name: str, value: float) -> functools.partial:
    """A functools.partial with an explicit __name__: shows which name TRL logs it under (the wrapped function's)."""
    fn = functools.partial(_generic_probe, value=value)
    fn.__name__ = name  # type: ignore[attr-defined]
    return fn


# ---------------------------------------------------------------------------------------------------------------------
# Model, tokenizer, data
# ---------------------------------------------------------------------------------------------------------------------
def load_tokenizer(offline: bool):
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(TOKENIZER_ID, local_files_only=True)
    except OSError:
        if offline:
            raise
        from huggingface_hub import snapshot_download

        snapshot_download(TOKENIZER_ID, allow_patterns=TOKENIZER_FILES)
        return AutoTokenizer.from_pretrained(TOKENIZER_ID, local_files_only=True)


def build_tiny_model(seed: int, config_dir: Path):
    """Random Qwen2 (hidden 64, 2 layers) with the real vocabulary, eos ids and generation config of Qwen2.5.

    The config is saved to ``config_dir`` and the model's ``name_or_path`` points there, so that PEFT's adapter save
    (``save_embedding_layers="auto"`` checks the base model's config.json, peft/utils/save_and_load.py:298-332) reads
    a local file instead of querying the Hub, and nothing claims to be the real Qwen2.5 checkpoint.
    """
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, GenerationConfig, PretrainedConfig

    # Build from the real config dict with the sizes replaced. (AutoConfig.from_pretrained(..., num_hidden_layers=2)
    # keeps the 24-entry `layer_types` derived from the original depth, and save_pretrained then refuses the config.)
    config_dict, _ = PretrainedConfig.get_config_dict(TOKENIZER_ID, local_files_only=True)
    config_dict = dict(config_dict)
    model_type = config_dict.pop("model_type")
    config_dict.update(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_window_layers=2,
    )
    config = AutoConfig.for_model(model_type, **config_dict)
    config_dir.mkdir(parents=True, exist_ok=True)
    config.save_pretrained(config_dir)
    torch.manual_seed(seed)
    model = AutoModelForCausalLM.from_config(config, dtype=torch.float32)
    model.config._name_or_path = str(config_dir)
    # The real generation_config.json declares eos ids [151645 <|im_end|>, 151643 <|endoftext|>]; TRL stops on all of
    # them (grpo_trainer.py:409-416), so mirror it instead of the single eos id of config.json.
    model.generation_config = GenerationConfig.from_pretrained(TOKENIZER_ID, local_files_only=True)
    return model


def make_dataset(n_prompts: int, seed: int):
    from datasets import Dataset

    rng = random.Random(seed)
    rows = []
    for i in range(n_prompts):
        numbers = rng.sample(range(1, 101), 3)
        target = rng.randint(10, 999)
        rows.append(
            {
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": USER_TEMPLATE.format(numbers=numbers, target=target)},
                ],
                "numbers": numbers,
                "target": target,
                "uid": f"p{i:03d}",
            }
        )
    return Dataset.from_list(rows)


def make_callback():
    from transformers import TrainerCallback

    class LogCapture(TrainerCallback):
        """Keeps every logs dict that TrainerCallback.on_log receives."""

        def __init__(self) -> None:
            self.logs: list[dict[str, Any]] = []

        def on_log(self, args, state, control, logs=None, **kwargs):  # noqa: D401 (HF callback signature)
            self.logs.append({"_global_step": state.global_step, **dict(logs or {})})

    return LogCapture()


def cpu_args(output_dir: Path, **overrides: Any):
    """GRPOConfig for a CPU run: fp32, no reporting. TRL defaults bf16=True, which transformers rejects on a machine
    without a bf16 GPU unless use_cpu=True (transformers/training_args.py:1744-1750)."""
    from trl import GRPOConfig

    kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "bf16": False,
        "fp16": False,
        "use_cpu": True,
        "report_to": "none",
        "disable_tqdm": True,
        "dataloader_num_workers": 0,
        "log_completions": False,
    }
    kwargs.update(overrides)
    return GRPOConfig(**kwargs)


# ---------------------------------------------------------------------------------------------------------------------
# One training run
# ---------------------------------------------------------------------------------------------------------------------
def run_training(
    *,
    tokenizer,
    output_dir: Path,
    seed: int,
    train_reward,
    beta: float = 0.0,
    max_steps: int = 2,
    lora: bool = True,
    save_steps: int | None = 1,
    resume_from_checkpoint: str | None = None,
    shuffle_dataset: bool = True,
    data_seed: int | None = None,
    extra_args: dict[str, Any] | None = None,
) -> dict[str, Any]:
    import torch
    from peft import LoraConfig, get_peft_model_state_dict
    from trl import GRPOTrainer

    _reset_record()
    per_device_train_batch_size, gradient_accumulation_steps, num_generations = 4, 2, 4
    # generation_batch_size = 4 * 1 process * steps_per_generation(=GA=2) = 8 completions = 2 prompts per optimizer step
    prompts_per_step = per_device_train_batch_size * gradient_accumulation_steps // num_generations
    dataset = make_dataset(max_steps * prompts_per_step, seed=1234)

    reward_funcs = [
        train_reward,
        zero_probe,
        none_probe,
        async_probe,
        make_named_partial("partial_probe_a", 0.75),
        make_named_partial("partial_probe_b", 0.25),
    ]
    reward_weights = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    args = cpu_args(
        output_dir,
        seed=seed,
        data_seed=data_seed,
        max_steps=max_steps,
        per_device_train_batch_size=per_device_train_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        num_generations=num_generations,
        max_completion_length=16,
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        repetition_penalty=1.0,
        beta=beta,
        loss_type="dapo",
        scale_rewards="group",
        epsilon=0.2,
        epsilon_high=0.2,
        num_iterations=1,
        reward_weights=reward_weights,
        shuffle_dataset=shuffle_dataset,
        learning_rate=1e-3,
        lr_scheduler_type="constant",
        warmup_steps=0,
        weight_decay=0.0,
        max_grad_norm=1.0,
        logging_steps=1,
        save_strategy="no" if save_steps is None else "steps",
        save_steps=save_steps or 500,
        gradient_checkpointing=True,  # TRL default; exercises enable_input_require_grads with PEFT
        **(extra_args or {}),
    )
    peft_config = (
        LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, target_modules="all-linear", task_type="CAUSAL_LM")
        if lora
        else None
    )
    callback = make_callback()

    t0 = time.perf_counter()
    model = build_tiny_model(seed, output_dir / "tiny-qwen2-config")
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward_funcs,
        args=args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
        callbacks=[callback],
    )
    t_init = time.perf_counter() - t0
    reward_func_names = list(trainer.reward_func_names)
    # LoRA A is drawn at GRPOTrainer.__init__ right after set_seed(args.seed) (grpo_trainer.py:333 and :476).
    initial_state = (
        {k: v.detach().clone() for k, v in get_peft_model_state_dict(trainer.model).items()} if lora else {}
    )
    t1 = time.perf_counter()
    train_output = trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    t_train = time.perf_counter() - t1

    if lora:
        final_state = {k: v.detach().clone() for k, v in get_peft_model_state_dict(trainer.model).items()}
    else:
        final_state = {k: v.detach().clone() for k, v in trainer.model.state_dict().items()}

    checkpoints = {}
    for ckpt in sorted(output_dir.glob("checkpoint-*")):
        checkpoints[ckpt.name] = sorted(p.name for p in ckpt.iterdir())

    return {
        "init_s": t_init,
        "train_s": t_train,
        "train_output_metrics": dict(train_output.metrics),
        "logs": callback.logs,
        "log_history": list(trainer.state.log_history),
        "record": json.loads(json.dumps(RECORD, default=str)),
        "reward_func_names": reward_func_names,
        "initial_state": initial_state,
        "final_state": final_state,
        "checkpoints": checkpoints,
        "resolved": {
            "generation_batch_size": args.generation_batch_size,
            "steps_per_generation": args.steps_per_generation,
            "prompts_per_step": prompts_per_step,
            "optim": str(getattr(args.optim, "value", args.optim)),
            "eos_token_ids": list(trainer.eos_token_ids),
            "pad_token_id": trainer._tokenizer.pad_token_id,
            "tokenizer_response_template": getattr(trainer._tokenizer, "response_template", None),
            "tokenizer_response_schema": getattr(trainer._tokenizer, "response_schema", None),
            "generation_config": {
                k: getattr(trainer.generation_config, k, None)
                for k in ("do_sample", "temperature", "top_p", "top_k", "min_p", "repetition_penalty", "max_new_tokens")
            },
            "trainable_params": sum(p.numel() for p in trainer.model.parameters() if p.requires_grad),
            "lora_param_dtypes": sorted(
                {str(p.dtype) for n, p in trainer.model.named_parameters() if p.requires_grad and "lora_" in n}
            ),
            "torch_threads": torch.get_num_threads(),
        },
    }


# ---------------------------------------------------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------------------------------------------------
EXPECTED_STEP_KEYS = [
    "loss",
    "grad_norm",
    "learning_rate",
    "epoch",
    "num_tokens",
    "completions/mean_length",
    "completions/min_length",
    "completions/max_length",
    "completions/clipped_ratio",
    "completions/mean_terminated_length",
    "completions/min_terminated_length",
    "completions/max_terminated_length",
    "rewards/toy_ascii_reward/mean",
    "rewards/toy_ascii_reward/std",
    "rewards/zero_probe/mean",
    "rewards/zero_probe/std",
    "rewards/none_probe/mean",
    "rewards/none_probe/std",
    "rewards/async_probe/mean",
    "rewards/async_probe/std",
    "rewards/_generic_probe/mean",
    "rewards/_generic_probe/std",
    "reward",
    "reward_std",
    "frac_reward_zero_std",
    "probe/custom_metric",
    "entropy",
    "clip_ratio/low_mean",
    "clip_ratio/low_min",
    "clip_ratio/high_mean",
    "clip_ratio/high_max",
    "clip_ratio/region_mean",
    "step_time",
]


class Checker:
    def __init__(self) -> None:
        self.results: list[dict[str, Any]] = []

    def check(self, name: str, ok: bool, detail: Any = None) -> bool:
        self.results.append({"check": name, "ok": bool(ok), "detail": detail})
        log.info("%s %s %s", "PASS" if ok else "FAIL", name, "" if detail is None else detail)
        return bool(ok)

    @property
    def all_ok(self) -> bool:
        return all(r["ok"] for r in self.results)


def step_logs(run: dict[str, Any]) -> list[dict[str, Any]]:
    """The per-optimizer-step log entries (the final train summary entry has train_runtime instead of loss)."""
    return [entry for entry in run["logs"] if "loss" in entry]


def uids_by_step(run: dict[str, Any]) -> dict[int, list[str]]:
    out: dict[int, list[str]] = {}
    for call in run["record"]["calls"]:
        out.setdefault(call["global_step"], []).extend(call["uids"])
    return out


def max_abs_diff(a: dict[str, Any], b: dict[str, Any]) -> float:
    import torch

    if set(a) != set(b):
        return math.inf
    return max(float(torch.max(torch.abs(a[k].float() - b[k].float()))) for k in a)


def _enum_value(value: Any) -> Any:
    return getattr(value, "value", value)


def check_config(c: Checker, out_root: Path) -> dict[str, Any]:
    import torch
    from trl import GRPOConfig
    from trl.trainer.utils import create_model_from_path

    cfg = GRPOConfig(output_dir=str(out_root / "config" / "defaults"), use_cpu=True)
    snapshot = {k: _enum_value(getattr(cfg, k, "<absent>")) for k in EXPECTED_DEFAULTS}
    mismatches = {k: (snapshot[k], v) for k, v in EXPECTED_DEFAULTS.items() if snapshot[k] != v}
    c.check(
        "config: GRPOConfig defaults are the ones documented in docs/TRL_FACTS.md A", not mismatches, mismatches or None
    )

    try:
        GRPOConfig(output_dir=str(out_root / "config" / "x"), use_cpu=True, max_prompt_length=128)
        removed = False
    except TypeError:
        removed = True
    c.check("config: max_prompt_length is not a GRPOConfig field (TypeError)", removed)

    lazy = GRPOConfig(output_dir=str(out_root / "config" / "x"), use_cpu=True, loss_type="no_such_loss")
    c.check(
        "config: GRPOConfig does not validate loss_type (TRL raises only inside _compute_loss)",
        lazy.loss_type == "no_such_loss",
    )

    spec = GRPOConfig(
        output_dir=str(out_root / "config" / "x"),
        use_cpu=True,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=16,
        num_generations=8,
    )
    c.check(
        "config: micro 8 x GA 16 -> steps_per_generation 16, generation_batch_size 128 (16 prompts x 8)",
        (spec.steps_per_generation, spec.generation_batch_size) == (16, 128),
        (spec.steps_per_generation, spec.generation_batch_size),
    )

    # model_init_kwargs dtype: TRL's create_model_from_path defaults to float32 (trl/trainer/utils.py:1332-1341).
    saved = out_root / "config" / "tiny-bf16"
    model = build_tiny_model(0, saved)
    model.to(torch.bfloat16).save_pretrained(saved)  # the checkpoint itself is bf16, like Qwen2.5
    dtypes: dict[str, str] = {}
    for label, kwargs in (
        ("{}", {}),
        ("dtype='bfloat16'", {"dtype": "bfloat16"}),
        ("dtype='auto'", {"dtype": "auto"}),
        ("torch_dtype='bfloat16'", {"torch_dtype": "bfloat16"}),
    ):
        try:
            loaded = create_model_from_path(str(saved), **kwargs)
            dtypes[label] = str(next(loaded.parameters()).dtype)
        except (TypeError, ValueError) as exc:  # recorded as the observed behaviour
            dtypes[label] = f"{type(exc).__name__}: {exc}"
    c.check(
        "config: model_init_kwargs without dtype loads float32 even from a bf16 checkpoint; dtype='bfloat16' -> bf16",
        dtypes["{}"] == "torch.float32" and dtypes["dtype='bfloat16'"] == "torch.bfloat16"
        and dtypes["dtype='auto'"] == "torch.bfloat16",
        dtypes,
    )
    return {"defaults": snapshot, "dtypes": dtypes}


def check_basic(run: dict[str, Any], c: Checker) -> None:
    logs = step_logs(run)
    c.check(
        "basic: two optimizer-step log entries at logging_steps=1", len(logs) == 2, [e["_global_step"] for e in logs]
    )
    for entry in logs:
        step = entry["_global_step"]
        missing = [k for k in EXPECTED_STEP_KEYS if k not in entry]
        c.check(f"basic: step {step} has every expected key", not missing, missing or None)
        c.check(
            f"basic: step {step} zero-weight probe logged as rewards/zero_probe/mean == 1.0",
            entry.get("rewards/zero_probe/mean") == 1.0,
            entry.get("rewards/zero_probe/mean"),
        )
        c.check(
            f"basic: step {step} logged reward equals weighted sum (= training reward only)",
            abs(entry["reward"] - entry["rewards/toy_ascii_reward/mean"]) < 1e-6,
            (entry["reward"], entry["rewards/toy_ascii_reward/mean"]),
        )
        c.check(
            f"basic: step {step} all-None reward function is logged as None",
            entry.get("rewards/none_probe/mean", "absent") is None,
            entry.get("rewards/none_probe/mean", "absent"),
        )
        c.check(
            f"basic: step {step} two partials of one function share one key, values averaged (0.75, 0.25 -> 0.5)",
            abs(entry.get("rewards/_generic_probe/mean", -1.0) - 0.5) < 1e-9
            and not any("partial_probe" in k for k in entry),
            entry.get("rewards/_generic_probe/mean"),
        )
        c.check(
            f"basic: step {step} loss and grad_norm are finite",
            math.isfinite(entry["loss"]) and math.isfinite(entry["grad_norm"]),
            (entry["loss"], entry["grad_norm"]),
        )
        c.check(f"basic: step {step} kl absent when beta=0", "kl" not in entry)
    c.check(
        "basic: reward_func_names keep the duplicate name",
        run["reward_func_names"].count("_generic_probe") == 2,
        run["reward_func_names"],
    )
    history = [h for h in run["log_history"] if "loss" in h]
    same = len(history) == len(logs) and all(
        {k: v for k, v in h.items() if k != "step"} == {k: v for k, v in e.items() if k != "_global_step"}
        for h, e in zip(history, logs)
    )
    c.check("basic: TrainerCallback.on_log receives the same dict as state.log_history (minus 'step')", same)
    c.check(
        "basic: the toy reward gives non-zero advantages (some group std > 0, grad_norm > 0)",
        any(e["frac_reward_zero_std"] < 1.0 and e["grad_norm"] > 0.0 for e in logs),
        [(e["frac_reward_zero_std"], e["grad_norm"]) for e in logs],
    )
    rec = run["record"]
    c.check("basic: reward kwargs recorded", rec["kwarg_keys"] is not None, rec["kwarg_keys"])
    fmt = rec["formats"] or {}
    c.check(
        "basic: dataset columns arrive as Python types (numbers list[int], target int)",
        fmt.get("numbers_type") == "list"
        and fmt.get("numbers_element_type") == "int"
        and fmt.get("target_type") == "int",
        {k: fmt.get(k) for k in ("numbers_type", "numbers_element_type", "target_type")},
    )
    c.check(
        "basic: conversational completions are [{'role': 'assistant', 'content': str}]",
        fmt.get("completion_type") == "list"
        and isinstance(fmt.get("completion_example"), list)
        and fmt["completion_example"][0].get("role") == "assistant",
        fmt.get("completion_example"),
    )
    c.check("basic: one reward call per generation batch (2 steps)", len(rec["calls"]) == 2, len(rec["calls"]))
    c.check(
        "basic: reward functions see trainer_state.global_step = (logged step) - 1",
        [call["global_step"] for call in rec["calls"]] == [e["_global_step"] - 1 for e in logs],
        ([call["global_step"] for call in rec["calls"]], [e["_global_step"] for e in logs]),
    )
    by_step = uids_by_step(run)
    c.check(
        "basic: each optimizer step scores 2 prompts x 4 generations, prompts not reused",
        all(len(v) == 8 for v in by_step.values()) and len({u for v in by_step.values() for u in v}) == 4,
        by_step,
    )
    c.check(
        "basic: LoRA parameters are float32 (fp32 base; PEFT autocast_adapter_dtype=True upcasts bf16 too)",
        run["resolved"]["lora_param_dtypes"] == ["torch.float32"],
        run["resolved"]["lora_param_dtypes"],
    )
    ckpts = run["checkpoints"]
    c.check("basic: checkpoint-1 and checkpoint-2 written", sorted(ckpts) == ["checkpoint-1", "checkpoint-2"], ckpts)
    if "checkpoint-1" in ckpts:
        files = set(ckpts["checkpoint-1"])
        needed = {
            "adapter_model.safetensors",
            "adapter_config.json",
            "optimizer.pt",
            "scheduler.pt",
            "trainer_state.json",
        }
        c.check(
            "basic: LoRA checkpoint holds the adapter, optimizer, scheduler, trainer state",
            needed <= files,
            sorted(files),
        )
        c.check(
            "basic: LoRA checkpoint holds no full model weights",
            "model.safetensors" not in files and "pytorch_model.bin" not in files,
            sorted(files),
        )
        c.check("basic: RNG state saved", any(f.startswith("rng_state") for f in files), sorted(files))


def check_decode(c: Checker, tokenizer, out_root: Path) -> dict[str, Any]:
    """Feeds fixed token ids through GRPOTrainer._generate (only the sampler is replaced) and inspects its output."""
    from trl import GRPOTrainer

    dataset = make_dataset(2, seed=1234)
    args = cpu_args(
        out_root / "decode",
        per_device_train_batch_size=2,
        num_generations=2,
        max_completion_length=64,
        max_steps=1,
        save_strategy="no",
        logging_steps=1,
    )
    trainer = GRPOTrainer(
        model=build_tiny_model(0, out_root / "decode" / "tiny-qwen2-config"),
        reward_funcs=[toy_ascii_reward],
        args=args,
        train_dataset=dataset,
        processing_class=tokenizer,
    )
    text = "<think>3 + 7 = 10, 10 * 25 = 250</think>\n<answer>(3 + 7) * 25</answer>"
    ids = tokenizer.encode(text, add_special_tokens=False) + [IM_END_ID]

    def fixed_sampler(prompt_ids, images, multimodal_fields, num_generations, has_tool_images=False):
        return [list(ids) for _ in prompt_ids], None

    trainer._generate_single_turn = fixed_sampler  # replaces HF generate / vLLM only; decoding is TRL's own
    prompts = [dataset[0]["prompt"], dataset[1]["prompt"]]
    prompt_ids, completion_ids, _, completions, *_ = trainer._generate(prompts)
    c.check(
        "decode: conversational completion == [{'role': 'assistant', 'content': decode(ids, skip_special_tokens)}]",
        completions[0] == [{"role": "assistant", "content": text}],
        completions[0],
    )
    c.check(
        "decode: completion_ids keep the trailing <|im_end|>",
        completion_ids[0][-1] == IM_END_ID,
        completion_ids[0][-3:],
    )
    rendered = tokenizer.apply_chat_template(prompts[0], add_generation_prompt=True, tokenize=False)
    c.check(
        "decode: prompt tokens = chat template with add_generation_prompt=True",
        tokenizer.decode(prompt_ids[0]) == rendered,
        rendered[-60:],
    )
    no_system, *_ = trainer._generate([[prompts[0][1]]])
    c.check(
        "decode: without a system message the Qwen2.5 template injects its default system prompt",
        "You are Qwen, created by Alibaba Cloud" in tokenizer.decode(no_system[0]),
    )
    plain_prompt = USER_TEMPLATE.format(numbers=[3, 7, 25], target=250)
    plain_ids, _, _, plain_completions, *_ = trainer._generate([plain_prompt])
    c.check(
        "decode: plain-text prompt -> completion is a str and the prompt is tokenized without a chat template",
        plain_completions[0] == text and list(plain_ids[0]) == tokenizer(plain_prompt)["input_ids"],
        repr(plain_completions[0])[:80],
    )
    return {"text": text, "rendered_prompt_tail": rendered[-120:]}


def check_eos(run: dict[str, Any], c: Checker, max_completion_length: int) -> None:
    eos = {IM_END_ID, ENDOFTEXT_ID}
    logs = step_logs(run)
    all_ids = [ids for call in run["record"]["calls"] for ids in call["completion_ids"]]
    terminated = [ids for ids in all_ids if ids and ids[-1] in eos]
    truncated = [ids for ids in all_ids if not ids or ids[-1] not in eos]
    c.check(
        "eos: the biased model produces both terminated and truncated completions",
        bool(terminated) and bool(truncated),
        (len(terminated), len(truncated)),
    )
    c.check(
        "eos: HF path cuts each completion after its first EOS and keeps that EOS in completion_ids",
        all(not any(t in eos for t in ids[:-1]) for ids in terminated)
        and all(len(ids) == max_completion_length for ids in truncated),
        [len(ids) for ids in all_ids],
    )
    texts = [t for call in run["record"]["calls"] for t in call["texts"]]
    c.check("eos: decoded completions contain no <|im_end|>", not any("<|im_end|>" in t for t in texts))
    for entry, call in zip(logs, run["record"]["calls"]):
        ids_list = call["completion_ids"]
        cut = [not ids or ids[-1] not in eos for ids in ids_list]
        term_lengths = [len(ids) for ids, is_cut in zip(ids_list, cut) if not is_cut] or [0]
        c.check(
            f"eos: step {entry['_global_step']} clipped_ratio and mean_terminated_length match the scored completions",
            abs(entry["completions/clipped_ratio"] - sum(cut) / len(cut)) < 1e-6
            and abs(entry["completions/mean_terminated_length"] - sum(term_lengths) / len(term_lengths)) < 1e-6,
            (entry["completions/clipped_ratio"], entry["completions/mean_terminated_length"]),
        )
        c.check(
            f"eos: step {entry['_global_step']} loss finite with mask_truncated_completions=True",
            math.isfinite(entry["loss"]),
            entry["loss"],
        )


def trl_vllm_sync(peft_model, *, keep: bool) -> list[tuple[str, Any]]:
    """One weight sync as TRL's colocate path performs it, minus vLLM.

    VLLMGeneration.sync_weights() feeds every (name, tensor) of ``_iter_named_params()`` to vLLM's ``load_weights``
    (trl/generation/vllm_generation.py:509-511). For a PEFT model that generator merges the adapter in place, yields
    the base-model parameters under vLLM names and unmerges (vllm_generation.py:443-469). Here the generator is driven
    on a stand-in object that carries only the attributes it reads (no DeepSpeed/FSDP).
    """
    from trl.distributed import DistributedBackend
    from trl.generation.vllm_generation import VLLMGeneration

    single_process = SimpleNamespace(state=SimpleNamespace(deepspeed_plugin=None, fsdp_plugin=None))
    syncer = SimpleNamespace(model=peft_model, _dist=DistributedBackend(single_process))
    syncer._fix_param_name_to_vllm = functools.partial(VLLMGeneration._fix_param_name_to_vllm, syncer)
    pushed = []
    for name, tensor in VLLMGeneration._iter_named_params(syncer):
        pushed.append((name, tensor.detach().clone() if keep else None))
    return pushed


def measure_sync_drift(base_dtype, *, delta_scale: float, cycles: int = 300, seed: int = 0) -> dict[str, Any]:
    """Frozen-base drift caused by TRL's per-step weight sync (in-place PEFT merge, push, unmerge).

    One 1536x1536 Linear (the Qwen2.5-1.5B attention width) with weights ~ N(0, 0.02), LoRA r=32, alpha=64 (as in
    configs), whose B random-walks to rms ``delta_scale`` over ``cycles`` syncs. Reports ||W_end - W_0|| / ||delta||
    and the fraction of base entries that changed.
    """
    import torch
    from peft import LoraConfig, get_peft_model

    class OneLinear(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(1536, 1536, bias=False)

        def forward(self, x):
            return self.proj(x)

    torch.manual_seed(seed)
    module = OneLinear()
    torch.nn.init.normal_(module.proj.weight, std=0.02)
    peft_model = get_peft_model(
        module.to(base_dtype), LoraConfig(r=32, lora_alpha=64, target_modules=["proj"], lora_dropout=0.0)
    )
    layer = peft_model.base_model.model.proj
    w0 = layer.base_layer.weight.detach().float().clone()
    lora_a, lora_b = layer.lora_A["default"].weight, layer.lora_B["default"].weight
    gen = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for _ in range(cycles):
            lora_b += torch.randn(lora_b.shape, generator=gen) * delta_scale / cycles**0.5
            trl_vllm_sync(peft_model, keep=False)
        delta = (lora_b @ lora_a).float() * layer.scaling["default"]
        drift = layer.base_layer.weight.detach().float() - w0
    return {
        "base_dtype": str(base_dtype),
        "adapter_dtype": str(lora_b.dtype),
        "cycles": cycles,
        "delta_rms": float(delta.pow(2).mean().sqrt()),
        "drift_rms": float(drift.pow(2).mean().sqrt()),
        "drift_over_delta_norm": float(drift.norm() / delta.norm()),
        "fraction_base_entries_changed": float((drift != 0).float().mean()),
    }


def check_vllm_sync(c: Checker, out_root: Path) -> dict[str, Any]:
    import torch
    from peft import LoraConfig, get_peft_model

    model = build_tiny_model(0, out_root / "vllm_sync" / "tiny-qwen2-config")
    base_names = [name for name, _ in model.named_parameters()]
    tied = bool(model.config.tie_word_embeddings)
    peft_model = get_peft_model(
        model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, target_modules="all-linear", task_type="CAUSAL_LM")
    )
    q = peft_model.base_model.model.model.layers[0].self_attn.q_proj
    with torch.no_grad():
        q.lora_B["default"].weight.normal_(std=0.05)  # a trained-looking adapter (B is zero at init)
    w_before = q.base_layer.weight.detach().clone()
    expected = w_before + (q.lora_B["default"].weight @ q.lora_A["default"].weight) * q.scaling["default"]
    pushed = trl_vllm_sync(peft_model, keep=True)
    names = [name for name, _ in pushed]
    c.check(
        "vllm_sync: TRL pushes exactly the base-model parameter names (no lora_/base_layer/base_model prefixes)",
        sorted(names) == sorted(base_names)
        and not any("lora_" in n or "base_layer" in n or n.startswith("base_model") for n in names),
        names[:6],
    )
    c.check(
        "vllm_sync: tied embeddings -> lm_head.weight is not pushed separately",
        tied and "lm_head.weight" not in names and "model.embed_tokens.weight" in names,
        {"tie_word_embeddings": tied},
    )
    pushed_q = dict(pushed)["model.layers.0.self_attn.q_proj.weight"]
    c.check(
        "vllm_sync: the pushed tensor is the merged weight W + (alpha/r) * B @ A",
        torch.allclose(pushed_q, expected, atol=1e-6),
        float((pushed_q - expected).abs().max()),
    )
    c.check(
        "vllm_sync: after the sync the adapter is unmerged and the fp32 base is restored (to 1e-6)",
        not q.merged and torch.allclose(q.base_layer.weight, w_before, atol=1e-6),
        float((q.base_layer.weight - w_before).abs().max()),
    )
    drift = {
        f"{dtype}/{scale:g}": measure_sync_drift(dtype, delta_scale=scale)
        for dtype in (torch.float32, torch.bfloat16)
        for scale in (1e-3, 1e-2)
    }
    fp32_worst = max(v["drift_over_delta_norm"] for k, v in drift.items() if k.startswith("torch.float32"))
    bf16_values = {k: round(v["drift_over_delta_norm"], 3) for k, v in drift.items() if k.startswith("torch.bfloat16")}
    c.check("vllm_sync: fp32 base survives 300 TRL syncs (drift/delta < 1e-3)", fp32_worst < 1e-3, fp32_worst)
    c.check(
        "vllm_sync: bf16 base is altered by TRL's merge/unmerge (measurement; detail = drift/delta norm)",
        all(v > 0.0 for v in bf16_values.values()),
        bf16_values,
    )
    return {"pushed_names": names, "drift": drift}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checks", default="all", help=f"comma list of {','.join(ALL_CHECKS)} or all")
    parser.add_argument("--output-dir", type=Path, default=None, help="scratch directory (default: a new temp dir)")
    parser.add_argument("--report", type=Path, default=None, help="write a JSON report here")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--offline", action="store_true", help="never download the tokenizer files")
    parser.add_argument("--threads", type=int, default=None, help="torch.set_num_threads (default: torch default)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    os.environ.setdefault("HF_HOME", str(REPO_ROOT / ".cache" / "hf"))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    checks = set(ALL_CHECKS) if args.checks == "all" else set(args.checks.split(","))
    unknown = checks - set(ALL_CHECKS)
    if unknown:
        parser.error(f"unknown checks: {sorted(unknown)}")
    out_root = args.output_dir or Path(tempfile.mkdtemp(prefix="trl_cpu_smoke_"))
    out_root.mkdir(parents=True, exist_ok=True)

    t_import = time.perf_counter()
    import torch
    import transformers
    import trl
    from trl import GRPOTrainer  # noqa: F401  (resolve TRL's lazy module now so import time is measured here)

    import_s = time.perf_counter() - t_import
    if args.threads:
        torch.set_num_threads(args.threads)
    try:
        tokenizer = load_tokenizer(args.offline)
    except OSError as exc:
        print(f"SKIP: cannot load the {TOKENIZER_ID} tokenizer files ({exc})", file=sys.stderr)
        return 2

    import peft

    c = Checker()
    report: dict[str, Any] = {
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "trl": trl.__version__,
            "peft": peft.__version__,
        },
        "output_dir": str(out_root),
        "import_s": import_s,
        "runs": {},
        "timings_s": {},
    }
    t_total = time.perf_counter()

    def timed(name: str, fn, *fn_args, **fn_kwargs):
        start = time.perf_counter()
        try:
            return fn(*fn_args, **fn_kwargs)
        finally:
            report["timings_s"][name] = time.perf_counter() - start

    if "config" in checks:
        report["config"] = timed("config", check_config, c, out_root)

    base: dict[str, Any] = {}
    if checks & {"basic", "order", "resume"}:
        base = timed(
            "base_run", run_training, tokenizer=tokenizer, output_dir=out_root / "base", seed=args.seed,
            train_reward=toy_ascii_reward,
        )
        report["runs"]["base"] = base
    if "basic" in checks:
        check_basic(base, c)

    if "decode" in checks:
        report["decode"] = timed("decode", check_decode, c, tokenizer, out_root)

    if "order" in checks:
        alt = run_training(
            tokenizer=tokenizer, output_dir=out_root / "order", seed=args.seed, train_reward=toy_ascii_reward_alt
        )
        report["runs"]["order"] = alt
        c.check(
            "order: same seed + different training reward -> identical prompt (uid) sequence per step",
            uids_by_step(alt) == uids_by_step(base),
            {"base": uids_by_step(base), "alt": uids_by_step(alt)},
        )
        c.check(
            "order: completions at step 1 identical (same init, same RNG)",
            alt["record"]["calls"][0]["texts"] == base["record"]["calls"][0]["texts"],
        )
        c.check(
            "order: initial LoRA weights identical for the same seed (set_seed(args.seed) before get_peft_model)",
            max_abs_diff(base["initial_state"], alt["initial_state"]) == 0.0,
        )
        other_seed = run_training(
            tokenizer=tokenizer, output_dir=out_root / "order_seed", seed=args.seed + 1, train_reward=toy_ascii_reward
        )
        report["runs"]["order_seed"] = other_seed
        c.check(
            "order: a different seed gives a different prompt order (shuffle_dataset=True)",
            uids_by_step(other_seed) != uids_by_step(base),
            {"seed+1": uids_by_step(other_seed)},
        )
        c.check(
            "order: a different seed gives different initial LoRA weights",
            max_abs_diff(base["initial_state"], other_seed["initial_state"]) > 0.0,
        )
        data_seed_run = run_training(
            tokenizer=tokenizer,
            output_dir=out_root / "order_data_seed",
            seed=args.seed,
            train_reward=toy_ascii_reward,
            data_seed=args.seed + 999,
        )
        report["runs"]["order_data_seed"] = data_seed_run
        c.check(
            "order: data_seed is ignored by GRPO's RepeatSampler (same seed, different data_seed -> same order)",
            uids_by_step(data_seed_run) == uids_by_step(base),
            {"data_seed": uids_by_step(data_seed_run)},
        )
        no_shuffle = run_training(
            tokenizer=tokenizer,
            output_dir=out_root / "order_no_shuffle",
            seed=args.seed + 1,
            train_reward=toy_ascii_reward,
            shuffle_dataset=False,
        )
        report["runs"]["order_no_shuffle"] = no_shuffle
        expected = {0: ["p000"] * 4 + ["p001"] * 4, 1: ["p002"] * 4 + ["p003"] * 4}
        c.check(
            "order: shuffle_dataset=False -> dataset order, whatever the seed",
            uids_by_step(no_shuffle) == expected,
            {"no_shuffle": uids_by_step(no_shuffle)},
        )

    if "resume" in checks:
        ckpt = out_root / "base" / "checkpoint-1"
        resumed = run_training(
            tokenizer=tokenizer,
            output_dir=out_root / "resume",
            seed=args.seed,
            train_reward=toy_ascii_reward,
            resume_from_checkpoint=str(ckpt),
        )
        report["runs"]["resume"] = resumed
        base_uids, res_uids = uids_by_step(base), uids_by_step(resumed)
        c.check(
            "resume: only step 2 is regenerated and it sees the same prompts as the uninterrupted run",
            sorted(res_uids) == [1] and res_uids.get(1) == base_uids.get(1),
            {"resumed": res_uids, "base": base_uids},
        )
        c.check(
            "resume: completions at step 2 identical (RNG state restored)",
            resumed["record"]["calls"][0]["texts"] == base["record"]["calls"][1]["texts"],
        )
        diff = max_abs_diff(base["final_state"], resumed["final_state"])
        c.check("resume: final adapter weights equal the uninterrupted run (max abs diff)", diff == 0.0, diff)

    if "beta" in checks:
        with_kl = run_training(
            tokenizer=tokenizer, output_dir=out_root / "beta", seed=args.seed, train_reward=toy_ascii_reward, beta=0.04,
            save_steps=None,
        )
        report["runs"]["beta"] = with_kl
        kl_values = [entry.get("kl") for entry in step_logs(with_kl)]
        c.check(
            "beta: kl logged at every step with beta=0.04 (LoRA: reference = adapter disabled)",
            all(v is not None and math.isfinite(v) for v in kl_values),
            kl_values,
        )
        c.check(
            "beta: kl is exactly 0 at step 1 (LoRA B=0 at init, so policy == reference)", kl_values[0] == 0.0, kl_values
        )

    if "eos" in checks:
        # +9.5 on the <|im_end|> logit of a near-uniform 151936-way distribution: roughly half of the 16-token
        # completions stop early, so both the terminated and the truncated paths are exercised.
        eos_run = run_training(
            tokenizer=tokenizer,
            output_dir=out_root / "eos",
            seed=args.seed,
            train_reward=toy_ascii_reward,
            save_steps=None,
            extra_args={
                "generation_kwargs": {"sequence_bias": [[[IM_END_ID], 9.5]]},
                "mask_truncated_completions": True,
            },
        )
        report["runs"]["eos"] = eos_run
        check_eos(eos_run, c, max_completion_length=16)

    if "vllm_sync" in checks:
        report["vllm_sync"] = timed("vllm_sync", check_vllm_sync, c, out_root)

    report["wall_time_total_s"] = time.perf_counter() - t_total
    report["checks"] = c.results
    report["all_ok"] = c.all_ok
    for name, run in report["runs"].items():
        log.info("run %-16s init %.1fs train %.1fs", name, run["init_s"], run["train_s"])
        run.pop("final_state", None)
        run.pop("initial_state", None)
    log.info(
        "import %.1fs, checks %.1fs; %d checks, %s",
        import_s,
        report["wall_time_total_s"],
        len(c.results),
        "ALL PASS" if c.all_ok else "FAILURES",
    )
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return 0 if c.all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
