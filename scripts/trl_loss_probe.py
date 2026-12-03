#!/usr/bin/env python
"""Run TRL's own GRPO advantage and loss code on synthetic tensors (written against trl 1.16.0).

This exists so that an independent reference implementation (``src/rhp/grpo_reference.py``) can be compared with
the *installed* TRL, value and gradient, without vLLM, a tokenizer download or the internet. Nothing in the public
API re-implements TRL's math: every number comes from methods of a real ``GRPOTrainer`` built on a tiny random Qwen2
model (vocabulary 64, hidden 32, 2 layers) with an in-memory word-level tokenizer.

Importable API (inputs on any device; results are returned on CPU; float32 is TRL's working dtype):

``trl_loss_from_logps(per_token_logps, completion_mask, advantages, **kw) -> LossProbeResult``
    TRL's ``GRPOTrainer._compute_loss`` with the policy log-probabilities supplied as a tensor (the model forward is
    replaced by ``per_token_logps``). Returns the loss and d(loss)/d(per_token_logps) (and d/d(entropies) when the
    entropy bonus is on). This isolates ratios, clipping, the KL term and the per-``loss_type`` aggregation.

``trl_loss_from_model(prompt_ids, prompt_mask, completion_ids, completion_mask, advantages, **kw) -> LossProbeResult``
    The same, but the log-probabilities are computed by TRL from the tiny model (fused LM head, temperature scaling);
    returns the loss and the gradients of every trainable parameter.

``trl_advantages(rewards, num_generations, **kw) -> AdvantageProbeResult``
    TRL's ``_generate_and_score_completions`` with generation replaced by fixed completions and the reward functions
    replaced by columns of ``rewards`` (NaN = the function returned ``None``). Returns TRL's advantages, the
    completion mask, ``num_items_in_batch`` and the logged reward metrics.

``probe_model() / probe_tokenizer() / get_probe_trainer(**overrides)``
    The tiny model, tokenizer and cached trainers, so a reference implementation can recompute log-probabilities.

``close()``
    Drops the cached trainers and deletes the probe's one temporary directory (prefix ``trl_loss_probe_``), which
    holds the saved tiny model and every trainer's ``output_dir``. Registered with ``atexit``, so a run leaves nothing
    in the system temp directory; a probe call after ``close()`` starts again in a new directory.

Keyword arguments that are not probe arguments are passed to ``GRPOConfig`` (``loss_type``, ``beta``, ``epsilon``,
``epsilon_high``, ``delta``, ``importance_sampling_level``, ``max_completion_length``, ``temperature``,
``scale_rewards``, ``top_entropy_quantile``, ``off_policy_mask_threshold``, ``use_bias_correction_kl``, ``sapo_*``,
``vespo_*``, ``entropy_coef``, ``reward_weights``, ``multi_objective_aggregation``, ``mask_truncated_completions``...).
Pass every algorithm-relevant field explicitly: TRL defaults change between versions. Probe trainers are cached per
distinct set of overrides (and device), so repeated calls with the same configuration cost one forward/backward.

Probe keywords (not GRPOConfig fields): ``old_per_token_logps``, ``ref_per_token_logps``, ``importance_sampling_ratio``
(switches on TRL's vLLM importance-sampling multiplication for the call), ``sampling_per_token_logps``,
``num_items_in_batch`` (default: ``completion_mask.sum()``), ``entropies`` (logps mode only; default zeros),
``tool_mask``, ``current_gradient_accumulation_steps`` (default 1), ``steps_per_generation`` (default 1) and
``train_mode`` (default True; eval mode skips the gradient-accumulation scaling).

Input contract of ``GRPOTrainer._compute_loss`` (trl/trainer/grpo_trainer.py:3020-3290; see docs/TRL_FACTS.md H):

* ``prompt_ids``, ``prompt_mask``: int64 (B, P), left padded. ``completion_ids``, ``completion_mask``: int64 (B, T),
  right padded; ``completion_mask`` is 1 on real completion tokens (EOS included), 0 on padding.
* ``advantages``: float32 (B,) (or (B, T)); ``num_items_in_batch``: 0-dim int64 tensor, number of mask-1 completion
  tokens in the whole *generation* batch summed over processes (read by dapo, cispo and vespo only).
* optional ``old_per_token_logps`` float32 (B, T) (absent = on-policy: ``per_token_logps.detach()`` is used),
  ``ref_per_token_logps`` (B, T) (required iff ``beta != 0``), ``importance_sampling_ratio`` (B, T) for token-level
  or (B, 1) for sequence-level vLLM IS modes (used iff ``use_vllm`` and ``vllm_importance_sampling_correction``; vespo
  reads it whenever present), ``sampling_per_token_logps`` (B, T) (read only with ``off_policy_mask_threshold``),
  ``tool_mask`` (B, T).

Device: the probe runs on CPU. Set ``RHP_TRL_PROBE_DEVICE=cuda`` to build the probe trainers on the GPU, which
exercises TRL's Triton log-prob kernel (trl/kernels/chunked_logprob.py:48-49) instead of its torch fallback. The CUDA
path has not been run (no GPU on the development laptop): UNVERIFIED.

Import from tests (``scripts/`` is not a package)::

    sys.path.insert(0, str(REPO_ROOT / "scripts")); import trl_loss_probe

Running the file executes a self-test (``python scripts/trl_loss_probe.py``); exit code 0 when every check passes.
The self-test also checks the per-``loss_type`` formulas written in docs/TRL_FACTS.md section C against TRL.
"""
from __future__ import annotations

import argparse
import atexit
import contextlib
import logging
import math
import os
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

log = logging.getLogger("trl_loss_probe")

# Loss types accepted by the installed GRPOTrainer._compute_loss (trl/trainer/grpo_trainer.py:3109-3184).
LOSS_TYPES = ("grpo", "dr_grpo", "dapo", "bnpo", "cispo", "sapo", "luspo", "vespo")
SCALE_REWARDS = ("group", "batch", "none")
VOCAB_SIZE = 64
PAD_ID, EOS_ID = 0, 1
DEVICE_ENV = "RHP_TRL_PROBE_DEVICE"
_SEED = 1234

# GRPOConfig fields the probe always fixes (fp32, no logging/checkpoint side effects). `use_cpu` follows DEVICE_ENV.
_FIXED_ARGS: dict[str, Any] = {
    "bf16": False,
    "fp16": False,
    "report_to": "none",
    "gradient_checkpointing": False,
    "use_vllm": False,
    "save_strategy": "no",
    "logging_steps": 1,
    "disable_tqdm": True,
    "dataloader_num_workers": 0,
    "seed": _SEED,
}
_PROBE_NAMES = {
    "old_per_token_logps",
    "ref_per_token_logps",
    "importance_sampling_ratio",
    "sampling_per_token_logps",
    "num_items_in_batch",
    "entropies",
    "tool_mask",
    "current_gradient_accumulation_steps",
    "steps_per_generation",
    "train_mode",
}

_STATE: dict[str, Any] = {"tmp": None, "model_dir": None, "tokenizer": None, "trainers": {}}


@dataclass
class LossProbeResult:
    """Output of a loss probe. ``grad`` is d(loss)/d(per_token_logps) (logps mode) or ``{param name: grad}``."""

    loss: torch.Tensor
    grad: torch.Tensor | dict[str, torch.Tensor]
    per_token_logps: torch.Tensor
    entropies: torch.Tensor | None
    metrics: dict[str, list[float]] = field(default_factory=dict)
    grad_entropies: torch.Tensor | None = None


@dataclass
class AdvantageProbeResult:
    """TRL's advantages (B,), completion mask (B, T), ``num_items_in_batch`` (0-dim) and logged metrics."""

    advantages: torch.Tensor
    completion_mask: torch.Tensor
    num_items_in_batch: torch.Tensor
    metrics: dict[str, list[float]] = field(default_factory=dict)


# ---------------------------------------------------------------------------------------------------------------------
# Tiny model / tokenizer / trainer
# ---------------------------------------------------------------------------------------------------------------------
def probe_device() -> str:
    """``cpu`` (default) or ``cuda``, from the RHP_TRL_PROBE_DEVICE environment variable."""
    value = os.environ.get(DEVICE_ENV, "cpu").strip().lower()
    if value not in ("cpu", "cuda"):
        raise ValueError(f"{DEVICE_ENV} must be 'cpu' or 'cuda', got {value!r}")
    if value == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"{DEVICE_ENV}=cuda but torch.cuda.is_available() is False")
    return value


def probe_tokenizer():
    """In-memory word-level tokenizer: ids 0 <pad>, 1 <eos>, 2..63 w2..w63. Left padding, as GRPOTrainer expects."""
    if _STATE["tokenizer"] is None:
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast

        vocab = {"<pad>": PAD_ID, "<eos>": EOS_ID, **{f"w{i}": i for i in range(2, VOCAB_SIZE)}}
        backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="w2"))
        backend.pre_tokenizer = pre_tokenizers.Whitespace()
        _STATE["tokenizer"] = PreTrainedTokenizerFast(
            tokenizer_object=backend, pad_token="<pad>", eos_token="<eos>", padding_side="left"
        )
    return _STATE["tokenizer"]


def _scratch_dir() -> Path:
    """The probe's one temporary directory per process: the saved tiny model and every trainer's ``output_dir``."""
    if _STATE["tmp"] is None:
        _STATE["tmp"] = tempfile.TemporaryDirectory(prefix="trl_loss_probe_")
        # The TemporaryDirectory's weakref.finalize has already registered its exit hook, and atexit runs callbacks
        # last-in first-out, so close() deletes the directory first, explicitly (no "Implicitly cleaning up"
        # ResourceWarning). Unregistering first keeps one registration when a directory is re-created after close().
        atexit.unregister(close)
        atexit.register(close)
    return Path(_STATE["tmp"].name)


def close() -> None:
    """Drops the cached trainers and deletes the probe's temporary directory. Idempotent; registered with atexit."""
    tmp = _STATE["tmp"]
    _STATE.update(tmp=None, model_dir=None, trainers={})
    if tmp is not None:
        tmp.cleanup()


def _model_dir() -> Path:
    """Saves the tiny random Qwen2 once per scratch directory.

    The trainer loads the model by path, which a beta>0 reference model needs.
    """
    if _STATE["model_dir"] is None:
        from transformers import GenerationConfig, Qwen2Config, Qwen2ForCausalLM

        path = _scratch_dir() / "model"
        config = Qwen2Config(
            vocab_size=VOCAB_SIZE,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=256,
            tie_word_embeddings=False,
            bos_token_id=None,
            eos_token_id=EOS_ID,
            pad_token_id=PAD_ID,
            initializer_range=0.5,  # large init: peaked, non-uniform token distributions, so ratios move
        )
        torch.manual_seed(_SEED)
        model = Qwen2ForCausalLM(config)
        model.generation_config = GenerationConfig(eos_token_id=EOS_ID, pad_token_id=PAD_ID)
        model.save_pretrained(path)
        probe_tokenizer().save_pretrained(path)
        _STATE["model_dir"] = path
    return _STATE["model_dir"]


def probe_model():
    """The policy model of a default probe trainer (TRL patched its forward with a fused LM head)."""
    return get_probe_trainer().model


def get_probe_trainer(**overrides: Any):
    """A cached GRPOTrainer on the tiny model; ``overrides`` are GRPOConfig fields (plus the probe batch keys)."""
    device = probe_device()
    key = (device, tuple(sorted((k, repr(v)) for k, v in overrides.items())))
    trainers = _STATE["trainers"]
    if key in trainers:
        return trainers[key]

    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    args_kwargs = {
        "output_dir": tempfile.mkdtemp(prefix="trainer_", dir=_scratch_dir()),
        "per_device_train_batch_size": 2,
        "num_generations": 2,
        "gradient_accumulation_steps": 1,
        "max_completion_length": 8,
        "model_init_kwargs": {"dtype": "float32"},
        **_FIXED_ARGS,
        "use_cpu": device == "cpu",
    }
    args_kwargs.update(overrides)
    n_funcs = int(args_kwargs.pop("_n_reward_funcs", 1))
    args = GRPOConfig(**args_kwargs)

    holder: dict[str, Any] = {"rewards": None}

    def make_reward(k: int):
        def reward(prompts, completions, row, **kwargs):
            values = holder["rewards"][torch.as_tensor(row), k]
            return [None if math.isnan(float(v)) else float(v) for v in values]

        reward.__name__ = f"r{k}"
        return reward

    dataset = Dataset.from_dict({"prompt": ["w5 w6 w7"] * 4})
    with _quiet():
        trainer = GRPOTrainer(
            model=str(_model_dir()),
            reward_funcs=[make_reward(k) for k in range(n_funcs)],
            args=args,
            train_dataset=dataset,
            processing_class=probe_tokenizer(),
        )
    trainer._probe_reward_holder = holder
    trainers[key] = trainer
    return trainer


@contextlib.contextmanager
def _quiet():
    """Silence transformers/TRL info chatter while building probe trainers."""
    previous = logging.root.manager.disable
    logging.disable(logging.WARNING)
    try:
        yield
    finally:
        logging.disable(previous)


@contextlib.contextmanager
def _call_context(trainer, *, train_mode: bool, ga_steps: int, steps_per_generation: int, use_vllm: bool):
    """Sets the run-time state that _compute_loss reads, and restores it afterwards."""
    saved = (trainer.args.steps_per_generation, trainer.use_vllm, trainer.model.training)
    trainer.current_gradient_accumulation_steps = ga_steps
    trainer.args.steps_per_generation = steps_per_generation
    trainer.use_vllm = use_vllm
    trainer.model.train(train_mode)
    for mode in ("train", "eval"):
        trainer._metrics[mode].clear()
    try:
        yield
    finally:
        trainer.args.steps_per_generation, trainer.use_vllm, training = saved
        trainer.model.train(training)


def _collect_metrics(trainer) -> dict[str, list[float]]:
    out = {f"{mode}/{k}": list(v) for mode in ("train", "eval") for k, v in trainer._metrics[mode].items()}
    for mode in ("train", "eval"):
        trainer._metrics[mode].clear()
    return out


def _split(kw: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    return {k: v for k, v in kw.items() if k in _PROBE_NAMES}, {k: v for k, v in kw.items() if k not in _PROBE_NAMES}


def _to(value: Any, device: torch.device) -> Any:
    return value.to(device) if isinstance(value, torch.Tensor) else value


def _build_inputs(base: dict[str, torch.Tensor], completion_mask, advantages, extra: dict[str, Any], device):
    inputs = {k: _to(v, device) for k, v in base.items()}
    inputs["completion_mask"] = _to(completion_mask, device)
    inputs["advantages"] = _to(advantages, device)
    n_items = extra.get("num_items_in_batch")
    inputs["num_items_in_batch"] = (
        inputs["completion_mask"].sum() if n_items is None else torch.as_tensor(n_items, device=device)
    )
    for name in (
        "old_per_token_logps",
        "ref_per_token_logps",
        "importance_sampling_ratio",
        "sampling_per_token_logps",
        "tool_mask",
    ):
        if extra.get(name) is not None:
            inputs[name] = _to(extra[name], device)
    return inputs


# ---------------------------------------------------------------------------------------------------------------------
# Public probes
# ---------------------------------------------------------------------------------------------------------------------
def trl_loss_from_logps(
    per_token_logps: torch.Tensor, completion_mask: torch.Tensor, advantages: torch.Tensor, **kw: Any
) -> LossProbeResult:
    """TRL's ``_compute_loss`` with ``per_token_logps`` (B, T) standing in for the policy forward.

    See the module docstring for the probe keywords; everything else is a GRPOConfig field.
    """
    extra, overrides = _split(kw)
    trainer = get_probe_trainer(**overrides)
    device = trainer.accelerator.device
    logps = per_token_logps.detach().to(device).clone().requires_grad_(True)
    entropies = extra.get("entropies")
    if entropies is None:
        entropies = torch.zeros_like(logps)
    else:
        entropies = entropies.detach().to(device).clone().requires_grad_(trainer._entropy_bonus_enabled)
    bsz, t = logps.shape
    base = {
        "prompt_ids": torch.full((bsz, 1), 5, dtype=torch.long),
        "prompt_mask": torch.ones((bsz, 1), dtype=torch.long),
        "completion_ids": torch.full((bsz, t), 7, dtype=torch.long),
    }
    inputs = _build_inputs(base, completion_mask, advantages, extra, device)

    def fake_logps(*args, **kwargs):  # replaces GRPOTrainer._get_per_token_logps_and_entropies for this call
        return logps, entropies, None

    trainer._get_per_token_logps_and_entropies = fake_logps
    try:
        with _call_context(
            trainer,
            train_mode=extra.get("train_mode", True),
            ga_steps=extra.get("current_gradient_accumulation_steps", 1),
            steps_per_generation=extra.get("steps_per_generation", 1),
            use_vllm=extra.get("importance_sampling_ratio") is not None,
        ):
            loss = trainer._compute_loss(trainer.model, inputs)
            metrics = _collect_metrics(trainer)
    finally:
        del trainer._get_per_token_logps_and_entropies  # back to the class method
    grads = torch.autograd.grad(loss, [logps, entropies] if entropies.requires_grad else [logps], allow_unused=True)
    grad_logps = grads[0] if grads[0] is not None else torch.zeros_like(logps)
    grad_entropies = grads[1] if len(grads) > 1 and grads[1] is not None else None
    return LossProbeResult(
        loss=loss.detach().cpu(),
        grad=grad_logps.cpu(),
        per_token_logps=logps.detach().cpu(),
        entropies=entropies.detach().cpu(),
        metrics=metrics,
        grad_entropies=None if grad_entropies is None else grad_entropies.cpu(),
    )


def trl_loss_from_model(
    prompt_ids: torch.Tensor,
    prompt_mask: torch.Tensor,
    completion_ids: torch.Tensor,
    completion_mask: torch.Tensor,
    advantages: torch.Tensor,
    **kw: Any,
) -> LossProbeResult:
    """TRL's ``_compute_loss`` with the log-probabilities computed by TRL from the tiny model.

    Same probe keywords as :func:`trl_loss_from_logps` (``entropies`` is ignored: TRL computes them). Returns the
    gradient of every trainable parameter by name, and the per-token log-probabilities and entropies TRL used.
    """
    extra, overrides = _split(kw)
    trainer = get_probe_trainer(**overrides)
    model = trainer.model
    device = trainer.accelerator.device
    base = {"prompt_ids": prompt_ids, "prompt_mask": prompt_mask, "completion_ids": completion_ids}
    inputs = _build_inputs(base, completion_mask, advantages, extra, device)
    captured: dict[str, torch.Tensor | None] = {}
    original = trainer._get_per_token_logps_and_entropies

    def capture(*args, **kwargs):
        logps, entropies, aux = original(*args, **kwargs)
        captured["logps"] = logps.detach().clone()
        captured["entropies"] = None if entropies is None else entropies.detach().clone()
        return logps, entropies, aux

    trainer._get_per_token_logps_and_entropies = capture
    model.zero_grad(set_to_none=True)
    try:
        with _call_context(
            trainer,
            train_mode=extra.get("train_mode", True),
            ga_steps=extra.get("current_gradient_accumulation_steps", 1),
            steps_per_generation=extra.get("steps_per_generation", 1),
            use_vllm=extra.get("importance_sampling_ratio") is not None,
        ):
            loss = trainer._compute_loss(model, inputs)
            metrics = _collect_metrics(trainer)
    finally:
        del trainer._get_per_token_logps_and_entropies
    loss.backward()
    grads = {
        name: (p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)).cpu()
        for name, p in model.named_parameters()
        if p.requires_grad
    }
    model.zero_grad(set_to_none=True)
    entropies = captured["entropies"]
    return LossProbeResult(
        loss=loss.detach().cpu(),
        grad=grads,
        per_token_logps=captured["logps"].cpu(),
        entropies=None if entropies is None else entropies.cpu(),
        metrics=metrics,
    )


def trl_advantages(
    rewards: torch.Tensor,
    num_generations: int,
    *,
    completion_lengths: list[int] | None = None,
    truncated: list[bool] | None = None,
    **overrides: Any,
) -> AdvantageProbeResult:
    """TRL's advantages for a (N,) or (N, K) reward tensor (rows grouped in blocks of ``num_generations``).

    NaN entries mean "this reward function returned None for this completion". Completion ``i`` has
    ``completion_lengths[i]`` tokens (default 4) and ends with EOS unless ``truncated[i]`` is True, which matters only
    for ``mask_truncated_completions`` and ``num_items_in_batch``. Overrides go to GRPOConfig
    (``scale_rewards``, ``reward_weights``, ``multi_objective_aggregation``, ``mask_truncated_completions``...).
    """
    rewards = torch.as_tensor(rewards, dtype=torch.float32).cpu()
    if rewards.dim() == 1:
        rewards = rewards.unsqueeze(1)
    n, k = rewards.shape
    if n % num_generations:
        raise ValueError(f"{n} rewards are not a whole number of groups of {num_generations}")
    lengths = completion_lengths or [4] * n
    truncated = truncated or [False] * n
    trainer = get_probe_trainer(
        per_device_train_batch_size=n, num_generations=num_generations, _n_reward_funcs=k, **overrides
    )
    trainer._probe_reward_holder["rewards"] = rewards
    completion_ids = [[7] * length if cut else [7] * (length - 1) + [EOS_ID] for length, cut in zip(lengths, truncated)]
    prompt_ids = [[5, 6, 7] for _ in range(n)]

    def fake_generate(prompts):  # replaces GRPOTrainer._generate (tokenize + sample + decode) for this call
        return prompt_ids, completion_ids, None, ["w7"] * n, None, {}, None, None

    inputs = [{"prompt": f"w{5 + i // num_generations}", "row": i} for i in range(n)]
    trainer._generate = fake_generate
    try:
        with _call_context(trainer, train_mode=True, ga_steps=1, steps_per_generation=1, use_vllm=False):
            output = trainer._generate_and_score_completions(inputs)
            metrics = _collect_metrics(trainer)
    finally:
        del trainer._generate
    return AdvantageProbeResult(
        advantages=output["advantages"].cpu(),
        completion_mask=output["completion_mask"].cpu(),
        num_items_in_batch=output["num_items_in_batch"].cpu(),
        metrics=metrics,
    )


# ---------------------------------------------------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------------------------------------------------
def _random_batch(bsz: int = 4, t: int = 6, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    completion_ids = torch.randint(2, VOCAB_SIZE, (bsz, t), generator=g)
    lengths = torch.tensor([t, t - 2, 1, t - 1][:bsz])
    completion_mask = (torch.arange(t).unsqueeze(0) < lengths.unsqueeze(1)).long()
    completion_ids = completion_ids.masked_fill(completion_mask == 0, PAD_ID)
    prompt_ids = torch.randint(2, VOCAB_SIZE, (bsz, 3), generator=g)
    prompt_mask = torch.ones_like(prompt_ids)
    prompt_ids[0, 0], prompt_mask[0, 0] = PAD_ID, 0  # one left-padded prompt
    advantages = torch.tensor([1.0, -0.5, 0.25, -1.5][:bsz])
    return prompt_ids, prompt_mask, completion_ids, completion_mask, advantages


def _doc_formula_loss(
    logps: torch.Tensor,
    mask: torch.Tensor,
    advantages: torch.Tensor,
    cfg: dict[str, Any],
    *,
    old: torch.Tensor | None = None,
    ref: torch.Tensor | None = None,
    is_ratio: torch.Tensor | None = None,
    n_items: float | None = None,
    ga: int = 1,
    spg: int = 1,
    train_mode: bool = True,
) -> torch.Tensor:
    """docs/TRL_FACTS.md section C(ii)-(iv) transcribed from the document, for checking the document against TRL.

    Single process. Not used by the public probes, which only ever call TRL.
    """
    loss_type = cfg["loss_type"]
    beta = cfg.get("beta", 0.0)
    eps_low = cfg.get("epsilon", 0.2)
    eps_high = eps_low if cfg.get("epsilon_high") is None else cfg["epsilon_high"]
    m = mask.to(logps.dtype)
    a = advantages.to(logps.dtype).unsqueeze(1)
    old = logps.detach() if old is None else old
    log_ratio = logps - old
    if cfg.get("importance_sampling_level", "token") == "token":
        log_w = log_ratio
    else:  # sequence: masked mean of the token log-ratios, one weight per sequence
        log_w = ((log_ratio * m).sum(-1) / m.sum(-1).clamp(min=1.0)).unsqueeze(1)
    ratio = torch.exp(log_w)

    if loss_type == "cispo":
        per_tok = -ratio.clamp(max=eps_high).detach() * a * logps
    elif loss_type in ("grpo", "bnpo", "dr_grpo", "dapo", "luspo"):
        unclipped = ratio if cfg.get("delta") is None else ratio.clamp(max=cfg["delta"])
        per_tok = -torch.minimum(unclipped * a, ratio.clamp(1 - eps_low, 1 + eps_high) * a)
    elif loss_type == "sapo":
        tau = torch.where(
            a > 0,
            torch.full_like(a, cfg.get("sapo_temperature_pos", 1.0)),
            torch.full_like(a, cfg.get("sapo_temperature_neg", 1.05)),
        )
        per_tok = -(torch.sigmoid(tau * (ratio - 1)) * 4 / tau) * a
    elif loss_type == "vespo":
        with torch.no_grad():  # phi only rescales the gradient
            low = math.log(1e-8)
            seq = (log_ratio.clamp(-20.0, 20.0) * m).sum(-1, keepdim=True)
            if is_ratio is not None:
                seq = seq + torch.log(is_ratio).clamp(low, 20.0).sum(-1, keepdim=True)
            log_w_seq = seq.clamp(low, 20.0)
            nonneg = a >= 0
            k = torch.where(nonneg, torch.full_like(a, cfg.get("vespo_k_pos", 2.0)), cfg.get("vespo_k_neg", 3.0))
            lam = torch.where(
                nonneg, torch.full_like(a, cfg.get("vespo_lambda_pos", 3.0)), cfg.get("vespo_lambda_neg", 2.0)
            ).clamp(min=1e-4)
            phi = torch.exp(lam + k * log_w_seq - lam * torch.exp(log_w_seq))
            phi = phi.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
        per_tok = -phi * a * logps
    else:
        raise ValueError(loss_type)

    if is_ratio is not None and loss_type != "vespo":
        per_tok = per_tok * is_ratio  # vLLM importance-sampling correction, policy term only
    if beta != 0.0:
        diff = ref - logps
        kl = torch.exp(diff) - diff - 1  # k3 estimator of KL(pi_theta || pi_ref)
        if cfg.get("use_bias_correction_kl", True):
            kl = kl * ratio  # the ratio is differentiable: adds kl * dlogp to the gradient even on-policy
        per_tok = per_tok + beta * kl

    acc = ga if train_mode else 1
    if loss_type in ("grpo", "sapo"):
        return ((per_tok * m).sum(-1) / m.sum(-1).clamp(min=1.0)).mean() / acc
    if loss_type == "bnpo":
        return (per_tok * m).sum() / m.sum().clamp(min=1.0) / acc
    if loss_type == "dr_grpo":
        return (per_tok * m).sum() / (logps.size(0) * cfg["max_completion_length"]) / acc
    if loss_type in ("dapo", "cispo", "vespo"):
        total = float(m.sum()) if n_items is None else float(n_items)
        normalizer = max(total, 1.0) / 1  # / num_processes
        if train_mode:
            normalizer = normalizer * ga / spg
        return (per_tok * m).sum() / normalizer
    return (per_tok * m).sum(-1).mean() / acc  # luspo


def self_test() -> list[tuple[str, bool, str]]:
    results: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: Any = "") -> None:
        results.append((name, bool(ok), str(detail)))
        log.info("%s %s %s", "PASS" if ok else "FAIL", name, detail)

    dev = torch.device(probe_device())
    prompt_ids, prompt_mask, completion_ids, completion_mask, advantages = _random_batch()
    base_cfg = {"epsilon": 0.2, "epsilon_high": 0.28, "max_completion_length": 8, "temperature": 1.0}
    n_tok = completion_mask.sum()

    # 1. TRL's fused log-probs equal an independent log_softmax(logits / T) of the same model.
    for temperature in (1.0, 0.7):
        cfg = {**base_cfg, "loss_type": "dapo", "beta": 0.0, "temperature": temperature}
        res = trl_loss_from_model(prompt_ids, prompt_mask, completion_ids, completion_mask, advantages, **cfg)
        model = get_probe_trainer(**cfg).model
        with torch.no_grad():
            ids = torch.cat([prompt_ids, completion_ids], 1).to(dev)
            att = torch.cat([prompt_mask, completion_mask], 1).to(dev)
            logits = model(input_ids=ids, attention_mask=att).logits[:, prompt_ids.size(1) - 1 : -1] / temperature
            logits = logits.float().cpu()
            ref = torch.log_softmax(logits, -1).gather(-1, completion_ids.unsqueeze(-1)).squeeze(-1)
            ent = -(torch.softmax(logits, -1) * torch.log_softmax(logits, -1)).sum(-1)
        m = completion_mask.bool()
        check(
            f"fused log-probs == log_softmax(logits/{temperature}) on mask tokens",
            torch.allclose(res.per_token_logps[m], ref[m], atol=1e-5),
            float((res.per_token_logps[m] - ref[m]).abs().max()),
        )
        check(f"log-probs are exactly 0 on padding (T={temperature})", bool((res.per_token_logps[~m] == 0).all()))
        check(
            f"entropies == entropy of softmax(logits/{temperature})",
            torch.allclose(res.entropies[m], ent[m], atol=1e-4),
            float((res.entropies[m] - ent[m]).abs().max()),
        )

    # 2. Model mode and logps mode agree (value and chain rule) for every loss type, beta in {0, 0.04}.
    g = torch.Generator().manual_seed(1)
    for loss_type in LOSS_TYPES:
        for beta in (0.0, 0.04):
            level = "sequence" if loss_type == "luspo" else "token"
            cfg = {**base_cfg, "loss_type": loss_type, "beta": beta, "importance_sampling_level": level}
            trainer = get_probe_trainer(**cfg)
            ids = torch.cat([prompt_ids, completion_ids], 1).to(dev)
            att = torch.cat([prompt_mask, completion_mask], 1).to(dev)
            with torch.no_grad():
                logps_now, _, _ = trainer._get_per_token_logps_and_entropies(
                    trainer.model, ids, att, completion_ids.size(1)
                )
            logps_now = logps_now.cpu()
            old = (logps_now + 0.3 * torch.randn(logps_now.shape, generator=g)) * completion_mask
            ref = (logps_now + 0.2 * torch.randn(logps_now.shape, generator=g)) * completion_mask
            extra = {"old_per_token_logps": old, "ref_per_token_logps": ref if beta else None}
            from_model = trl_loss_from_model(
                prompt_ids, prompt_mask, completion_ids, completion_mask, advantages, **extra, **cfg
            )
            from_logps = trl_loss_from_logps(from_model.per_token_logps, completion_mask, advantages, **extra, **cfg)
            same_value = torch.allclose(from_model.loss, from_logps.loss, atol=1e-6, rtol=1e-5)
            # chain rule: dL/dtheta = (dlogps/dtheta)^T dL/dlogps
            model = trainer.model
            params = [p for p in model.parameters() if p.requires_grad]
            logps_graph, _, _ = trainer._get_per_token_logps_and_entropies(model, ids, att, completion_ids.size(1))
            chain = torch.autograd.grad(logps_graph, params, grad_outputs=from_logps.grad.to(dev), allow_unused=True)
            names = [n for n, p in model.named_parameters() if p.requires_grad]
            diffs = []
            for c, p, name in zip(chain, params, names):
                c = torch.zeros_like(p) if c is None else c
                diffs.append(float((c.cpu() - from_model.grad[name]).abs().max()))
            worst = max(diffs)
            check(
                f"{loss_type:7s} beta={beta}: model-mode loss == logps-mode loss and grads obey the chain rule",
                same_value and worst < 1e-5 and math.isfinite(float(from_model.loss)),
                f"loss {float(from_model.loss):.6g} vs {float(from_logps.loss):.6g}, max grad diff {worst:.2e}",
            )

    # 3. Hand-checkable on-policy DAPO: coef_1 = 1 so loss = -sum(A * M) / N and dL/dlogp = -A * M / N.
    logps = -torch.rand(completion_mask.shape, generator=g) * completion_mask
    res = trl_loss_from_logps(logps, completion_mask, advantages, loss_type="dapo", beta=0.0, **base_cfg)
    expected = -(advantages.unsqueeze(1) * completion_mask).sum() / n_tok
    check(
        "dapo on-policy value = -sum(A*M)/N",
        torch.allclose(res.loss, expected, atol=1e-7),
        (float(res.loss), float(expected)),
    )
    check(
        "dapo on-policy grad = -A*M/N",
        torch.allclose(res.grad, -(advantages.unsqueeze(1) * completion_mask) / n_tok, atol=1e-7),
    )

    # 4. dapo normalizer uses num_items_in_batch * GA / steps_per_generation (train) and ignores GA in eval.
    res2 = trl_loss_from_logps(
        logps, completion_mask, advantages, loss_type="dapo", beta=0.0, num_items_in_batch=40,
        current_gradient_accumulation_steps=4, steps_per_generation=2, **base_cfg,
    )
    check("dapo normalizer = num_items * GA / spg", torch.allclose(res2.loss, expected * n_tok / 80.0, atol=1e-7))
    res3 = trl_loss_from_logps(
        logps, completion_mask, advantages, loss_type="grpo", beta=0.0, current_gradient_accumulation_steps=4,
        **base_cfg,
    )
    res4 = trl_loss_from_logps(
        logps, completion_mask, advantages, loss_type="grpo", beta=0.0, current_gradient_accumulation_steps=4,
        train_mode=False, **base_cfg,
    )
    check("grpo loss is divided by GA in train mode only", torch.allclose(res3.loss * 4, res4.loss, atol=1e-7))

    # 4b. TRL scales the loss for gradient accumulation itself and switches off transformers' own GA division:
    # GRPOTrainer.loss_is_scaled_for_ga = True (grpo_trainer.py:285); with transformers < 5.19 _BaseTrainer sets
    # model_accepts_loss_kwargs=False and a non-None compute_loss_func (base_trainer.py:75-79), which skips the
    # `loss / current_gradient_accumulation_steps` in transformers' Trainer.training_step.
    import transformers
    from packaging.version import Version

    t0 = get_probe_trainer(loss_type="dapo", beta=0.0, **base_cfg)
    if Version(transformers.__version__) < Version("5.19.0"):
        no_double = (
            t0.loss_is_scaled_for_ga is True and not t0.model_accepts_loss_kwargs and t0.compute_loss_func is not None
        )
    else:
        no_double = t0.loss_is_scaled_for_ga is True
    check(
        "transformers' Trainer.training_step does not divide TRL's loss by GA a second time",
        no_double,
        (transformers.__version__, t0.loss_is_scaled_for_ga, t0.model_accepts_loss_kwargs, t0.compute_loss_func),
    )

    # 5. All-masked micro-batch: finite zero loss and zero gradient for every loss type.
    zero_mask = torch.zeros_like(completion_mask)
    for loss_type in LOSS_TYPES:
        level = "sequence" if loss_type == "luspo" else "token"
        res = trl_loss_from_logps(
            logps, zero_mask, advantages, loss_type=loss_type, beta=0.04, importance_sampling_level=level,
            ref_per_token_logps=logps * 0.5, num_items_in_batch=0, **base_cfg,
        )
        check(
            f"{loss_type:7s}: all-masked batch -> loss 0, grad 0",
            float(res.loss) == 0.0 and float(res.grad.abs().max()) == 0.0,
            (float(res.loss), float(res.grad.abs().max())),
        )

    # 5b. KL term: k3 estimator; with use_bias_correction_kl=True (TRL default) it is multiplied by the
    # (differentiable) ratio coef_1, which adds kl * dlogp to the gradient even on-policy.
    ref_logps = (logps - 0.3 * torch.rand(logps.shape, generator=g)) * completion_mask
    kl = torch.exp(ref_logps - logps) - (ref_logps - logps) - 1
    zero_adv = torch.zeros_like(advantages)
    for bias_correction in (True, False):
        res = trl_loss_from_logps(
            logps, completion_mask, zero_adv, loss_type="dapo", beta=0.04, ref_per_token_logps=ref_logps,
            use_bias_correction_kl=bias_correction, **base_cfg,
        )
        grad_kl = (1 - torch.exp(ref_logps - logps)) + (kl if bias_correction else 0.0)
        check(
            f"KL k3 value and gradient (use_bias_correction_kl={bias_correction})",
            torch.allclose(res.loss, 0.04 * (kl * completion_mask).sum() / n_tok, atol=1e-7)
            and torch.allclose(res.grad, 0.04 * grad_kl * completion_mask / n_tok, atol=1e-7),
        )

    # 6. Unknown loss types are rejected by TRL itself (only when the loss is computed, not by GRPOConfig).
    try:
        trl_loss_from_logps(logps, completion_mask, advantages, loss_type="not_a_loss", **base_cfg)
        check("unknown loss_type raises ValueError", False)
    except ValueError as exc:
        check("unknown loss_type raises ValueError", "Unknown loss type" in str(exc), exc)

    # 7. The formulas of docs/TRL_FACTS.md section C reproduce TRL, value and gradient, off-policy (clipping active),
    # with GA=2 / steps_per_generation=4 / num_items_in_batch != local token count, a zero-length row, A=0 rows,
    # beta in {0, 0.04}, token and sequence importance sampling, vLLM IS ratios of both shapes, and two-sided delta.
    gd = torch.Generator().manual_seed(7)
    b, t = 6, 7
    lengths = torch.tensor([7, 4, 0, 5, 1, 6])
    mask = (torch.arange(t).unsqueeze(0) < lengths.unsqueeze(1)).long()
    adv = torch.tensor([1.0, -0.5, 0.3, -1.5, 0.0, 0.7])
    lp = (-3.0 * torch.rand((b, t), generator=gd)) * mask
    old_lp = (lp + 0.3 * torch.randn((b, t), generator=gd)) * mask
    ref_lp = (lp + 0.2 * torch.randn((b, t), generator=gd)) * mask
    is_tok = torch.where(mask.bool(), 0.5 + 1.5 * torch.rand((b, t), generator=gd), torch.ones(b, t))
    is_seq = 0.5 + 1.5 * torch.rand((b, 1), generator=gd)
    run = {"ga": 2, "spg": 4, "n_items": 3 * int(mask.sum())}

    scenarios: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    for loss_type in LOSS_TYPES:
        for beta in (0.0, 0.04):
            scenarios.append((f"{loss_type} beta={beta} token", {"loss_type": loss_type, "beta": beta}, {}))
        if loss_type != "vespo":
            scenarios.append(
                (
                    f"{loss_type} beta=0.04 sequence-level IS",
                    {"loss_type": loss_type, "beta": 0.04, "importance_sampling_level": "sequence"},
                    {},
                )
            )
    for loss_type in ("dapo", "grpo", "vespo"):
        scenarios.append((f"{loss_type} vLLM IS ratio (B,T)", {"loss_type": loss_type, "beta": 0.04}, {"is": is_tok}))
        scenarios.append((f"{loss_type} vLLM IS ratio (B,1)", {"loss_type": loss_type, "beta": 0.0}, {"is": is_seq}))
    scenarios += [
        ("grpo two-sided delta=1.25", {"loss_type": "grpo", "beta": 0.0, "delta": 1.25}, {}),
        ("dapo eval mode", {"loss_type": "dapo", "beta": 0.04}, {"train_mode": False}),
        ("dr_grpo eval mode", {"loss_type": "dr_grpo", "beta": 0.0}, {"train_mode": False}),
        (
            "sapo custom temperatures",
            {"loss_type": "sapo", "beta": 0.0, "sapo_temperature_pos": 0.5, "sapo_temperature_neg": 2.0},
            {},
        ),
        ("vespo custom gamma", {"loss_type": "vespo", "beta": 0.0, "vespo_k_pos": 1.5, "vespo_lambda_pos": 2.5}, {}),
        (
            "dapo use_bias_correction_kl=False",
            {"loss_type": "dapo", "beta": 0.04, "use_bias_correction_kl": False},
            {},
        ),
    ]

    for label, cfg_extra, opts in scenarios:
        cfg = {**base_cfg, **cfg_extra}
        train_mode = opts.get("train_mode", True)
        is_ratio = opts.get("is")
        res = trl_loss_from_logps(
            lp, mask, adv, old_per_token_logps=old_lp,
            ref_per_token_logps=ref_lp if cfg.get("beta") else None,
            importance_sampling_ratio=is_ratio, num_items_in_batch=run["n_items"],
            current_gradient_accumulation_steps=run["ga"], steps_per_generation=run["spg"],
            train_mode=train_mode, **cfg,
        )
        x = lp.clone().requires_grad_(True)
        doc = _doc_formula_loss(
            x, mask, adv, cfg, old=old_lp, ref=ref_lp, is_ratio=is_ratio, n_items=run["n_items"],
            ga=run["ga"], spg=run["spg"], train_mode=train_mode,
        )
        (doc_grad,) = torch.autograd.grad(doc, [x])
        value_ok = torch.allclose(res.loss, doc.detach(), atol=1e-6, rtol=1e-5)
        grad_ok = torch.allclose(res.grad, doc_grad, atol=1e-6, rtol=1e-5)
        grad_diff = float((res.grad - doc_grad).abs().max())
        check(
            f"doc formula == TRL: {label}",
            value_ok and grad_ok and math.isfinite(float(res.loss)),
            f"loss {float(res.loss):.6g} vs {float(doc):.6g}, max grad diff {grad_diff:.1e}",
        )
    clipped = trl_loss_from_logps(
        lp, mask, adv, old_per_token_logps=old_lp, loss_type="dapo", beta=0.0, num_items_in_batch=run["n_items"],
        **base_cfg,
    ).metrics
    check(
        "the off-policy scenarios really exercise clipping (clip_ratio/region_mean > 0)",
        clipped.get("train/clip_ratio/region_mean", [0.0])[0] > 0.0,
        {k: v for k, v in clipped.items() if "clip_ratio" in k},
    )

    # 8. Advantages: group / batch / none on a hand example, zero-variance group, NaN handling, weights.
    r = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    group_means = torch.tensor([0.25] * 4 + [1.0] * 4)
    group_std = 0.5  # unbiased std of [1, 0, 0, 0]
    adv_g = trl_advantages(r, 4, scale_rewards="group")
    exp = (r - group_means) / torch.tensor([group_std + 1e-4] * 4 + [1e-4] * 4)
    check(
        "advantages group: (r - mean_g) / (std_g + 1e-4), Bessel std",
        torch.allclose(adv_g.advantages, exp, atol=1e-6),
        adv_g.advantages.tolist(),
    )
    zero_std = adv_g.metrics["train/frac_reward_zero_std"]
    check("frac_reward_zero_std = fraction of completions in zero-std groups", zero_std == [0.5], zero_std)
    adv_b = trl_advantages(r, 4, scale_rewards="batch")
    exp_b = (r - group_means) / (float(torch.std(r)) + 1e-4)
    check(
        "advantages batch: (r - mean_g) / (std_batch + 1e-4)",
        torch.allclose(adv_b.advantages, exp_b, atol=1e-6),
        adv_b.advantages.tolist(),
    )
    zero_std = adv_b.metrics["train/frac_reward_zero_std"]
    check("frac_reward_zero_std with scale_rewards=batch reflects the batch std only", zero_std == [0.0], zero_std)
    adv_n = trl_advantages(r, 4, scale_rewards="none")
    check("advantages none: r - mean_g", torch.allclose(adv_n.advantages, r - group_means, atol=1e-7))
    zero_std = adv_n.metrics["train/frac_reward_zero_std"]
    check("frac_reward_zero_std with scale_rewards=none still uses the group std", zero_std == [0.5], zero_std)
    rk = torch.stack([r, torch.full_like(r, float("nan"))], 1)
    rk[0, 1] = 5.0
    adv_w = trl_advantages(rk, 4, scale_rewards="group", reward_weights=[1.0, 0.0])
    check(
        "weight-0 function (with NaNs) does not change advantages",
        torch.allclose(adv_w.advantages, adv_g.advantages, atol=1e-6),
    )
    logged = adv_w.metrics["train/rewards/r1/mean"]
    check("weight-0 function is still logged (nanmean over non-None)", logged == [5.0], logged)
    logged = adv_w.metrics["train/reward"]
    check("logged reward = mean of the weighted sum", abs(logged[0] - float(r.mean())) < 1e-6, logged)
    r_nan = torch.tensor([float("nan"), 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    adv_nan = trl_advantages(r_nan, 4, scale_rewards="group")
    rest = r_nan[1:4]
    exp_rest = (rest - rest.mean()) / (torch.std(rest) + 1e-4)
    check(
        "an unscorable completion (all functions None) gets advantage 0 and is excluded from its group's mean/std",
        float(adv_nan.advantages[0]) == 0.0 and torch.allclose(adv_nan.advantages[1:4], exp_rest, atol=1e-6),
        adv_nan.advantages.tolist(),
    )
    # A None from the *weighted* function next to a number from a weight-0 function is NOT unscorable: nansum turns
    # it into reward 0 (grpo_trainer.py:2759-2764), so the completion competes in its group with reward 0.
    r_mixed = torch.stack([r_nan, torch.zeros_like(r_nan)], 1)
    adv_mixed = trl_advantages(r_mixed, 4, scale_rewards="none", reward_weights=[1.0, 0.0])
    exp_mixed = torch.tensor([0.0, 1.0, 0.0, 0.0]) - 0.25
    check(
        "None from the weighted function + a number from a weight-0 function -> reward 0, not excluded",
        torch.allclose(adv_mixed.advantages[:4], exp_mixed, atol=1e-6),
        adv_mixed.advantages[:4].tolist(),
    )
    norm_sum = trl_advantages(
        rk, 4, multi_objective_aggregation="normalize_then_sum", scale_rewards="none", reward_weights=[1.0, 0.0]
    )
    per_fn = (r.view(2, 4) - r.view(2, 4).mean(1, keepdim=True)) / (r.view(2, 4).std(1, keepdim=True) + 1e-4)
    per_fn = per_fn.flatten()
    exp_ns = (per_fn - per_fn.mean()) / (per_fn.std() + 1e-4)
    check(
        "normalize_then_sum: per-function group z-scores, weighted sum, batch z-score (scale_rewards ignored)",
        torch.allclose(norm_sum.advantages, exp_ns, atol=1e-5),
        norm_sum.advantages.tolist(),
    )
    trunc = trl_advantages(
        r, 4, mask_truncated_completions=True, truncated=[True] + [False] * 7, completion_lengths=[4] * 8
    )
    check(
        "mask_truncated_completions zeroes the mask row and removes it from num_items_in_batch",
        int(trunc.completion_mask[0].sum()) == 0 and int(trunc.num_items_in_batch) == 28,
        (trunc.completion_mask.sum(1).tolist(), int(trunc.num_items_in_batch)),
    )
    check(
        "a truncated completion keeps its advantage (masking happens in the loss only)",
        torch.allclose(trunc.advantages, adv_g.advantages, atol=1e-6),
        trunc.advantages.tolist(),
    )
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # the probe never needs the Hub
    start = time.perf_counter()
    results = self_test()
    failed = [name for name, ok, _ in results if not ok]
    elapsed = time.perf_counter() - start
    log.info("%d checks, %d failed, device %s, %.1f s", len(results), len(failed), probe_device(), elapsed)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
