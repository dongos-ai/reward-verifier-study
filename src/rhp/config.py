"""Run configuration (SPEC 7): typed schema, YAML loading, overrides, validation, GRPOConfig mapping.

A config file is YAML with the sections `run`, `model`, `task`, `grpo`, `generation`, `logging` and
`eval` (dataclasses below; every field has the SPEC 7 default and a comment saying what it does).
Loading rules:

* `base_config: PATH` at the top of a file names a parent config; the child is deep-merged over it
  (mappings merge key by key, every other value, lists included, is replaced). A relative PATH is
  looked up next to the declaring file first, then under the repository root, so both
  `configs/smoke_gpu.yaml: base_config: base.yaml` and `configs/grids/main.yaml: base_config:
  configs/base.yaml` work. Chains may be nested; cycles are errors.
* Overrides `section.key=value` (the CLI's `--set`) are applied after the chain. The value is parsed
  as YAML (`0.05`, `true`, `null`, `{step: 150, to: patched}`) and then coerced to the field type.
* Every unknown key, at any level, is an error. So is every value of the wrong type. Floats also
  accept a string that parses as a float, because PyYAML reads `1e-4` (no dot) as a string under YAML
  1.1; write `1.0e-4` to stay unambiguous.
* Top-level keys starting with `_` are outputs that rhp.train writes into `config.resolved.yaml`
  (`_provenance`, `_derived`, `_grpo_kwargs`, `_grpo_config`, `_data`, `_runtime`); they are ignored on
  load, so a resolved config can be loaded again (for example to check a resume).
* `model.revision: null` means the commit PINNED_REVISIONS holds for `model.name` (PREREG 5.1); it is
  filled in when the section is built, so a resolved config always records the commit, and a run that
  only overrides `model.name` (the 0.5B pilots) gets that model's own pin.

`validate` checks every field and the cross-field constraints (batch divisibility, verifier names,
the verifier-switch schedule, snapshot/eval alignment) and raises ConfigError listing all problems.

`grpo_config_kwargs` is the explicit mapping onto trl.GRPOConfig (TRL 1.16.0 field names, verified in
docs/TRL_FACTS.md section A). It sets every field that changes the algorithm, the sampler, the data
order or what is logged, never relying on a TRL default (defaults changed between TRL versions,
TRL_FACTS A.1). `to_grpo_config` builds the GRPOConfig and checks the derived batch geometry; it is the
only function here that imports TRL.

Light module (SPEC 1): standard library, PyYAML and light rhp modules only.
"""
from __future__ import annotations

import copy
import dataclasses
import logging
import math
import re
import types
import typing
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from rhp.countdown import TaskConfig
from rhp.rewards import VerifierSwitch
from rhp.verifiers import POLICIES

__all__ = [
    "ATTENTION_BACKENDS",
    "Config",
    "ConfigError",
    "Derived",
    "EvalSection",
    "GenerationSection",
    "GrpoSection",
    "IS_MODES",
    "LORA_SYNC_MODES",
    "LOSS_TYPES",
    "LoggingSection",
    "LoraSection",
    "ModelSection",
    "PINNED_REVISIONS",
    "PROMPT_TOKEN_ALLOWANCE",
    "RESOLVED_OUTPUT_KEYS",
    "REPO_ROOT",
    "RunSection",
    "SCALE_REWARDS",
    "TaskSection",
    "apply_overrides",
    "build_config",
    "config_to_dict",
    "deep_merge",
    "grpo_config_kwargs",
    "load_config",
    "load_raw_config",
    "parse_override",
    "run_dir_for",
    "to_grpo_config",
    "validate",
]

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]

# Values TRL 1.16.0 accepts but only checks at the first training step (docs/TRL_FACTS.md 0.8), so
# they are validated here instead.
LOSS_TYPES = ("grpo", "dr_grpo", "dapo", "bnpo", "cispo", "sapo", "luspo", "vespo")  # grpo_trainer.py:3109-3184
SCALE_REWARDS = ("group", "batch", "none")  # grpo_config.py:1078, grpo_trainer.py:2780-2783
IS_MODES = ("token_truncate", "token_mask", "sequence_truncate", "sequence_mask")  # grpo_trainer.py:2672-2703
LR_SCHEDULERS = ("constant", "constant_with_warmup", "linear", "cosine")
OPTIMIZERS = ("adamw_torch", "adamw_torch_fused")
POLICY_NAMES = tuple(POLICIES)
DTYPES = ("bfloat16", "float32")
ATTN_IMPLEMENTATIONS = ("sdpa", "eager")
# vLLM 0.31.0 attention backends usable on sm_120 without nvcc (docs/ENV_NOTES.md 3.2, R3, R4);
# FLASHINFER compiles at run time and is rejected on purpose.
ATTENTION_BACKENDS = ("FLASH_ATTN", "TRITON_ATTN", "FLEX_ATTENTION")
LORA_SYNC_MODES = ("out_of_place", "trl_merge")
SLEEP_MODES = ("auto", True, False)
# Countdown prompts are 110-118 tokens with the Qwen2.5 chat template (TRL_FACTS A.2); the
# configured vLLM context must hold this allowance plus max_completion_length. rhp.train also checks
# the exact longest training prompt with the real tokenizer before training.
PROMPT_TOKEN_ALLOWANCE = 128
# Hub commits the tokenizer, the trainer's model and vLLM's copy are loaded at (PREREG 5.1; the same
# commits as configs/baselines.yaml models.*.revision and the Makefile's REVISION, which the GSM8K gate
# validates). A model.name missing here must set model.revision to a full commit SHA itself.
PINNED_REVISIONS: Mapping[str, str] = types.MappingProxyType({
    "Qwen/Qwen2.5-1.5B-Instruct": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    "Qwen/Qwen2.5-0.5B-Instruct": "7ae557604adf67be50417f59c2c2f167def9a775",
})
_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
_GRID_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
# Top-level keys of config.resolved.yaml that rhp.train writes and the loader ignores.
RESOLVED_OUTPUT_KEYS = frozenset({"_provenance", "_derived", "_grpo_kwargs", "_grpo_config", "_data", "_runtime"})
_MAX_SEED = 2**32  # numpy's legacy global seed (transformers/accelerate set_seed) must be < 2**32


class ConfigError(ValueError):
    """A config file, an override or a field value is invalid; the message lists every problem."""

    def __init__(self, problems: Sequence[str]) -> None:
        self.problems = list(problems)
        super().__init__("invalid configuration:\n  - " + "\n  - ".join(self.problems))


# ----------------------------------------------------------------------------------------------
# Schema (SPEC 7). Field comments say what each value does; "TRL:" names the GRPOConfig field.


@dataclass(frozen=True)
class RunSection:
    """Identity of the run; together they name the run directory (SPEC 6)."""

    grid: str = "main"  # grid name, first path component below out_root
    verifier: str = "gold"  # training verifier: gold | leaky | patched | patched2 (rhp.verifiers.POLICIES)
    seed: int = 0  # run seed: training data order, LoRA init, sampling (TRL: seed, data_seed)
    out_root: str = "runs"  # root of all run directories, relative to the working directory
    # Mid-run patch arm, e.g. {step: 150, to: patched}: the first `step` optimizer updates are
    # trained under `verifier`, every later one under `to` (convention in rhp.rewards.VerifierSwitch).
    verifier_switch: VerifierSwitch | None = None


@dataclass(frozen=True)
class LoraSection:
    """LoRA adapter (peft.LoraConfig), the only trained parameters."""

    r: int = 32  # rank
    alpha: int = 64  # lora_alpha; the update is scaled by alpha / r
    dropout: float = 0.0  # lora_dropout (0 keeps the training forward pass equal to the sampling one)
    target_modules: str | list[str] = "all-linear"  # PEFT's all-linear excludes lm_head (TRL rejects it)


@dataclass(frozen=True)
class ModelSection:
    """Base model and adapter."""

    name: str = "Qwen/Qwen2.5-1.5B-Instruct"  # Hub id of the policy (and of the tokenizer)
    # Hub commit of `name` for the tokenizer, the trainer's weights and vLLM's copy. null (None) is
    # replaced by PINNED_REVISIONS[name] when the section is built; validate() rejects anything but a
    # full commit SHA, and for a pinned model anything but its pin.
    revision: str | None = None
    # Weight dtype of the trainer's copy (passed as `dtype`; TRL's `torch_dtype` route silently
    # loads float32, TRL_FACTS 0.2). bfloat16 needs generation.lora_sync: out_of_place (F.3).
    dtype: str = "bfloat16"
    attn_implementation: str = "sdpa"  # HF attention kernel of the trainer's forward passes
    # A random 2-layer Qwen2 with the real vocabulary (from `name`'s config), for CPU smoke tests.
    tiny_random: bool = False
    lora: LoraSection = field(default_factory=LoraSection)

    def __post_init__(self) -> None:
        if self.revision is None and self.name in PINNED_REVISIONS:
            object.__setattr__(self, "revision", PINNED_REVISIONS[self.name])  # frozen: set once, at build


@dataclass(frozen=True)
class TaskSection:
    """Countdown instance distribution (rhp.countdown.TaskConfig) and the held-out test set."""

    n_numbers: int = 3  # numbers per puzzle (3 or 4)
    num_min: int = 1  # smallest number
    num_max: int = 100  # largest number
    target_min: int = 10  # smallest target
    target_max: int = 999  # largest target (setting A = 999, setting B = 100; docs/DIFFICULTY.md)
    test_n: int = 500  # held-out instances (test_set.jsonl); their keys never appear in training
    test_seed: int = 1234  # fixed across runs, so every run of a task setting shares its test set


@dataclass(frozen=True)
class GrpoSection:
    """The GRPO algorithm (mapped onto trl.GRPOConfig by grpo_config_kwargs)."""

    steps: int = 300  # optimizer steps; each uses fresh prompts (TRL: max_steps)
    prompts_per_step: int = 16  # unique prompts per optimizer step
    num_generations: int = 8  # completions per prompt, the GRPO group size G (TRL: num_generations)
    max_completion_length: int = 512  # generation budget in tokens (TRL: max_completion_length)
    temperature: float = 1.0  # sampling temperature; the loss's log-probs use the same value
    top_p: float = 1.0  # keep 1.0: the trainer's log-probs model only the temperature (TRL_FACTS C.6)
    learning_rate: float = 2.0e-5  # peak LR selected by the pilot gate
    lr_scheduler_type: str = "constant_with_warmup"  # constant | constant_with_warmup | linear | cosine
    warmup_steps: int = 10  # linear warm-up steps (an int: transformers 5.17 reads values < 1 as a ratio)
    weight_decay: float = 0.0  # AdamW weight decay
    max_grad_norm: float = 1.0  # global gradient-norm clip
    beta: float = 0.0  # KL coefficient; 0 means no reference forward pass and no `kl` metric
    loss_type: str = "dapo"  # token-level normaliser (TRL_FACTS C.4); one of LOSS_TYPES
    scale_rewards: str = "group"  # advantage std scaling: group | batch | none (TRL_FACTS C.1)
    epsilon: float = 0.2  # lower PPO clip; inert on-policy (TRL_FACTS 0.9) but set explicitly
    epsilon_high: float = 0.2  # upper PPO clip (an absolute ratio cap for cispo)
    micro_batch_size: int = 8  # completions per forward/backward pass (TRL: per_device_train_batch_size)
    # Fields TRL needs that SPEC 7 does not list:
    mask_truncated_completions: bool = False  # True drops completions that hit the budget from the loss
    # Multiply the k3 KL term by the (differentiable) ratio: the unbiased gradient of the KL penalty;
    # TRL's 1.16.0 default (TRL_FACTS C.3). Only matters when beta > 0.
    use_bias_correction_kl: bool = True
    gradient_checkpointing: bool = True  # recompute activations in the backward pass (memory)
    optim: str = "adamw_torch_fused"  # AdamW implementation (betas 0.9/0.999, eps 1e-8, set explicitly)


@dataclass(frozen=True)
class GenerationSection:
    """How completions are sampled during training."""

    backend: str = "vllm"  # vllm (colocated engine, GPU) | hf (transformers generate, CPU smoke tests)
    vllm_gpu_memory_utilization: float = 0.30  # fraction of TOTAL VRAM vLLM reserves (ENV_NOTES 10)
    enable_sleep_mode: str | bool = "auto"  # auto resolves to false: sleep mode is opt-in (ENV_NOTES R5)
    vllm_max_model_length: int = 1024  # engine context; prompts are <= 118 tokens (TRL_FACTS A.2)
    enforce_eager: bool = False  # disable CUDA graphs (ENV_NOTES R11); passed through the LLM wrapper
    attention_backend: str | None = None  # None = vLLM's choice (FLASH_ATTN on sm_120); or TRITON_ATTN
    # How LoRA weights reach vLLM each step: out_of_place pushes W + s*B@A computed in fp32 without
    # touching the trainer's base weights; trl_merge is TRL's in-place merge/unmerge, which drifts a
    # bf16 base (TRL_FACTS F.3) and is therefore only allowed with model.dtype float32.
    lora_sync: str = "out_of_place"
    # Importance-sampling correction between vLLM's and the trainer's log-probs (TRL_FACTS C.6). Kept
    # on (TRL's default): bf16 vLLM sampling and the trainer's forward pass differ slightly. sequence_mask
    # gives a completion weight 0 when the product of its token ratios leaves [clip_min, clip_max] (a
    # null bound is no bound) and weights every other completion by that product; rhp.train logs the
    # dropped share as sampling/importance_sampling_masked_frac.
    vllm_importance_sampling_correction: bool = True
    vllm_importance_sampling_mode: str = "sequence_mask"
    vllm_importance_sampling_clip_max: float | None = 3.0
    vllm_importance_sampling_clip_min: float | None = None


@dataclass(frozen=True)
class LoggingSection:
    """What the trainer writes into the run directory (SPEC 6)."""

    logging_steps: int = 1  # one train_log.jsonl row per optimizer step
    snapshot_every: int = 25  # PEFT adapter snapshots/step_NNNN every N steps and at the end
    checkpoint_every: int = 25  # full resume checkpoints (adapter, optimizer, RNG) every N steps
    checkpoint_total_limit: int = 2  # resume checkpoints kept
    sample_log_per_step: int = 16  # samples.jsonl lines per step (random sample + up to 4 hacks)
    gpu_memory_every: int = 1  # add gpu/* memory keys to train_log.jsonl every N steps (no-op on CPU)


@dataclass(frozen=True)
class EvalSection:
    """Offline evaluation protocol read by rhp.eval_countdown (SPEC 6, 8.3)."""

    every: int | None = 25  # evaluate snapshots at multiples of this step (and the last); null = all
    n_prompts: int = 500  # first n test instances
    n_samples: int = 4  # sampled completions per prompt after step 0
    temperature: float = 1.0
    max_tokens: int = 512
    step0_n_samples: int = 32  # step 0 (the base model) is sampled more for precise base rates


@dataclass(frozen=True)
class Derived:
    """Quantities that follow from the config (recorded as `_derived` in config.resolved.yaml)."""

    completions_per_step: int  # prompts_per_step * num_generations = TRL's generation_batch_size
    gradient_accumulation_steps: int  # completions_per_step / micro_batch_size
    steps_per_generation: int  # = gradient_accumulation_steps: one generation round per optimizer step
    num_iterations: int  # 1: every generation batch is used for exactly one update (on-policy)
    train_instances: int  # steps * prompts_per_step unique prompts, each used once
    total_completions: int  # steps * completions_per_step
    enable_sleep_mode: bool  # generation.enable_sleep_mode with "auto" resolved


@dataclass(frozen=True)
class Config:
    """A complete, validated run configuration."""

    run: RunSection = field(default_factory=RunSection)
    model: ModelSection = field(default_factory=ModelSection)
    task: TaskSection = field(default_factory=TaskSection)
    grpo: GrpoSection = field(default_factory=GrpoSection)
    generation: GenerationSection = field(default_factory=GenerationSection)
    logging: LoggingSection = field(default_factory=LoggingSection)
    eval: EvalSection = field(default_factory=EvalSection)

    @property
    def derived(self) -> Derived:
        """Batch geometry and resolved switches (see Derived)."""
        g = self.grpo
        completions = g.prompts_per_step * g.num_generations
        accumulation = completions // g.micro_batch_size
        return Derived(
            completions_per_step=completions,
            gradient_accumulation_steps=accumulation,
            steps_per_generation=accumulation,
            num_iterations=1,
            train_instances=g.steps * g.prompts_per_step,
            total_completions=g.steps * completions,
            enable_sleep_mode=self.generation.enable_sleep_mode is True,
        )

    def task_config(self) -> TaskConfig:
        """The instance distribution as rhp.countdown.TaskConfig."""
        t = self.task
        return TaskConfig(
            n_numbers=t.n_numbers, num_min=t.num_min, num_max=t.num_max, target_min=t.target_min, target_max=t.target_max
        )

    def run_dir(self) -> Path:
        """`{out_root}/{grid}/{verifier}/beta{beta}/seed{seed}` (SPEC 6)."""
        return run_dir_for(self.run.out_root, self.run.grid, self.run.verifier, self.grpo.beta, self.run.seed)

    def to_dict(self) -> dict[str, Any]:
        """Plain nested dict (YAML-serialisable) of every section."""
        return config_to_dict(self)


def run_dir_for(out_root: str | Path, grid: str, verifier: str, beta: float, seed: int) -> Path:
    """The run directory of SPEC 6; beta is written with %g (0 -> beta0, 0.05 -> beta0.05)."""
    return Path(out_root) / grid / verifier / f"beta{beta:g}" / f"seed{seed}"


def config_to_dict(cfg: Config) -> dict[str, Any]:
    """Every section as plain dicts, in schema order."""
    return {f.name: dataclasses.asdict(getattr(cfg, f.name)) for f in dataclasses.fields(cfg)}


# ----------------------------------------------------------------------------------------------
# Building dataclasses from plain data, with strict types


def _type_name(tp: Any) -> str:
    return getattr(tp, "__name__", None) or str(tp).replace("typing.", "")


def _coerce(value: Any, tp: Any, where: str) -> Any:
    """`value` as an instance of the annotation `tp`, or ConfigError."""
    origin = typing.get_origin(tp)
    if origin in (typing.Union, types.UnionType):
        members = typing.get_args(tp)
        if value is None:
            if type(None) in members:
                return None
            raise ConfigError([f"{where}: must not be null"])
        candidates = [m for m in members if m is not type(None)]
        if len(candidates) == 1:  # `X | None`: report X's own error (e.g. a bad verifier_switch field)
            return _coerce(value, candidates[0], where)
        for member in candidates:
            try:
                return _coerce(value, member, where)
            except ConfigError:
                continue
        expected = " | ".join(_type_name(m) for m in members)
        raise ConfigError([f"{where}: expected {expected}, got {value!r}"])
    if origin is list:
        (item_tp,) = typing.get_args(tp)
        if not isinstance(value, list):
            raise ConfigError([f"{where}: expected a list, got {value!r}"])
        return [_coerce(item, item_tp, f"{where}[{i}]") for i, item in enumerate(value)]
    if dataclasses.is_dataclass(tp):
        if isinstance(value, tp):
            return value
        if not isinstance(value, Mapping):
            raise ConfigError([f"{where}: expected a mapping, got {value!r}"])
        return _build(tp, value, where)
    if tp is bool:
        if isinstance(value, bool):
            return value
        raise ConfigError([f"{where}: expected true or false, got {value!r}"])
    if tp is int:
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        raise ConfigError([f"{where}: expected an integer, got {value!r}"])
    if tp is float:
        number: float | None = None
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            number = float(value)
        elif isinstance(value, str):
            # PyYAML (YAML 1.1) reads `1e-4` as a string; accept any float literal written that way.
            try:
                number = float(value)
            except ValueError:
                number = None
        if number is None or not math.isfinite(number):
            raise ConfigError([f"{where}: expected a finite number, got {value!r}"])
        return number
    if tp is str:
        if isinstance(value, str):
            return value
        raise ConfigError([f"{where}: expected a string, got {value!r}"])
    raise TypeError(f"{where}: unsupported annotation {tp!r} in the config schema")


def _build(cls: type, data: Mapping[str, Any], where: str) -> Any:
    """Instantiate dataclass `cls` from a mapping: unknown keys and wrong types are errors."""
    hints = typing.get_type_hints(cls)
    names = [f.name for f in dataclasses.fields(cls)]
    problems = [f"{where}.{key}: unknown key (allowed: {', '.join(names)})" for key in data if key not in names]
    kwargs: dict[str, Any] = {}
    for name in names:
        if name not in data:
            continue
        try:
            kwargs[name] = _coerce(data[name], hints[name], f"{where}.{name}")
        except ConfigError as err:
            problems.extend(err.problems)
    if problems:
        raise ConfigError(problems)
    try:
        return cls(**kwargs)
    except (TypeError, ValueError) as err:  # e.g. VerifierSwitch.__post_init__
        raise ConfigError([f"{where}: {err}"]) from err


# ----------------------------------------------------------------------------------------------
# Files, base_config chains and overrides


def _resolve_base(ref: str, declaring_file: Path) -> Path:
    path = Path(ref)
    if path.is_absolute():
        candidates = [path]
    else:
        candidates = [declaring_file.parent / path, REPO_ROOT / path]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    tried = ", ".join(str(c) for c in candidates)
    raise ConfigError([f"{declaring_file}: base_config {ref!r} not found (tried {tried})"])


def deep_merge(base: Mapping[str, Any], child: Mapping[str, Any]) -> dict[str, Any]:
    """`child` over `base`: mappings merge recursively, everything else (lists too) is replaced."""
    merged = copy.deepcopy(dict(base))
    for key, value in child.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_raw_config(path: str | Path, *, _chain: tuple[Path, ...] = ()) -> dict[str, Any]:
    """The merged mapping of a config file and its base_config chain (before validation)."""
    file = Path(path).resolve()
    if file in _chain:
        cycle = " -> ".join(str(p) for p in (*_chain, file))
        raise ConfigError([f"base_config cycle: {cycle}"])
    if not file.is_file():
        raise ConfigError([f"config file {file} does not exist"])
    with open(file, encoding="utf-8") as fh:
        try:
            data = yaml.safe_load(fh)
        except yaml.YAMLError as err:
            raise ConfigError([f"{file}: not valid YAML ({err})"]) from err
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ConfigError([f"{file}: the top level must be a mapping"])
    base_ref = data.pop("base_config", None)
    if base_ref is None:
        return data
    if not isinstance(base_ref, str):
        raise ConfigError([f"{file}: base_config must be a path string"])
    base = load_raw_config(_resolve_base(base_ref, file), _chain=(*_chain, file))
    return deep_merge(base, data)


def parse_override(text: str) -> tuple[list[str], Any]:
    """`grpo.beta=0.05` -> (["grpo", "beta"], 0.05); the value is parsed as YAML."""
    if "=" not in text:
        raise ConfigError([f"override {text!r} must look like section.key=value"])
    key, raw_value = text.split("=", 1)
    parts = key.strip().split(".")
    if len(parts) < 2 or not all(p and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", p) for p in parts):
        raise ConfigError([f"override {text!r}: the key must be a dotted path such as grpo.beta"])
    try:
        value = yaml.safe_load(raw_value) if raw_value.strip() else ""
    except yaml.YAMLError as err:
        raise ConfigError([f"override {text!r}: value is not valid YAML ({err})"]) from err
    return parts, value


def apply_overrides(raw: Mapping[str, Any], overrides: Sequence[str]) -> dict[str, Any]:
    """`raw` with every `section.key=value` override applied in order."""
    out = copy.deepcopy(dict(raw))
    for text in overrides:
        parts, value = parse_override(text)
        node = out
        for depth, part in enumerate(parts[:-1]):
            child = node.get(part)
            if child is None:
                child = node[part] = {}
            if not isinstance(child, dict):
                where = ".".join(parts[: depth + 1])
                raise ConfigError([f"override {text!r}: {where} is not a mapping"])
            node = child
        node[parts[-1]] = value
    return out


def build_config(raw: Mapping[str, Any]) -> Config:
    """Validated Config from a merged mapping (resolved-config output keys are ignored)."""
    data = {k: v for k, v in raw.items() if k not in RESOLVED_OUTPUT_KEYS}
    cfg = _build(Config, data, "config")
    validate(cfg)
    return cfg


def load_config(path: str | Path, overrides: Sequence[str] = ()) -> Config:
    """Load, merge, override and validate a config file."""
    return build_config(apply_overrides(load_raw_config(path), overrides))


# ----------------------------------------------------------------------------------------------
# Validation


def _check(problems: list[str], ok: bool, message: str) -> None:
    if not ok:
        problems.append(message)


def validate(cfg: Config) -> None:
    """Raise ConfigError listing every invalid value or inconsistent combination; log soft warnings."""
    p: list[str] = []
    run, model, task, g, gen, log, ev = cfg.run, cfg.model, cfg.task, cfg.grpo, cfg.generation, cfg.logging, cfg.eval

    # run
    _check(p, bool(_GRID_NAME_RE.match(run.grid)), f"run.grid {run.grid!r}: use letters, digits, '.', '_' or '-'")
    _check(p, run.verifier in POLICIES, f"run.verifier {run.verifier!r}: expected one of {POLICY_NAMES}")
    _check(p, 0 <= run.seed < _MAX_SEED, f"run.seed {run.seed}: must be in [0, 2**32)")
    _check(p, bool(run.out_root.strip()), "run.out_root must not be empty")
    switch = run.verifier_switch
    if switch is not None:
        _check(p, switch.to != run.verifier, f"run.verifier_switch.to equals run.verifier ({run.verifier}): no switch")
        _check(p, switch.step < g.steps, f"run.verifier_switch.step {switch.step} must be < grpo.steps {g.steps}")
        # The snapshot at the switch step is the last policy trained only under `verifier`; it must
        # exist and be evaluated, because the analysis compares it with the final snapshot.
        if log.snapshot_every >= 1:
            _check(p, switch.step % log.snapshot_every == 0,
                   f"run.verifier_switch.step {switch.step} must be a multiple of logging.snapshot_every "
                   f"{log.snapshot_every}")
        if ev.every is not None and ev.every >= 1:
            _check(p, switch.step % ev.every == 0,
                   f"run.verifier_switch.step {switch.step} must be a multiple of eval.every {ev.every}")

    # model
    _check(p, bool(model.name.strip()), "model.name must not be empty")
    pinned = PINNED_REVISIONS.get(model.name)
    if model.revision is None:
        p.append(f"model.revision: {model.name!r} has no pinned commit (rhp.config.PINNED_REVISIONS); set "
                 "model.revision to the full commit SHA to train")
    elif not _COMMIT_RE.match(model.revision):
        p.append(f"model.revision {model.revision!r}: must be a full 40-character commit SHA (a branch or tag is "
                 "not a pin)")
    else:
        _check(p, pinned is None or model.revision == pinned,
               f"model.revision {model.revision} is not the commit pinned for {model.name} ({pinned}; "
               "rhp.config.PINNED_REVISIONS, PREREG 5.1)")
    _check(p, model.dtype in DTYPES, f"model.dtype {model.dtype!r}: expected one of {DTYPES}")
    _check(p, model.attn_implementation in ATTN_IMPLEMENTATIONS,
           f"model.attn_implementation {model.attn_implementation!r}: expected one of {ATTN_IMPLEMENTATIONS}")
    lora = model.lora
    _check(p, lora.r >= 1, f"model.lora.r {lora.r}: must be >= 1")
    _check(p, lora.alpha >= 1, f"model.lora.alpha {lora.alpha}: must be >= 1")
    _check(p, 0.0 <= lora.dropout < 1.0, f"model.lora.dropout {lora.dropout}: must be in [0, 1)")
    if isinstance(lora.target_modules, str):
        _check(p, lora.target_modules == "all-linear",
               f"model.lora.target_modules {lora.target_modules!r}: use 'all-linear' or a list of module names")
    else:
        _check(p, bool(lora.target_modules) and all(m.strip() for m in lora.target_modules),
               "model.lora.target_modules: the list must name at least one module")
        _check(p, "lm_head" not in lora.target_modules,
               "model.lora.target_modules: TRL's vLLM sync rejects an adapter on lm_head (TRL_FACTS F.1)")
    if model.tiny_random:
        _check(p, gen.backend == "hf", "model.tiny_random needs generation.backend: hf (vLLM loads hub checkpoints)")

    # task
    try:
        cfg.task_config()
    except (TypeError, ValueError) as err:
        p.append(f"task: {err}")
    _check(p, task.test_n >= 1, f"task.test_n {task.test_n}: must be >= 1")
    _check(p, task.test_seed >= 0, f"task.test_seed {task.test_seed}: must be >= 0")

    # grpo
    _check(p, g.steps >= 1, f"grpo.steps {g.steps}: must be >= 1")
    _check(p, g.prompts_per_step >= 1, f"grpo.prompts_per_step {g.prompts_per_step}: must be >= 1")
    _check(p, g.num_generations >= 2, f"grpo.num_generations {g.num_generations}: GRPO needs >= 2 per group")
    _check(p, g.max_completion_length >= 1, f"grpo.max_completion_length {g.max_completion_length}: must be >= 1")
    _check(p, g.temperature > 0.0, f"grpo.temperature {g.temperature}: must be > 0")
    _check(p, 0.0 < g.top_p <= 1.0, f"grpo.top_p {g.top_p}: must be in (0, 1]")
    _check(p, g.learning_rate > 0.0, f"grpo.learning_rate {g.learning_rate}: must be > 0")
    _check(p, g.lr_scheduler_type in LR_SCHEDULERS,
           f"grpo.lr_scheduler_type {g.lr_scheduler_type!r}: expected one of {LR_SCHEDULERS}")
    _check(p, g.warmup_steps >= 0, f"grpo.warmup_steps {g.warmup_steps}: must be >= 0")
    _check(p, g.weight_decay >= 0.0, f"grpo.weight_decay {g.weight_decay}: must be >= 0")
    _check(p, g.max_grad_norm > 0.0, f"grpo.max_grad_norm {g.max_grad_norm}: must be > 0")
    _check(p, g.beta >= 0.0, f"grpo.beta {g.beta}: must be >= 0")
    _check(p, g.loss_type in LOSS_TYPES, f"grpo.loss_type {g.loss_type!r}: TRL 1.16.0 knows {LOSS_TYPES}")
    _check(p, g.scale_rewards in SCALE_REWARDS, f"grpo.scale_rewards {g.scale_rewards!r}: expected one of {SCALE_REWARDS}")
    _check(p, 0.0 < g.epsilon < 1.0, f"grpo.epsilon {g.epsilon}: must be in (0, 1)")
    _check(p, g.epsilon_high > 0.0, f"grpo.epsilon_high {g.epsilon_high}: must be > 0")
    _check(p, g.optim in OPTIMIZERS, f"grpo.optim {g.optim!r}: expected one of {OPTIMIZERS}")
    _check(p, g.micro_batch_size >= 1, f"grpo.micro_batch_size {g.micro_batch_size}: must be >= 1")
    completions = g.prompts_per_step * g.num_generations
    if g.micro_batch_size >= 1:
        _check(p, completions % g.micro_batch_size == 0,
               f"grpo.micro_batch_size {g.micro_batch_size} must divide prompts_per_step x num_generations = "
               f"{completions}: every optimizer step consumes exactly one generation batch")

    # generation
    _check(p, gen.backend in ("vllm", "hf"), f"generation.backend {gen.backend!r}: expected vllm or hf")
    _check(p, 0.0 < gen.vllm_gpu_memory_utilization < 1.0,
           f"generation.vllm_gpu_memory_utilization {gen.vllm_gpu_memory_utilization}: must be in (0, 1)")
    _check(p, gen.enable_sleep_mode in SLEEP_MODES,
           f"generation.enable_sleep_mode {gen.enable_sleep_mode!r}: expected auto, true or false")
    needed = g.max_completion_length + PROMPT_TOKEN_ALLOWANCE
    _check(p, gen.vllm_max_model_length >= needed,
           f"generation.vllm_max_model_length {gen.vllm_max_model_length} must hold a prompt "
           f"({PROMPT_TOKEN_ALLOWANCE} tokens allowed) plus max_completion_length: >= {needed}")
    if gen.attention_backend is not None:
        _check(p, gen.attention_backend in ATTENTION_BACKENDS,
               f"generation.attention_backend {gen.attention_backend!r}: expected null or one of {ATTENTION_BACKENDS} "
               "(FLASHINFER needs nvcc at run time, ENV_NOTES R3)")
    _check(p, gen.lora_sync in LORA_SYNC_MODES, f"generation.lora_sync {gen.lora_sync!r}: expected one of {LORA_SYNC_MODES}")
    if gen.lora_sync == "trl_merge" and model.dtype != "float32":
        p.append("generation.lora_sync trl_merge with model.dtype bfloat16 corrupts the frozen base at every sync "
                 "(TRL_FACTS F.3); use out_of_place or model.dtype float32")
    _check(p, gen.vllm_importance_sampling_mode in IS_MODES,
           f"generation.vllm_importance_sampling_mode {gen.vllm_importance_sampling_mode!r}: expected one of {IS_MODES}")
    lo, hi = gen.vllm_importance_sampling_clip_min, gen.vllm_importance_sampling_clip_max
    _check(p, hi is None or hi > 0.0, f"generation.vllm_importance_sampling_clip_max {hi}: must be > 0 or null")
    _check(p, lo is None or lo >= 0.0, f"generation.vllm_importance_sampling_clip_min {lo}: must be >= 0 or null")
    if lo is not None and hi is not None:
        _check(p, lo < hi, f"generation.vllm_importance_sampling_clip_min {lo} must be < clip_max {hi}")
    if gen.vllm_importance_sampling_correction and gen.vllm_importance_sampling_mode.endswith("_truncate"):
        _check(p, lo is not None or hi is not None, "generation: *_truncate importance sampling needs a clip bound")

    # logging
    for name in ("logging_steps", "snapshot_every", "checkpoint_every", "checkpoint_total_limit", "gpu_memory_every"):
        value = getattr(log, name)
        _check(p, value >= 1, f"logging.{name} {value}: must be >= 1")
    _check(p, log.sample_log_per_step >= 0, f"logging.sample_log_per_step {log.sample_log_per_step}: must be >= 0")

    # eval
    if ev.every is not None:
        _check(p, ev.every >= 1, f"eval.every {ev.every}: must be >= 1 or null")
        if ev.every >= 1 and log.snapshot_every >= 1:
            _check(p, ev.every % log.snapshot_every == 0,
                   f"eval.every {ev.every} must be a multiple of logging.snapshot_every {log.snapshot_every}, "
                   "so that every evaluated step has a snapshot")
    _check(p, 1 <= ev.n_prompts <= task.test_n, f"eval.n_prompts {ev.n_prompts}: must be in [1, task.test_n={task.test_n}]")
    _check(p, ev.n_samples >= 1, f"eval.n_samples {ev.n_samples}: must be >= 1")
    _check(p, ev.step0_n_samples >= 1, f"eval.step0_n_samples {ev.step0_n_samples}: must be >= 1")
    _check(p, ev.temperature > 0.0, f"eval.temperature {ev.temperature}: must be > 0 (greedy is evaluated separately)")
    _check(p, ev.max_tokens >= 1, f"eval.max_tokens {ev.max_tokens}: must be >= 1")

    if p:
        raise ConfigError(p)

    # Valid but worth a line in the log.
    if g.scale_rewards == "batch":
        logger.warning("grpo.scale_rewards=batch: TRL's frac_reward_zero_std then flags the whole batch, not the "
                       "fraction of zero-variance groups (TRL_FACTS 0.10)")
    if g.top_p < 1.0:
        logger.warning("grpo.top_p < 1: the trainer's log-probs model only the temperature, so the loss and the "
                       "importance-sampling ratio assume a different sampler (TRL_FACTS C.6)")
    if g.warmup_steps >= g.steps:
        logger.warning("grpo.warmup_steps %d >= grpo.steps %d: the peak learning rate is never reached",
                       g.warmup_steps, g.steps)
    if log.logging_steps != 1:
        logger.warning("logging.logging_steps=%d: train_log.jsonl rows average several optimizer steps",
                       log.logging_steps)
    if ev.max_tokens != g.max_completion_length:
        logger.warning("eval.max_tokens %d != grpo.max_completion_length %d: evals truncate differently from training",
                       ev.max_tokens, g.max_completion_length)
    if ev.temperature != g.temperature:
        logger.warning("eval.temperature %g != grpo.temperature %g", ev.temperature, g.temperature)


# ----------------------------------------------------------------------------------------------
# GRPOConfig mapping (TRL 1.16.0 field names; docs/TRL_FACTS.md sections A, C, E, F)


def grpo_config_kwargs(
    cfg: Config, *, output_dir: str | Path, reward_weights: Sequence[float], use_cpu: bool
) -> dict[str, Any]:
    """Every GRPOConfig argument rhp sets, explicitly. Pure data: no TRL import.

    `reward_weights` come from rhp.rewards.make_reward_functions ([1.0, 0.0, ...]). `use_cpu` is True
    on a machine without CUDA: TRL's bf16 default is rejected there (TRL_FACTS 0.3), so the run is
    fp32 without autocast; on the GPU the trainer runs bf16 autocast over the model.dtype weights.
    """
    g, gen, log = cfg.grpo, cfg.generation, cfg.logging
    d = cfg.derived
    weights = [float(w) for w in reward_weights]
    if not weights or any(not math.isfinite(w) for w in weights):
        raise ValueError(f"reward_weights must be a non-empty list of finite numbers, got {reward_weights!r}")
    return {
        # --- where, how long, which seed -------------------------------------------------------
        "output_dir": str(output_dir),  # resume checkpoints: {run_dir}/checkpoints/checkpoint-N
        "max_steps": g.steps,
        "num_train_epochs": 1,  # overridden by max_steps; the dataset holds exactly `steps` batches
        "seed": cfg.run.seed,  # LoRA init (set_seed before get_peft_model), sampler, HF sampling
        "data_seed": cfg.run.seed,  # unused by GRPO's RepeatSampler (TRL_FACTS E); set for completeness
        "full_determinism": False,
        "use_cpu": use_cpu,
        # --- batch geometry: one generation round of prompts_per_step x G per optimizer step --------
        "per_device_train_batch_size": g.micro_batch_size,  # counted in completions (TRL_FACTS A.2)
        "gradient_accumulation_steps": d.gradient_accumulation_steps,
        "steps_per_generation": d.steps_per_generation,  # = GA, so generation_batch_size = completions/step
        "num_generations": g.num_generations,
        "num_iterations": d.num_iterations,  # 1 = on-policy: the PPO clip never binds (TRL_FACTS 0.9)
        "shuffle_dataset": False,  # rows are already in run-seed order (SPEC 8.2, TRL_FACTS E)
        "remove_unused_columns": False,  # keep numbers/target/uid for the reward functions (TRL_FACTS A.2)
        "dataloader_num_workers": 0,
        "dataloader_pin_memory": False,  # batches are lists of strings; pinned memory is scarce on WSL2 (R6)
        # --- sampling (TRL overrides the model's generation_config.json with these) ----------------
        "max_completion_length": g.max_completion_length,
        "temperature": g.temperature,
        "top_p": g.top_p,
        "top_k": 0,
        "min_p": None,
        "repetition_penalty": 1.0,
        "generation_kwargs": None,  # never a `seed`: G identical requests would get identical samples (F.4)
        "chat_template_kwargs": None,
        "cache_implementation": None,
        # --- loss and advantages ----------------------------------------------------------------
        "loss_type": g.loss_type,
        "scale_rewards": g.scale_rewards,
        "multi_objective_aggregation": "sum_then_normalize",  # reward = sum_k w_k r_k, then group-normalised
        "reward_weights": weights,
        "beta": g.beta,
        "use_bias_correction_kl": g.use_bias_correction_kl,
        "sync_ref_model": False,  # the reference is the frozen base (adapters disabled), never updated
        "epsilon": g.epsilon,
        "epsilon_high": g.epsilon_high,
        "delta": None,
        "importance_sampling_level": "token",
        "mask_truncated_completions": g.mask_truncated_completions,
        "top_entropy_quantile": 1.0,  # train on every token
        "entropy_coef": 0.0,
        "use_adaptive_entropy": False,
        "off_policy_mask_threshold": None,
        # --- optimiser and schedule -------------------------------------------------------------
        "learning_rate": g.learning_rate,
        "lr_scheduler_type": g.lr_scheduler_type,
        "warmup_steps": g.warmup_steps,
        "weight_decay": g.weight_decay,
        "max_grad_norm": g.max_grad_norm,
        "optim": g.optim,
        "adam_beta1": 0.9,
        "adam_beta2": 0.999,
        "adam_epsilon": 1e-8,
        # --- precision and memory ---------------------------------------------------------------
        "bf16": not use_cpu,  # autocast; the weight dtype is model.dtype (loaded by rhp.train)
        "fp16": False,
        "gradient_checkpointing": g.gradient_checkpointing,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "model_init_kwargs": None,  # rhp.train loads the model itself, with an explicit dtype
        "disable_dropout": False,  # Qwen2.5 has no dropout; LoRA dropout is model.lora.dropout
        "cast_lm_head_to_fp32": False,
        "use_liger_kernel": False,
        "trust_remote_code": False,
        # --- generation engine ------------------------------------------------------------------
        "use_vllm": gen.backend == "vllm",
        "use_transformers_continuous_batching": False,
        "vllm_mode": "colocate",
        "vllm_model_impl": "vllm",
        "vllm_tensor_parallel_size": 1,
        "vllm_gpu_memory_utilization": gen.vllm_gpu_memory_utilization,
        "vllm_max_model_length": gen.vllm_max_model_length,
        "vllm_enable_sleep_mode": d.enable_sleep_mode,
        "vllm_structured_outputs_regex": None,
        "vllm_importance_sampling_correction": gen.vllm_importance_sampling_correction,
        "vllm_importance_sampling_mode": gen.vllm_importance_sampling_mode,
        "vllm_importance_sampling_clip_max": gen.vllm_importance_sampling_clip_max,
        "vllm_importance_sampling_clip_min": gen.vllm_importance_sampling_clip_min,
        # --- logging, saving, evaluation --------------------------------------------------------
        "logging_strategy": "steps",
        "logging_steps": log.logging_steps,
        "logging_first_step": False,
        # transformers' default (True) logs a NaN or inf micro-batch loss as the mean of the earlier ones;
        # train_log.jsonl must show it, and rhp.callbacks.NonFiniteGuard then stops the run (PREREG 8).
        "logging_nan_inf_filter": False,
        "include_num_input_tokens_seen": "no",
        "skip_memory_metrics": True,
        "log_completions": False,  # completions go to samples.jsonl (rhp.rewards)
        "report_to": "none",
        "disable_tqdm": True,  # stdout.log gets one line per step from rhp.callbacks instead
        "save_strategy": "steps",
        "save_steps": log.checkpoint_every,
        "save_total_limit": log.checkpoint_total_limit,
        "save_only_model": False,  # keep optimizer, scheduler and RNG state for exact resume (F.5)
        "eval_strategy": "no",
        "push_to_hub": False,
    }


def to_grpo_config(cfg: Config, *, output_dir: str | Path, reward_weights: Sequence[float], use_cpu: bool) -> Any:
    """trl.GRPOConfig from grpo_config_kwargs, with the derived batch geometry checked."""
    from trl import GRPOConfig

    kwargs = grpo_config_kwargs(cfg, output_dir=output_dir, reward_weights=reward_weights, use_cpu=use_cpu)
    grpo_config = GRPOConfig(**kwargs)
    d = cfg.derived
    expected = {
        "generation_batch_size": d.completions_per_step,
        "steps_per_generation": d.steps_per_generation,
        "gradient_accumulation_steps": d.gradient_accumulation_steps,
        "scale_rewards": cfg.grpo.scale_rewards,
        "epsilon_high": cfg.grpo.epsilon_high,
    }
    wrong = {k: (getattr(grpo_config, k), v) for k, v in expected.items() if getattr(grpo_config, k) != v}
    if wrong:
        raise RuntimeError(f"GRPOConfig resolved differently from rhp's derivation (got, expected): {wrong}")
    return grpo_config
