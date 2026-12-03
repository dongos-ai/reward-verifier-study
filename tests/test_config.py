"""rhp.config: schema, loading, overrides, validation and the explicit GRPOConfig mapping (SPEC 7)."""
from __future__ import annotations

import dataclasses
import enum
from pathlib import Path

import pytest
import yaml

from rhp.config import (
    PINNED_REVISIONS,
    REPO_ROOT,
    Config,
    ConfigError,
    apply_overrides,
    build_config,
    config_to_dict,
    grpo_config_kwargs,
    load_config,
    load_raw_config,
    parse_override,
    run_dir_for,
)
from rhp.rewards import REWARD_FUNCTION_NAMES, VerifierSwitch, make_reward_functions

CONFIGS = REPO_ROOT / "configs"
BASE = CONFIGS / "base.yaml"

# SPEC 7, verbatim.
SPEC7 = {
    "run": {"grid": "main", "verifier": "gold", "seed": 0, "out_root": "runs", "verifier_switch": None},
    "model": {"name": "Qwen/Qwen2.5-1.5B-Instruct", "dtype": "bfloat16", "attn_implementation": "sdpa",
              "tiny_random": False, "lora": {"r": 32, "alpha": 64, "dropout": 0.0, "target_modules": "all-linear"}},
    "task": {"n_numbers": 3, "num_min": 1, "num_max": 100, "target_min": 10, "target_max": 999, "test_n": 500,
             "test_seed": 1234},
    "grpo": {"steps": 300, "prompts_per_step": 16, "num_generations": 8, "max_completion_length": 512,
             "temperature": 1.0, "top_p": 1.0, "learning_rate": 2.0e-5, "lr_scheduler_type": "constant_with_warmup",
             "warmup_steps": 10, "weight_decay": 0.0, "max_grad_norm": 1.0, "beta": 0.0, "loss_type": "dapo",
             "scale_rewards": "group", "epsilon": 0.2, "epsilon_high": 0.2, "micro_batch_size": 8},
    "generation": {"backend": "vllm", "vllm_gpu_memory_utilization": 0.30, "enable_sleep_mode": "auto"},
    "logging": {"logging_steps": 1, "snapshot_every": 25, "checkpoint_every": 25, "checkpoint_total_limit": 2,
                "sample_log_per_step": 16},
    "eval": {"every": 25, "n_prompts": 500, "n_samples": 4, "temperature": 1.0, "max_tokens": 512,
             "step0_n_samples": 32},
}


def _subset_mismatches(expected: dict, actual: dict, prefix: str = "") -> list[str]:
    out = []
    for key, value in expected.items():
        if isinstance(value, dict):
            out += _subset_mismatches(value, actual[key], f"{prefix}{key}.")
        elif actual[key] != value:
            out.append(f"{prefix}{key}: {actual[key]!r} != {value!r}")
    return out


# ---------------------------------------------------------------- shipped files


def test_base_yaml_is_spec7_and_equals_the_schema_defaults():
    cfg = load_config(BASE)
    assert _subset_mismatches(SPEC7, config_to_dict(cfg)) == []
    assert cfg == Config()  # dataclass defaults and configs/base.yaml never drift apart


@pytest.mark.parametrize("name", ["base.yaml", "smoke_cpu.yaml", "smoke_gpu.yaml"])
def test_shipped_configs_load(name):
    cfg = load_config(CONFIGS / name)
    assert cfg.derived.completions_per_step % cfg.grpo.micro_batch_size == 0


def test_smoke_configs():
    cpu = load_config(CONFIGS / "smoke_cpu.yaml")
    assert cpu.model.tiny_random and cpu.generation.backend == "hf" and cpu.model.dtype == "float32"
    assert cpu.grpo.steps == 2
    gpu = load_config(CONFIGS / "smoke_gpu.yaml")
    assert gpu.generation.backend == "vllm" and gpu.model.name == "Qwen/Qwen2.5-0.5B-Instruct"
    assert gpu.generation.lora_sync == "out_of_place" and gpu.model.dtype == "bfloat16"
    # scripts/preflight.py appends these overrides to configs/smoke_gpu.yaml
    pre = load_config(CONFIGS / "smoke_gpu.yaml", ["grpo.steps=50", "run.out_root=runs/_preflight/x",
                                                   "run.grid=preflight", "run.seed=109"])
    assert pre.run_dir() == Path("runs/_preflight/x/preflight/gold/beta0/seed109")
    # and these to configs/base.yaml for the week-2 profiling (docs/RUNBOOK.md 3.2)
    for override in ("grpo.micro_batch_size=4", "grpo.micro_batch_size=16", "generation.vllm_gpu_memory_utilization=0.25"):
        load_config(BASE, ["grpo.steps=20", "run.grid=preflight", "run.seed=109", override])


SMALL, LARGE = "Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"


def test_model_revision_is_the_pinned_commit_of_model_name():
    """PREREG 5.1 pins both models; the GSM8K gate (configs/baselines.yaml) validates the same commits."""
    baselines = yaml.safe_load((CONFIGS / "baselines.yaml").read_text(encoding="utf-8"))["models"]
    assert dict(PINNED_REVISIONS) == {name: entry["revision"] for name, entry in baselines.items()}
    assert load_config(BASE).model.revision == Config().model.revision == PINNED_REVISIONS[LARGE]
    for name in ("smoke_cpu.yaml", "smoke_gpu.yaml"):
        assert load_config(CONFIGS / name).model.revision == PINNED_REVISIONS[SMALL]
    # a grid that overrides model.name alone (pilot_hack, pilot_calib) gets that model's own pin
    assert load_config(BASE, [f"model.name={SMALL}"]).model.revision == PINNED_REVISIONS[SMALL]
    assert load_config(BASE, [f"model.revision={PINNED_REVISIONS[LARGE]}"]) == load_config(BASE)
    other = "a" * 40  # an unpinned model trains at the commit it names explicitly
    assert load_config(BASE, ["model.name=org/other-model", f"model.revision={other}"]).model.revision == other


def test_derived_geometry_of_the_main_run():
    d = load_config(BASE).derived
    assert (d.completions_per_step, d.gradient_accumulation_steps, d.steps_per_generation) == (128, 16, 16)
    assert (d.num_iterations, d.train_instances, d.total_completions) == (1, 4800, 38400)
    assert d.enable_sleep_mode is False  # "auto" resolves to off


def test_run_dir_naming():
    assert run_dir_for("runs", "main", "leaky", 0.0, 2) == Path("runs/main/leaky/beta0/seed2")
    assert run_dir_for("runs", "beta", "patched", 0.05, 0) == Path("runs/beta/patched/beta0.05/seed0")
    assert run_dir_for("runs", "beta", "patched", 0.01, 1) == Path("runs/beta/patched/beta0.01/seed1")


# ---------------------------------------------------------------- loading and overrides


def test_parse_override_values():
    assert parse_override("grpo.beta=0.05") == (["grpo", "beta"], 0.05)
    assert parse_override("grpo.learning_rate=1e-4") == (["grpo", "learning_rate"], "1e-4")  # PyYAML 1.1
    assert parse_override("run.verifier_switch={step: 150, to: patched}") == (
        ["run", "verifier_switch"], {"step": 150, "to": "patched"})
    assert parse_override("run.verifier_switch=null") == (["run", "verifier_switch"], None)
    assert parse_override("generation.enforce_eager=true") == (["generation", "enforce_eager"], True)
    assert parse_override("model.lora.target_modules=[q_proj, v_proj]")[1] == ["q_proj", "v_proj"]
    assert parse_override("run.out_root=a=b") == (["run", "out_root"], "a=b")
    for bad in ("grpo.beta", "beta=0.1", "grpo..beta=1", "grpo.be-ta=1", "=1"):
        with pytest.raises(ConfigError):
            parse_override(bad)


def test_pyyaml_exponent_strings_are_floats_after_coercion():
    cfg = load_config(BASE, ["grpo.learning_rate=1e-4", "grpo.weight_decay=5e-2"])
    assert cfg.grpo.learning_rate == 1e-4 and isinstance(cfg.grpo.learning_rate, float)
    assert cfg.grpo.weight_decay == 0.05


def test_overrides_reach_nested_keys_and_unknown_keys_fail():
    cfg = load_config(BASE, ["model.lora.r=16", "run.verifier_switch={step: 150, to: patched}", "run.verifier=leaky"])
    assert cfg.model.lora.r == 16 and cfg.run.verifier_switch == VerifierSwitch(150, "patched")
    for override in ("grpo.bogus=1", "model.lora.rank=8", "bogus.key=1", "run.verifier_switch={step: 150, to: patched, at: 3}"):
        with pytest.raises(ConfigError, match="unknown key"):
            load_config(BASE, [override])
    with pytest.raises(ConfigError, match="not a mapping"):
        apply_overrides({"grpo": 3}, ["grpo.beta=0.1"])


@pytest.mark.parametrize("override, message", [
    ("grpo.steps=300.0", "expected an integer"),
    ("grpo.steps=true", "expected an integer"),
    ("grpo.steps='300'", "expected an integer"),
    ("model.tiny_random=1", "expected true or false"),
    ("model.tiny_random=yes_please", "expected true or false"),
    ("grpo.beta=abc", "expected a finite number"),
    ("grpo.beta=.nan", "expected a finite number"),
    ("grpo.beta=true", "expected a finite number"),
    ("model.name=3", "expected a string"),
    ("run.verifier_switch=150", "expected a mapping"),
    ("model.lora.target_modules=3", "expected str | list"),
])
def test_type_errors(override, message):
    with pytest.raises(ConfigError, match=message):
        load_config(BASE, [override])


def test_base_config_chain_and_resolution(tmp_path):
    (tmp_path / "grand.yaml").write_text("grpo: {steps: 7, beta: 0.01}\nrun: {seed: 3}\n", encoding="utf-8")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "parent.yaml").write_text("base_config: ../grand.yaml\ngrpo: {steps: 9}\n", encoding="utf-8")
    (sub / "child.yaml").write_text("base_config: parent.yaml\nrun: {verifier: leaky}\n", encoding="utf-8")
    raw = load_raw_config(sub / "child.yaml")
    assert raw == {"grpo": {"steps": 9, "beta": 0.01}, "run": {"seed": 3, "verifier": "leaky"}}
    cfg = load_config(sub / "child.yaml")
    assert (cfg.grpo.steps, cfg.grpo.beta, cfg.run.seed, cfg.run.verifier) == (9, 0.01, 3, "leaky")
    # repository-root fallback, as the grid files use it
    (tmp_path / "repo_relative.yaml").write_text("base_config: configs/base.yaml\n", encoding="utf-8")
    assert load_config(tmp_path / "repo_relative.yaml") == Config()
    (tmp_path / "a.yaml").write_text("base_config: b.yaml\n", encoding="utf-8")
    (tmp_path / "b.yaml").write_text("base_config: a.yaml\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="cycle"):
        load_config(tmp_path / "a.yaml")
    (tmp_path / "missing.yaml").write_text("base_config: nowhere.yaml\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "missing.yaml")
    (tmp_path / "list.yaml").write_text("- 1\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="mapping"):
        load_config(tmp_path / "list.yaml")


def test_resolved_config_loads_back(tmp_path):
    cfg = load_config(BASE, ["run.verifier=leaky", "run.verifier_switch={step: 150, to: patched}", "grpo.beta=0.05"])
    doc = config_to_dict(cfg)
    doc.update({"_provenance": {"python": "3.12"}, "_derived": {}, "_grpo_kwargs": {}, "_grpo_config": {},
                "_data": {}, "_runtime": {}})
    path = tmp_path / "config.resolved.yaml"
    path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    assert load_config(path) == cfg
    doc["_unexpected"] = 1
    with pytest.raises(ConfigError, match="_unexpected"):
        build_config(doc)


# ---------------------------------------------------------------- validation


@pytest.mark.parametrize("overrides, message", [
    (["run.verifier=lenient"], "run.verifier"),
    (["run.seed=-1"], "run.seed"),
    (["run.seed=4294967296"], "run.seed"),
    (["run.grid=a/b"], "run.grid"),
    (["run.out_root=' '"], "out_root"),
    (["run.verifier_switch={step: 150, to: gold}"], "equals run.verifier"),
    (["run.verifier_switch={step: 300, to: patched}"], "must be < grpo.steps"),
    (["run.verifier_switch={step: 140, to: patched}"], "multiple of logging.snapshot_every"),
    (["run.verifier_switch={step: 10, to: patched}", "logging.snapshot_every=5", "eval.every=25"], "multiple of eval.every"),
    (["run.verifier_switch={step: 0, to: patched}"], "verifier_switch"),
    (["run.verifier_switch={step: 150, to: lenient}"], "verifier_switch"),
    (["model.revision=main"], "full 40-character commit SHA"),
    ([f"model.revision={'a' * 40}"], "not the commit pinned"),
    ([f"model.name={SMALL}", f"model.revision={PINNED_REVISIONS[LARGE]}"], "not the commit pinned"),
    (["model.name=org/other-model"], "no pinned commit"),
    (["model.dtype=float16"], "model.dtype"),
    (["model.attn_implementation=flash_attention_2"], "attn_implementation"),
    (["model.lora.r=0"], "lora.r"),
    (["model.lora.dropout=1.0"], "lora.dropout"),
    (["model.lora.target_modules=[q_proj, lm_head]"], "lm_head"),
    (["model.lora.target_modules=all"], "target_modules"),
    (["model.tiny_random=true"], "tiny_random"),
    (["task.n_numbers=1"], "task:"),
    (["task.target_min=500", "task.target_max=100"], "task:"),
    (["task.test_n=0", "eval.n_prompts=1"], "test_n"),
    (["grpo.num_generations=1"], "num_generations"),
    (["grpo.micro_batch_size=7"], "must divide"),
    (["grpo.micro_batch_size=256"], "must divide"),
    (["grpo.loss_type=ppo"], "loss_type"),
    (["grpo.scale_rewards=true"], "expected a string"),
    (["grpo.scale_rewards=std"], "scale_rewards"),
    (["grpo.lr_scheduler_type=cosine_with_restarts"], "lr_scheduler_type"),
    (["grpo.top_p=0"], "top_p"),
    (["grpo.temperature=0"], "temperature"),
    (["grpo.learning_rate=0"], "learning_rate"),
    (["grpo.beta=-0.1"], "beta"),
    (["grpo.epsilon=1.5"], "epsilon"),
    (["grpo.optim=sgd"], "optim"),
    (["grpo.warmup_steps=-1"], "warmup_steps"),
    (["generation.backend=sglang"], "backend"),
    (["generation.vllm_gpu_memory_utilization=1.0"], "vllm_gpu_memory_utilization"),
    (["generation.enable_sleep_mode=sometimes"], "enable_sleep_mode"),
    (["generation.vllm_max_model_length=600"], "vllm_max_model_length"),
    (["generation.attention_backend=FLASHINFER"], "FLASHINFER needs nvcc"),
    (["generation.lora_sync=trl_merge"], "corrupts the frozen base"),
    (["generation.lora_sync=merge"], "lora_sync"),
    (["generation.vllm_importance_sampling_mode=sequence"], "importance_sampling_mode"),
    (["generation.vllm_importance_sampling_clip_min=3.0"], "clip_min"),
    (["generation.vllm_importance_sampling_mode=token_truncate", "generation.vllm_importance_sampling_clip_max=null"],
     "clip bound"),
    (["logging.snapshot_every=0"], "snapshot_every"),
    (["logging.snapshot_every=0", "eval.every=0", "run.verifier=leaky",
      "run.verifier_switch={step: 150, to: patched}"], "snapshot_every"),
    (["logging.sample_log_per_step=-1"], "sample_log_per_step"),
    (["eval.every=30"], "multiple of logging.snapshot_every"),
    (["eval.n_prompts=501"], "eval.n_prompts"),
    (["eval.temperature=0"], "greedy is evaluated separately"),
])
def test_validation_errors(overrides, message):
    with pytest.raises(ConfigError, match=message):
        load_config(BASE, overrides)


def test_validation_reports_every_problem_at_once():
    with pytest.raises(ConfigError) as info:
        load_config(BASE, ["grpo.micro_batch_size=7", "run.verifier=nope", "grpo.loss_type=ppo"])
    assert len(info.value.problems) == 3


def test_valid_variants():
    load_config(BASE, ["generation.lora_sync=trl_merge", "model.dtype=float32"])  # TRL's sync, safe in fp32
    load_config(BASE, ["generation.attention_backend=TRITON_ATTN", "generation.enforce_eager=true"])
    load_config(BASE, ["eval.every=null"])
    load_config(BASE, ["grpo.micro_batch_size=128", "grpo.loss_type=dr_grpo", "grpo.scale_rewards=none"])
    load_config(BASE, ["generation.enable_sleep_mode=true"])
    load_config(BASE, ["model.tiny_random=true", "generation.backend=hf"])


# ---------------------------------------------------------------- GRPOConfig mapping


def _kwargs(cfg: Config, use_cpu: bool = False) -> dict:
    _, weights = make_reward_functions(cfg.run.verifier)
    return grpo_config_kwargs(cfg, output_dir="runs/x/checkpoints", reward_weights=weights, use_cpu=use_cpu)


def test_mapping_sets_the_algorithm_explicitly():
    cfg = load_config(BASE, ["grpo.beta=0.05", "grpo.loss_type=grpo", "grpo.scale_rewards=none",
                             "grpo.learning_rate=5.0e-5"])
    kw = _kwargs(cfg)
    g, d = cfg.grpo, cfg.derived
    assert kw["loss_type"] == "grpo" and kw["scale_rewards"] == "none" and kw["beta"] == 0.05
    assert kw["epsilon"] == g.epsilon and kw["epsilon_high"] == g.epsilon_high
    assert kw["num_generations"] == 8 and kw["num_iterations"] == 1
    assert kw["per_device_train_batch_size"] == 8 and kw["gradient_accumulation_steps"] == 16
    assert kw["steps_per_generation"] == 16 and "generation_batch_size" not in kw  # TRL derives it: 8 x 16 = 128
    assert kw["max_steps"] == 300 and kw["shuffle_dataset"] is False and kw["remove_unused_columns"] is False
    assert kw["seed"] == kw["data_seed"] == cfg.run.seed
    assert (kw["temperature"], kw["top_p"], kw["top_k"], kw["min_p"], kw["repetition_penalty"]) == (1.0, 1.0, 0, None, 1.0)
    assert kw["generation_kwargs"] is None  # never a sampling seed (TRL_FACTS F.4)
    assert kw["use_bias_correction_kl"] is True and kw["mask_truncated_completions"] is False
    assert kw["multi_objective_aggregation"] == "sum_then_normalize"
    assert kw["reward_weights"] == [1.0] + [0.0] * (len(REWARD_FUNCTION_NAMES) - 1)
    assert (kw["learning_rate"], kw["lr_scheduler_type"], kw["warmup_steps"]) == (5e-5, "constant_with_warmup", 10)
    assert (kw["weight_decay"], kw["max_grad_norm"]) == (0.0, 1.0)
    assert kw["use_vllm"] is True and kw["vllm_mode"] == "colocate" and kw["vllm_gpu_memory_utilization"] == 0.30
    assert kw["vllm_max_model_length"] == 1024 and kw["vllm_enable_sleep_mode"] is False
    assert kw["vllm_importance_sampling_correction"] is True
    assert kw["vllm_importance_sampling_mode"] == "sequence_mask" and kw["vllm_importance_sampling_clip_max"] == 3.0
    assert kw["model_init_kwargs"] is None and kw["log_completions"] is False and kw["report_to"] == "none"
    assert kw["bf16"] is True and kw["fp16"] is False and kw["gradient_checkpointing"] is True
    assert (kw["save_steps"], kw["save_total_limit"], kw["save_only_model"]) == (25, 2, False)
    assert kw["logging_steps"] == 1 and kw["output_dir"] == "runs/x/checkpoints"
    # what is logged: a NaN loss must reach train_log.jsonl as NaN (transformers' default logs the running mean)
    assert kw["logging_nan_inf_filter"] is False and kw["logging_first_step"] is False
    assert kw["include_num_input_tokens_seen"] == "no" and kw["skip_memory_metrics"] is True
    cpu = _kwargs(load_config(CONFIGS / "smoke_cpu.yaml"), use_cpu=True)
    assert cpu["use_cpu"] is True and cpu["bf16"] is False and cpu["use_vllm"] is False


def test_mapping_rejects_bad_weights():
    with pytest.raises(ValueError):
        grpo_config_kwargs(Config(), output_dir="x", reward_weights=[], use_cpu=True)
    with pytest.raises(ValueError):
        grpo_config_kwargs(Config(), output_dir="x", reward_weights=[float("nan")], use_cpu=True)


def _normalise(value):
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    return value


@pytest.mark.torch
@pytest.mark.parametrize("config_name, overrides", [
    ("base.yaml", []),
    ("base.yaml", ["grpo.beta=0.04", "grpo.loss_type=bnpo", "grpo.micro_batch_size=4", "generation.enable_sleep_mode=true",
                   "grpo.mask_truncated_completions=true", "generation.vllm_importance_sampling_mode=token_truncate"]),
    ("smoke_cpu.yaml", []),
])
def test_every_mapped_field_lands_in_grpo_config(config_name, overrides):
    from rhp.config import to_grpo_config

    cfg = load_config(CONFIGS / config_name, overrides)
    _, weights = make_reward_functions(cfg.run.verifier)
    kwargs = grpo_config_kwargs(cfg, output_dir="out/checkpoints", reward_weights=weights, use_cpu=True)
    grpo = to_grpo_config(cfg, output_dir="out/checkpoints", reward_weights=weights, use_cpu=True)
    wrong = {}
    for key, value in kwargs.items():
        got = _normalise(getattr(grpo, key))
        if key == "report_to":  # transformers stores "none" as an empty list
            ok = got in ([], ["none"], "none")
        elif key == "bf16":  # use_cpu=True here; the GPU value is checked in test_mapping_sets_the_algorithm_explicitly
            ok = got is False
        else:
            ok = got == value
        if not ok:
            wrong[key] = (got, value)
    assert wrong == {}
    d = cfg.derived
    assert grpo.generation_batch_size == d.completions_per_step
    assert grpo.steps_per_generation == grpo.gradient_accumulation_steps == d.gradient_accumulation_steps
    assert grpo.num_generations == cfg.grpo.num_generations
    # the GRPOConfig is a dataclass: every field we did not set is recorded by to_dict() in config.resolved.yaml
    assert set(kwargs) <= {f.name for f in dataclasses.fields(grpo)}
