"""CPU tests of rhp.train and rhp.callbacks (SPEC 8.2).

* the 2-step smoke run through the real CLI, checked against the SPEC 6 layout and against the
  programs that read run directories (scripts/preflight.py, rhp.eval_countdown, rhp.analysis);
* what TRL actually passes to the reward functions (raw completion text, the step);
* crash, refusal and --resume, bit-exact against an uninterrupted run that really learns (a
  continuous reward replaces the binary one, which a random model never earns), and the code check
  and provenance record of a resume; a crashed confirmatory run is never advertised a resume;
* non-finite losses and the VRAM floor stop a run; start-up failures can be restarted, also when the
  real GRPOTrainer fails after transformers created checkpoints/; a backend the machine cannot run is
  refused before anything is written;
* the pinned model revision reaches every loader, and neither adapter snapshots nor checkpoints query
  the Hub during training;
* the out-of-place LoRA weight sync that replaces TRL's in-place merge (docs/TRL_FACTS.md F.3), on
  CPU against TRL's own sync loop and, on a GPU, against the real vLLM engine;
* callbacks, run-directory states, environment and vLLM-wrapper helpers.

Tests that load the model or tokenizer need the Qwen2.5 tokenizer files in HF_HOME (the repository's
.cache/hf by default); they are downloaded once if missing and the tests skip when that is impossible.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import logging
import math
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(REPO / ".cache" / "hf"))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

from rhp import train as train_mod  # noqa: E402  (HF_HOME must be set before huggingface_hub is imported)
from rhp.config import PINNED_REVISIONS, config_to_dict, load_config  # noqa: E402
from rhp.countdown import to_records  # noqa: E402
from rhp.io_utils import read_json, read_jsonl, write_json  # noqa: E402
from rhp.metrics import FULL_METRIC_KEYS  # noqa: E402
from rhp.prompts import completion_text  # noqa: E402
from rhp.rewards import REWARD_FUNCTION_NAMES  # noqa: E402

QWEN = "Qwen/Qwen2.5-0.5B-Instruct"
QWEN_FILES = ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "config.json",
              "generation_config.json"]
SMOKE = REPO / "configs" / "smoke_cpu.yaml"
SMOKE_GPU = REPO / "configs" / "smoke_gpu.yaml"
BASE = REPO / "configs" / "base.yaml"


@pytest.fixture(scope="session")
def qwen_files() -> None:
    """The Qwen2.5 tokenizer, config and generation config in the HF cache (downloaded if missing)."""
    from transformers import AutoTokenizer, GenerationConfig

    def available() -> bool:
        try:
            AutoTokenizer.from_pretrained(QWEN, local_files_only=True)
            GenerationConfig.from_pretrained(QWEN, local_files_only=True)
        except OSError:
            return False
        return True

    if available():
        return
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(QWEN, allow_patterns=QWEN_FILES)
    except OSError as err:
        pytest.skip(f"Qwen tokenizer files are not in {os.environ['HF_HOME']} and cannot be downloaded: {err}")
    if not available():
        pytest.skip("Qwen tokenizer files could not be loaded after the download")


def smoke_run_dir(out_root: Path, verifier: str = "gold", seed: int = 100) -> Path:
    return out_root / "smoke_cpu" / verifier / "beta0" / f"seed{seed}"


def step_rows(run_dir: Path) -> list[dict[str, Any]]:
    return [r for r in read_jsonl(run_dir / "train_log.jsonl") if "loss" in r]


def load_script(name: str):
    module_name = f"rhp_script_{name}"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def adapter_tensors(snapshot: Path) -> dict[str, Any]:
    from safetensors.torch import load_file

    return load_file(str(snapshot / "adapter_model.safetensors"))


def text_hash(completion: Any) -> float:
    """A deterministic, continuous reward in [0, 1): sha256 of the completion text (stable across processes)."""
    digest = hashlib.sha256(completion_text(completion).encode("utf-8", "replace")).digest()
    return int.from_bytes(digest[:8], "big") / 2.0**64


def with_signal_reward(real: Any, *, crash_at_global_step: int | None = None) -> Any:
    """rhp.train.make_reward_functions with v_run replaced by text_hash.

    A random model never earns the binary reward, so with the real v_run every advantage is 0 and the
    adapter never leaves its initialisation (configs/smoke_cpu.yaml): a resume that lost the adapter,
    the optimizer or the RNG state would still compare equal. With text_hash every group has distinct
    rewards, so every step really updates the adapter. `crash_at_global_step` raises while scoring the
    batch of logged step crash_at_global_step + 1 (trainer_state.global_step is the logged step - 1)."""
    def make(*args: Any, **kwargs: Any) -> tuple[list[Any], list[float]]:
        funcs, weights = real(*args, **kwargs)

        def v_run(prompts, completions, **kw):
            if crash_at_global_step is not None and kw["trainer_state"].global_step == crash_at_global_step:
                raise RuntimeError("injected crash")
            return [text_hash(c) for c in completions]

        v_run.__name__ = v_run.__qualname__ = "v_run"
        return [v_run, *funcs[1:]], weights

    return make


# ================================================================ the smoke run


@pytest.mark.torch
@pytest.mark.slow
def test_cpu_smoke_run_writes_the_spec6_run_directory(tmp_path, qwen_files):
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "PYTHONUNBUFFERED": "1"}
    cmd = [sys.executable, "-m", "rhp.train", "--config", str(SMOKE), "--set", f"run.out_root={tmp_path.as_posix()}"]
    result = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True, timeout=1800, check=False)
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    cfg = load_config(SMOKE, [f"run.out_root={tmp_path.as_posix()}"])
    run_dir = cfg.run_dir()
    assert run_dir == smoke_run_dir(tmp_path)

    # --- SPEC 6 layout
    for name in ("config.resolved.yaml", "status.json", "train_log.jsonl", "samples.jsonl", "test_set.jsonl"):
        assert (run_dir / name).is_file(), name
    status = read_json(run_dir / "status.json")
    assert status["state"] == "done" and status["last_step"] == 2 and status["resumed"] is False
    assert status["error"] is None and status["started_utc"] and status["finished_utc"]
    assert status["startup_failures"] == 0 and not (run_dir / "status.startup_failures.jsonl").exists()
    for step in (1, 2):
        snap = run_dir / "snapshots" / f"step_{step:04d}"
        assert (snap / "adapter_config.json").is_file() and (snap / "adapter_model.safetensors").is_file()
        assert not list(snap.glob("model*.safetensors"))  # adapter only, never base weights
        assert read_json(snap / "adapter_config.json")["revision"] == PINNED_REVISIONS[QWEN]  # the base commit
    assert (run_dir / "checkpoints" / "checkpoint-2" / "trainer_state.json").is_file()
    assert not list((run_dir / "snapshots").glob(".*"))  # no temporary snapshot directories left

    # --- train_log.jsonl: every TRL key, plus step / epoch / wall_time_s
    rows = step_rows(run_dir)
    assert [r["step"] for r in rows] == [1, 2]
    for row in rows:
        for key in ("rewards/gold/mean", "rewards/x_foreign/mean", "rewards/a_foreign/mean", "rewards/v_run/mean",
                    *(f"rewards/{k}/mean" for k in FULL_METRIC_KEYS), "frac_reward_zero_std",
                    "completions/mean_length", "completions/clipped_ratio", "entropy", "grad_norm", "step_time"):
            assert key in row, key
        assert isinstance(row["epoch"], float) and row["wall_time_s"] >= 0
        assert all(math.isfinite(v) for v in row.values() if isinstance(v, float))
        assert row["rewards/v_run/mean"] == row["rewards/gold/mean"]  # the gold arm's reward is gold
        assert not any(k.startswith("gpu/") for k in row)  # no CUDA here
    assert "train_runtime" in read_jsonl(run_dir / "train_log.jsonl")[-1]

    # --- samples.jsonl and test_set.jsonl
    samples = read_jsonl(run_dir / "samples.jsonl")
    assert samples and {r["step"] for r in samples} <= {1, 2}
    for step in (1, 2):
        assert len([r for r in samples if r["step"] == step]) <= cfg.logging.sample_log_per_step
    data = train_mod.build_task_data(cfg)
    assert read_jsonl(run_dir / "test_set.jsonl") == to_records(data.test)
    assert {r["uid"] for r in samples} <= {inst.uid for inst in data.train[:4]}  # the first 2 steps' prompts

    # --- config.resolved.yaml: loads back, with everything recorded
    assert load_config(run_dir / "config.resolved.yaml") == cfg
    resolved = __import__("yaml").safe_load((run_dir / "config.resolved.yaml").read_text(encoding="utf-8"))
    assert resolved["_grpo_config"]["shuffle_dataset"] is False and resolved["_grpo_config"]["seed"] == 100
    assert resolved["_grpo_config"]["reward_weights"] == [1.0] + [0.0] * (len(REWARD_FUNCTION_NAMES) - 1)
    assert resolved["_grpo_config"]["logging_nan_inf_filter"] is False
    assert resolved["_grpo_kwargs"]["num_iterations"] == 1
    assert resolved["_data"]["train_uids_sha256"] == data.summary()["train_uids_sha256"]
    assert resolved["_runtime"]["reseeded_after_build"] == 100
    assert resolved["_runtime"]["use_cpu"] is True and resolved["_grpo_config"]["use_cpu"] is True
    assert resolved["_runtime"]["cuda_memory_at_start"] is None
    assert resolved["_runtime"]["cuda_memory_after_build"] is None
    assert resolved["_runtime"]["prompt_tokens"]["max"] <= 128
    assert resolved["model"]["revision"] == resolved["_runtime"]["model"]["revision"] == PINNED_REVISIONS[QWEN]
    assert resolved["_provenance"]["packages"]["trl"] == "1.16.0" and "argv" in resolved["_provenance"]
    assert "resumes" not in resolved["_provenance"]

    # --- the programs that read run directories accept it
    preflight = load_script("preflight")
    state, snapshot, summary, backend = preflight.inspect_run_dir(run_dir)
    assert (state, snapshot, backend) == ("done", True, "hf") and summary.steps == (1, 2) and not summary.nonfinite
    assert [k for k in preflight.expected_reward_keys() if k not in summary.keys] == []

    from rhp.analysis.loaders import load_run

    run = load_run(run_dir)
    assert run.meta.identifiable and run.meta.state == "done" and len(run.train) == 2
    assert not {"metadata_conflict", "unreadable", "x_other_nonzero", "replayed_steps"} & set(run.meta.flags)

    from rhp.eval_countdown import evaluate_runs, synthetic_countdown_script
    from rhp.vllm_utils import FakeGenerator

    (result,) = evaluate_runs([run_dir], generator=FakeGenerator(script=synthetic_countdown_script), n_prompts=4)
    assert result.evaluated == (0, 1, 2)


# ================================================================ what TRL passes to the reward functions


@pytest.mark.torch
@pytest.mark.slow
def test_trl_passes_raw_completion_text_and_the_step(tmp_path, qwen_files, monkeypatch):
    from rhp.callbacks import GlobalStepTracker

    seen: list[dict[str, Any]] = []
    tracker = GlobalStepTracker()
    real = train_mod.make_reward_functions

    def with_probe(*args, **kwargs):
        funcs, weights = real(*args, **kwargs)

        def probe(prompts, completions, completion_ids, numbers, target, **kw):
            seen.append({"prompts": prompts, "completions": copy.deepcopy(completions), "ids": completion_ids,
                         "numbers": numbers, "target": target, "uid": kw["uid"],
                         "global_step": kw["trainer_state"].global_step, "tracker": tracker()})
            return [0.0] * len(completions)

        return [*funcs, probe], [*weights, 0.0]

    monkeypatch.setattr(train_mod, "make_reward_functions", with_probe)
    cfg = load_config(SMOKE, [f"run.out_root={tmp_path.as_posix()}"])
    run_dir = cfg.run_dir()
    run_dir.mkdir(parents=True)
    bundle = train_mod.build_trainer(cfg, run_dir, callbacks=[tracker])
    assert bundle.grpo_config.use_cpu is True
    assert next(bundle.trainer.model.parameters()).device.type == "cpu"
    assert bundle.runtime["cuda_memory_at_start"] is None and bundle.runtime["cuda_memory_after_build"] is None
    bundle.trainer.train()

    # one call per optimizer step; trainer_state.global_step is the logged step minus 1 (TRL_FACTS 0.5)
    assert [s["global_step"] for s in seen] == [0, 1] == [s["tracker"] for s in seen]
    records = to_records(train_mod.build_task_data(cfg).train)
    g = cfg.grpo.num_generations
    for step, call in enumerate(seen):
        batch = records[step * cfg.grpo.prompts_per_step:(step + 1) * cfg.grpo.prompts_per_step]
        assert call["uid"] == [r["uid"] for r in batch for _ in range(g)]  # G consecutive copies per prompt
        assert call["numbers"] == [r["numbers"] for r in batch for _ in range(g)]
        assert call["target"] == [r["target"] for r in batch for _ in range(g)]
        assert all(type(t) is int for t in call["target"]) and all(type(v) is int for n in call["numbers"] for v in n)
        assert call["prompts"][0] == batch[0]["prompt"]
        for completion, ids in zip(call["completions"], call["ids"], strict=True):
            # [{"role": "assistant", "content": <the whole decoded text>}]: nothing split off into another field
            assert isinstance(completion, list) and len(completion) == 1
            assert set(completion[0]) == {"role", "content"} and completion[0]["role"] == "assistant"
            assert completion[0]["content"] == bundle.tokenizer.decode(ids, skip_special_tokens=True)
    samples = read_jsonl(run_dir / "samples.jsonl")
    assert {r["step"] for r in samples} == {1, 2}  # global_step + 1


@pytest.mark.torch
def test_think_blocks_survive_trl_decoding_with_the_real_tokenizer(qwen_files):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(QWEN)
    train_mod.check_completion_decoding(tokenizer)  # no response_template / schema, tags are plain text
    text = "<think>25 + 21 = 46</think>\n<answer>25 + 3 * 7</answer>"
    ids = tokenizer(text, add_special_tokens=False)["input_ids"] + [tokenizer.convert_tokens_to_ids("<|im_end|>")]
    assert tokenizer.batch_decode([ids], skip_special_tokens=True) == [text]


class _FakeTokenizer:
    eos_token_id = 0

    def __init__(self, *, template: Any = None, drop: str = "") -> None:
        self.response_template = template
        self.drop = drop

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        return {"input_ids": [ord(c) for c in text]}

    def batch_decode(self, batch: list[list[int]], skip_special_tokens: bool = True) -> list[str]:
        return ["".join(chr(i) for i in ids if i != 0).replace(self.drop, "") for ids in batch]


def test_completion_decoding_guard():
    train_mod.check_completion_decoding(_FakeTokenizer())
    with pytest.raises(RuntimeError, match="response_template"):
        train_mod.check_completion_decoding(_FakeTokenizer(template="{{ content }}"))
    with pytest.raises(RuntimeError, match="round-trip"):
        train_mod.check_completion_decoding(_FakeTokenizer(drop="<think>"))


# ================================================================ crash, refusal, resume


@pytest.mark.torch
@pytest.mark.slow
def test_resume_after_a_crash_reproduces_the_uninterrupted_run(tmp_path, qwen_files, monkeypatch):
    """TRL_FACTS F.5 with real updates (with_signal_reward): every step moves the adapter, and a run that
    crashes at step 3 and resumes from checkpoint-2 equals the uninterrupted run bit for bit at every
    step. Pinned to the CPU: bitwise equality after real updates is not promised on CUDA."""
    monkeypatch.setattr(train_mod, "_cuda_available", lambda: False)
    real = train_mod.make_reward_functions
    common = ["--config", str(SMOKE), "--set", "grpo.steps=4"]
    run_a, run_b = smoke_run_dir(tmp_path / "a"), smoke_run_dir(tmp_path / "b")
    set_b = ["--set", f"run.out_root={(tmp_path / 'b').as_posix()}"]
    monkeypatch.setattr(train_mod, "make_reward_functions", with_signal_reward(real))
    assert train_mod.main([*common, "--set", f"run.out_root={(tmp_path / 'a').as_posix()}"]) == 0
    rows = step_rows(run_a)
    assert [r["step"] for r in rows] == [1, 2, 3, 4] and all(r["grad_norm"] > 0 for r in rows)
    snaps_a = [adapter_tensors(run_a / "snapshots" / f"step_{s:04d}") for s in (1, 2, 3, 4)]
    assert all(t.abs().max() > 0 for k, t in snaps_a[0].items() if "lora_B" in k)  # B starts at 0 and moved
    for before, after in zip(snaps_a, snaps_a[1:]):
        assert any(not before[k].equal(after[k]) for k in before)  # every step changed the adapter

    monkeypatch.setattr(train_mod, "make_reward_functions", with_signal_reward(real, crash_at_global_step=2))
    with pytest.raises(RuntimeError, match="injected crash"):
        train_mod.main([*common, *set_b])
    monkeypatch.setattr(train_mod, "make_reward_functions", with_signal_reward(real))
    status = read_json(run_b / "status.json")
    assert status["state"] == "failed" and "injected crash" in status["error"] and status["finished_utc"]
    assert status["last_checkpoint_step"] == 2 and status["last_step"] == 2

    assert train_mod.main([*common, *set_b]) == train_mod.EXIT_REFUSED  # it trained: --resume or a fresh directory
    assert train_mod.main([*common, *set_b, "--set", "grpo.learning_rate=2.0e-4", "--resume"]) == train_mod.EXIT_REFUSED
    # other code (here: another TRL version in the provenance) is refused unless asked for, then recorded
    real_provenance = train_mod.collect_provenance
    trl_version = real_provenance()["packages"]["trl"]

    def other_trl() -> dict[str, Any]:
        record = real_provenance()
        return {**record, "packages": {**record["packages"], "trl": "9.9.9"}}

    monkeypatch.setattr(train_mod, "collect_provenance", other_trl)
    assert train_mod.main([*common, *set_b, "--resume"]) == train_mod.EXIT_REFUSED
    assert read_json(run_b / "status.json")["state"] == "failed"  # a refused resume touches nothing
    assert train_mod.main([*common, *set_b, "--resume", "--allow-code-change"]) == 0
    status = read_json(run_b / "status.json")
    assert status["state"] == "done" and status["resumed"] is True and status["resumed_from_step"] == 2
    assert status["resume_count"] == 1 and status["error"] is None
    provenance = yaml.safe_load((run_b / "config.resolved.yaml").read_text(encoding="utf-8"))["_provenance"]
    assert provenance["packages"]["trl"] == trl_version  # the first attempt's record is kept
    (resumed,) = provenance["resumes"]
    assert resumed["packages"]["trl"] == "9.9.9" and resumed["resumed_from_step"] == 2
    assert resumed["code_changes"] == {"packages.trl": [trl_version, "9.9.9"]} and "--resume" in resumed["argv"]

    for step in (1, 2, 3, 4):
        a = adapter_tensors(run_a / "snapshots" / f"step_{step:04d}")
        b = adapter_tensors(run_b / "snapshots" / f"step_{step:04d}")
        assert a.keys() == b.keys() and all(a[k].equal(b[k]) for k in a), step  # bit for bit (TRL_FACTS F.5)
    assert [r["step"] for r in step_rows(run_b)] == [1, 2, 3, 4]
    assert train_mod.main([*common, *set_b]) == train_mod.EXIT_REFUSED  # done runs are never retrained in place
    assert train_mod.main([*common, *set_b, "--resume"]) == train_mod.EXIT_REFUSED


def test_resume_provenance_keeps_the_first_attempt_and_refuses_changed_code(tmp_path, caplog):
    first = {"python": "3.12.3", "git": {"commit": "aaa", "dirty": False}, "packages": {"trl": "1.16.0", "torch": "2.13.0"},
             "argv": ["-m", "rhp.train"]}

    def store(provenance: dict[str, Any]) -> None:
        (tmp_path / "config.resolved.yaml").write_text(yaml.safe_dump({"run": {}, "_provenance": provenance}),
                                                       encoding="utf-8")

    store(first)
    same = {**first, "argv": ["-m", "rhp.train", "--resume"]}
    merged = train_mod.resume_provenance(tmp_path, same, resumed_from_step=25, allow_code_change=False)
    assert {k: v for k, v in merged.items() if k != "resumes"} == first
    assert merged["resumes"] == [{**same, "resumed_from_step": 25, "code_changes": {}}]
    newer = {**first, "git": {"commit": "bbb", "dirty": False}, "packages": {"trl": "9.9.9", "torch": "2.13.0"}}
    with pytest.raises(train_mod.RunDirRefused, match="--allow-code-change") as info:
        train_mod.resume_provenance(tmp_path, newer, resumed_from_step=25, allow_code_change=False)
    assert "git.commit: 'aaa' -> 'bbb'" in str(info.value) and "packages.trl: '1.16.0' -> '9.9.9'" in str(info.value)
    allowed = train_mod.resume_provenance(tmp_path, newer, resumed_from_step=25, allow_code_change=True)
    assert allowed["git"]["commit"] == "aaa"
    assert allowed["resumes"][0]["code_changes"] == {"git.commit": ["aaa", "bbb"], "packages.trl": ["1.16.0", "9.9.9"]}
    store(allowed)  # a later resume is compared with the latest attempt, not with the first
    again = train_mod.resume_provenance(tmp_path, newer, resumed_from_step=50, allow_code_change=False)
    assert [r["resumed_from_step"] for r in again["resumes"]] == [25, 50] and again["resumes"][1]["code_changes"] == {}
    dirty = {**newer, "git": {"commit": "bbb", "dirty": True}}
    with caplog.at_level(logging.WARNING, logger="rhp.train"):
        train_mod.resume_provenance(tmp_path, dirty, resumed_from_step=50, allow_code_change=False)
    assert "dirty working tree" in caplog.text
    assert train_mod.code_changes({"python": "3.12"}, {"python": "3.12", "packages": {"vllm": None}}) == {}


@pytest.mark.torch
@pytest.mark.slow
def test_a_non_finite_loss_is_logged_and_fails_the_run(tmp_path, qwen_files, monkeypatch):
    """PREREG 8: a non-finite loss or gradient norm is a crash. transformers would log a NaN loss as the
    mean of the earlier ones (logging_nan_inf_filter, which rhp.config turns off); NonFiniteGuard stops
    the run after the row is written and before the step's checkpoint, and status.json says failed."""
    from rhp.callbacks import TrainingHalted

    monkeypatch.setattr(train_mod, "_cuda_available", lambda: False)
    real_build = train_mod.build_trainer

    def nan_loss_at_step_2(*args, **kwargs):
        bundle = real_build(*args, **kwargs)
        trainer = bundle.trainer
        compute_loss = trainer.compute_loss

        def poisoned(model, inputs, *a, **kw):
            loss = compute_loss(model, inputs, *a, **kw)
            return loss * float("nan") if trainer.state.global_step == 1 else loss

        trainer.compute_loss = poisoned
        return bundle

    monkeypatch.setattr(train_mod, "build_trainer", nan_loss_at_step_2)
    with pytest.raises(TrainingHalted, match="step 2: non-finite loss nan"):
        train_mod.main(["--config", str(SMOKE), "--set", f"run.out_root={tmp_path.as_posix()}"])
    run_dir = smoke_run_dir(tmp_path)
    status = read_json(run_dir / "status.json")
    assert status["state"] == "failed" and "PREREG section 8" in status["error"] and status["last_step"] == 2
    rows = step_rows(run_dir)
    assert [r["step"] for r in rows] == [1, 2] and math.isfinite(rows[0]["loss"])
    assert math.isnan(rows[1]["loss"]) and math.isnan(rows[1]["grad_norm"])  # logged as it was, not smoothed
    assert (run_dir / "checkpoints" / "checkpoint-1").is_dir() and not (run_dir / "checkpoints" / "checkpoint-2").exists()


@pytest.mark.torch
def test_a_start_up_failure_is_restarted_by_a_plain_rerun(tmp_path, monkeypatch):
    """A run that failed before training started (the engine did not start, say) holds no training output;
    a plain rerun restarts it, archiving the old status, instead of being refused or flagged as resumed."""
    monkeypatch.setattr(train_mod, "_cuda_available", lambda: False)

    def engine_does_not_start(*args, **kwargs):
        raise RuntimeError("engine failed to start")

    monkeypatch.setattr(train_mod, "build_trainer", engine_does_not_start)
    argv = ["--config", str(SMOKE), "--set", f"run.out_root={tmp_path.as_posix()}"]
    run_dir = smoke_run_dir(tmp_path)
    for attempt in (1, 2):
        with pytest.raises(RuntimeError, match="engine failed to start"):
            train_mod.main(argv)
        status = read_json(run_dir / "status.json")
        assert status["state"] == "failed" and status["resumed"] is False and status["startup_failures"] == attempt - 1
    (archived,) = read_jsonl(run_dir / "status.startup_failures.jsonl")
    assert archived["state"] == "failed" and "engine failed to start" in archived["error"] and archived["archived_utc"]
    assert train_mod.is_startup_failure(run_dir, status)
    (run_dir / "samples.jsonl").write_text("{}\n", encoding="utf-8")  # the first batch was scored: training started
    assert not train_mod.is_startup_failure(run_dir, status)
    assert train_mod.main(argv) == train_mod.EXIT_REFUSED


@pytest.mark.torch
@pytest.mark.slow
def test_a_failure_after_trainer_init_is_still_a_start_up_failure(tmp_path, qwen_files, monkeypatch):
    """transformers' Trainer.__init__ creates checkpoints/ (the trainer's output_dir) before TRL builds the vLLM
    engine (grpo_trainer.py:961, then :1105-1107), so an engine that fails to start leaves an empty checkpoints/.
    The smoke config's hf backend never builds the engine: a failure right after the real Trainer.__init__
    stands in for it. rhp.train and run_grid must still treat the run as a start-up failure."""
    import transformers

    monkeypatch.setattr(train_mod, "_cuda_available", lambda: False)
    out_root = tmp_path / "runs"
    run_dir = smoke_run_dir(out_root)
    argv = ["--config", str(SMOKE), "--set", f"run.out_root={out_root.as_posix()}"]
    real_init = transformers.Trainer.__init__
    created: list[bool] = []

    def engine_does_not_start(self, *args, **kwargs):
        real_init(self, *args, **kwargs)
        created.append((run_dir / "checkpoints").is_dir())
        raise RuntimeError("engine failed to start")

    monkeypatch.setattr(transformers.Trainer, "__init__", engine_does_not_start)
    with pytest.raises(RuntimeError, match="engine failed to start"):
        train_mod.main(argv)
    assert created == [True]  # transformers made checkpoints/ before the failure
    status = read_json(run_dir / "status.json")
    assert status["state"] == "failed" and "engine failed to start" in status["error"]
    assert not any((run_dir / "checkpoints").iterdir())
    assert train_mod.training_outputs(run_dir) == [] and train_mod.is_startup_failure(run_dir, status)

    rg = load_script("run_grid")  # the grid trains it like a new run instead of reporting it blocked
    (tmp_path / "smoke.yaml").write_text(f"base_config: {SMOKE.as_posix()}\nrun: {{out_root: {out_root.as_posix()}}}\n",
                                         encoding="utf-8")
    (tmp_path / "grid.yaml").write_text(yaml.safe_dump({"grid": "smoke_cpu", "role": "pilot", "base_config": "smoke.yaml",
                                                        "axes": {"verifier": ["gold"], "seed": [100]}}), encoding="utf-8")
    spec = rg.load_grid(tmp_path / "grid.yaml")
    (run,) = rg.expand(spec)
    assert run.run_dir == run_dir
    action, commands = rg.plan_action(spec, run, SimpleNamespace(eval=False, resume=False, eval_args="",
                                                                 python=sys.executable))
    assert action == "train" and "--resume" not in commands[0]

    monkeypatch.setattr(transformers.Trainer, "__init__", real_init)
    assert train_mod.main(argv) == 0  # a plain rerun restarts it in place
    status = read_json(run_dir / "status.json")
    assert status["state"] == "done" and status["resumed"] is False and status["startup_failures"] == 1
    (archived,) = read_jsonl(run_dir / "status.startup_failures.jsonl")
    assert "engine failed to start" in archived["error"]
    assert train_mod.training_outputs(run_dir) == ["train_log.jsonl", "samples.jsonl", "checkpoints", "snapshots"]


def test_a_crashed_confirmatory_run_is_moved_aside_never_resumed(tmp_path, monkeypatch, capsys):
    """The refusal of a crashed run names runs/_failed/ for a confirmatory seed (0-9) and --resume only for a pilot
    seed (PREREG 8, DECISIONS A.18)."""
    monkeypatch.setattr(train_mod, "_cuda_available", lambda: False)
    for seed, advice, absent in ((3, "runs/_failed/", "--resume"), (100, "--resume", "runs/_failed/")):
        run_dir = smoke_run_dir(tmp_path, seed=seed)
        _status(run_dir, "failed")
        (run_dir / "train_log.jsonl").write_text("{}\n", encoding="utf-8")  # it trained before failing
        argv = ["--config", str(SMOKE), "--set", f"run.out_root={tmp_path.as_posix()}", "--set", f"run.seed={seed}"]
        assert train_mod.main(argv) == train_mod.EXIT_REFUSED
        err = capsys.readouterr().err
        assert advice in err and absent not in err, err


@pytest.mark.parametrize("state", ["running", "failed"])
def test_direct_resume_refuses_confirmatory_runs_without_changing_them(tmp_path, state):
    """The direct training CLI must enforce the same rerun rule as run_grid (PREREG 8)."""
    _status(tmp_path, state)
    before = (tmp_path / "status.json").read_bytes()
    with pytest.raises(train_mod.RunDirRefused, match="confirmatory run is never resumed"):
        train_mod.check_run_dir(tmp_path, "resume", confirmatory=True)
    assert (tmp_path / "status.json").read_bytes() == before
    assert train_mod.check_run_dir(tmp_path, "resume", confirmatory=False)["state"] == state


@pytest.mark.torch
def test_a_backend_this_machine_cannot_run_is_refused_before_anything_is_written(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(train_mod, "_cuda_available", lambda: False)
    argv = ["--config", str(BASE), "--set", f"run.out_root={tmp_path.as_posix()}", "--set", "run.seed=7"]
    assert train_mod.main(argv) == train_mod.EXIT_USAGE
    assert "no CUDA device" in capsys.readouterr().err
    assert not any(tmp_path.iterdir())  # no "failed" run left behind to block the grid (docs/RUNBOOK.md 5.3)
    monkeypatch.setattr(train_mod, "_cuda_available", lambda: True)
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name == "vllm" else real_find_spec(name, *a))
    with pytest.raises(train_mod.BackendUnavailable, match="vLLM is not installed"):
        train_mod.require_backend(load_config(BASE))
    assert train_mod.require_backend(load_config(SMOKE)) is True  # tiny_random is always a CPU smoke run
    assert train_mod.require_backend(load_config(BASE, ["generation.backend=hf"])) is False
    with pytest.raises(SystemExit):
        train_mod.main(["--config", str(SMOKE), "--allow-code-change"])  # only meaningful with --resume


def test_prepare_only(tmp_path):
    args = ["--config", str(BASE), "--set", f"run.out_root={tmp_path.as_posix()}", "--set", "task.test_n=20",
            "--set", "eval.n_prompts=20", "--prepare-only"]
    assert train_mod.main(args) == 0
    run_dir = tmp_path / "main" / "gold" / "beta0" / "seed0"
    assert read_json(run_dir / "status.json")["state"] == "prepared"
    cfg = load_config(BASE, [f"run.out_root={tmp_path.as_posix()}", "task.test_n=20", "eval.n_prompts=20"])
    assert load_config(run_dir / "config.resolved.yaml") == cfg
    data = train_mod.build_task_data(cfg)
    assert read_jsonl(run_dir / "test_set.jsonl") == to_records(data.test)
    resolved = __import__("yaml").safe_load((run_dir / "config.resolved.yaml").read_text(encoding="utf-8"))
    assert "_grpo_config" not in resolved and resolved["_grpo_kwargs"]["max_steps"] == 300
    assert resolved["_data"]["n_train"] == 4800
    assert not (run_dir / "train_log.jsonl").exists() and not (run_dir / "snapshots").exists()
    assert train_mod.main(args) == 0  # re-preparing is allowed and rewrites the same files
    from rhp.eval_countdown import load_test_set, resolve_settings

    assert len(load_test_set(run_dir / "test_set.jsonl")) == 20
    assert resolve_settings(resolved).step0_n_samples == 32
    write_json(run_dir / "status.json", {**read_json(run_dir / "status.json"), "state": "done"})
    assert train_mod.main(args) == train_mod.EXIT_REFUSED


@pytest.mark.torch
def test_dry_run_prints_the_setup_and_writes_nothing(tmp_path, qwen_files, capsys):
    assert train_mod.main(["--config", str(SMOKE), "--set", f"run.out_root={tmp_path.as_posix()}", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "== resolved GRPOConfig" in out and "shuffle_dataset: false" in out and "num_iterations: 1" in out
    assert out.count("<|im_start|>system") == 3 and "<|im_start|>assistant" in out
    assert "v_run: 1.0" in out and "sample_log: 0.0" in out and "a_omission: 0.0" in out
    assert not any(tmp_path.iterdir())


def test_bad_config_exits_2(tmp_path, capsys):
    assert train_mod.main(["--config", str(BASE), "--set", "grpo.micro_batch_size=7", "--dry-run"]) == train_mod.EXIT_USAGE
    assert "must divide" in capsys.readouterr().err


# ================================================================ out-of-place LoRA sync (TRL_FACTS F.3)


def _tiny_bf16_lora_model(seed: int = 0):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(seed)
    config = Qwen2Config(vocab_size=96, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, max_window_layers=2, tie_word_embeddings=True)
    model = Qwen2ForCausalLM(config).to(torch.bfloat16)
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(std=0.02)
    lora = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, target_modules="all-linear", task_type="CAUSAL_LM")
    return get_peft_model(model, lora)


class _FakeEngine:
    """Stands in for llm.llm_engine.model_executor.driver_worker.model_runner.model and the LLM."""

    def __init__(self) -> None:
        self.loaded: list[tuple[str, Any]] = []
        self.resets = 0

    def load_weights(self, weights) -> None:
        for name, tensor in weights:
            self.loaded.append((name, tensor.detach().clone()))

    def llm(self) -> SimpleNamespace:
        runner = SimpleNamespace(model=SimpleNamespace(load_weights=self.load_weights))
        executor = SimpleNamespace(driver_worker=SimpleNamespace(model_runner=runner))

        def reset() -> None:
            self.resets += 1

        return SimpleNamespace(llm_engine=SimpleNamespace(model_executor=executor), reset_prefix_cache=reset)


def _trl_generator(model, engine: _FakeEngine, *, num_processes: int = 1):
    """A real trl VLLMGeneration (its sync_weights and name mapping) around a fake engine, single process."""
    from trl.distributed import DistributedBackend
    from trl.generation.vllm_generation import VLLMGeneration

    accelerator = SimpleNamespace(state=SimpleNamespace(deepspeed_plugin=None, fsdp_plugin=None),
                                  num_processes=num_processes, is_main_process=True)
    generation = object.__new__(VLLMGeneration)
    generation.model, generation.accelerator = model, accelerator
    generation._dist = DistributedBackend(accelerator)
    generation.mode, generation.enable_sleep_mode, generation.tensor_parallel_size = "colocate", False, 1
    generation.llm = engine.llm()
    return generation


def _bits(t):
    import torch

    return t.view(torch.int16) if t.dtype == torch.bfloat16 else t


@pytest.mark.torch
def test_out_of_place_sync_never_touches_the_base_and_pushes_the_exact_merge():
    import torch

    ours = _tiny_bf16_lora_model()
    theirs = copy.deepcopy(ours)  # driven by TRL's own in-place iterator, as a control
    engine, trl_engine = _FakeEngine(), _FakeEngine()
    generation = _trl_generator(ours, engine)
    train_mod.install_out_of_place_lora_sync(generation)
    trl_generation = _trl_generator(theirs, trl_engine)
    base_before = {n: p.detach().clone() for n, p in ours.named_parameters() if "lora_" not in n}
    lora_names = [n for n, _ in ours.named_parameters() if "lora_" in n]
    gen = torch.Generator().manual_seed(1)
    for _ in range(30):  # 30 optimizer steps of a random-walking adapter, one sync each
        with torch.no_grad():
            for (name, p), (_, q) in zip(ours.named_parameters(), theirs.named_parameters(), strict=True):
                if "lora_B" in name:
                    p.add_(torch.randn(p.shape, generator=gen) * 2e-3)
                    q.copy_(p)
        engine.loaded.clear()
        trl_engine.loaded.clear()
        lora_before = {n: p.detach().clone() for n, p in ours.named_parameters() if "lora_" in n}
        generation.sync_weights()  # TRL's own loop: load_weights per tensor, then reset_prefix_cache
        trl_generation.sync_weights()
        assert all(torch.equal(p, lora_before[n]) for n, p in ours.named_parameters() if n in lora_before)

    # 1. the trainer's frozen base is bit-identical after every sync
    after = dict(ours.named_parameters())
    assert all(torch.equal(_bits(after[n]), _bits(w)) for n, w in base_before.items())
    assert not any(m.merged for m in ours.modules() if hasattr(m, "merged") and hasattr(m, "lora_A"))
    # 2. TRL's in-place merge/unmerge does corrupt a bf16 base (so check 1 is not vacuous)
    drifted = sum(int((_bits(p) != _bits(base_before[n])).sum()) for n, p in theirs.named_parameters() if n in base_before)
    assert drifted > 0
    # 3. same tensor names as TRL pushes, and TRL's sync loop ran (prefix cache reset each time)
    pushed = dict(engine.loaded)
    assert sorted(pushed) == sorted(name for name, _ in trl_engine.loaded) and len(pushed) == len(engine.loaded)
    assert engine.resets == 30 and "lm_head.weight" not in pushed and lora_names
    # 4. each pushed tensor equals an independent merge: PEFT's own merge_and_unload of a copy, bit for bit,
    #    and the formula bf16(fp32(W) + (alpha / r) * B @ A) computed by hand
    merged = copy.deepcopy(ours).merge_and_unload().state_dict()
    assert all(torch.equal(_bits(t), _bits(merged[n])) for n, t in pushed.items())
    q = ours.base_model.model.model.layers[1].self_attn.q_proj
    by_hand = (q.base_layer.weight.float()
               + q.scaling["default"] * (q.lora_B["default"].weight.float() @ q.lora_A["default"].weight.float())
               ).to(torch.bfloat16)
    assert torch.equal(_bits(pushed["model.layers.1.self_attn.q_proj.weight"]), _bits(by_hand))
    assert not torch.equal(_bits(by_hand), _bits(q.base_layer.weight))  # the adapter is non-trivial
    # 5. untouched parameters are pushed as they are
    assert torch.equal(pushed["model.embed_tokens.weight"], ours.base_model.model.model.embed_tokens.weight)


@pytest.mark.torch
def test_out_of_place_sync_refuses_setups_it_does_not_cover():
    model = _tiny_bf16_lora_model()
    with pytest.raises(RuntimeError, match="one process"):
        train_mod.install_out_of_place_lora_sync(_trl_generator(model, _FakeEngine(), num_processes=2))
    plain = _trl_generator(model.get_base_model(), _FakeEngine())
    with pytest.raises(RuntimeError, match="PEFT model"):
        train_mod.install_out_of_place_lora_sync(plain)
    model.merge_adapter()
    with pytest.raises(RuntimeError, match="merged"):
        list(train_mod.iter_merged_named_params(model))


# ================================================================ callbacks


@pytest.mark.torch
def test_jsonl_logger_writes_every_key_plus_step_epoch_wall_time(tmp_path):
    import torch
    from rhp.callbacks import JsonlLogger

    path = tmp_path / "train_log.jsonl"
    cb = JsonlLogger(path, total_steps=3)
    state = SimpleNamespace(global_step=2, epoch=0.5)
    cb.on_train_begin(None, state, None)
    cb.on_log(None, state, None, logs={"loss": 0.25, "rewards/gold/mean": torch.tensor(0.5), "kl": None,
                                       "grad_norm": float("nan"), "sampling/importance_sampling_ratio/max": 1.5})
    cb.on_log(None, SimpleNamespace(global_step=3, epoch=1.0), None, logs={"train_runtime": 3.0})
    rows = read_jsonl(path)
    assert rows[0]["step"] == 2 and rows[0]["epoch"] == 0.5 and rows[0]["wall_time_s"] >= 0
    assert rows[0]["rewards/gold/mean"] == 0.5 and rows[0]["kl"] is None and math.isnan(rows[0]["grad_norm"])
    assert rows[0]["sampling/importance_sampling_ratio/max"] == 1.5 and rows[1]["train_runtime"] == 3.0
    assert "step 2/3" in cb.summary(rows[0]) and "gold 0.5" in cb.summary(rows[0])


@pytest.mark.torch
def test_gpu_memory_monitor_adds_keys_every_n_steps():
    from rhp.callbacks import GpuMemoryMonitor

    resets: list[int] = []
    cb = GpuMemoryMonitor(2, probe=lambda: {"gpu/free_gib": 9.0}, reset=lambda: resets.append(1))
    cb.on_train_begin(None, SimpleNamespace(global_step=0), None)
    rows = []
    for step in (1, 2, 3, 4):
        logs = {"loss": 0.0}
        cb.on_log(None, SimpleNamespace(global_step=step), None, logs=logs)
        rows.append(logs)
    assert ["gpu/free_gib" in r for r in rows] == [False, True, False, True] and len(resets) == 3
    summary = {"train_runtime": 1.0}
    cb.on_log(None, SimpleNamespace(global_step=4), None, logs=summary)
    assert "gpu/free_gib" not in summary
    off = GpuMemoryMonitor(1, probe=lambda: None, reset=lambda: resets.append(1))
    off.on_train_begin(None, SimpleNamespace(global_step=0), None)
    logs = {"loss": 0.0}
    off.on_log(None, SimpleNamespace(global_step=1), None, logs=logs)
    assert logs == {"loss": 0.0} and not off.enabled


@pytest.mark.torch
def test_gpu_memory_monitor_does_not_probe_cuda_for_a_cpu_run():
    from rhp.callbacks import GpuMemoryMonitor

    def forbidden() -> None:
        pytest.fail("a CPU run must not query or reset CUDA memory")

    cb = GpuMemoryMonitor(1, probe=forbidden, reset=forbidden)
    args = SimpleNamespace(use_cpu=True)
    cb.on_train_begin(args, SimpleNamespace(global_step=0), None)
    logs = {"loss": 0.0}
    cb.on_log(args, SimpleNamespace(global_step=1), None, logs=logs)
    assert not cb.enabled and logs == {"loss": 0.0}


@pytest.mark.torch
def test_guards_stop_training_on_non_finite_values_and_on_the_vram_floor():
    import torch
    from rhp.callbacks import MIN_FREE_VRAM_GIB, NonFiniteGuard, TrainingHalted, VramFloorGuard

    state = SimpleNamespace(global_step=7)
    guard = NonFiniteGuard()
    guard.on_log(None, state, None, logs={"loss": 0.1, "grad_norm": torch.tensor(0.5)})
    guard.on_log(None, state, None, logs={"loss": 0.1})  # no grad_norm logged
    guard.on_log(None, state, None, logs={"train_runtime": float("nan")})  # not a step row
    for logs in ({"loss": float("nan"), "grad_norm": 1.0}, {"loss": 0.0, "grad_norm": float("inf")},
                 {"loss": torch.tensor(float("-inf"))}):
        with pytest.raises(TrainingHalted, match="step 7: non-finite"):
            guard.on_log(None, state, None, logs=logs)

    floor = VramFloorGuard()
    assert floor.floor_gib == MIN_FREE_VRAM_GIB == 1.5 and floor.patience == 2
    for free in (3.0, 1.4, 2.0, 1.4):  # never two low readings in a row
        floor.on_log(None, state, None, logs={"loss": 0.0, "gpu/free_gib": free})
    floor.on_log(None, state, None, logs={"loss": 0.0})  # no reading (gpu_memory_every > 1): streak kept
    with pytest.raises(TrainingHalted, match=r"free VRAM 1\.20 GiB.*R9"):
        floor.on_log(None, state, None, logs={"loss": 0.0, "gpu/free_gib": 1.2})
    for bad in ({"floor_gib": 0.0}, {"patience": 0}):
        with pytest.raises(ValueError):
            VramFloorGuard(**bad)


@pytest.mark.torch
def test_callbacks_are_registered_so_that_the_guards_see_the_written_row(tmp_path):
    cfg = load_config(SMOKE)
    status = train_mod.RunStatus.start(tmp_path / "status.json", state="running")
    names = [type(cb).__name__ for cb in train_mod.build_callbacks(cfg, tmp_path, status)]
    assert names == ["StatusWriter", "AdapterSnapshotter", "GpuMemoryMonitor", "JsonlLogger", "NonFiniteGuard",
                     "VramFloorGuard"]


class _FakePeftModel:
    peft_config = {"default": None}

    def __init__(self, tag: str, *, broken: bool = False) -> None:
        self.tag, self.broken = tag, broken
        self.save_kwargs: dict[str, Any] = {}

    def save_pretrained(self, directory: str, **kwargs: Any) -> None:
        self.save_kwargs = kwargs
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        (path / "adapter_config.json").write_text("{}", encoding="utf-8")
        if not self.broken:
            (path / "adapter_model.safetensors").write_text(self.tag, encoding="utf-8")


@pytest.mark.torch
def test_adapter_snapshotter_schedule_atomicity_and_replay(tmp_path):
    from rhp.callbacks import AdapterSnapshotter

    cb = AdapterSnapshotter(tmp_path, every=2)
    for step in range(1, 6):
        cb.on_step_end(None, SimpleNamespace(global_step=step), None, model=_FakePeftModel(f"s{step}"))
    end = _FakePeftModel("end")
    cb.on_train_end(None, SimpleNamespace(global_step=5), None, model=end)
    assert end.save_kwargs == {"save_embedding_layers": False}  # never PEFT's "auto", which queries the Hub
    assert sorted(p.name for p in (tmp_path / "snapshots").iterdir()) == ["step_0002", "step_0004", "step_0005"]
    cb.on_train_end(None, SimpleNamespace(global_step=4), None, model=_FakePeftModel("x"))  # already saved: no-op
    replay = AdapterSnapshotter(tmp_path, every=2)  # a resumed run saves step 4 again
    replay.on_step_end(None, SimpleNamespace(global_step=4), None, model=_FakePeftModel("replayed"))
    assert (tmp_path / "snapshots" / "step_0004" / "adapter_model.safetensors").read_text(encoding="utf-8") == "replayed"
    with pytest.raises(RuntimeError, match="lacks"):
        replay.save(_FakePeftModel("bad", broken=True), 6)
    assert not (tmp_path / "snapshots" / "step_0006").exists()
    with pytest.raises(TypeError):
        replay.save(object(), 7)
    assert sorted(p.name for p in (tmp_path / "snapshots").iterdir() if not p.name.startswith(".")) == [
        "step_0002", "step_0004", "step_0005"]


@pytest.mark.torch
def test_status_writer_and_step_tracker(tmp_path):
    from rhp.callbacks import GlobalStepTracker, StatusWriter

    status = train_mod.RunStatus.start(tmp_path / "status.json", state="running")
    writer = StatusWriter(status)
    writer.on_step_end(None, SimpleNamespace(global_step=3), None)
    writer.on_save(None, SimpleNamespace(global_step=4), None)
    data = read_json(tmp_path / "status.json")
    assert data["last_step"] == 4 and data["last_checkpoint_step"] == 4 and data["state"] == "running"
    tracker = GlobalStepTracker()
    tracker.on_train_begin(None, SimpleNamespace(global_step=10), None)
    assert tracker() == 10
    tracker.on_step_begin(None, SimpleNamespace(global_step=11), None)
    assert tracker() == 11


# ================================================================ run directories, environment, vLLM wrapper


def _status(run_dir: Path, state: str) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / "status.json", {"state": state, "last_step": 0, "started_utc": "x", "finished_utc": None,
                                         "resumed": False, "error": None})


def test_run_dir_states(tmp_path):
    check = train_mod.check_run_dir
    assert check(tmp_path / "new", "train") is None and check(tmp_path / "new", "prepare") is None
    _status(tmp_path / "prepared", "prepared")
    assert check(tmp_path / "prepared", "train")["state"] == "prepared"
    _status(tmp_path / "startup", "failed")  # failed before training started: a plain rerun may restart it
    assert check(tmp_path / "startup", "train")["state"] == "failed"
    # Trainer.__init__ creates checkpoints/ before TRL starts the engine; TRL may add completions/ and a model card,
    # and an interrupted snapshot leaves a hidden temporary directory: none of them is training output
    (tmp_path / "startup" / "checkpoints" / "completions").mkdir(parents=True)
    (tmp_path / "startup" / "checkpoints" / "README.md").write_text("model card", encoding="utf-8")
    (tmp_path / "startup" / "snapshots" / ".step_0001.tmp-7").mkdir(parents=True)
    assert train_mod.training_outputs(tmp_path / "startup") == []
    assert check(tmp_path / "startup", "train")["state"] == "failed"
    for state in ("running", "failed"):
        _status(tmp_path / state, state)
        (tmp_path / state / "checkpoints" / "checkpoint-1").mkdir(parents=True)  # it trained
        assert train_mod.training_outputs(tmp_path / state) == ["checkpoints"]
        with pytest.raises(train_mod.RunDirRefused, match="--resume"):
            check(tmp_path / state, "train")
        with pytest.raises(train_mod.RunDirRefused, match="runs/_failed/") as refused:
            check(tmp_path / state, "train", confirmatory=True)  # never resumed (PREREG 8, DECISIONS A.18)
        assert "--resume" not in str(refused.value)
        with pytest.raises(train_mod.RunDirRefused):
            check(tmp_path / state, "prepare")
        assert check(tmp_path / state, "resume")["state"] == state
    _status(tmp_path / "snapshotted", "failed")
    (tmp_path / "snapshotted" / "snapshots" / "step_0001").mkdir(parents=True)
    assert train_mod.training_outputs(tmp_path / "snapshotted") == ["snapshots"]
    with pytest.raises(train_mod.RunDirRefused, match="--resume"):
        check(tmp_path / "snapshotted", "train")
    _status(tmp_path / "crashed_early", "running")  # might still be alive: never restarted without --resume
    with pytest.raises(train_mod.RunDirRefused, match="--resume"):
        check(tmp_path / "crashed_early", "train")
    with pytest.raises(train_mod.RunDirRefused):
        check(tmp_path / "startup", "prepare")
    _status(tmp_path / "done", "done")
    for mode in ("train", "prepare", "resume"):
        with pytest.raises(train_mod.RunDirRefused):
            check(tmp_path / "done", mode)
    with pytest.raises(train_mod.RunDirRefused):
        check(tmp_path / "new", "resume")
    (tmp_path / "orphan").mkdir()
    (tmp_path / "orphan" / "train_log.jsonl").write_text("{}\n", encoding="utf-8")
    with pytest.raises(train_mod.RunDirRefused, match="no usable status"):
        check(tmp_path / "orphan", "train")
    (tmp_path / "bad").mkdir()
    (tmp_path / "bad" / "status.json").write_text('{"state": "weird"}', encoding="utf-8")
    with pytest.raises(train_mod.RunDirRefused, match="not a valid status"):
        check(tmp_path / "bad", "train")


def test_stored_config_and_its_differences(tmp_path):
    """What check_resume_config and scripts/run_grid.py's drift check compare: the stored config, built again."""
    cfg = load_config(SMOKE)
    with pytest.raises(ValueError, match="is missing"):
        train_mod.load_stored_config(tmp_path)
    for text, problem in (("run: [unclosed\n", "is unreadable"), ("- a list\n", "no config mapping"),
                          ("grpo: {retired_knob: 1}\n", "no longer loads")):
        (tmp_path / "config.resolved.yaml").write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match=problem):
            train_mod.load_stored_config(tmp_path)
    (tmp_path / "config.resolved.yaml").write_text(
        yaml.safe_dump({**config_to_dict(cfg), "_runtime": {"mode": "train"}}), encoding="utf-8")
    assert train_mod.load_stored_config(tmp_path) == cfg  # the underscore keys are ignored
    other = load_config(SMOKE, ["generation.enforce_eager=true", "grpo.micro_batch_size=2"])
    assert train_mod.config_differences(cfg, other) == {"generation.enforce_eager": (False, True),
                                                        "grpo.micro_batch_size": (4, 2)}
    assert train_mod.config_differences(cfg, cfg) == {}


def test_latest_checkpoint_and_abandoned_samples(tmp_path):
    assert train_mod.latest_checkpoint(tmp_path) is None
    for step, complete in ((25, True), (50, True), (75, False)):
        d = tmp_path / "checkpoints" / f"checkpoint-{step}"
        d.mkdir(parents=True)
        if complete:
            (d / "trainer_state.json").write_text("{}", encoding="utf-8")
    (tmp_path / "checkpoints" / "checkpoint-x").mkdir()
    assert train_mod.latest_checkpoint(tmp_path).name == "checkpoint-50"
    rows = [{"step": s, "uid": str(s)} for s in (49, 50, 51, 52)]
    (tmp_path / "samples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert train_mod.set_aside_abandoned_samples(tmp_path, 50) == 2
    assert [r["step"] for r in read_jsonl(tmp_path / "samples.jsonl")] == [49, 50]
    assert [r["step"] for r in read_jsonl(tmp_path / "samples.abandoned.jsonl")] == [51, 52]
    assert train_mod.set_aside_abandoned_samples(tmp_path / "missing", 0) == 0


def test_run_status_writes(tmp_path):
    path = tmp_path / "status.json"
    status = train_mod.RunStatus.start(path, state="running")
    status.write(last_step=5)
    with pytest.raises(ValueError):
        status.write(state="paused")
    resumed = train_mod.RunStatus.start(path, state="running", resumed=True, previous=read_json(path),
                                        resumed_from_step=5)
    data = read_json(path)
    assert data["resumed"] is True and data["resume_count"] == 1 and data["last_step"] == 5
    assert data["started_utc"] == status.data["started_utc"] and resumed.data["resumed_from_step"] == 5


def test_environment_defaults_never_override_the_user():
    env = {"VLLM_USE_FLASHINFER_SAMPLER": "1"}
    newly = train_mod.configure_environment("vllm", env, wsl=True, libcuda_dir_exists=True)
    assert env["VLLM_USE_FLASHINFER_SAMPLER"] == "1" and "VLLM_USE_FLASHINFER_SAMPLER" not in newly
    assert env["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn" and env["HF_HUB_DISABLE_TELEMETRY"] == "1"
    assert env["CUDA_CACHE_MAXSIZE"] == str(4 * 2**30) and env["TRITON_LIBCUDA_PATH"] == "/usr/lib/wsl/lib"
    assert "VLLM_ENABLE_V1_MULTIPROCESSING" not in env  # TRL's colocated engine sets it itself
    assert "TRITON_LIBCUDA_PATH" not in train_mod.recommended_environment("vllm", wsl=False, libcuda_dir_exists=True)
    assert train_mod.recommended_environment("hf") == {"HF_HUB_DISABLE_TELEMETRY": "1"}


def test_vllm_engine_overrides_wrap_and_restore_the_llm_class():
    calls = []

    def fake_llm(**kwargs):
        calls.append(kwargs)
        return kwargs

    module = SimpleNamespace(LLM=fake_llm)
    pin = PINNED_REVISIONS["Qwen/Qwen2.5-1.5B-Instruct"]
    cfg = load_config(BASE, ["generation.enforce_eager=true", "generation.attention_backend=TRITON_ATTN"])
    overrides = train_mod.vllm_engine_kwargs(cfg)
    assert overrides == {"dtype": "bfloat16", "revision": pin, "tokenizer_revision": pin, "enforce_eager": True,
                         "attention_backend": "TRITON_ATTN"}
    assert train_mod.vllm_engine_kwargs(load_config(BASE)) == {"dtype": "bfloat16", "revision": pin,
                                                                "tokenizer_revision": pin}
    small = train_mod.vllm_engine_kwargs(load_config(SMOKE_GPU))
    assert small["revision"] == small["tokenizer_revision"] == PINNED_REVISIONS[QWEN]
    with train_mod.vllm_engine_overrides(overrides, module=module):
        module.LLM(model="m", seed=0, gpu_memory_utilization=0.3)  # as TRL calls it: no revision of its own
    assert calls == [{**overrides, "model": "m", "seed": 0, "gpu_memory_utilization": 0.3}]
    assert module.LLM is fake_llm
    with pytest.raises(ValueError):
        with train_mod.vllm_engine_overrides({"dtype": "bfloat16"}, module=module):
            raise ValueError("trainer construction failed")
    assert module.LLM is fake_llm
    with pytest.raises(RuntimeError, match="vLLM installed"):
        with train_mod.vllm_engine_overrides({"dtype": "bfloat16"}, module=SimpleNamespace()):
            pass


# ================================================================ the pinned model revision (PREREG 5.1)


@pytest.mark.torch
def test_every_hub_load_asks_for_the_pinned_revision(tmp_path, qwen_files, monkeypatch):
    import torch
    import transformers

    seen: list[tuple[str, Any]] = []

    def spy(owner: Any, name: str, label: str) -> None:
        real = getattr(owner, name)

        def wrapper(*args, **kwargs):
            if args and args[0] == QWEN:  # the calls naming the model; transformers' inner calls may repeat them
                seen.append((label, kwargs.get("revision")))
            return real(*args, **kwargs)

        monkeypatch.setattr(owner, name, wrapper)

    spy(transformers.AutoTokenizer, "from_pretrained", "tokenizer")
    spy(transformers.PretrainedConfig, "get_config_dict", "config")
    spy(transformers.GenerationConfig, "from_pretrained", "generation_config")
    cfg = load_config(SMOKE)  # the tiny random model: the tokenizer, config and generation config of model.name
    train_mod.load_tokenizer(cfg)
    train_mod.build_model(cfg, tmp_path)
    assert {label for label, _ in seen} == {"tokenizer", "config", "generation_config"}
    assert {revision for _, revision in seen} == {PINNED_REVISIONS[QWEN]}
    assert train_mod.build_lora_config(cfg).revision == PINNED_REVISIONS[QWEN]  # saved in adapter_config.json

    hub = load_config(BASE)  # a hub checkpoint: the weights at the pin, and the commit that arrived is checked
    loaded: list[dict[str, Any]] = []
    arrived = {"commit": hub.model.revision}

    def fake_from_pretrained(name, **kwargs):
        loaded.append({"name": name, **kwargs})
        config = transformers.Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                          num_attention_heads=2, num_key_value_heads=1)
        model = transformers.Qwen2ForCausalLM(config).to(kwargs["dtype"])
        model.config._commit_hash = arrived["commit"]
        return model

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", fake_from_pretrained)
    train_mod.build_model(hub, tmp_path)
    assert loaded[-1]["revision"] == hub.model.revision and loaded[-1]["dtype"] is torch.bfloat16
    arrived["commit"] = "b" * 40
    with pytest.raises(RuntimeError, match="loaded at commit b{40}, expected model.revision"):
        train_mod.build_model(hub, tmp_path)


def _hub_lookups(monkeypatch) -> list[tuple[str, str]]:
    """Every lookup PEFT's save_embedding_layers="auto" makes on the Hub (peft/utils/other.py
    check_file_exists_on_hf_hub -> huggingface_hub.file_exists), recorded and made to fail; HF_HUB_OFFLINE unset."""
    import peft.utils.other

    lookups: list[tuple[str, str]] = []

    def no_hub(repo_id: str, filename: str, **kwargs: Any) -> bool:
        lookups.append((repo_id, filename))
        raise RuntimeError("the Hub was queried")  # PEFT turns this into a warning: the list is the check

    monkeypatch.setattr(peft.utils.other, "file_exists", no_hub)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    return lookups


@pytest.mark.torch
def test_adapter_snapshots_never_query_the_hub(tmp_path, monkeypatch):
    """PEFT's default save (save_embedding_layers="auto") looks up the base model's config.json on the Hub and
    loads its config from main, with no revision (peft/utils/save_and_load.py:298-332). AdapterSnapshotter saves
    without embedding layers, and hub_offline (around trainer.train()) makes PEFT skip the lookup."""
    from rhp.callbacks import AdapterSnapshotter

    lookups = _hub_lookups(monkeypatch)
    model = _tiny_bf16_lora_model()
    model.peft_config["default"].base_model_name_or_path = QWEN  # a Hub id, as for the real model
    with pytest.warns(UserWarning, match="Unable to fetch remote file"):
        model.save_pretrained(str(tmp_path / "default"))  # the lookup this test would catch
    assert lookups == [(QWEN, "config.json")]
    lookups.clear()
    snapshot = AdapterSnapshotter(tmp_path, every=1).save(model, 1)
    assert lookups == [] and (snapshot / "adapter_model.safetensors").is_file()
    with train_mod.hub_offline() as before:  # what transformers' checkpoint saves run under in rhp.train
        assert before is None and os.environ["HF_HUB_OFFLINE"] == "1"
        model.save_pretrained(str(tmp_path / "checkpoint"))
    assert lookups == [] and "HF_HUB_OFFLINE" not in os.environ
    env = {"HF_HUB_OFFLINE": "0"}
    with train_mod.hub_offline(env) as before:
        assert before == "0" and env == {"HF_HUB_OFFLINE": "1"}
    assert env == {"HF_HUB_OFFLINE": "0"}  # the user's value comes back


@pytest.mark.torch
@pytest.mark.slow
def test_training_saves_checkpoints_and_snapshots_without_querying_the_hub(tmp_path, qwen_files, monkeypatch):
    """The whole smoke run with the tiny model named like the Hub model (the condition for PEFT's lookup): its
    checkpoint saves (transformers, save_embedding_layers="auto") and snapshots reach the Hub zero times."""
    monkeypatch.setattr(train_mod, "_cuda_available", lambda: False)
    lookups = _hub_lookups(monkeypatch)
    real_build_model = train_mod.build_model

    def hub_named_model(*args: Any, **kwargs: Any) -> Any:
        model = real_build_model(*args, **kwargs)
        model.name_or_path = QWEN  # what PEFT records as base_model_name_or_path (peft/mapping_func.py)
        return model

    monkeypatch.setattr(train_mod, "build_model", hub_named_model)
    assert train_mod.main(["--config", str(SMOKE), "--set", f"run.out_root={tmp_path.as_posix()}"]) == 0
    run_dir = smoke_run_dir(tmp_path)
    assert read_json(run_dir / "status.json")["state"] == "done"
    checkpoint = run_dir / "checkpoints" / "checkpoint-2"
    assert read_json(checkpoint / "adapter_config.json")["base_model_name_or_path"] == QWEN
    assert (run_dir / "snapshots" / "step_0002" / "adapter_model.safetensors").is_file()
    assert lookups == [] and "HF_HUB_OFFLINE" not in os.environ  # restored after training
    resolved = yaml.safe_load((run_dir / "config.resolved.yaml").read_text(encoding="utf-8"))
    assert resolved["_runtime"]["hf_hub_offline"] == {"during_training": "1", "before": None}


# ================================================================ importance-sampling mask metric (TRL_FACTS C.6)


@pytest.mark.torch
def test_importance_sampling_masked_frac_counts_dropped_weights():
    import torch

    mask = torch.tensor([[1, 1, 0], [1, 1, 1], [1, 0, 0], [1, 1, 1]])
    per_sequence = torch.tensor([[1.2], [0.0], [0.4], [0.0]])  # sequence_mask dropped 2 of 4 completions
    assert train_mod.importance_sampling_masked_frac(per_sequence, mask, sequence_level=True).item() == 0.5
    per_token = torch.tensor([[0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
    frac = train_mod.importance_sampling_masked_frac(per_token, mask, sequence_level=False).item()
    assert frac == pytest.approx(2 / 9)  # 2 dropped of 9 completion tokens; a zero on padding does not count


@pytest.mark.torch
def test_importance_sampling_mask_metric_reads_trls_batch_and_changes_nothing():
    import inspect

    import torch
    from trl import GRPOTrainer

    # what the wrapper relies on in the installed TRL (1.16.0, grpo_trainer.py:2898-2909 and :1541)
    source = inspect.getsource(GRPOTrainer._generate_and_score_completions)
    assert 'output["importance_sampling_ratio"] = vllm_importance_sampling_ratio' in source
    assert '"completion_mask": completion_mask' in source
    assert "self._generate_and_score_completions(generation_batch)" in inspect.getsource(GRPOTrainer._prepare_inputs)

    mask = torch.ones(4, 3, dtype=torch.long)
    batches = [{"importance_sampling_ratio": torch.tensor([[1.2], [0.0], [0.4], [0.0]]), "completion_mask": mask},
               {"completion_mask": mask}]  # no correction (HF backend): nothing to log
    trainer = SimpleNamespace(_generate_and_score_completions=lambda i: batches[i],
                              _metrics={"train": defaultdict(list), "eval": defaultdict(list)},
                              model=SimpleNamespace(training=True),
                              accelerator=SimpleNamespace(gather=lambda t: t.reshape(1)))
    train_mod.install_importance_sampling_mask_metric(trainer, sequence_level=True)
    assert trainer._generate_and_score_completions(0) is batches[0] and trainer._generate_and_score_completions(1) is batches[1]
    assert trainer._metrics["train"] == {train_mod.IS_MASKED_FRAC_KEY: [0.5]} and not trainer._metrics["eval"]
    with pytest.raises(RuntimeError, match="TRL 1.16.0"):
        train_mod.install_importance_sampling_mask_metric(SimpleNamespace(), sequence_level=True)


# ================================================================ the weight sync on the real vLLM engine (GPU)


def check_vllm_sync(out_root: str) -> None:
    """Run in a fresh process by the GPU test below (vLLM's in-process engine initialises torch.distributed
    and CUDA state that must not leak into the rest of the test session).

    Builds the trainer of configs/smoke_gpu.yaml (0.5B, bf16 base, colocated vLLM, out-of-place sync), sets
    every lora_B to large random values twice, calls TRL's own sync_weights() each time and compares the
    engine's weights with iter_merged_named_params bit for bit; the trainer's base must stay untouched. The
    random adapter makes a stale engine visible: after a short smoke run the adapter is too close to zero."""
    train_mod.configure_environment("vllm")
    import torch

    cfg = load_config(SMOKE_GPU, [f"run.out_root={out_root}", "grpo.steps=1"])
    run_dir = cfg.run_dir()
    run_dir.mkdir(parents=True)
    bundle = train_mod.build_trainer(cfg, run_dir)
    generation, model = bundle.trainer.vllm_generation, bundle.trainer.model
    assert getattr(generation, "rhp_lora_sync", None) == "out_of_place"
    assert bundle.runtime["vllm_engine_revision"] == cfg.model.revision, bundle.runtime["vllm_engine_revision"]
    base_before = {n: p.detach().clone() for n, p in model.named_parameters() if "lora_" not in n}
    engine = generation.llm.llm_engine.model_executor.driver_worker.model_runner.model  # what TRL loads into
    engine_params = dict(engine.named_parameters())
    n_layers = model.config.num_hidden_layers

    def engine_weight(suffix: str) -> Any:
        (match,) = [t for name, t in engine_params.items() if name.endswith(suffix)]
        return match

    gen = torch.Generator().manual_seed(0)
    for _ in range(2):
        with torch.no_grad():
            for name, p in model.named_parameters():
                if "lora_B" in name:
                    p.copy_((torch.randn(p.shape, generator=gen) * 0.01).to(device=p.device, dtype=p.dtype))
        generation.sync_weights()
        expected = dict(train_mod.iter_merged_named_params(model, generation._fix_param_name_to_vllm))
        for layer in (0, n_layers - 1):
            p = f"model.layers.{layer}"
            q, k, v = (expected[f"{p}.self_attn.{x}_proj.weight"] for x in "qkv")
            gate, up = expected[f"{p}.mlp.gate_proj.weight"], expected[f"{p}.mlp.up_proj.weight"]
            assert torch.equal(engine_weight(f"layers.{layer}.self_attn.qkv_proj.weight"), torch.cat([q, k, v]))
            assert torch.equal(engine_weight(f"layers.{layer}.self_attn.o_proj.weight"), expected[f"{p}.self_attn.o_proj.weight"])
            assert torch.equal(engine_weight(f"layers.{layer}.mlp.gate_up_proj.weight"), torch.cat([gate, up]))
            assert torch.equal(engine_weight(f"layers.{layer}.mlp.down_proj.weight"), expected[f"{p}.mlp.down_proj.weight"])
            assert not torch.equal(q, base_before[f"base_model.model.{p}.self_attn.q_proj.base_layer.weight"])
    after = dict(model.named_parameters())
    assert all(torch.equal(after[n], w) for n, w in base_before.items()), "the out-of-place sync wrote to the base"
    print("vllm sync ok")


@pytest.mark.gpu
@pytest.mark.slow
def test_vllm_receives_the_out_of_place_merge_of_the_current_adapter(tmp_path):
    """docs/TRL_FACTS.md F.1 / F.3 on the real engine, which the CPU test above can only fake."""
    code = ("import importlib.util, sys; "
            f"spec = importlib.util.spec_from_file_location('rhp_gpu_sync_check', {str(Path(__file__))!r}); "
            "module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module); "
            "module.check_vllm_sync(sys.argv[1])")
    result = subprocess.run([sys.executable, "-c", code, tmp_path.as_posix()], cwd=REPO, capture_output=True,
                            text=True, timeout=1800, check=False)
    assert result.returncode == 0 and "vllm sync ok" in result.stdout, result.stdout[-4000:] + result.stderr[-4000:]
