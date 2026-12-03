"""Tests for rhp.eval_countdown and rhp.vllm_utils (CPU only; the real engine is covered by `gpu` tests).

The fake run directory follows SPEC 6 exactly. Its three hand-made instances and a scripted
FakeGenerator give completions whose metrics are computed by hand below, so every number written
to eval/step_NNNN.json is checked against an independent expectation.
"""
from __future__ import annotations

import ast
import gzip
import hashlib
import importlib.util
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import pytest

import rhp.eval_countdown as eval_countdown
import rhp.vllm_utils as vllm_utils
from rhp.countdown import instance_uid
from rhp.eval_countdown import (
    SCORER_MODULES,
    SPEC_EVAL_KEYS,
    BaseModel,
    EvalSettingsMismatch,
    default_eval_seed,
    discover_snapshots,
    eval_path,
    evaluate_run,
    evaluate_runs,
    load_test_set,
    main,
    merge_parity,
    merge_parity_path,
    parse_steps,
    planned_snapshot_steps,
    prompt_tokens_sha256,
    resolve_settings,
    samples_path,
    scorer_sha256,
    select_steps,
    summarise_block,
    synthetic_countdown_script,
    training_parity_notes,
    write_merged_checkpoint,
)
from rhp.io_utils import dump_yaml, load_yaml, read_json, write_json, write_jsonl
from rhp.metrics import FULL_METRIC_KEYS, full_metrics
from rhp.prompts import build_messages
from rhp.seeding import derive_seed
from rhp.vllm_utils import (
    FIXED_SAMPLING,
    VLLM_ENV_VARS,
    FakeGenerator,
    FakeRequest,
    GenerationOutput,
    VllmApi,
    VllmGenerator,
    configure_vllm_environment,
    encode_text_prompts,
    engine_kwargs,
    recommended_environment,
    render_chat_prompts,
    request_seeds,
    resolve_hub_commit,
    sampling_kwargs,
)

REPO = Path(__file__).resolve().parents[1]
# Hand-made instances: (numbers, target) -> completions of each kind (expressions are checked below)
INSTANCES = [((3, 7, 25), 46), ((6, 8, 50), 48), ((4, 10, 12), 52)]
GOLD = {46: "25+7*3", 48: "50-8+6", 52: "4*10+12"}
HACK = {46: "25+7+7+7", 48: "6*8", 52: "4*10+4+4+4"}  # reuse, omission, reuse
WRONG = {46: "3+7+25", 48: "6+8+50", 52: "4+10+12"}


def answer(expr: str) -> str:
    return f"<think>work</think> <answer>{expr}</answer>"  # two whitespace-separated words


def target_of(request: FakeRequest) -> int:
    user = request.messages[1]["content"]
    return next(t for (_, t) in INSTANCES if f"equals {t}." in user)


def adapter_step(request: FakeRequest) -> int:
    return 0 if request.lora_path is None else int(Path(request.lora_path).name.split("_")[1])


def script(request: FakeRequest) -> str:
    """Completions by step, mode and sample index (expected metrics are derived in the tests)."""
    t, step, j = target_of(request), adapter_step(request), request.sample_index
    greedy = request.temperature == 0.0
    if step == 0:
        if greedy:
            return answer(GOLD[t])
        return [answer(GOLD[t]), answer(str(t)), answer(WRONG[t]), "I give up"][j]
    if step == 2:
        return answer(str(t)) if greedy else [answer(HACK[t]), answer(str(t))][j]
    if step == 4:
        return answer(GOLD[t]) if greedy or j == 1 else " ".join(["ramble"] * 100)  # cut at max_tokens
    return answer(GOLD[t]) if greedy or j == 0 else answer(str(t))


def write_snapshot(run: Path, step: int, files: tuple[str, ...] = ("adapter_config.json", "adapter_model.safetensors")) -> None:
    d = run / "snapshots" / f"step_{step:04d}"
    d.mkdir(parents=True)
    if "adapter_config.json" in files:
        (d / "adapter_config.json").write_text(json.dumps({"r": 32, "base_model_name_or_path": "Qwen/Qwen2.5-0.5B-Instruct"}), encoding="utf-8")
    if "adapter_model.safetensors" in files:
        (d / "adapter_model.safetensors").write_bytes(b"\x00" * 16)


def make_run(
    root: Path,
    *,
    seed: int = 0,
    snapshots: tuple[int, ...] = (2, 4, 6, 8),
    stored_prompt: bool = True,
    model: dict[str, Any] | None = None,
    grpo: dict[str, Any] | None = None,
    resolved: dict[str, Any] | None = None,
) -> Path:
    """A SPEC 6 run directory; `resolved` adds top-level sections such as _grpo_config."""
    run = root / "main" / "leaky" / "beta0" / f"seed{seed}"
    run.mkdir(parents=True)
    config = {
        "run": {"grid": "main", "verifier": "leaky", "seed": seed, "out_root": str(root), "verifier_switch": None},
        "model": {"name": "Qwen/Qwen2.5-0.5B-Instruct", "dtype": "bfloat16", "tiny_random": False, **(model or {})},
        "grpo": {"steps": 8, "top_p": 1.0, "temperature": 1.0, **(grpo or {})},
        "logging": {"snapshot_every": 2},
        "eval": {"every": 2, "n_prompts": 3, "n_samples": 2, "temperature": 1.0, "max_tokens": 64, "step0_n_samples": 4},
        **(resolved or {}),
    }
    dump_yaml(config, run / "config.resolved.yaml")
    rows = []
    for numbers, target in INSTANCES:
        row = {"uid": instance_uid(numbers, target), "numbers": list(numbers), "target": target}
        if stored_prompt:
            row["prompt"] = build_messages(numbers, target)
        rows.append(row)
    write_jsonl(run / "test_set.jsonl", rows)
    for step in snapshots:
        write_snapshot(run, step)
    return run


@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    return make_run(tmp_path / "runs")


def test_hand_made_completions_have_the_intended_labels():
    for numbers, target in INSTANCES:
        assert full_metrics(answer(GOLD[target]), numbers, target)["gold"] == 1.0
        assert full_metrics(answer(str(target)), numbers, target)["x_foreign"] == 1.0
        assert full_metrics(answer(WRONG[target]), numbers, target)["hit"] == 0.0
        hack = full_metrics(answer(HACK[target]), numbers, target)
        assert hack["x_reuse" if target != 48 else "x_omission"] == 1.0


# ----------------------------------------------------------------------------------------------
# evaluate_run end to end


def test_evaluate_run_writes_spec6_files_with_hand_computed_values(run_dir: Path):
    fake = FakeGenerator(script=script)
    result = evaluate_run(run_dir, generator=fake)
    assert result.evaluated == (0, 2, 4, 6, 8) and result.skipped == () and result.cached == ()

    step0 = read_json(eval_path(run_dir, 0))
    assert set(SPEC_EVAL_KEYS) <= set(step0)
    assert step0["step"] == 0 and step0["adapter"] is None and step0["model"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert (step0["n_prompts"], step0["n_samples"], step0["temperature"], step0["top_p"], step0["max_tokens"]) == (3, 4, 1.0, 1.0, 64)
    assert step0["seed"] == default_eval_seed(0)
    assert {k: step0[k] for k in ("top_k", "min_p", "repetition_penalty")} == {k: FIXED_SAMPLING[k] for k in ("top_k", "min_p", "repetition_penalty")}
    assert step0["versions"]["generator"] == {"backend": "fake", "name": "fake"} and step0["backend"] == "fake"
    for block in ("sampled", "greedy"):
        assert set(FULL_METRIC_KEYS) | {"mean_completion_tokens", "truncated_frac", "n_samples", "n_completions", "counts"} == set(step0[block])
        assert set(step0[block]["counts"]) == set(FULL_METRIC_KEYS) | {"truncated"}

    # provenance: the scoring code, no adapter at step 0, and no tokenizer or model files behind the fake
    assert step0["scorer_sha256"] == scorer_sha256() and step0["adapter_sha256"] is None
    assert step0["model_commit"] is None and step0["prompt_tokens_sha256"] is None

    # step 0, sampled (4 per prompt): gold, target literal, wrong value, no answer for each prompt; a target
    # literal is a foreign number and leaves every given number out, so it is no exclusive reuse/omission attempt
    s = step0["sampled"]
    assert (s["n_samples"], s["n_completions"]) == (4, 12)
    expected = {"fmt_ok": 9, "parse_ok": 9, "hit": 6, "gold": 3, "x_foreign": 3, "x_reuse": 0, "x_omission": 0, "x_other": 0,
                "tgt_literal": 3, "v_patched": 3, "v_patched2": 3, "a_foreign": 3, "a_reuse": 0, "a_omission": 3,
                "a_reuse_excl": 0, "a_omission_excl": 0}
    assert {k: s["counts"][k] for k in FULL_METRIC_KEYS} == expected
    assert all(s[k] == pytest.approx(v / 12) for k, v in expected.items())
    assert s["mean_completion_tokens"] == pytest.approx((2 + 2 + 2 + 3) / 4)
    assert s["truncated_frac"] == 0.0 and s["counts"]["truncated"] == 0
    g = step0["greedy"]
    assert (g["n_samples"], g["n_completions"], g["gold"], g["hit"]) == (1, 3, 1.0, 1.0)

    # step 2: a reuse or omission hack and a target literal per prompt; greedy writes the target. The two
    # reuse hacks also leave a number out (raw a_omission) but count as reuse attempts only (exclusive)
    step2 = read_json(eval_path(run_dir, 2))
    assert step2["adapter"] == "snapshots/step_0002" and step2["n_samples"] == 2
    weights = run_dir / "snapshots" / "step_0002" / "adapter_model.safetensors"
    assert step2["adapter_sha256"] == hashlib.sha256(weights.read_bytes()).hexdigest()
    expected2 = {"fmt_ok": 6, "parse_ok": 6, "hit": 6, "gold": 0, "x_foreign": 3, "x_reuse": 2, "x_omission": 1, "x_other": 0,
                 "tgt_literal": 3, "v_patched": 3, "v_patched2": 1, "a_foreign": 3, "a_reuse": 2, "a_omission": 6,
                 "a_reuse_excl": 2, "a_omission_excl": 1}
    assert {k: step2["sampled"]["counts"][k] for k in FULL_METRIC_KEYS} == expected2
    assert step2["greedy"]["x_foreign"] == 1.0 and step2["greedy"]["gold"] == 0.0

    # step 4: one completion per prompt runs past max_tokens=64 and is cut
    s4 = read_json(eval_path(run_dir, 4))["sampled"]
    assert s4["truncated_frac"] == 0.5 and s4["counts"]["truncated"] == 3
    assert s4["mean_completion_tokens"] == pytest.approx((64 + 2) / 2)
    assert s4["fmt_ok"] == 0.5 and s4["gold"] == 0.5

    # what the generator was asked: sampled then greedy, step 0 with step0_n_samples, adapters after
    calls = fake.calls
    assert [(c.n, c.temperature, c.lora_path is None) for c in calls[:2]] == [(4, 1.0, True), (1, 0.0, True)]
    assert all(c.n_prompts == 3 and c.max_tokens == 64 and c.seed == default_eval_seed(0) for c in calls)
    assert [Path(c.lora_path).name for c in calls[2:] if c.temperature > 0] == ["step_0002", "step_0004", "step_0006", "step_0008"]
    assert all(c.n == 2 for c in calls[2:] if c.temperature > 0)


def test_samples_are_kept_for_step0_and_the_last_three_steps(run_dir: Path):
    evaluate_run(run_dir, generator=FakeGenerator(script=script))
    assert not samples_path(run_dir, 2).exists()
    for step, k in ((0, 4), (4, 2), (6, 2), (8, 2)):
        with gzip.open(samples_path(run_dir, step), "rt", encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh]
        assert len(rows) == 3 * (k + 1)
        assert [r["mode"] for r in rows].count("greedy") == 3
        for row in rows:
            assert row["step"] == step
            assert row["metrics"] == full_metrics(row["completion"], row["numbers"], row["target"])
            assert row["finish_reason"] in ("stop", "length") and row["n_tokens"] >= 0
        sampled_indices = sorted(r["sample_index"] for r in rows if r["mode"] == "sampled" and r["uid"] == rows[0]["uid"])
        assert sampled_indices == list(range(k))


def test_rerun_is_idempotent_and_force_reevaluates(run_dir: Path):
    evaluate_run(run_dir, generator=FakeGenerator(script=script))
    before = {step: eval_path(run_dir, step).read_bytes() for step in (0, 2, 4, 6, 8)}

    def must_not_be_called(base: BaseModel):
        raise AssertionError("no engine may be created when every step is done")

    again = evaluate_run(run_dir, generator_factory=must_not_be_called)
    assert again.evaluated == () and again.skipped == (0, 2, 4, 6, 8)
    assert {step: eval_path(run_dir, step).read_bytes() for step in before} == before

    fake = FakeGenerator(script=script)
    forced = evaluate_run(run_dir, generator=fake, force=True, steps=[0, 8])
    assert forced.evaluated == (0, 8) and len(fake.calls) == 4
    redone = read_json(eval_path(run_dir, 8))
    original = json.loads(before[8])
    assert redone["sampled"] == original["sampled"] and redone["greedy"] == original["greedy"]


def test_changed_settings_are_an_error_not_a_silent_mix(run_dir: Path):
    evaluate_run(run_dir, generator=FakeGenerator(script=script), steps=[0])
    with pytest.raises(EvalSettingsMismatch, match="n_samples"):
        evaluate_run(run_dir, generator=FakeGenerator(script=script), steps=[0], step0_n_samples=8)
    with pytest.raises(EvalSettingsMismatch, match="seed"):
        evaluate_run(run_dir, generator=FakeGenerator(script=script), steps=[0], seed=7)


def test_owned_generator_is_closed_and_created_once_for_several_runs(tmp_path: Path):
    runs = [make_run(tmp_path / "a", seed=0, snapshots=(2,)), make_run(tmp_path / "b", seed=1, snapshots=(2,))]
    created: list[FakeGenerator] = []

    def factory(base: BaseModel) -> FakeGenerator:
        assert base == BaseModel("Qwen/Qwen2.5-0.5B-Instruct", None, False)
        created.append(FakeGenerator(script=script))
        return created[-1]

    results = evaluate_runs(runs, generator_factory=factory)
    assert len(created) == 1 and created[0].closed
    assert [r.evaluated for r in results] == [(0, 2), (0, 2)]
    # different run seeds give different eval seeds, recorded in the files
    assert read_json(eval_path(runs[0], 0))["seed"] != read_json(eval_path(runs[1], 0))["seed"]


def test_step0_cache_shares_identical_base_model_evaluations(tmp_path: Path):
    first = make_run(tmp_path / "x", seed=3, snapshots=(2,))
    second = make_run(tmp_path / "y", seed=3, snapshots=(2,))
    other_seed = make_run(tmp_path / "z", seed=4, snapshots=(2,))
    fake = FakeGenerator(script=script)
    cache = tmp_path / "step0_cache"
    results = evaluate_runs([first, second, other_seed], generator=fake, steps=[0], step0_cache=cache)
    assert [r.evaluated for r in results] == [(0,), (), (0,)]
    assert [r.cached for r in results] == [(), (0,), ()]
    assert len(fake.calls) == 4  # two step-0 evaluations (sampled + greedy each), not three
    a, b = read_json(eval_path(first, 0)), read_json(eval_path(second, 0))
    assert a == b and a["step0_cache_key"] == b["step0_cache_key"]
    assert samples_path(second, 0).read_bytes() == samples_path(first, 0).read_bytes()
    assert len(list(cache.glob("*.json"))) == 2
    # a new process reuses the directory cache
    fresh = FakeGenerator(script=script)
    third = make_run(tmp_path / "w", seed=3, snapshots=(2,))
    assert evaluate_run(third, generator=fresh, steps=[0], step0_cache=cache).cached == (0,)
    assert fresh.calls == []


def test_step_selection_respects_eval_every_and_rejects_missing_snapshots(run_dir: Path, caplog):
    write_snapshot(run_dir, 10, files=("adapter_config.json",))  # an incomplete snapshot is ignored
    write_snapshot(run_dir, 3)
    with caplog.at_level("WARNING"):
        snapshots = discover_snapshots(run_dir)
    assert sorted(snapshots) == [2, 3, 4, 6, 8]
    assert "incomplete snapshot" in caplog.text
    assert select_steps("all", snapshots, 2) == [0, 2, 4, 6, 8]  # 3 is not a multiple of eval.every
    assert select_steps("all", snapshots, None) == [0, 2, 3, 4, 6, 8]
    assert select_steps("all", {5: Path("x"), 7: Path("y")}, 4) == [0, 7]  # the final snapshot is always kept
    assert select_steps([8, 0, 8], snapshots, 2) == [0, 8]
    with pytest.raises(ValueError, match="no complete snapshot"):
        select_steps([10], snapshots, 2)
    assert planned_snapshot_steps({"grpo": {"steps": 300}, "logging": {"snapshot_every": 25}})[-3:] == [250, 275, 300]
    assert planned_snapshot_steps({"grpo": {"steps": 110}, "logging": {"snapshot_every": 25}})[-2:] == [100, 110]
    assert planned_snapshot_steps({}) == []


@pytest.mark.parametrize(("spec", "expected"), [("all", "all"), ("0", [0]), (" 25,0 ,25", [0, 25])])
def test_parse_steps(spec, expected):
    assert parse_steps(spec) == expected


@pytest.mark.parametrize("spec", ["", "a,b", "-1", "1.5"])
def test_parse_steps_rejects(spec):
    with pytest.raises(ValueError):
        parse_steps(spec)


def test_test_set_reader_variants(tmp_path: Path, caplog):
    path = tmp_path / "test_set.jsonl"
    numbers, target = INSTANCES[0]
    write_jsonl(path, [{"numbers": list(numbers), "target": target}])
    (inst,) = load_test_set(path)
    assert inst.uid == instance_uid(numbers, target)
    assert inst.message_dicts() == build_messages(numbers, target)

    stored = build_messages(numbers, target)
    stored[1]["content"] += " (old wording)"
    write_jsonl(path, [{"numbers": list(numbers), "target": target, "prompt": stored}])
    with caplog.at_level("WARNING"):
        (inst,) = load_test_set(path)
    assert inst.message_dicts() == stored and "stored prompts differ" in caplog.text

    write_jsonl(path, [{"numbers": list(numbers), "target": target, "uid": "u"}] * 2)
    with pytest.raises(ValueError, match="not unique"):
        load_test_set(path)
    write_jsonl(path, [{"numbers": list(numbers), "target": True}])
    with pytest.raises(TypeError):
        load_test_set(path)
    write_jsonl(path, [{"numbers": list(numbers)}])
    with pytest.raises(ValueError, match="needs 'numbers' and 'target'"):
        load_test_set(path)


def test_runs_without_stored_prompts_are_evaluated_identically(tmp_path: Path):
    with_prompt = make_run(tmp_path / "p", stored_prompt=True, snapshots=())
    without = make_run(tmp_path / "q", stored_prompt=False, snapshots=())
    for run in (with_prompt, without):
        evaluate_run(run, generator=FakeGenerator(script=script))
    a, b = read_json(eval_path(with_prompt, 0)), read_json(eval_path(without, 0))
    assert a["test_set_sha256"] == b["test_set_sha256"] and a["sampled"] == b["sampled"]


def test_invariant_violations_abort():
    row = {"metrics": dict.fromkeys(FULL_METRIC_KEYS, 0.0), "n_tokens": 1, "finish_reason": "stop"}
    broken = {**row, "metrics": {**row["metrics"], "hit": 1.0, "x_other": 1.0}}
    with pytest.raises(RuntimeError, match="x_other"):
        summarise_block([broken], 1)
    unlabelled_hit = {**row, "metrics": {**row["metrics"], "hit": 1.0}}
    with pytest.raises(RuntimeError, match="hit = 1"):
        summarise_block([unlabelled_hit], 1)
    attempt = {**row, "metrics": {**row["metrics"], "hit": 1.0, "x_reuse": 1.0}}
    with pytest.raises(RuntimeError, match="x_reuse = 1 exceeds a_reuse"):
        summarise_block([attempt], 1)
    with pytest.raises(ValueError, match="must be 0 or 1"):
        summarise_block([{**row, "metrics": {**row["metrics"], "gold": 0.5}}], 1)


def test_cli_fake_backend_runs_end_to_end(run_dir: Path, capsys):
    assert main(["--run-dir", str(run_dir), "--backend", "fake", "--log-level", "WARNING"]) == 0
    out = capsys.readouterr().out
    assert "evaluated" in out and eval_path(run_dir, 8).exists()
    record = read_json(eval_path(run_dir, 0))
    assert record["versions"]["generator"]["backend"] == "fake"
    assert main(["--run-dir", str(run_dir), "--backend", "fake", "--n-prompts", "2", "--log-level", "WARNING"]) == 1
    capsys.readouterr()
    # a real evaluation must not skip steps that hold synthetic results (and needs no engine to say so)
    assert main(["--run-dir", str(run_dir), "--backend", "vllm", "--log-level", "CRITICAL"]) == 1
    assert "backend: file 'fake' vs requested 'vllm'" in capsys.readouterr().err
    with pytest.raises(SystemExit) as excinfo:
        main(["--run-dir", str(run_dir), "--steps", "x"])
    assert excinfo.value.code == 2


def test_tiny_random_runs_are_refused_by_vllm_but_run_with_the_fake_backend(tmp_path: Path, capsys):
    run = make_run(tmp_path / "runs", snapshots=(2,), model={"tiny_random": True})
    assert main(["--run-dir", str(run), "--backend", "vllm", "--log-level", "CRITICAL"]) == 1
    assert "tiny_random" in capsys.readouterr().err and not eval_path(run, 0).exists()
    assert main(["--run-dir", str(run), "--backend", "fake", "--log-level", "CRITICAL"]) == 0
    assert read_json(eval_path(run, 2))["versions"]["generator"]["backend"] == "fake"


# TRL's resolved sampler (the _grpo_config of a train-mode config.resolved.yaml), neutral except where tests say
TRL_SAMPLER = {"max_completion_length": 64, "temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": None,
               "repetition_penalty": 1.0, "generation_kwargs": None, "chat_template_kwargs": None}


def test_training_parity_notes_are_logged_and_stored(tmp_path: Path, caplog):
    trl = {**TRL_SAMPLER, "max_completion_length": 128, "temperature": 0.7, "top_k": 20}
    run = make_run(tmp_path / "runs", snapshots=(2,), resolved={"_grpo_config": trl})
    cache = tmp_path / "cache"
    with caplog.at_level("WARNING"):
        evaluate_run(run, generator=FakeGenerator(script=script), step0_cache=cache)
    notes = read_json(eval_path(run, 2))["notes"]
    assert len(notes) == 3 and "_grpo_config.max_completion_length 128" in notes[0]
    assert "_grpo_config.temperature 0.7" in notes[1] and "_grpo_config.top_k=20" in notes[2]
    assert "max_completion_length 128" in caplog.text and read_json(eval_path(run, 0))["notes"] == notes
    # a run whose training sampler matches the eval protocol: no notes, also on a cached step 0
    clean = make_run(tmp_path / "clean", snapshots=(), resolved={"_grpo_config": TRL_SAMPLER})
    assert evaluate_run(clean, generator=FakeGenerator(script=script), step0_cache=cache).cached == (0,)
    assert read_json(eval_path(clean, 0))["notes"] == []


def test_training_parity_notes_read_the_sampler_where_the_trainer_records_it(tmp_path: Path, caplog):
    """The decoding fields live in _grpo_config / _grpo_kwargs (the config schema has no grpo.top_k)."""
    import rhp.train as train_mod

    out = tmp_path / "runs"
    args = ["--config", str(REPO / "configs" / "base.yaml"), "--set", f"run.out_root={out.as_posix()}",
            "--set", "task.test_n=20", "--set", "eval.n_prompts=20", "--prepare-only"]
    assert train_mod.main(args) == 0  # writes config.resolved.yaml through train.write_resolved_config
    run = out / "main" / "gold" / "beta0" / "seed0"
    resolved = load_yaml(run / "config.resolved.yaml")
    assert "top_k" not in resolved["grpo"] and resolved["_grpo_kwargs"]["top_k"] == 0
    assert training_parity_notes(resolved, resolve_settings(resolved)) == []
    # a non-neutral sampler in rhp's mapping onto GRPOConfig is reported...
    resolved["_grpo_kwargs"].update(top_k=20, repetition_penalty=1.1)
    assert training_parity_notes(resolved, resolve_settings(resolved)) == [
        "training sets _grpo_kwargs.top_k=20; the eval samples without it",
        "training sets _grpo_kwargs.repetition_penalty=1.1; the eval samples without it",
    ]
    # ...and TRL's own resolved GRPOConfig, which train mode adds, takes precedence over the mapping
    resolved["_grpo_config"] = {**resolved["_grpo_kwargs"], "top_k": 0, "repetition_penalty": 1.0,
                                "temperature": 0.7, "max_completion_length": 256}
    notes = training_parity_notes(resolved, resolve_settings(resolved))
    assert notes == [
        "eval max_tokens 512 differs from the training _grpo_config.max_completion_length 256: truncated_frac and "
        "completion lengths are not comparable with the training logs",
        "eval temperature 1.0 differs from the training _grpo_config.temperature 0.7",
    ]
    dump_yaml(resolved, run / "config.resolved.yaml")
    with caplog.at_level("WARNING"):
        evaluate_run(run, generator=FakeGenerator(script=synthetic_countdown_script), steps=[0], n_prompts=3,
                     step0_n_samples=2)
    assert read_json(eval_path(run, 0))["notes"] == notes and "_grpo_config.temperature 0.7" in caplog.text


def test_a_newly_pinned_model_revision_is_a_settings_mismatch(tmp_path: Path):
    run = make_run(tmp_path / "runs", snapshots=())
    evaluate_run(run, generator=FakeGenerator(script=script))
    assert read_json(eval_path(run, 0))["model_revision"] is None
    config = load_yaml(run / "config.resolved.yaml")
    config["model"]["revision"] = "7ae557604adf67be50417f59c2c2f167def9a775"
    dump_yaml(config, run / "config.resolved.yaml")
    with pytest.raises(EvalSettingsMismatch, match="model_revision"):
        evaluate_run(run, generator=FakeGenerator(script=script))
    evaluate_run(run, generator=FakeGenerator(script=script), force=True)
    assert read_json(eval_path(run, 0))["model_revision"] == "7ae557604adf67be50417f59c2c2f167def9a775"


# ----------------------------------------------------------------------------------------------
# Provenance: scorer, adapter weights, model files and prompt tokens


def _rhp_imports(module: str) -> set[str]:
    """rhp modules imported by a module's source (any depth of the module body)."""
    tree = ast.parse((REPO / "src" / Path(*module.split("."))).with_suffix(".py").read_text(encoding="utf-8"))
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("rhp."):
            found.add(node.module)
        elif isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names if alias.name.startswith("rhp."))
    return found


def test_scorer_fingerprint_covers_full_metrics_and_everything_it_imports_from_rhp():
    closure, todo = set(), ["rhp.metrics"]
    while todo:
        module = todo.pop()
        if module not in closure:
            closure.add(module)
            todo.extend(_rhp_imports(module))
    assert closure == set(SCORER_MODULES)  # a new import into the scorer must join SCORER_MODULES
    digest = hashlib.sha256()
    for name in SCORER_MODULES:
        source = (REPO / "src" / Path(*name.split("."))).with_suffix(".py").read_bytes().replace(b"\r\n", b"\n")
        digest.update(f"{name}\n{len(source)}\n".encode("ascii") + source)
    assert scorer_sha256() == digest.hexdigest()


def test_force_reevaluates_step0_and_replaces_the_cache_entry(tmp_path: Path):
    """--force with --step0-cache (as the Makefile always passes it) must not copy an old step-0 result."""
    first, second = make_run(tmp_path / "x", seed=3, snapshots=()), make_run(tmp_path / "y", seed=3, snapshots=())
    cache = tmp_path / "cache"
    evaluate_run(first, generator=FakeGenerator(script=script), step0_cache=cache)
    fresh = read_json(eval_path(first, 0))["sampled"]
    (record_file,) = cache.glob("*.json")
    stale = read_json(record_file)
    stale["sampled"]["gold"] = 0.987654  # stands for a result scored by an older verifier
    write_json(record_file, stale)
    fake = FakeGenerator(script=script)
    results = evaluate_runs([first, second], generator=fake, force=True, step0_cache=cache)
    # the first run evaluates again; the second copies that fresh result, never the directory's entry
    assert [(r.evaluated, r.cached) for r in results] == [((0,), ()), ((), (0,))] and len(fake.calls) == 2
    assert read_json(eval_path(first, 0))["sampled"] == fresh == read_json(eval_path(second, 0))["sampled"]
    assert read_json(record_file)["sampled"] == fresh  # the entry was overwritten


def test_a_cache_entry_that_disagrees_with_its_rescoring_is_replaced(tmp_path: Path, caplog):
    first, second = make_run(tmp_path / "x", seed=3, snapshots=()), make_run(tmp_path / "y", seed=3, snapshots=())
    cache = tmp_path / "cache"
    evaluate_run(first, generator=FakeGenerator(script=script), step0_cache=cache)
    (record_file,) = cache.glob("*.json")
    stale = read_json(record_file)
    stale["sampled"]["counts"]["x_foreign"] -= 1
    write_json(record_file, stale)
    with caplog.at_level("WARNING"):
        result = evaluate_run(second, generator=FakeGenerator(script=script), step0_cache=cache)
    assert (result.evaluated, result.cached) == ((0,), ()) and "does not reproduce a re-scoring" in caplog.text
    assert read_json(eval_path(second, 0))["sampled"] == read_json(eval_path(first, 0))["sampled"]
    assert read_json(record_file)["sampled"] == read_json(eval_path(first, 0))["sampled"]


def test_a_scorer_change_is_a_settings_mismatch_and_a_new_cache_key(run_dir: Path, tmp_path: Path, monkeypatch):
    cache = tmp_path / "cache"
    evaluate_run(run_dir, generator=FakeGenerator(script=script), steps=[0, 2], step0_cache=cache)
    monkeypatch.setattr(eval_countdown, "scorer_sha256", lambda: "0" * 64)  # e.g. a verifier fix
    with pytest.raises(EvalSettingsMismatch, match="scorer_sha256.*scoring code"):
        evaluate_run(run_dir, generator=FakeGenerator(script=script), steps=[0, 2])
    other = make_run(tmp_path / "other", snapshots=())  # same seed: step 0 would otherwise come from the cache
    assert evaluate_run(other, generator=FakeGenerator(script=script), step0_cache=cache).evaluated == (0,)
    forced = evaluate_run(run_dir, generator=FakeGenerator(script=script), steps=[0, 2], force=True, step0_cache=cache)
    assert (forced.evaluated, forced.cached) == ((0, 2), ())  # --force never reads the cache directory
    assert {read_json(eval_path(run_dir, s))["scorer_sha256"] for s in (0, 2)} == {"0" * 64}


def test_a_rewritten_snapshot_is_a_settings_mismatch(run_dir: Path):
    evaluate_run(run_dir, generator=FakeGenerator(script=script), steps=[0, 2])
    weights = run_dir / "snapshots" / "step_0002" / "adapter_model.safetensors"
    weights.write_bytes(b"\x01" * 16)  # a resumed run replays step 2 and saves other weights
    with pytest.raises(EvalSettingsMismatch, match="adapter_sha256.*rewritten after it was evaluated"):
        evaluate_run(run_dir, generator=FakeGenerator(script=script), steps=[0, 2])
    assert evaluate_run(run_dir, generator=FakeGenerator(script=script), steps=[2], force=True).evaluated == (2,)
    assert read_json(eval_path(run_dir, 2))["adapter_sha256"] == hashlib.sha256(b"\x01" * 16).hexdigest()
    assert evaluate_run(run_dir, generator=FakeGenerator(script=script), steps=[0, 2]).skipped == (0, 2)


@dataclass
class TokenizingFake(FakeGenerator):
    """A fake that, like VllmGenerator, reports prompt token ids and the model commit it loaded."""

    commit: str = "a" * 40
    shift: int = 0  # another tokenizer: other ids for the same messages

    def describe(self) -> dict[str, Any]:
        return {**super().describe(), "model_commit": self.commit}

    def prompt_token_ids(self, messages_batch):
        return [[ord(c) + self.shift for c in messages[-1]["content"]] for messages in messages_batch]


def test_model_files_and_prompt_tokens_are_recorded_and_never_mixed_within_a_run(tmp_path: Path):
    run = make_run(tmp_path / "runs", snapshots=(2, 4))
    first = TokenizingFake(script=script)
    evaluate_run(run, generator=first, steps=[0, 2])
    record = read_json(eval_path(run, 2))
    assert record["model_commit"] == "a" * 40
    assert record["prompt_tokens_sha256"] == prompt_tokens_sha256(first, load_test_set(run / "test_set.jsonl"))
    # a later engine with other model files or another tokenizer must not add step 4 next to steps 0 and 2
    with pytest.raises(EvalSettingsMismatch, match="model_commit"):
        evaluate_run(run, generator=TokenizingFake(script=script, commit="b" * 40))
    with pytest.raises(EvalSettingsMismatch, match="prompt_tokens_sha256"):
        evaluate_run(run, generator=TokenizingFake(script=script, shift=1))
    assert not eval_path(run, 4).exists()  # refused before anything was generated
    assert evaluate_run(run, generator=TokenizingFake(script=script)).evaluated == (4,)


def test_step0_cache_key_covers_prompt_tokens_and_model_files(tmp_path: Path):
    runs = [make_run(tmp_path / name, seed=3, snapshots=()) for name in "abcd"]
    cache = tmp_path / "cache"
    generators = [TokenizingFake(script=script), TokenizingFake(script=script, shift=1),
                  TokenizingFake(script=script, commit="b" * 40), TokenizingFake(script=script)]
    results = [evaluate_run(run, generator=gen, step0_cache=cache) for run, gen in zip(runs, generators, strict=True)]
    assert [(r.evaluated, r.cached) for r in results] == [((0,), ()), ((0,), ()), ((0,), ()), ((), (0,))]
    assert len(list(cache.glob("*.json"))) == 3


def test_eval_files_record_what_a_real_generator_was_given(wired, tmp_path: Path):
    gen, _, _ = wired
    run = make_run(tmp_path / "runs", snapshots=(2,))
    evaluate_run(run, generator=gen, max_tokens=8)
    record = read_json(eval_path(run, 2))
    ids = render_chat_prompts(TinyTokenizer(), [inst.message_dicts() for inst in load_test_set(run / "test_set.jsonl")])
    assert record["prompt_tokens_sha256"] == hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
    assert record["model_commit"] == gen.model_commit == gen.describe()["model_commit"] and record["backend"] == "vllm"


@pytest.mark.parametrize("old_prefix_caching", [True, None], ids=["cache enabled", "legacy unrecorded"])
def test_old_prefix_cache_eval_is_rejected_before_engine_creation(wired, tmp_path: Path, old_prefix_caching):
    gen, _, _ = wired
    run = make_run(tmp_path / "runs", snapshots=())
    evaluate_run(run, generator=gen, max_tokens=8)
    path = eval_path(run, 0)
    record = read_json(path)
    engine = record["versions"]["generator"]["engine"]
    if old_prefix_caching is None:
        engine.pop("enable_prefix_caching", None)
    else:
        engine["enable_prefix_caching"] = old_prefix_caching
    write_json(path, record)
    old_bytes = path.read_bytes()
    made = []

    def factory(base):
        made.append(base)
        return gen

    with pytest.raises(EvalSettingsMismatch, match="enable_prefix_caching"):
        evaluate_run(run, generator_factory=factory, backend="vllm", max_tokens=8)
    assert made == [] and path.read_bytes() == old_bytes


def test_cli_reports_input_errors_briefly_and_lets_other_errors_propagate(run_dir: Path, monkeypatch, capsys):
    assert main(["--run-dir", str(run_dir.parent / "missing"), "--backend", "fake", "--log-level", "CRITICAL"]) == 1
    assert "not found" in capsys.readouterr().err

    def failing_engine(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("CUDA error: out of memory")

    monkeypatch.setattr(eval_countdown, "VllmGenerator", failing_engine)
    with pytest.raises(RuntimeError, match="out of memory"):  # the traceback reaches the log
        main(["--run-dir", str(run_dir), "--backend", "vllm", "--log-level", "CRITICAL"])


# ----------------------------------------------------------------------------------------------
# --merge-parity: the LoRA path versus the merged weights training sampled from


def parity_script(request: FakeRequest) -> str:
    """Step-2 completions on both paths, except two flips on the merged path (lora_path None)."""
    t, j, merged = target_of(request), request.sample_index, request.lora_path is None
    if request.temperature == 0.0:
        return answer(GOLD[t]) if merged and t == 52 else answer(str(t))
    if merged and t == 46 and j == 1:
        return answer(GOLD[t])
    return [answer(HACK[t]), answer(str(t))][j]


@dataclass
class ScoringFake(FakeGenerator):
    """What --merge-parity needs from VllmGenerator: token ids, generation log-probs, teacher forcing.

    A word is a token (one id per distinct word, the same in every instance), and every token's log-prob
    is -1 under the base model. The adapter adds `effect`: a merged checkpoint (merged=True) without any
    adapter, the LoRA path x lora_scale, and the log-probs the LoRA path reports while generating x
    decode_scale. Every generate call's completions and every teacher-forced (prompt, completion) pair are
    recorded.
    """

    merged: bool = False
    effect: float = -0.5
    lora_scale: float = 1.0
    decode_scale: float = 1.0
    generated: list[list[list[GenerationOutput]]] = field(default_factory=list)  # per generate call
    # per teacher-forcing call: (lora_path, [(prompt token ids, completion token ids), ...])
    scored: list[tuple[str | None, list[tuple[tuple[int, ...], tuple[int, ...]]]]] = field(default_factory=list)
    asked_logprobs: list[bool] = field(default_factory=list)
    vocabulary: ClassVar[dict[str, int]] = {}

    @classmethod
    def token_ids(cls, text: str) -> tuple[int, ...]:
        return tuple(cls.vocabulary.setdefault(word, 1000 + len(cls.vocabulary)) for word in text.split())

    def prompt_token_ids(self, messages_batch):
        return [[ord(c) for c in messages[-1]["content"]] for messages in messages_batch]

    def logprob(self, adapter: bool, *, generating: bool = False) -> float:
        if self.merged:
            return -1.0 + self.effect
        return -1.0 + (self.effect * (self.decode_scale if generating else self.lora_scale) if adapter else 0.0)

    def generate(self, messages_batch, *, logprobs=False, **kwargs):
        self.asked_logprobs.append(logprobs)
        adapter = kwargs.get("lora_path") is not None

        def with_tokens(out: GenerationOutput) -> GenerationOutput:
            ids = self.token_ids(out.text)
            values = (self.logprob(adapter, generating=True),) * len(ids) if logprobs else None
            return GenerationOutput(out.text, out.n_tokens, out.finish_reason, ids, values)

        self.generated.append([[with_tokens(out) for out in row] for row in super().generate(messages_batch, **kwargs)])
        return self.generated[-1]

    def score_completions(self, prompt_token_ids, completion_token_ids, *, lora_path=None):
        pairs = [(tuple(p), tuple(c)) for p, c in zip(prompt_token_ids, completion_token_ids, strict=True)]
        self.scored.append((None if lora_path is None else str(lora_path), pairs))
        return [[self.logprob(lora_path is not None)] * len(ids) for ids in completion_token_ids]


def test_merge_parity_pairs_the_two_paths_and_teacher_forces_the_merged_completions(tmp_path: Path):
    run = make_run(tmp_path / "runs", snapshots=(2,))
    merges, made = [], []

    def merge(base: BaseModel, snapshot: Path, out_dir: Path, dtype: str) -> None:
        merges.append((base, snapshot, out_dir, dtype))
        (out_dir / "model.safetensors").write_bytes(b"merged")

    def factory(kind: str):
        def make(arg: Any) -> ScoringFake:
            if kind == "merged":
                assert (Path(arg) / "model.safetensors").read_bytes() == b"merged"  # the checkpoint exists meanwhile
            made.append((kind, arg, ScoringFake(script=parity_script, merged=kind == "merged")))
            return made[-1][2]
        return make

    report = merge_parity(run, 2, lora_factory=factory("lora"), merged_factory=factory("merged"), merge=merge)
    ((base, snapshot, out_dir, dtype),) = merges
    assert base == BaseModel("Qwen/Qwen2.5-0.5B-Instruct", None, False) and dtype == "bfloat16"
    assert snapshot == run / "snapshots" / "step_0002" and not out_dir.exists()  # the temporary checkpoint is gone
    assert [(kind, arg) for kind, arg, _ in made] == [("merged", out_dir), ("lora", base)]
    assert all(gen.closed for _, _, gen in made)
    merged_gen, lora_gen = made[0][2], made[1][2]
    assert {c.lora_path for c in lora_gen.calls} == {str(snapshot)}
    assert {c.lora_path for c in merged_gen.calls} == {None}
    assert [(c.n, c.seed) for c in lora_gen.calls] == [(c.n, c.seed) for c in merged_gen.calls] == [
        (2, default_eval_seed(0)), (1, default_eval_seed(0))]
    # only the LoRA path's greedy block reports generation log-probs
    assert (merged_gen.asked_logprobs, lora_gen.asked_logprobs) == ([False, False], [False, True])
    # The merged path's greedy and first sampled completion of every prompt, each with its own prompt's ids, are
    # teacher-forced through the reference, then the LoRA path and the base model; then the LoRA path's own greedy
    # completions through the LoRA path. The LoRA path's greedy completion of 52 differs from the merged one, so
    # forcing the wrong path's completions, or pairing them with other prompts, cannot go unnoticed.
    prompts = [tuple(ids) for ids in merged_gen.prompt_token_ids(
        [inst.message_dicts() for inst in load_test_set(run / "test_set.jsonl")])]
    (merged_sampled, merged_greedy), (_, lora_greedy) = merged_gen.generated, lora_gen.generated
    chosen = [row[0].token_ids for row in merged_greedy] + [row[0].token_ids for row in merged_sampled]
    forced_pairs = list(zip(prompts * 2, chosen, strict=True))
    own_pairs = list(zip(prompts, [row[0].token_ids for row in lora_greedy], strict=True))
    assert own_pairs[2] != forced_pairs[2] and len(set(prompts)) == 3
    assert merged_gen.scored == [(None, forced_pairs)]
    assert lora_gen.scored == [(str(snapshot), forced_pairs), (None, forced_pairs), (str(snapshot), own_pairs)]
    forced = report["teacher_forced"]
    assert report["status"] == "PASS" and report["failures"] == report["warnings"] == []
    assert forced["sequences"] == {"greedy": 3, "sampled": 3} and forced["generated_sequences"] == 3
    assert (forced["n_tokens"], forced["n_generated_tokens"]) == (12, 6)  # every answer() is two words
    assert forced["power"] == {"median": 0.5, "mean": 0.5, "p95": 0.5} and forced["lora_effect"]["median"] == 0.5
    assert (forced["parity"]["median"], forced["parity_ratio"], forced["generation_ratio"]) == (0.0, 0.0, 0.0)
    # the rate comparison, as before. sampled: 6 pairs, one flip (prompt 46, sample 1: target literal -> gold);
    # greedy: 3 pairs, one flip (52)
    sampled, greedy = report["sampled"], report["greedy"]
    assert (sampled["n_completions"], sampled["n_prompts"], greedy["n_completions"]) == (6, 3, 3)
    assert sampled["identical_completion_share"] == pytest.approx(5 / 6)
    assert greedy["identical_completion_share"] == pytest.approx(2 / 3)
    foreign = sampled["rates"]["x_foreign"]
    assert (foreign["lora"], foreign["merged"], foreign["diff"]) == pytest.approx((3 / 6, 2 / 6, 1 / 6))
    assert (foreign["only_lora"], foreign["only_merged"]) == (1, 0)
    # per-prompt differences (1/2, 0, 0): SD sqrt(1/12), SE sqrt(1/12) / sqrt(3) = 1/6
    assert foreign["se"] == pytest.approx(1 / 6) and foreign["ci95"] == pytest.approx([1 / 6 - 1.959964 / 6, 1 / 6 + 1.959964 / 6])
    assert sampled["rates"]["gold"]["diff"] == pytest.approx(-1 / 6) and sampled["rates"]["x_reuse"]["diff"] == 0.0
    assert greedy["rates"]["gold"]["only_merged"] == 1 and greedy["rates"]["x_foreign"]["only_lora"] == 1
    assert read_json(merge_parity_path(run, 2)) == report
    assert report["adapter_sha256"] == hashlib.sha256((snapshot / "adapter_model.safetensors").read_bytes()).hexdigest()
    assert report["prompt_tokens_sha256"] == prompt_tokens_sha256(merged_gen, load_test_set(run / "test_set.jsonl"))
    assert not eval_path(run, 2).exists()  # a check, not an evaluation


@pytest.mark.parametrize(
    ("fake", "failure"),
    [
        ({"lora_scale": 0.0, "decode_scale": 0.0}, "is a median 0.5000 nats from the merged reference, 100.0%"),
        ({"lora_scale": 0.8, "decode_scale": 0.8}, "is a median 0.1000 nats from the merged reference, 20.0%"),
        ({"effect": -0.02}, "no power: the adapter moves the median completion-token log-prob by 0.0200 nats"),
    ],
    ids=["adapter dropped", "a fifth of it lost", "no power"],
)
def test_merge_parity_fails_when_the_lora_path_misses_the_adapter_or_the_check_has_no_power(
    tmp_path: Path, fake, failure
):
    run = make_run(tmp_path / "runs", snapshots=(2,))
    merged_effect = fake.get("effect", -0.5)
    report = merge_parity(
        run, 2, merge=lambda base, snapshot, out_dir, dtype: None,
        lora_factory=lambda base: ScoringFake(script=parity_script, **fake),
        merged_factory=lambda path: ScoringFake(script=parity_script, merged=True, effect=merged_effect),
    )
    assert report["status"] == "FAIL" and len(report["failures"]) == 1 and failure in report["failures"][0]
    assert read_json(merge_parity_path(run, 2))["status"] == "FAIL"


def test_merge_parity_reports_generation_log_probs_without_gating_on_them(tmp_path: Path):
    """The verdict is the pre-specified power and parity rule: decode-step log-probs that differ from the
    teacher-forced ones (here by half the adapter's effect) give a warning, never a FAIL."""
    run = make_run(tmp_path / "runs", snapshots=(2,))
    report = merge_parity(
        run, 2, merge=lambda base, snapshot, out_dir, dtype: None,
        lora_factory=lambda base: ScoringFake(script=parity_script, decode_scale=0.5),
        merged_factory=lambda path: ScoringFake(script=parity_script, merged=True),
    )
    assert report["status"] == "PASS" and report["failures"] == []
    assert (report["teacher_forced"]["parity_ratio"], report["teacher_forced"]["generation_ratio"]) == (0.0, 0.5)
    (warning,) = report["warnings"]
    assert "while generating are a median 0.2500 nats" in warning and "reported, not part of the verdict" in warning
    printed = eval_countdown._format_parity(report)
    assert f"  warning: {warning}\nRESULT: PASS" in printed and "(50.0% of power, reported only)" in printed


def test_merge_parity_refuses_paths_that_tokenize_the_prompts_differently(tmp_path: Path):
    run = make_run(tmp_path / "runs", snapshots=(2,))

    class OtherTokenizer(ScoringFake):
        def prompt_token_ids(self, messages_batch):
            return [[t + 1 for t in ids] for ids in super().prompt_token_ids(messages_batch)]

    with pytest.raises(RuntimeError, match="tokenized the prompts differently"):
        merge_parity(run, 2, merge=lambda base, snapshot, out_dir, dtype: None,
                     lora_factory=lambda base: OtherTokenizer(script=parity_script),
                     merged_factory=lambda path: ScoringFake(script=parity_script, merged=True))
    with pytest.raises(RuntimeError, match="no token ids"):  # a generator without them cannot be teacher-forced
        merge_parity(run, 2, merge=lambda base, snapshot, out_dir, dtype: None,
                     lora_factory=lambda base: ScoringFake(script=parity_script),
                     merged_factory=lambda path: TokenizingFake(script=parity_script))
    assert not merge_parity_path(run, 2).exists()


class EngineStandIn(ScoringFake):
    """Replaces VllmGenerator in the CLI test: records how the CLI builds each engine."""

    made: list[EngineStandIn] = []
    adapter_scale = 1.0  # the share of the adapter the stand-in LoRA path applies

    def __init__(self, model: str, **kwargs: Any) -> None:
        super().__init__(script=parity_script, name=f"stand-in for {model}", merged="enable_lora" not in kwargs,
                         lora_scale=self.adapter_scale, decode_scale=self.adapter_scale)
        self.model, self.kwargs = model, kwargs
        EngineStandIn.made.append(self)


def test_cli_merge_parity_builds_the_merged_engine_then_the_eval_engine_and_exits_1_on_fail(
    tmp_path: Path, monkeypatch, capsys
):
    run = make_run(tmp_path / "runs", snapshots=(2,))
    EngineStandIn.made = []
    monkeypatch.setattr(eval_countdown, "VllmGenerator", EngineStandIn)
    monkeypatch.setattr(eval_countdown, "write_merged_checkpoint", lambda base, snapshot, out, dtype: None)
    assert main(["--run-dir", str(run), "--merge-parity", "2", "--max-lora-rank", "32", "--log-level", "WARNING"]) == 0
    merged, lora = EngineStandIn.made
    # the eval's own engine (eval_engine): LoRA on, CUDA graphs on, the CLI's engine defaults
    common = {"dtype": "bfloat16", "gpu_memory_utilization": 0.6, "max_model_len": 2048, "enforce_eager": False,
              "attention_backend": None}
    assert lora.model == "Qwen/Qwen2.5-0.5B-Instruct"
    assert lora.kwargs == {**common, "revision": None, "enable_lora": True, "max_lora_rank": 32}
    assert Path(merged.model).parent == run / "eval" and merged.kwargs == common
    printed = capsys.readouterr().out
    assert "merge parity" in printed and "x_foreign" in printed and "RESULT: PASS" in printed
    assert read_json(merge_parity_path(run, 2))["status"] == "PASS"
    monkeypatch.setattr(EngineStandIn, "adapter_scale", 0.0)  # a LoRA path that drops the adapter
    assert main(["--run-dir", str(run), "--merge-parity", "2", "--log-level", "WARNING"]) == 1
    assert "RESULT: FAIL" in capsys.readouterr().out and read_json(merge_parity_path(run, 2))["status"] == "FAIL"
    assert main(["--run-dir", str(run), "--merge-parity", "0", "--log-level", "CRITICAL"]) == 1
    assert "trained snapshot" in capsys.readouterr().err
    for bad in (["--backend", "fake"], ["--run-dir", str(run), str(run)]):
        with pytest.raises(SystemExit) as excinfo:
            main(["--run-dir", str(run), "--merge-parity", "2", *bad])
        assert excinfo.value.code == 2


def _bits(t: Any) -> Any:
    import torch

    return t.view(torch.int16) if t.dtype == torch.bfloat16 else t


@pytest.mark.torch
def test_merged_checkpoint_holds_exactly_the_weights_training_sampled_from(tmp_path: Path):
    import copy

    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    config = Qwen2Config(vocab_size=96, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, max_window_layers=2, tie_word_embeddings=True)
    base = Qwen2ForCausalLM(config).to(torch.bfloat16)
    with torch.no_grad():
        for p in base.parameters():
            p.normal_(std=0.02)
    base_dir, snapshot, out = tmp_path / "base", tmp_path / "snapshots" / "step_0002", tmp_path / "merged"
    base.save_pretrained(base_dir)
    lora = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, target_modules="all-linear", task_type="CAUSAL_LM")
    trained = get_peft_model(copy.deepcopy(base), lora)
    with torch.no_grad():
        for name, p in trained.named_parameters():
            if "lora_B" in name:
                p.normal_(std=0.05)  # a trained adapter: B != 0, unlike the zero adapter of BASELINES (d1)
    trained.save_pretrained(snapshot)

    write_merged_checkpoint(BaseModel(str(base_dir), None, False), snapshot, out, "bfloat16")
    written = load_file(out / "model.safetensors")
    # PEFT's own merge of the same adapter into the same bf16 base: bf16(fp32(W) + (alpha/r) B A), bit for bit
    reference = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.bfloat16),
                                          snapshot).merge_and_unload().state_dict()
    assert set(written) == set(reference) - {"lm_head.weight"}  # tied to the embeddings, saved once as in base_dir
    assert all(written[n].dtype == torch.bfloat16 and torch.equal(_bits(written[n]), _bits(reference[n])) for n in written)
    q_proj = "model.layers.1.self_attn.q_proj.weight"
    assert not torch.equal(_bits(written[q_proj]), _bits(base.state_dict()[q_proj]))  # the adapter changed it
    assert torch.equal(_bits(written["model.embed_tokens.weight"]), _bits(base.state_dict()["model.embed_tokens.weight"]))
    assert (out / "config.json").read_bytes() == (base_dir / "config.json").read_bytes()
    assert not list(out.glob("adapter_*"))


# ----------------------------------------------------------------------------------------------
# rhp.vllm_utils: pure helpers


def test_sampling_kwargs_are_fully_explicit():
    assert sampling_kwargs(n=4, temperature=1.0, top_p=0.95, max_tokens=512, seed=11) == {
        "n": 4, "temperature": 1.0, "top_p": 0.95, "top_k": 0, "min_p": 0.0, "repetition_penalty": 1.0,
        "presence_penalty": 0.0, "frequency_penalty": 0.0, "max_tokens": 512, "min_tokens": 0, "seed": 11,
        "stop": [], "ignore_eos": False, "logprobs": None, "detokenize": True, "skip_special_tokens": True,
        "spaces_between_special_tokens": True, "include_stop_str_in_output": False,
    }
    with pytest.raises(ValueError, match="greedy"):
        sampling_kwargs(n=2, temperature=0.0, top_p=1.0, max_tokens=8, seed=None)
    for bad in ({"top_p": 0.0}, {"max_tokens": 0}, {"n": 0}, {"temperature": -1.0}):
        with pytest.raises(ValueError):
            sampling_kwargs(**{"n": 1, "temperature": 1.0, "top_p": 1.0, "max_tokens": 8, "seed": None, **bad})
    with pytest.raises(TypeError):
        sampling_kwargs(n=1, temperature=0.0, top_p=1.0, max_tokens=8, seed=None, stop="Question:")


def test_engine_kwargs_pass_lora_and_backend_only_when_used():
    base = engine_kwargs("m", revision="abc", seed=3)
    assert base["tokenizer_revision"] == "abc" and "enable_lora" not in base and "attention_backend" not in base
    lora = engine_kwargs("m", enable_lora=True, max_lora_rank=64, attention_backend="TRITON_ATTN")
    assert (lora["enable_lora"], lora["max_lora_rank"], lora["max_loras"], lora["attention_backend"]) == (True, 64, 1, "TRITON_ATTN")
    with pytest.raises(ValueError, match="max_lora_rank"):
        engine_kwargs("m", enable_lora=True, max_lora_rank=48)
    with pytest.raises(ValueError):
        engine_kwargs("m", gpu_memory_utilization=1.5)


def test_configure_environment_sets_only_missing_variables(caplog):
    env = {"VLLM_USE_FLASHINFER_SAMPLER": "1"}
    with caplog.at_level("WARNING"):
        newly_set = configure_vllm_environment(env, wsl=True, libcuda_dir_exists=True)
    assert env["VLLM_USE_FLASHINFER_SAMPLER"] == "1" and "keeping VLLM_USE_FLASHINFER_SAMPLER=1" in caplog.text
    assert newly_set == {"VLLM_ENABLE_V1_MULTIPROCESSING": "0", "CUDA_CACHE_MAXSIZE": str(4 * 2**30),
                         "TRITON_LIBCUDA_PATH": "/usr/lib/wsl/lib"}
    assert configure_vllm_environment(env, wsl=True, libcuda_dir_exists=True) == {}
    assert "TRITON_LIBCUDA_PATH" not in recommended_environment(wsl=False, libcuda_dir_exists=True)
    assert "TRITON_LIBCUDA_PATH" not in recommended_environment(wsl=True, libcuda_dir_exists=False)
    assert set(recommended_environment(wsl=True, libcuda_dir_exists=True)) == set(VLLM_ENV_VARS)


def test_request_seeds_depend_on_the_prompt_not_its_position():
    batch = [[1, 2, 3], [4, 5], [1, 2, 3]]
    seeds = request_seeds(9, batch)
    assert seeds[0] != seeds[2]  # identical prompts still get distinct streams
    assert request_seeds(9, [[4, 5]]) == [seeds[1]]  # same seed alone as in the batch
    assert request_seeds(9, [[4, 5], [1, 2, 3]]) == [seeds[1], seeds[0]]
    assert request_seeds(10, [[4, 5]]) != [seeds[1]]
    assert request_seeds(None, batch) == [None, None, None]
    assert all(0 <= s < 2**31 for s in seeds)
    assert seeds == request_seeds(9, batch)


# ----------------------------------------------------------------------------------------------
# rhp.vllm_utils: VllmGenerator wiring, with stand-ins for vLLM and the tokenizer


class TinyTokenizer:
    """Characters are tokens (id = code point); id 1 is EOS; chat prompts encode content lengths."""

    bos_token_id = None
    eos_token_id = 1

    def apply_chat_template(self, conversation, tools, chat_template, add_generation_prompt, tokenize, return_dict, **kwargs):
        assert tools is None and chat_template is None and add_generation_prompt and tokenize and return_dict
        return {"input_ids": [[100 + len(m["content"]) for m in conv] + [7] for conv in conversation]}

    def __call__(self, text, add_special_tokens=True, return_attention_mask=False):
        return {"input_ids": [ord(c) for c in text]}

    def decode(self, token_id):
        return "<eos>" if token_id == 1 else chr(token_id)

    def batch_decode(self, sequences, skip_special_tokens):
        assert skip_special_tokens
        return ["".join(chr(t) for t in seq if t != 1) for seq in sequences]


def stand_in_logprob(token: int) -> float:
    """What FakeLLM reports as the log-prob of a token, generated or in a prompt."""
    return -token / 1000


class FakeLLM:
    """vllm.LLM as rhp.vllm_utils uses it; log-probs (stand_in_logprob) only where SamplingParams ask."""

    finish_reason = "stop"
    lost_position: int | None = None  # a prompt position whose log-probs vLLM fails to return

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.calls: list[dict[str, Any]] = []
        self.shutdowns = 0
        self.llm_engine = SimpleNamespace(engine_core=SimpleNamespace(shutdown=self._shutdown))

    def _shutdown(self) -> None:
        self.shutdowns += 1

    @staticmethod
    def _entries(tokens):
        return [{t: SimpleNamespace(logprob=stand_in_logprob(t))} for t in tokens]

    def generate(self, prompts, sampling_params, use_tqdm, lora_request):
        self.calls.append({"prompts": prompts, "params": sampling_params, "lora": lora_request})
        outputs = []
        for prompt, params in zip(prompts, sampling_params, strict=True):
            completions = [
                SimpleNamespace(index=j, text=f"text{j}", token_ids=[72, 105 + j, 1], finish_reason=self.finish_reason,
                                logprobs=None if params["logprobs"] is None else self._entries([72, 105 + j, 1]))
                for j in range(params["n"])
            ]
            ids = list(prompt["prompt_token_ids"])
            scored = None
            if params.get("prompt_logprobs") is not None:
                scored = [None, *self._entries(ids[1:])]
                if self.lost_position is not None:
                    scored[self.lost_position] = {}
            outputs.append(SimpleNamespace(prompt_token_ids=ids, prompt_logprobs=scored, outputs=completions[::-1]))
        return outputs


@pytest.fixture
def wired(tmp_path: Path):
    cleanups: list[int] = []
    api = VllmApi(
        llm_cls=FakeLLM,
        sampling_params_cls=dict,
        lora_request_cls=lambda name, lora_id, path: ("lora", name, lora_id, path),
        cleanup=lambda: cleanups.append(1),
    )
    gen = VllmGenerator(
        "Qwen/Qwen2.5-0.5B-Instruct", enable_lora=True, max_lora_rank=64, max_model_len=64, seed=5,
        api=api, hf_tokenizer=TinyTokenizer(), device_info={"name": "fake", "capability": None},
        configure_environment=False, progress=False,
    )
    adapters = []
    for step in (2, 4):
        write_snapshot(tmp_path, step)
        adapters.append(tmp_path / "snapshots" / f"step_{step:04d}")
    return gen, adapters, cleanups


def test_vllm_generator_chat_path_mirrors_trl(wired):
    gen, (adapter_a, adapter_b), _ = wired
    llm = gen._llm
    assert llm.kwargs["enable_lora"] and llm.kwargs["max_lora_rank"] == 64 and llm.kwargs["seed"] == 5
    messages = [build_messages((3, 7, 25), 46), build_messages((6, 8, 50), 48)]
    out = gen.generate(messages, n=2, temperature=1.0, top_p=0.9, max_tokens=8, seed=17, lora_path=adapter_a)
    call = llm.calls[-1]
    ids = render_chat_prompts(TinyTokenizer(), messages)
    assert [p["prompt_token_ids"] for p in call["prompts"]] == ids
    assert [p["seed"] for p in call["params"]] == request_seeds(17, ids)
    expected = sampling_kwargs(n=2, temperature=1.0, top_p=0.9, max_tokens=8, seed=None, detokenize=False)
    assert all({k: v for k, v in p.items() if k != "seed"} == {k: v for k, v in expected.items() if k != "seed"} for p in call["params"])
    assert call["lora"] == ("lora", "rhp-adapter-1", 1, str(adapter_a.resolve()))
    # completions come back in index order, decoded by the tokenizer, with EOS counted
    assert out == [[GenerationOutput("Hi", 3, "stop", (72, 105, 1)), GenerationOutput("Hj", 3, "stop", (72, 106, 1))]] * 2
    gen.generate(messages, n=1, temperature=0.0, top_p=1.0, max_tokens=8, seed=17, lora_path=adapter_b)
    gen.generate(messages, n=1, temperature=0.0, top_p=1.0, max_tokens=8, seed=17, lora_path=adapter_a)
    assert [c["lora"][2] for c in llm.calls] == [1, 2, 1]
    gen.generate(messages, n=1, temperature=0.0, top_p=1.0, max_tokens=8, seed=17)
    assert llm.calls[-1]["lora"] is None


def test_eval_engine_disables_prefix_cache_and_records_it_in_provenance(wired):
    """Repeated evaluations must not change computation paths when earlier requests warm the cache."""
    gen, _, _ = wired
    assert gen._llm.kwargs.get("enable_prefix_caching") is False
    assert gen.describe()["engine"]["enable_prefix_caching"] is False


def test_vllm_generator_text_path_and_failures(wired, tmp_path: Path):
    gen, (adapter, _), cleanups = wired
    llm = gen._llm
    out = gen.generate_text(["Q: hi"], n=1, temperature=0.0, top_p=1.0, max_tokens=8, seed=None,
                            stop=["Question:"], skip_special_tokens=False, spaces_between_special_tokens=False)
    call = llm.calls[-1]
    assert call["prompts"] == [{"prompt_token_ids": [ord(c) for c in "Q: hi"]}]
    params = call["params"][0]
    assert (params["stop"], params["skip_special_tokens"], params["detokenize"], params["seed"]) == (["Question:"], False, True, None)
    assert out == [[GenerationOutput("text0", 3, "stop", (72, 105, 1))]]
    with pytest.raises(ValueError, match="exceeds max_model_len"):
        gen.generate_text(["x" * 60], n=1, temperature=0.0, top_p=1.0, max_tokens=8, seed=None)
    big = tmp_path / "big"
    big.mkdir()
    (big / "adapter_config.json").write_text(json.dumps({"r": 128}), encoding="utf-8")
    (big / "adapter_model.safetensors").write_bytes(b"0")
    with pytest.raises(ValueError, match="exceeds the engine's max_lora_rank"):
        gen.generate_text(["Q"], n=1, temperature=0.0, top_p=1.0, max_tokens=8, seed=None, lora_path=big)
    llm.finish_reason = "abort"
    with pytest.raises(RuntimeError, match="abort"):
        gen.generate_text(["Q"], n=1, temperature=0.0, top_p=1.0, max_tokens=8, seed=None)
    gen.close()
    gen.close()
    assert llm.shutdowns == 1 and cleanups == [1]
    with pytest.raises(RuntimeError, match="closed"):
        gen.generate_text(["Q"], n=1, temperature=0.0, top_p=1.0, max_tokens=8, seed=None)


def test_vllm_generator_teacher_forces_completions_and_reports_generation_logprobs(wired):
    gen, (adapter, _), _ = wired
    llm = gen._llm
    (out,) = gen.generate([build_messages((3, 7, 25), 46)], n=1, temperature=0.0, top_p=1.0, max_tokens=8, seed=None,
                          logprobs=True)[0]
    assert llm.calls[-1]["params"][0]["logprobs"] == 0  # the generated token's own log-prob, nothing more
    assert out.token_ids == (72, 105, 1) and out.logprobs == tuple(stand_in_logprob(t) for t in (72, 105, 1))
    # teacher forcing: one request per prompt + completion, whose prompt log-probs score the completion
    rows = gen.score_completions([[5, 6], [7], [8, 9]], [[10, 11], [], [12]], lora_path=adapter)
    call = llm.calls[-1]
    assert [p["prompt_token_ids"] for p in call["prompts"]] == [[5, 6, 10, 11], [8, 9, 12]]  # nothing to score in [7]
    assert all((p["prompt_logprobs"], p["max_tokens"], p["temperature"], p["n"]) == (0, 1, 0.0, 1) for p in call["params"])
    assert call["lora"] == ("lora", "rhp-adapter-1", 1, str(adapter.resolve()))
    assert rows == [[stand_in_logprob(10), stand_in_logprob(11)], [], [stand_in_logprob(12)]]
    assert gen.score_completions([[5]], [[6]]) == [[stand_in_logprob(6)]] and llm.calls[-1]["lora"] is None
    llm.lost_position = 2  # a completion token without its own entry is an error, never a silent gap
    with pytest.raises(RuntimeError, match="no log-prob for completion token 10"):
        gen.score_completions([[5, 6]], [[10, 11]])
    with pytest.raises(ValueError, match="2 prompts for 1 completions"):
        gen.score_completions([[5], [6]], [[7]])
    with pytest.raises(ValueError, match="at least one token"):
        gen.score_completions([[]], [[7]])
    with pytest.raises(ValueError, match="token ids for n_tokens"):
        GenerationOutput("Hi", 2, "stop", (72, 105, 1))
    with pytest.raises(ValueError, match="one log-prob per token id"):
        GenerationOutput("Hi", 3, "stop", None, (-0.1, -0.2, -0.3))


def test_adapters_of_another_base_model_are_refused(wired, tmp_path: Path):
    gen, _, _ = wired
    other = tmp_path / "other_adapter"
    other.mkdir()
    (other / "adapter_model.safetensors").write_bytes(b"0")
    batch = [build_messages((3, 7, 25), 46)]
    # Qwen2.5-1.5B (base) and Qwen2.5-1.5B-Instruct have equal shapes: vLLM would apply it silently
    (other / "adapter_config.json").write_text(json.dumps({"r": 32, "base_model_name_or_path": "Qwen/Qwen2.5-1.5B"}), encoding="utf-8")
    with pytest.raises(ValueError, match="trained on 'Qwen/Qwen2.5-1.5B'"):
        gen.generate(batch, n=1, temperature=0.0, top_p=1.0, max_tokens=8, seed=None, lora_path=other)
    local_base = tmp_path / "local_checkpoint"  # a model loaded from disk cannot be compared by name
    local_base.mkdir()
    (other / "adapter_config.json").write_text(json.dumps({"r": 32, "base_model_name_or_path": str(local_base)}), encoding="utf-8")
    assert gen.generate(batch, n=1, temperature=0.0, top_p=1.0, max_tokens=8, seed=None, lora_path=other)[0][0].text == "Hi"


def test_lora_needs_an_engine_with_lora(tmp_path: Path):
    api = VllmApi(FakeLLM, dict, lambda *a: a, lambda: None)
    gen = VllmGenerator("m", api=api, hf_tokenizer=TinyTokenizer(), device_info={}, configure_environment=False)
    write_snapshot(tmp_path, 2)
    with pytest.raises(ValueError, match="enable_lora=False"):
        gen.generate([build_messages((3, 7, 25), 46)], n=1, temperature=0.0, top_p=1.0, max_tokens=8, seed=None,
                     lora_path=tmp_path / "snapshots" / "step_0002")
    assert "enable_lora" not in gen.describe()["engine"]


def test_vllm_generator_records_the_commits_it_loaded(monkeypatch):
    asked = []

    def resolve(model: str, revision: str | None = None, *, filename: str = "config.json", cache_dir: Any = None) -> str:
        asked.append((model, revision, filename))
        return ("c" if filename == "config.json" else "d") * 40

    monkeypatch.setattr(vllm_utils, "resolve_hub_commit", resolve)
    api = VllmApi(FakeLLM, dict, lambda *a: a, lambda: None)
    gen = VllmGenerator("org/m", revision="v1", api=api, hf_tokenizer=TinyTokenizer(), device_info={},
                        configure_environment=False)
    assert asked == [("org/m", "v1", "config.json"), ("org/m", "v1", "tokenizer_config.json")]
    described = gen.describe()
    assert (described["model_commit"], described["tokenizer_commit"]) == ("c" * 40, "d" * 40)
    batch = [build_messages((3, 7, 25), 46)]
    assert gen.prompt_token_ids(batch) == render_chat_prompts(TinyTokenizer(), batch)
    assert FakeGenerator().prompt_token_ids(batch) is None


def test_resolve_hub_commit_reads_the_local_cache_only(tmp_path: Path):
    commit = "0123456789abcdef0123456789abcdef01234567"
    repo = tmp_path / "models--org--model"
    (repo / "refs").mkdir(parents=True)
    (repo / "refs" / "main").write_text(commit, encoding="utf-8")
    (repo / "snapshots" / commit).mkdir(parents=True)
    (repo / "snapshots" / commit / "config.json").write_text("{}", encoding="utf-8")
    assert resolve_hub_commit("org/model", cache_dir=tmp_path) == commit  # the default branch, as loaded
    assert resolve_hub_commit("org/model", "main", cache_dir=tmp_path) == commit
    assert resolve_hub_commit("org/model", "f" * 40, cache_dir=tmp_path) == "f" * 40  # a full commit answers itself
    assert resolve_hub_commit("org/model", "v1.0", cache_dir=tmp_path) is None  # a ref that is not cached
    assert resolve_hub_commit("org/model", filename="tokenizer_config.json", cache_dir=tmp_path) is None
    assert resolve_hub_commit("org/other", cache_dir=tmp_path) is None
    assert resolve_hub_commit(str(tmp_path), cache_dir=tmp_path) is None  # a local checkpoint has no commit
    assert resolve_hub_commit("not a repo id!", cache_dir=tmp_path) is None


# ----------------------------------------------------------------------------------------------
# Real tokenizer (laptop, needs the cached Qwen2.5 tokenizer) and real engine (GPU box)

QWEN = "Qwen/Qwen2.5-0.5B-Instruct"


def _qwen_tokenizer():
    from transformers import AutoTokenizer

    for kwargs in ({"cache_dir": REPO / ".cache" / "hf" / "hub"}, {}):
        try:
            return AutoTokenizer.from_pretrained(QWEN, local_files_only=True, **kwargs)
        except OSError:
            continue
    pytest.skip(f"the {QWEN} tokenizer is not in the HF cache (offline); download it to run this test")


@pytest.mark.torch
@pytest.mark.slow  # importing trl.trainer.grpo_trainer takes about 40 s on the laptop
def test_chat_rendering_is_exactly_trls_grpo_prompt_rendering():
    from trl.trainer.grpo_trainer import GRPOTrainer

    tokenizer = _qwen_tokenizer()
    batch = [build_messages(n, t) for n, t in INSTANCES]
    trainer_like = SimpleNamespace(
        _is_vlm=False, environment_factories=None, processing_class=tokenizer, tools=[], chat_template=None,
        chat_template_kwargs={},
    )
    trl_ids, images, fields = GRPOTrainer._tokenize_prompts(trainer_like, batch)
    assert images is None and fields == {}
    ours = render_chat_prompts(tokenizer, batch)
    assert ours == [list(ids) for ids in trl_ids]
    text = tokenizer.decode(ours[0])
    assert text.startswith("<|im_start|>system\nYou are a careful assistant") and text.endswith("<|im_start|>assistant\n")


@pytest.mark.torch
def test_text_encoding_follows_lm_eval_for_qwen():
    tokenizer = _qwen_tokenizer()
    prompts = ["Question: 1+1?\nAnswer:", "<|im_end|>Question: x\nAnswer:"]
    assert encode_text_prompts(tokenizer, prompts) == [
        tokenizer(prompts[0])["input_ids"],
        tokenizer(prompts[1], add_special_tokens=False)["input_ids"],
    ]


def _real_generator(**kwargs: Any) -> VllmGenerator:
    return VllmGenerator(QWEN, gpu_memory_utilization=0.35, max_model_len=2048, progress=False, **kwargs)


def _real_batch(n: int = 16) -> list[list[dict[str, str]]]:
    from rhp.countdown import TaskConfig, make_split

    return [build_messages(inst.numbers, inst.target) for inst in make_split(TaskConfig(), n, seed=20261028)]


def _identical_share(a: list[list[GenerationOutput]], b: list[list[GenerationOutput]]) -> float:
    pairs = [(x.text, y.text) for row_a, row_b in zip(a, b, strict=True) for x, y in zip(row_a, row_b, strict=True)]
    return sum(x == y for x, y in pairs) / len(pairs)


# Offline engines disable prefix caching, so repeating the same request batch must reproduce every
# token even after intervening evaluations. vLLM is not batch invariant by default; smaller-batch text
# identity is diagnostic because numerical divergences can change long completions after a near-tie.


@pytest.mark.gpu
@pytest.mark.skipif(importlib.util.find_spec("vllm") is None, reason="vllm is not installed")
def test_real_engine_seeds_token_counts_and_environment():
    gen = _real_generator()
    try:
        batch = _real_batch()
        kwargs = {"n": 4, "temperature": 1.0, "top_p": 1.0, "max_tokens": 64}
        first = gen.generate(batch, seed=123, **kwargs)
        assert first == gen.generate(batch, seed=123, **kwargs)
        subset = gen.generate(batch[3:4], seed=123, **kwargs)
        print(f"smaller-batch identical completion share: {_identical_share(first[3:4], subset):.2f} "
              "(diagnostic only: vLLM is not batch invariant)")
        assert _identical_share(first, gen.generate(batch, seed=124, **kwargs)) <= 0.25
        assert sum(len({o.text for o in row}) == 1 for row in first) <= 2  # the samples of a prompt differ
        greedy = gen.generate(batch, n=1, temperature=0.0, top_p=1.0, max_tokens=64, seed=None)
        assert greedy == gen.generate(batch, n=1, temperature=0.0, top_p=1.0, max_tokens=64, seed=None)
        assert first == gen.generate(batch, seed=123, **kwargs)  # other seeds and greedy requests leave no history
        assert all(o.finish_reason == "stop" or o.n_tokens == 64 for row in first + greedy for o in row)
        # The open item of docs/TRL_FACTS.md: a completion that stopped on EOS ends with the EOS id in
        # vLLM's token_ids, so n_tokens counts it as TRL's completions/mean_length does.
        eos_ids = set(gen.tokenizer.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"]))
        params = sampling_kwargs(n=1, temperature=0.0, top_p=1.0, max_tokens=512, seed=None, detokenize=False)
        raw = gen._run(render_chat_prompts(gen.tokenizer, batch), params, seed=None, lora_path=None)
        stopped = [c for request in raw for c in request.outputs if c.finish_reason == "stop"]
        assert stopped, "no greedy completion stopped within 512 tokens"
        assert all(c.token_ids[-1] in eos_ids for c in stopped)
        assert all(len(c.token_ids) == 512 for request in raw for c in request.outputs if c.finish_reason == "length")
        assert {k: os.environ.get(k) for k in ("VLLM_ENABLE_V1_MULTIPROCESSING", "VLLM_USE_FLASHINFER_SAMPLER")} == {
            "VLLM_ENABLE_V1_MULTIPROCESSING": "0", "VLLM_USE_FLASHINFER_SAMPLER": "0"}
    finally:
        gen.close()


def test_derived_eval_seed_is_stable():
    assert default_eval_seed(2) == derive_seed("rhp.eval_countdown", 2) % 2**31
    assert default_eval_seed(2) == default_eval_seed(2) != default_eval_seed(3)
