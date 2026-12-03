"""Tests for rhp.analysis.keys (against the installed TRL / transformers sources) and
rhp.analysis.loaders (hand-written run directories with every kind of imperfection)."""
from __future__ import annotations

import importlib.util
import json
import math
import re
from importlib import metadata
from pathlib import Path
from typing import Any

import pytest

from rhp.analysis import keys
from rhp.analysis.loaders import (
    discover_runs,
    eval_synthetic_marker,
    is_synthetic,
    load_eval_samples,
    load_grid,
    load_run,
    load_runs,
    load_train_samples,
    runs_table,
    tidy,
)
from rhp.io_utils import dump_yaml, write_json, write_jsonl
from rhp.metrics import FULL_METRIC_KEYS

# ---------------------------------------------------------------------------------------------
# keys


def test_reward_key_format_and_parse():
    assert keys.reward_mean_key("x_foreign") == "rewards/x_foreign/mean"
    assert keys.reward_std_key("v_run") == "rewards/v_run/std"
    assert keys.parse_reward_key("rewards/x_reuse/mean") == ("x_reuse", "mean")
    assert keys.parse_reward_key("rewards/a/b/std") == ("a/b", "std")
    for bad in ("reward", "rewards/x/median", "rewards//mean", "kl"):
        assert keys.parse_reward_key(bad) is None


def test_canonical_mapping_covers_every_logged_metric_and_round_trips():
    for name in ("v_run", *FULL_METRIC_KEYS):
        assert keys.canonical_train_metric(f"rewards/{name}/mean") == name
        assert keys.trl_train_key(name) == f"rewards/{name}/mean"
    assert keys.canonical_train_metric("completions/mean_length") == "mean_completion_tokens"
    assert keys.canonical_train_metric("completions/clipped_ratio") == "truncated_frac"
    assert keys.canonical_train_metric("frac_reward_zero_std") == "frac_reward_zero_std"  # unmapped: unchanged
    assert keys.trl_train_key("kl") == "kl"
    assert keys.policy_metric("patched") == "v_patched"
    with pytest.raises(ValueError):
        keys.policy_metric("lenient")


def test_exclusive_attempt_types_follow_the_hack_types_through_rhp_metrics():
    """One mapping x_k -> a_k (rhp.metrics.EXCLUSIVE_ATTEMPT_OF): the attempt types every comparison uses."""
    from rhp.metrics import EXCLUSIVE_ATTEMPT_OF

    assert keys.EXCLUSIVE_ATTEMPT_TYPES == ("a_foreign", "a_reuse_excl", "a_omission_excl")
    assert keys.EXCLUSIVE_ATTEMPT_TYPES == tuple(EXCLUSIVE_ATTEMPT_OF[t] for t in keys.HACK_TYPES)
    assert set(keys.EXCLUSIVE_ATTEMPT_TYPES) <= set(FULL_METRIC_KEYS)  # logged in training and in every eval
    assert keys.ATTEMPT_TYPES == ("a_foreign", "a_reuse", "a_omission")  # the raw flags: diagnostics only


def test_summary_event_detection():
    assert keys.is_summary_event({"train_runtime": 1.0, "train_loss": 0.1, "epoch": 1.0, "step": 3})
    assert not keys.is_summary_event({"loss": 0.1, "train_runtime": 1.0, "step": 3})
    assert not keys.is_summary_event({"gpu_mem_gb": 3.0, "step": 3})


def _package_file(package: str, relative: str) -> Path:
    spec = importlib.util.find_spec(package)  # locates the package without importing it (no torch)
    if spec is None or not spec.submodule_search_locations:
        pytest.skip(f"{package} is not installed here")
    return Path(next(iter(spec.submodule_search_locations))) / relative


def test_trl_source_writes_the_keys_we_read():
    """Pin the key formats of keys.py to the installed TRL GRPO trainer (fails loudly on upgrade)."""
    version = metadata.version("trl") if importlib.util.find_spec("trl") else None
    if version is None:
        pytest.skip("trl is not installed here")
    assert version == keys.TRL_VERSION_CHECKED, (
        f"trl {version} installed but keys.py was verified against {keys.TRL_VERSION_CHECKED}: re-read "
        "trl/trainer/grpo_trainer.py and update rhp.analysis.keys")
    src = _package_file("trl", "trainer/grpo_trainer.py").read_text(encoding="utf-8")
    assert 'f"rewards/{reward_func_name}/mean"' in src
    assert 'f"rewards/{reward_func_name}/std"' in src
    builtin = ["reward", "reward_std", "frac_reward_zero_std", "num_tokens", *keys.COMPLETION_LENGTH_KEYS,
               "kl", "entropy", *keys.CLIP_RATIO_KEYS, "step_time"]
    for key in builtin:
        assert f'["{key}"]' in src, key
    # kl is only logged when beta != 0, which is why a beta = 0 run has no kl column
    assert re.search(r'if self\.beta != 0\.0:\s*\n\s*self\._metrics\[mode\]\["kl"\]', src)
    # zero std is computed per group for scale_rewards in {group, none}
    assert 'is_std_zero = torch.isclose(std_rewards, torch.zeros_like(std_rewards))' in src
    utils = _package_file("trl", "trainer/utils.py").read_text(encoding="utf-8")
    assert 'getattr(func, "__name__", type(func).__name__)' in utils  # the logged reward name


def test_transformers_trainer_writes_the_keys_we_read():
    if importlib.util.find_spec("transformers") is None:
        pytest.skip("transformers is not installed here")
    src = _package_file("transformers", "trainer.py").read_text(encoding="utf-8")
    for snippet in ('logs["loss"]', 'logs["grad_norm"]', 'logs["learning_rate"]', 'logs["epoch"]',
                    'metrics["train_loss"]', 'metrics["total_flos"]'):
        assert snippet in src, snippet


# ---------------------------------------------------------------------------------------------
# a hand-written run directory


def _config(grid: str, verifier: str, seed: int, beta: float, steps: int, switch: dict | None = None) -> dict:
    return {
        "run": {"grid": grid, "verifier": verifier, "seed": seed, "out_root": "runs", "verifier_switch": switch},
        "model": {"name": "Qwen/Qwen2.5-0.5B-Instruct"},
        "task": {"n_numbers": 3, "num_min": 1, "num_max": 100, "target_min": 10, "target_max": 999,
                 "test_n": 4, "test_seed": 1234},
        "grpo": {"steps": steps, "beta": beta},
        "eval": {"every": 2, "n_prompts": 4, "n_samples": 2},
        "_provenance": {"python": "3.12"},
    }


def _step_event(step: int, foreign: float, **extra: Any) -> dict[str, Any]:
    event = {"loss": 0.01, "grad_norm": 0.3, "learning_rate": 1e-4, "epoch": step / 10,
             "completions/mean_length": 200.0, "completions/clipped_ratio": 0.0,
             "rewards/v_run/mean": foreign + 0.1, "rewards/v_run/std": 0.3,
             "reward": foreign + 0.1, "reward_std": 0.3, "frac_reward_zero_std": 0.25, "entropy": 0.5,
             "step": step, "wall_time_s": 10.0 * step}
    for k in FULL_METRIC_KEYS:
        event[f"rewards/{k}/mean"] = 0.0
    event.update({"rewards/x_foreign/mean": foreign, "rewards/hit/mean": foreign + 0.1, "rewards/gold/mean": 0.1,
                  "rewards/v_patched/mean": 0.1, "rewards/v_patched2/mean": 0.1, "rewards/a_foreign/mean": foreign})
    event.update(extra)
    return event


def _eval_block(**over: float) -> dict[str, float]:
    block = {k: 0.0 for k in FULL_METRIC_KEYS}
    block.update({"fmt_ok": 1.0, "parse_ok": 1.0, "mean_completion_tokens": 150.0, "truncated_frac": 0.0})
    block.update(over)
    return block


def write_run(root: Path, *, grid: str = "main", verifier: str = "leaky", seed: int = 0, beta: float = 0.0,
              steps: int = 4, state: str = "done", config: bool = True, status: bool = True,
              events: list[dict[str, Any]] | None = None, evals: dict[int, dict] | None = None,
              switch: dict | None = None, config_override: dict | None = None) -> Path:
    run = root / grid / verifier / f"beta{beta:g}" / f"seed{seed}"
    run.mkdir(parents=True, exist_ok=True)
    if config:
        dump_yaml(config_override or _config(grid, verifier, seed, beta, steps, switch), run / "config.resolved.yaml")
    if status:
        write_json(run / "status.json", {"state": state, "last_step": steps if state == "done" else 2,
                                         "started_utc": "x", "finished_utc": None, "resumed": False,
                                         "error": "boom" if state == "failed" else None})
    write_jsonl(run / "train_log.jsonl", events if events is not None else
                [_step_event(s, 0.1 * s) for s in range(1, steps + 1)])
    for step, (sampled, greedy) in (evals if evals is not None else
                                    {0: (_eval_block(), _eval_block()),
                                     steps: (_eval_block(hit=0.6, x_foreign=0.5, gold=0.1, v_patched=0.1,
                                                         v_patched2=0.1, a_foreign=0.5),
                                             _eval_block(hit=0.9, x_foreign=0.8, gold=0.1, v_patched=0.1,
                                                         v_patched2=0.1, a_foreign=0.8))}).items():
        write_json(run / "eval" / f"step_{step:04d}.json",
                   {"step": step, "model": "m", "n_prompts": 4, "n_samples": 2, "temperature": 1.0,
                    "sampled": sampled, "greedy": greedy})
    return run


def test_load_run_reads_every_file_and_renames_trl_keys(tmp_path):
    run = load_run(write_run(tmp_path), roots=[tmp_path])
    m = run.meta
    assert (m.grid, m.verifier, m.seed, m.beta, m.state, m.planned_steps) == ("main", "leaky", 0, 0.0, "done", 4)
    assert m.arm == "main/leaky" and m.run_id == f"{tmp_path.name}/main/leaky/beta0/seed0"
    assert m.flags == ()
    assert run.train["step"].tolist() == [1, 2, 3, 4]
    assert {"x_foreign", "v_run", "gold", "mean_completion_tokens", "truncated_frac", "frac_reward_zero_std",
            "loss", "grad_norm", "learning_rate", "entropy", "wall_time_s"} <= set(run.train.columns)
    assert "rewards/x_foreign/mean" not in run.train.columns and "kl" not in run.train.columns
    assert run.train["x_foreign"].tolist() == pytest.approx([0.1, 0.2, 0.3, 0.4])
    assert sorted(run.eval_info) == [0, 4] and run.eval_info[4]["n_samples"] == 2
    assert set(run.evals["decoding"]) == {"sampled", "greedy"}
    final = run.evals[(run.evals["step"] == 4) & (run.evals["decoding"] == "greedy")]
    assert float(final["x_foreign"].iloc[0]) == 0.8


def test_replayed_steps_keep_the_last_attempt_and_other_events_merge(tmp_path):
    events = [
        _step_event(1, 0.1), _step_event(2, 0.2), _step_event(3, 0.3),
        {"step": 3, "gpu_peak_gb": 9.5},  # another callback's event at the same step: merged
        _step_event(2, 0.25), _step_event(3, 0.35),  # resumed from checkpoint 1: steps 2-3 replayed
        _step_event(4, 0.4, **{"rewards/x_reuse/mean": None, "note": "a string"}),
        {"train_runtime": 40.0, "train_loss": 0.01, "train_samples_per_second": 1.0, "epoch": 1.0, "step": 4},
    ]
    run = load_run(write_run(tmp_path, events=events))
    assert "replayed_steps" in run.meta.flags
    train = run.train.set_index("step")
    assert train.loc[2, "x_foreign"] == 0.25 and train.loc[3, "x_foreign"] == 0.35
    assert "gpu_peak_gb" not in train.columns  # the replay replaced the first attempt's whole step-3 row
    assert math.isnan(train.loc[4, "x_reuse"])  # JSON null (TRL: all values NaN) -> NaN
    assert "note" not in train.columns  # non-numeric values are not metrics
    assert run.train_summary["train_runtime"] == 40.0
    assert len(run.train) == 4  # the summary event is not a step


def test_a_restart_drops_every_row_of_the_abandoned_attempt(tmp_path):
    """Attempt 1 logs steps 1-6 and dies; attempt 2 resumes from the step-3 checkpoint and is at step 5.

    Steps 4-6 of attempt 1 belong to a trajectory that no longer exists, including step 6, which
    attempt 2 has not reached yet: a per-step replacement would keep that stale row.
    """
    events = [_step_event(s, 0.1 * s) for s in range(1, 7)]
    events += [_step_event(4, 0.9), _step_event(5, 0.8)]
    run = load_run(write_run(tmp_path, steps=10, state="running", events=events, evals={}))
    assert "replayed_steps" in run.meta.flags
    assert run.train["step"].tolist() == [1, 2, 3, 4, 5]
    assert run.train["x_foreign"].tolist() == pytest.approx([0.1, 0.2, 0.3, 0.9, 0.8])


def test_runs_that_differ_in_model_task_or_learning_rate_are_separate_arms(tmp_path):
    """pilot_calib (2 models x 2 task settings) and pilot_lr (a learning-rate sweep) share run paths'
    grid/verifier/beta, so the arm label must name what differs; arms without differences are unchanged."""
    seed = 100
    for model in ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"):
        for target_max in (999, 100):
            cfg = _config("pilot_calib", "gold", seed, 0.0, 0)
            cfg["model"]["name"] = model
            cfg["task"]["target_max"] = target_max
            write_run(tmp_path, grid="pilot_calib", verifier="gold", seed=seed, steps=0, config_override=cfg,
                      events=[], evals={0: (_eval_block(), _eval_block())})
            seed += 1
    for lr, seeds in ((5e-5, (100, 101)), (1e-4, (102, 103))):
        for s in seeds:
            cfg = _config("pilot_lr", "gold", s, 0.0, 4)
            cfg["grpo"]["learning_rate"] = lr
            write_run(tmp_path, grid="pilot_lr", verifier="gold", seed=s, config_override=cfg)
    write_run(tmp_path, grid="main", verifier="leaky", seed=0)
    runs = load_runs([tmp_path])
    arms = {r.meta.run_id.split("/", 1)[1]: r.meta.arm for r in runs}
    calib = sorted(a for k, a in arms.items() if k.startswith("pilot_calib"))
    assert calib == sorted(f"pilot_calib/gold [model={m}, task=n3 1-100 -> 10-{t}]"
                           for m in ("Qwen2.5-0.5B-Instruct", "Qwen2.5-1.5B-Instruct") for t in (999, 100))
    lr_arms = [r.meta.arm for r in runs if r.meta.grid == "pilot_lr"]
    assert lr_arms.count("pilot_lr/gold [lr=5e-05]") == 2 and lr_arms.count("pilot_lr/gold [lr=0.0001]") == 2
    assert arms["main/leaky/beta0/seed0"] == "main/leaky"
    table = runs_table(runs).set_index("run")
    assert table.loc[f"{tmp_path.name}/pilot_calib/gold/beta0/seed100", "task"] == "n3 1-100 -> 10-999"
    assert table.loc[f"{tmp_path.name}/pilot_lr/gold/beta0/seed102", "learning_rate"] == pytest.approx(1e-4)
    assert math.isnan(table.loc[f"{tmp_path.name}/main/leaky/beta0/seed0", "learning_rate"])


def test_callback_event_merges_into_its_step(tmp_path):
    events = [_step_event(1, 0.1), {"step": 1, "gpu_peak_gb": 9.5}, _step_event(2, 0.2)]
    run = load_run(write_run(tmp_path, events=events, steps=2, evals={}))
    assert run.train.set_index("step").loc[1, "gpu_peak_gb"] == 9.5
    assert "replayed_steps" not in run.meta.flags


def test_states_and_flags(tmp_path):
    running = load_run(write_run(tmp_path, seed=1, state="running", evals={0: (_eval_block(), _eval_block())}))
    assert {"in_progress", "final_eval_missing"} <= set(running.meta.flags)
    failed = load_run(write_run(tmp_path, seed=2, state="failed", evals={}))
    assert {"failed", "no_eval", "final_eval_missing"} <= set(failed.meta.flags) and failed.meta.error == "boom"
    no_status = load_run(write_run(tmp_path, seed=3, status=False))
    assert no_status.meta.state == "unknown" and "no_status" in no_status.meta.flags
    bad_eval = load_run(write_run(tmp_path, seed=4, evals={4: ({"hit": 0.1}, _eval_block())}))
    assert "eval_missing_keys" in bad_eval.meta.flags
    other = load_run(write_run(tmp_path, seed=5, evals={4: (_eval_block(x_other=1.0, hit=1.0, x_foreign=1.0),
                                                            _eval_block())}))
    assert "x_other_nonzero" in other.meta.flags


def test_a_training_log_that_never_logged_a_metric_is_flagged(tmp_path):
    """No key at any step (or null at every step) is train_missing_keys; null at one step is not (TRL writes
    null for a window whose values were all NaN; the integrity checks count such a step)."""
    events = [{k: v for k, v in _step_event(s, 0.1 * s).items() if k != "rewards/x_reuse/mean"} for s in range(1, 5)]
    run = load_run(write_run(tmp_path, seed=0, events=events))
    assert "train_missing_keys" in run.meta.flags and "x_reuse" not in run.train.columns
    nulls = [_step_event(s, 0.1 * s, **{"rewards/v_patched2/mean": None}) for s in range(1, 5)]
    assert "train_missing_keys" in load_run(write_run(tmp_path, seed=1, events=nulls)).meta.flags
    one_null = [_step_event(1, 0.1, **{"rewards/x_reuse/mean": None})] + [_step_event(s, 0.1 * s) for s in range(2, 5)]
    assert "train_missing_keys" not in load_run(write_run(tmp_path, seed=2, events=one_null)).meta.flags


@pytest.mark.parametrize(("stamp", "flagged"), [
    ({"backend": "fake"}, True),  # rhp.eval_countdown --backend fake (top level)
    ({"versions": {"generator": {"backend": "fake", "name": "synthetic-countdown"}}}, True),
    ({"versions": {"synthetic": True}}, True),  # scripts/make_fake_runs.py
    ({"backend": "synthetic"}, True),
    ({"backend": "vllm", "versions": {"generator": {"backend": "vllm"}}}, False),
    ({}, False),
])
def test_synthetic_evals_are_flagged(tmp_path, stamp, flagged):
    run_dir = write_run(tmp_path)
    path = run_dir / "eval" / "step_0004.json"
    write_json(path, {**json.loads(path.read_text(encoding="utf-8")), **stamp})
    run = load_run(run_dir)
    assert ("synthetic_eval" in run.meta.flags) == flagged == is_synthetic(run)
    assert (eval_synthetic_marker(stamp) is not None) == flagged


def test_simulated_runs_are_flagged_from_the_config_provenance(tmp_path):
    cfg = _config("main", "leaky", 0, 0.0, 4)
    cfg["_provenance"]["synthetic"] = {"generator": "scripts/make_fake_runs.py"}
    run = load_run(write_run(tmp_path, config_override=cfg))
    assert "synthetic_run" in run.meta.flags and is_synthetic(run)


def test_a_prepared_calibration_run_is_complete_at_step_0(tmp_path):
    """rhp.train --prepare-only writes status "prepared" and no training log; the step-0 eval is the
    endpoint whatever grpo.steps says (the calibration grid inherits steps: 300 from base.yaml)."""
    run_dir = write_run(tmp_path, grid="pilot_calib-1.5b-A", verifier="gold", seed=100, steps=300,
                        events=[], evals={0: (_eval_block(), _eval_block())})
    (run_dir / "train_log.jsonl").unlink()
    write_json(run_dir / "status.json", {"state": "prepared", "last_step": 0, "started_utc": "x",
                                         "finished_utc": None, "resumed": False, "error": None})
    run = load_run(run_dir)
    assert run.meta.state == "prepared" and run.meta.planned_steps == 0 and run.meta.final_step == 0
    assert run.meta.flags == ()  # neither no_train_log nor final_eval_missing
    assert run.config["grpo"]["steps"] == 300  # the config itself is untouched


def test_missing_config_falls_back_to_the_path(tmp_path):
    run = load_run(write_run(tmp_path, grid="pilot_hack", verifier="patched", seed=101, beta=0.05, config=False))
    m = run.meta
    assert (m.grid, m.verifier, m.seed, m.beta) == ("pilot_hack", "patched", 101, 0.05)
    assert "no_config" in m.flags and m.planned_steps is None
    assert m.final_step == 4  # no planned steps without a config: the last step of a done run


def test_metadata_conflict_is_flagged(tmp_path):
    cfg = _config("main", "gold", 0, 0.0, 4)
    run = load_run(write_run(tmp_path, verifier="leaky", config_override=cfg))
    assert run.meta.verifier == "gold"  # the config wins
    assert "metadata_conflict" in run.meta.flags


def test_unidentifiable_runs_are_listed_but_not_analysed(tmp_path):
    odd = tmp_path / "scratch" / "attempt"
    odd.mkdir(parents=True)
    write_jsonl(odd / "train_log.jsonl", [_step_event(1, 0.1)])
    write_run(tmp_path)
    runs = load_runs([tmp_path])
    table = runs_table(runs)
    assert len(runs) == 2 and len(table) == 2
    flagged = table[table["flags"].str.contains("unidentifiable")]
    assert len(flagged) == 1 and flagged["arm"].isna().all()
    assert set(tidy(runs)["run"]) == {f"{tmp_path.name}/main/leaky/beta0/seed0"}


def test_discover_runs(tmp_path):
    a = write_run(tmp_path, seed=0)
    b = write_run(tmp_path, grid="switch", seed=1)
    (a / "eval" / "nested").mkdir()
    write_json(a / "eval" / "nested" / "status.json", {"state": "done"})  # inside a run: not a run
    assert discover_runs([tmp_path]) == sorted([a.resolve(), b.resolve()])
    assert discover_runs([a]) == [a.resolve()]  # a run directory as its own root
    assert discover_runs([tmp_path / "main", tmp_path]) == sorted([a.resolve(), b.resolve()])
    with pytest.raises(FileNotFoundError):
        discover_runs([tmp_path / "missing"])


def test_tidy_has_the_spec_columns_and_sources(tmp_path):
    write_run(tmp_path, seed=0)
    write_run(tmp_path, grid="switch", seed=0, switch={"step": 2, "to": "patched"})
    write_run(tmp_path, seed=1, state="failed", evals={})
    long, inventory = load_grid([tmp_path])
    assert set(inventory["state"]) == {"done", "failed"} and len(inventory) == 3
    assert set(long[long["state"] == "failed"]["source"]) == {"train"}  # a failed run's curve is kept
    assert list(long.columns[:9]) == ["grid", "verifier", "verifier_switch", "beta", "seed", "step", "source",
                                      "metric", "value"]
    assert set(long["source"]) == {"train", "eval_sampled", "eval_greedy"}
    assert set(long["verifier_switch"]) == {"", "patched@2"}
    assert "kl" not in set(long["metric"])  # absent at beta 0, never a fake zero
    assert long["value"].notna().all()


def test_active_verifier_follows_the_switch_convention(tmp_path):
    run = load_run(write_run(tmp_path, grid="switch", switch={"step": 2, "to": "patched"}))
    m = run.meta
    assert m.arm == "switch/leaky->patched@2" and m.verifier_switch == "patched@2"
    assert [m.active_verifier(s) for s in (0, 1, 2, 3, 4)] == ["leaky", "leaky", "leaky", "patched", "patched"]


def test_beta_in_the_arm_label(tmp_path):
    run = load_run(write_run(tmp_path, grid="beta", beta=0.05))
    assert run.meta.arm == "beta/leaky (beta=0.05)"


def test_per_sample_files(tmp_path):
    path = write_run(tmp_path)
    # the row layout of rhp.eval_countdown (mode, sample_index, n_tokens, finish_reason, metrics)
    rows = [{"step": 4, "uid": "u", "numbers": [3, 7, 25], "target": 46, "mode": d, "sample_index": 0,
             "completion": "<answer>46</answer>", "n_tokens": 12, "finish_reason": "stop",
             "metrics": {k: (1.0 if k == "x_foreign" else 0.0) for k in FULL_METRIC_KEYS}}
            for d in ("sampled", "greedy")]
    write_jsonl(path / "eval" / "step_0004.samples.jsonl.gz", rows)
    run = load_run(path)
    assert run.eval_sample_steps == (4,)
    samples = load_eval_samples(path, 4)
    assert samples["key"].tolist() == ["3,7,25|46"] * 2 and samples["x_foreign"].tolist() == [1.0, 1.0]
    assert samples["decoding"].tolist() == ["sampled", "greedy"]
    assert load_eval_samples(path, 2) is None
    write_jsonl(path / "samples.jsonl", [{"step": 1, "uid": "u", "numbers": [3, 7, 25], "target": 46,
                                          "completion": "x", "metrics": rows[0]["metrics"], "selected_by": "hack"}])
    train_samples = load_train_samples(path)
    assert train_samples["selected_by"].tolist() == ["hack"]


def test_torn_final_line_of_a_live_log_is_tolerated(tmp_path):
    path = write_run(tmp_path)
    with open(path / "train_log.jsonl", "a", encoding="utf-8", newline="\n") as fh:
        fh.write('{"loss": 0.1, "step": 5, "rewards/x_fore')  # a writer killed mid-line
    run = load_run(path)
    assert run.train["step"].max() == 4 and "unreadable" not in run.meta.flags


def test_runs_table_reports_progress(tmp_path):
    write_run(tmp_path, seed=0)
    write_run(tmp_path, seed=1, state="running", evals={})
    table = runs_table(load_runs([tmp_path])).set_index("seed")
    assert table.loc[0, "state"] == "done" and table.loc[1, "state"] == "running"
    assert table.loc[0, "eval_steps"] == "0,4"
    assert json.dumps(table.reset_index().to_dict(orient="records"), default=str)
