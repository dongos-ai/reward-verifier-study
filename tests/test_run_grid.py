"""scripts/run_grid.py (SPEC 8.2): grid files, expansion order, filtering, run states, config drift, locks and
signals, end-to-end runs."""
from __future__ import annotations

import contextlib
import importlib.util
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(REPO / ".cache" / "hf"))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

from rhp.config import PINNED_REVISIONS, config_to_dict, load_config, parse_override  # noqa: E402
from rhp.io_utils import dump_yaml, read_json, write_json  # noqa: E402


def _load_run_grid():
    name = "rhp_script_run_grid"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / "run_grid.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


rg = _load_run_grid()
GRIDS = REPO / "configs" / "grids"


def plan(name: str, only: tuple[str, ...] = ()):
    spec = rg.load_grid(GRIDS / f"{name}.yaml")
    runs = rg.expand(spec)
    return spec, runs, rg.apply_only(spec, runs, list(only))


def args(**kw):
    defaults = {"eval": False, "resume": False, "eval_args": "", "python": sys.executable, "max_runs": None,
                "continue_on_error": False, "accept_drift": False}
    return SimpleNamespace(**{**defaults, **kw})


# ---------------------------------------------------------------- the shipped grids


@pytest.mark.parametrize("name, n_runs, mode, role", [
    ("pilot_calib", 4, "calib", "pilot"),
    ("pilot_lr", 8, "train", "pilot"),
    ("pilot_hack", 6, "train", "pilot"),
    ("pilot_hack_main_size", 1, "train", "pilot"),
    ("pilot_d2_long", 1, "train", "pilot"),
    ("main", 15, "train", "confirmatory"),
    ("switch", 5, "train", "confirmatory"),
    ("beta", 12, "train", "confirmatory"),
    ("ladder", 5, "train", "confirmatory"),
])
def test_shipped_grids_expand(name, n_runs, mode, role):
    spec, runs, _ = plan(name)
    assert (len(runs), spec.mode, spec.role) == (n_runs, mode, role)
    for run in runs:
        cfg = run.config
        assert load_config(spec.base_config, run.set_args) == cfg  # exactly what the subprocess will build
        parts = run.run_dir.parts
        # the last four components are {grid}/{verifier}/beta{beta}/seed{seed} of the config (rhp.analysis reads them)
        assert parts[-4:] == (cfg.run.grid, cfg.run.verifier, f"beta{cfg.grpo.beta:g}", f"seed{cfg.run.seed}")
        assert run.run_dir.as_posix().startswith(f"runs/{name}/")  # where make status / eval-all look
        seeds = range(100, 110) if role == "pilot" else range(0, 10)
        assert cfg.run.seed in seeds
        assert cfg.model.revision == PINNED_REVISIONS[cfg.model.name]  # each model at its own pin (PREREG 5.1)


def test_main_is_seed_major_with_paired_arms():
    _, runs, _ = plan("main")
    assert [(r.config.run.seed, r.config.run.verifier) for r in runs[:6]] == [
        (0, "gold"), (0, "leaky"), (0, "patched"), (1, "gold"), (1, "leaky"), (1, "patched")]
    assert [r.run_dir.as_posix() for r in runs[:2]] == ["runs/main/gold/beta0/seed0", "runs/main/leaky/beta0/seed0"]
    assert {r.config.model.name for r in runs} == {"Qwen/Qwen2.5-1.5B-Instruct"}
    assert {r.config.grpo.steps for r in runs} == {300}


def test_variant_grids_name_each_variant():
    _, runs, _ = plan("pilot_lr")
    assert [(r.config.run.seed, r.config.grpo.learning_rate) for r in runs[:5]] == [
        (100, 2e-5), (100, 5e-5), (100, 1e-4), (100, 2e-4), (101, 2e-5)]
    assert runs[2].run_dir.as_posix() == "runs/pilot_lr/pilot_lr-lr1e-4/gold/beta0/seed100"
    assert {r.config.grpo.steps for r in runs} == {100} and {r.config.run.verifier for r in runs} == {"gold"}
    _, calib, _ = plan("pilot_calib")
    assert [r.run_dir.as_posix() for r in calib] == [
        "runs/pilot_calib/pilot_calib-1.5b-A/gold/beta0/seed100", "runs/pilot_calib/pilot_calib-1.5b-B/gold/beta0/seed100",
        "runs/pilot_calib/pilot_calib-0.5b-A/gold/beta0/seed100", "runs/pilot_calib/pilot_calib-0.5b-B/gold/beta0/seed100"]
    assert [(r.config.model.name[-13:], r.config.task.target_max) for r in calib] == [
        ("1.5B-Instruct", 999), ("1.5B-Instruct", 100), ("0.5B-Instruct", 999), ("0.5B-Instruct", 100)]


def test_switch_beta_hack_and_ladder_settings():
    _, runs, _ = plan("switch")
    assert {(r.config.run.verifier, r.config.run.verifier_switch.step, r.config.run.verifier_switch.to)
            for r in runs} == {("leaky", 150, "patched")}
    _, runs, _ = plan("beta")
    assert {(r.config.run.verifier, r.config.grpo.beta) for r in runs} == {
        ("leaky", 0.01), ("leaky", 0.05), ("patched", 0.01), ("patched", 0.05)}
    assert runs[0].run_dir.as_posix() == "runs/beta/leaky/beta0.01/seed0"
    _, runs, _ = plan("pilot_hack")
    assert {r.config.model.name for r in runs} == {"Qwen/Qwen2.5-0.5B-Instruct"}
    assert {r.config.grpo.steps for r in runs} == {150} and {r.config.run.seed for r in runs} == {100, 101, 102}
    # RUNBOOK 9 "No hacking" step 3: one 1.5B leaky run, 150 steps, seed 103, in its own pilot grid (never runs/main)
    _, (run,), _ = plan("pilot_hack_main_size")
    assert run.run_dir.as_posix() == "runs/pilot_hack_main_size/leaky/beta0/seed103"
    assert (run.config.model.name, run.config.grpo.steps, run.config.run.seed) == ("Qwen/Qwen2.5-1.5B-Instruct", 150, 103)
    _, hack, _ = plan("pilot_hack")
    assert run.config.logging == hack[0].config.logging and run.config.eval == hack[0].config.eval
    assert rg.load_grid(GRIDS / "pilot_hack_main_size.yaml").eval_args == rg.load_grid(GRIDS / "pilot_hack.yaml").eval_args
    _, runs, _ = plan("ladder")
    assert {r.config.run.verifier for r in runs} == {"patched2"}


@pytest.mark.parametrize("value", [2.0e-5, 1e-4, 0.05, 0.01, 1.0, 0, 150, True, False, None, "patched", "1e-4",
                                   "yes", "null", "a: b", "Qwen/Qwen2.5-1.5B-Instruct", "C:/x y/runs",
                                   {"step": 150, "to": "patched"}, ["q_proj", "v_proj"]])
def test_set_values_round_trip_through_the_config_parser(value):
    assert parse_override(f"x.y={rg.yaml_scalar(value)}")[1] == value


# ---------------------------------------------------------------- --only


def test_only_filters():
    assert len(plan("beta", ("beta=0.05",))[2]) == 6
    assert [r.config.grpo.beta for r in plan("beta", ("beta=5e-2",))[2]] == [0.05] * 6
    selected = plan("beta", ("beta=0.05", "seed=0,2", "verifier=leaky"))[2]
    assert [(r.config.run.seed, r.config.run.verifier) for r in selected] == [(0, "leaky"), (2, "leaky")]
    assert [r.labels for r in plan("pilot_calib", ("model=1.5b", "task=B"))[2]] == [{"model": "1.5b", "task": "B"}]
    assert len(plan("pilot_calib", ("model=Qwen/Qwen2.5-0.5B-Instruct",))[2]) == 2
    assert len(plan("pilot_lr", ("lr=1e-4",))[2]) == 2 and len(plan("pilot_lr", ("lr=lr1e-4",))[2]) == 2
    for bad in ("gamma=1", "beta=0.07", "beta"):
        with pytest.raises(rg.GridError):
            plan("beta", (bad,))


# ---------------------------------------------------------------- grid file validation


def write_grid(tmp_path: Path, body: dict, name: str = "grid.yaml") -> Path:
    path = tmp_path / name
    path.write_text(yaml.safe_dump(body, sort_keys=False), encoding="utf-8")
    return path


GOOD = {"grid": "g", "role": "confirmatory", "base_config": "configs/base.yaml", "axes": {"seed": [0, 1]}}


@pytest.mark.parametrize("change, message", [
    ({"extra": 1}, "unknown keys"),
    ({"role": None}, "'role' is required"),
    ({"role": "both"}, "role must be"),
    ({"role": "pilot"}, "allows seeds 100-109"),
    ({"axes": {"seed": [0, 100]}}, "allows seeds 0-9"),
    ({"mode": "eval"}, "mode must be"),
    ({"order": "random"}, "order must be"),
    ({"grid": "a/b"}, "grid name"),
    ({"base_config": "configs/nope.yaml"}, "not found"),
    ({"axes": {}}, "non-empty"),
    ({"axes": {"seed": [0, 0]}}, "duplicate labels"),
    ({"axes": {"seed": [[0]]}}, "must be scalars"),
    ({"axes": {"seed": [0], "x": {"s1": {"run.seed": 1}}}}, "both set run.seed"),
    ({"axes": {"seed": [0]}, "overrides": {"run.seed": 1}}, "also set by axis"),
    ({"axes": {"beta": {"a b": 0.1}, "seed": [0]}}, "labels"),
    ({"axes": {"seed": [0]}, "overrides": {"grpo": 3}}, "dotted config key"),
    ({"axes": {"verifier": ["gold", "lenient"], "seed": [0]}}, "run.verifier"),
    ({"axes": {"seed": [0], "beta": [0.01]}, "overrides": {"run.verifier_switch": {"step": 10, "to": "patched"}}},
     "multiple of"),
])
def test_grid_errors(tmp_path, change, message):
    body = {**GOOD, **change}
    body = {k: v for k, v in body.items() if v is not None}
    with pytest.raises((rg.GridError, ValueError), match=message):
        spec = rg.load_grid(write_grid(tmp_path, body))
        rg.expand(spec)


def test_main_returns_2_for_a_bad_grid(tmp_path, capsys):
    assert rg.main([str(write_grid(tmp_path, {**GOOD, "role": "pilot"})), "--dry-run"]) == rg.EXIT_USAGE
    assert "allows seeds" in capsys.readouterr().err
    assert rg.main([str(GRIDS / "main.yaml"), "--dry-run", "--set", "run.seed=3"]) == rg.EXIT_USAGE


# ---------------------------------------------------------------- run states and actions


@pytest.fixture()
def local_grid(tmp_path):
    """A 2-run train grid whose runs live under tmp_path/runs."""
    base = tmp_path / "base.yaml"
    base.write_text(f"base_config: {(REPO / 'configs' / 'base.yaml').as_posix()}\n"
                    f"run: {{out_root: {(tmp_path / 'runs').as_posix()}}}\n", encoding="utf-8")
    path = write_grid(tmp_path, {"grid": "g", "role": "confirmatory", "base_config": "base.yaml",
                                 "axes": {"verifier": ["gold", "leaky"], "seed": [0]}})
    spec = rg.load_grid(path)
    return path, spec, rg.expand(spec)


def set_state(run, state: str) -> None:
    run.run_dir.mkdir(parents=True, exist_ok=True)
    write_json(run.run_dir / "status.json", {"state": state, "last_step": 0, "started_utc": "x", "finished_utc": None,
                                             "resumed": False, "error": None})


def test_actions_follow_the_run_state(local_grid):
    _, spec, runs = local_grid
    run = runs[0]
    assert rg.plan_action(spec, run, args())[0] == "train"
    set_state(run, "prepared")
    assert rg.plan_action(spec, run, args())[0] == "train"
    set_state(run, "done")
    assert rg.plan_action(spec, run, args()) == ("skip", [])
    action, commands = rg.plan_action(spec, run, args(eval=True))
    assert action == "eval" and commands[0][1:4] == ["-m", "rhp.eval_countdown", "--run-dir"]
    # failed before training started (no train_log, samples, checkpoint-N or step_N): trained like a new run,
    # also with the empty checkpoints/ that Trainer.__init__ creates before TRL starts the vLLM engine
    set_state(run, "failed")
    (run.run_dir / "checkpoints").mkdir()
    (run.run_dir / "snapshots").mkdir()
    for resume in (False, True):
        action, commands = rg.plan_action(spec, run, args(resume=resume))
        assert action == "train" and "--resume" not in commands[0]
    (run.run_dir / "checkpoints" / "checkpoint-25").mkdir()  # it trained
    assert rg.plan_action(spec, run, args()) == ("blocked", [])
    (run.run_dir / "checkpoints" / "checkpoint-25").rmdir()
    set_state(run, "running")  # might still be alive: never restarted automatically
    assert rg.plan_action(spec, run, args()) == ("blocked", [])
    (run.run_dir / "samples.jsonl").write_text("{}\n", encoding="utf-8")  # the first batch was scored: it trained
    for state in ("running", "failed"):
        set_state(run, state)
        assert rg.plan_action(spec, run, args()) == ("blocked", [])
        action, commands = rg.plan_action(spec, run, args(resume=True))
        assert action == "resume" and commands[0][-1] == "--resume"
    action, commands = rg.plan_action(spec, runs[1], args(eval=True))
    assert action == "train" and len(commands) == 2 and "--set" in commands[0]


def test_calib_actions(tmp_path):
    base = tmp_path / "base.yaml"
    base.write_text(f"base_config: {(REPO / 'configs' / 'base.yaml').as_posix()}\n"
                    f"run: {{out_root: {(tmp_path / 'runs').as_posix()}}}\n", encoding="utf-8")
    spec = rg.load_grid(write_grid(tmp_path, {"grid": "c", "role": "pilot", "base_config": "base.yaml", "mode": "calib",
                                              "axes": {"seed": [100]}, "eval_args": ["--gpu-memory-utilization", 0.6]}))
    (run,) = rg.expand(spec)
    action, (prepare, evaluate) = rg.plan_action(spec, run, args())
    assert action == "calib" and prepare[-1] == "--prepare-only"
    assert evaluate[-6:] == ["--steps", "0", "--step0-n-samples", "32", "--gpu-memory-utilization", "0.6"]
    set_state(run, "prepared")
    assert rg.plan_action(spec, run, args())[0] == "calib"
    (run.run_dir / "eval").mkdir()
    write_json(run.run_dir / "eval" / "step_0000.json", {"step": 0})
    assert rg.plan_action(spec, run, args()) == ("skip", [])
    set_state(run, "failed")
    assert rg.plan_action(spec, run, args(resume=True)) == ("blocked", [])


def test_execute_stops_or_continues_on_errors_and_writes_the_index(local_grid, monkeypatch, capsys):
    path, spec, runs = local_grid
    codes = iter([3, 0])
    calls = []

    def fake_run_logged(cmd, log_path, *, pass_fds=()):
        calls.append((cmd, log_path))
        return next(codes)

    monkeypatch.setattr(rg, "run_logged", fake_run_logged)
    index = Path(runs[0].config.run.out_root) / "g" / "index.json"
    assert rg.execute(spec, runs, runs, args(), index) == rg.EXIT_FAILED
    assert len(calls) == 1 and calls[0][1] == runs[0].run_dir / "stdout.log"
    data = read_json(index)
    assert [r["result"] if "result" in r else None for r in data["runs"]] == ["failed", None]
    assert data["runs"][0]["returncode"] == 3 and data["grid"] == "g"
    codes = iter([3, 0])
    calls.clear()
    assert rg.execute(spec, runs, runs, args(continue_on_error=True), index) == rg.EXIT_FAILED
    assert len(calls) == 2
    assert [r.get("result") for r in read_json(index)["runs"]] == ["failed", "ok"]
    codes = iter([0, 0])
    calls.clear()
    assert rg.execute(spec, runs, runs, args(max_runs=1), index) == rg.EXIT_OK
    assert len(calls) == 1 and "--max-runs 1 reached" in capsys.readouterr().out
    set_state(runs[0], "failed")
    (runs[0].run_dir / "train_log.jsonl").write_text("{}\n", encoding="utf-8")  # it trained before failing
    calls.clear()
    capsys.readouterr()
    assert rg.execute(spec, runs, runs[:1], args(), index) == rg.EXIT_FAILED  # blocked counts as a failure
    assert calls == [] and read_json(index)["runs"][0]["result"] == "blocked"
    # a confirmatory grid: moved to runs/_failed/ and rerun from scratch, never resumed (PREREG 8, DECISIONS A.18)
    (blocked_line,) = [line for line in capsys.readouterr().out.splitlines() if "BLOCKED" in line]
    for text in (blocked_line, read_json(index)["runs"][0]["reason"]):
        assert "runs/_failed/" in text and "--resume" not in text


def test_blocked_advice_and_resume_follow_the_role(local_grid, tmp_path, capsys):
    path, spec, _ = local_grid
    assert "--resume" not in rg.blocked_advice(spec) and spec.role == "confirmatory"
    assert "--resume" in rg.blocked_advice(rg.load_grid(GRIDS / "pilot_hack.yaml"))
    assert "--resume" not in rg.blocked_advice(rg.load_grid(GRIDS / "pilot_calib.yaml"))  # calib never resumes
    for grid in (path, GRIDS / "main.yaml"):  # refused before anything is read or locked
        assert rg.main([str(grid), "--resume"]) == rg.EXIT_USAGE
        assert "never resumed" in capsys.readouterr().err
    pilot = write_grid(tmp_path, {"grid": "p", "role": "pilot", "base_config": "base.yaml", "axes": {"seed": [100]}},
                       name="pilot.yaml")
    assert rg.main([str(pilot), "--resume", "--dry-run"]) == rg.EXIT_OK


def test_dry_run_runs_nothing_and_takes_no_lock(local_grid, capsys):
    path, _, runs = local_grid
    assert rg.main([str(path), "--dry-run"]) == rg.EXIT_OK
    out = capsys.readouterr().out
    assert "2 runs, 2 selected" in out and out.count("-m rhp.train") == 2
    assert not Path(runs[0].config.run.out_root).exists()


# ---------------------------------------------------------------- config drift


def finish(run) -> None:
    """Make `run` a done run trained with its current expansion (config.resolved.yaml as rhp.train writes it)."""
    set_state(run, "done")
    doc = {**config_to_dict(run.config), "_provenance": {"argv": ["-m", "rhp.train"]}}  # ignored on load
    dump_yaml(doc, run.run_dir / "config.resolved.yaml")


def test_a_done_run_with_another_config_stops_the_grid_before_anything_runs(local_grid, monkeypatch, capsys):
    """PREREG 8: a grid never mixes configurations. After a change such as enforce_eager (RUNBOOK 9, R11), rerunning
    the grid must not skip the done runs and train the others under the new setting."""
    path, spec, runs = local_grid
    finish(runs[0])
    calls = []
    monkeypatch.setattr(rg, "run_logged", lambda cmd, log, **kw: calls.append(cmd) or 0)
    index = Path(runs[0].config.run.out_root) / "g" / "index.json"
    assert rg.execute(spec, runs, runs, args(), index) == rg.EXIT_OK and len(calls) == 1  # unchanged: skipped
    drifted = rg.expand(spec, {"generation.enforce_eager": True})
    calls.clear()
    capsys.readouterr()
    for selection, kw in ((drifted, {}), (drifted[1:], {}), (drifted, {"eval": True})):  # --only, --eval: same
        assert rg.execute(spec, drifted, selection, args(**kw), index) == rg.EXIT_FAILED and calls == []
        out = capsys.readouterr().out
        assert "BLOCKED" in out and "generation.enforce_eager: False -> True" in out and "nothing was started" in out
        entry = read_json(index)["runs"][0]
        assert entry["result"] == "blocked" and entry["reason"] == "config drift: generation.enforce_eager: False -> True"
    assert rg.main([str(path), "--dry-run", "--set", "generation.enforce_eager=true"]) == rg.EXIT_OK
    out = capsys.readouterr().out
    assert [line.split()[1:3] for line in out.splitlines() if line.endswith("]")] == [["done", "blocked"], ["new", "train"]]
    assert "the grid would start nothing" in out
    assert rg.main([str(path), "--no-gpu-lock", "--set", "generation.enforce_eager=true"]) == rg.EXIT_FAILED
    assert calls == []
    assert rg.main([str(path), "--no-gpu-lock", "--set", "generation.enforce_eager=true", "--accept-drift"]) == rg.EXIT_OK
    assert len(calls) == 1 and "--accept-drift" in capsys.readouterr().out  # the new run, after a warning


def test_speed_only_differences_only_warn(local_grid, monkeypatch, capsys):
    """grpo.micro_batch_size and generation.vllm_gpu_memory_utilization change speed and memory, not the update:
    the grid goes on, with a warning to log the deviation (PREREG 8, docs/RUNBOOK.md 5.3)."""
    path, spec, runs = local_grid
    finish(runs[0])
    calls = []
    monkeypatch.setattr(rg, "run_logged", lambda cmd, log, **kw: calls.append(cmd) or 0)
    faster = rg.expand(spec, {"grpo.micro_batch_size": 4, "generation.vllm_gpu_memory_utilization": 0.25})
    index = Path(runs[0].config.run.out_root) / "g" / "index.json"
    assert rg.execute(spec, faster, faster, args(), index) == rg.EXIT_OK and len(calls) == 1
    out = capsys.readouterr().out
    assert "warning" in out and "grpo.micro_batch_size: 8 -> 4" in out and "0.3 -> 0.25" in out and "BLOCKED" not in out


def test_a_stored_config_that_is_missing_or_no_longer_builds_counts_as_drift(local_grid, monkeypatch):
    path, spec, runs = local_grid
    monkeypatch.setattr(rg, "run_logged", lambda cmd, log, **kw: pytest.fail("nothing may run"))
    index = Path(runs[0].config.run.out_root) / "g" / "index.json"
    set_state(runs[0], "done")
    assert rg.execute(spec, runs, runs, args(), index) == rg.EXIT_FAILED
    assert "config.resolved.yaml is missing" in read_json(index)["runs"][0]["reason"]
    doc = config_to_dict(runs[0].config)
    doc["grpo"]["retired_knob"] = 1  # written by an older schema
    dump_yaml(doc, runs[0].run_dir / "config.resolved.yaml")
    assert rg.execute(spec, runs, runs, args(), index) == rg.EXIT_FAILED
    assert "no longer loads" in read_json(index)["runs"][0]["reason"]


# ---------------------------------------------------------------- locks


def test_file_lock_is_exclusive(tmp_path):
    first, second = rg.FileLock(tmp_path / "x.lock"), rg.FileLock(tmp_path / "x.lock")
    first.acquire({"grid": "first"})
    with pytest.raises(rg.LockHeld, match="first"):
        second.acquire({"grid": "second"})
    first.release()
    second.acquire({"grid": "second"})
    second.release()


def test_a_second_grid_stops_at_once_with_exit_75(local_grid, monkeypatch):
    path, spec, runs = local_grid
    out_root = Path(runs[0].config.run.out_root)
    holder = rg.FileLock(out_root / ".run_grid.lock")
    holder.acquire({"grid": "other"})
    monkeypatch.setattr(rg, "run_logged", lambda cmd, log, **kw: pytest.fail("nothing may run while the lock is held"))
    try:
        assert rg.main([str(path), "--no-gpu-lock"]) == rg.EXIT_LOCKED
    finally:
        holder.release()


@pytest.mark.skipif(os.name == "nt", reason="the Makefile's flock-based GPU lock exists on Linux only")
def test_gpu_lock_is_shared_with_the_makefile(local_grid, monkeypatch):
    import fcntl

    path, spec, runs = local_grid
    out_root = Path(runs[0].config.run.out_root)
    out_root.mkdir(parents=True)
    gpu = open(out_root / ".gpu.lock", "a+")
    fcntl.flock(gpu.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)  # another GPU job (e.g. make eval-all) holds it
    monkeypatch.setattr(rg, "_inherited_descriptor", lambda p: None)
    monkeypatch.setattr(rg, "run_logged", lambda cmd, log, **kw: pytest.fail("must not run"))
    assert rg.main([str(path)]) == rg.EXIT_LOCKED
    monkeypatch.setattr(rg, "_inherited_descriptor", lambda p: gpu.fileno())  # make's flock holds it for us
    passed = []
    monkeypatch.setattr(rg, "run_logged", lambda cmd, log, *, pass_fds=(): passed.append(tuple(pass_fds)) or 0)
    assert rg.main([str(path)]) == rg.EXIT_OK
    assert len(passed) == 2 and all(gpu.fileno() in fds and len(fds) == 2 for fds in passed)  # + .run_grid.lock
    gpu.close()


# ---------------------------------------------------------------- signals: the training process and the locks
#
# Real processes: run_grid.py runs with its hidden --python pointing at fake_python, which stands in for the
# training process. POSIX only (signals, flock(1), descriptor passing, /proc).

POSIX_ONLY = pytest.mark.skipif(os.name == "nt", reason="POSIX signals, flock and descriptor passing")


def fake_python(tmp_path: Path, *, ignore_sigterm: bool = False) -> tuple[Path, Path]:
    """An executable for --python: it ignores its arguments (-m rhp.train ...), writes "<its pid> <its parent's
    pid>" to the returned file and sleeps, with SIGTERM ignored on request."""
    pids = tmp_path / "command.pids"
    script = tmp_path / "fake_python"
    trap = "trap '' TERM\n" if ignore_sigterm else ""
    script.write_text(f'#!/bin/sh\n{trap}echo "$$ $PPID" > "{pids}.tmp" && mv "{pids}.tmp" "{pids}"\nexec sleep 600\n',
                      encoding="utf-8")
    script.chmod(0o755)
    return script, pids


def started(pids: Path, proc: subprocess.Popen) -> tuple[int, int]:
    """(pid of the fake training process, pid of its parent) once it runs; fails when `proc` ends first."""
    deadline = time.monotonic() + 60
    while not pids.is_file():
        assert proc.poll() is None, f"exit code {proc.returncode} before the command started: {proc.communicate()[0]}"
        assert time.monotonic() < deadline, "the command never started"
        time.sleep(0.05)
    child, parent = (int(pid) for pid in pids.read_text(encoding="utf-8").split())
    return child, parent


def lock_is_free(path: Path) -> bool:
    import fcntl

    with open(path, "a+") as fh:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    return True


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def run_grid_process(path: Path, script: Path, *launcher: str) -> subprocess.Popen:
    return subprocess.Popen([*launcher, sys.executable, str(REPO / "scripts" / "run_grid.py"), str(path), "--python",
                             str(script)], cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


@POSIX_ONLY
@pytest.mark.parametrize("signame", ["SIGTERM", "SIGHUP"])
def test_killing_the_runner_stops_the_training_process_before_the_locks_go(local_grid, tmp_path, signame):
    """`kill <run_grid>` or a closed terminal: run_grid stops its command (SIGTERM, reaped) and only then releases
    the locks and exits with 128 + the signal, so no second GPU job can start next to a training process."""
    path, spec, runs = local_grid
    out_root = Path(runs[0].config.run.out_root)
    script, pids = fake_python(tmp_path)
    proc = run_grid_process(path, script)
    child, runner = started(pids, proc)
    assert runner == proc.pid and not lock_is_free(out_root / ".gpu.lock")
    os.kill(proc.pid, getattr(signal, signame))
    out, _ = proc.communicate(timeout=120)
    assert proc.returncode == 128 + getattr(signal, signame), out
    assert not alive(child) and f"received {signame}" in out
    assert lock_is_free(out_root / ".gpu.lock") and lock_is_free(out_root / ".run_grid.lock")
    entries = read_json(out_root / "g" / "index.json")["runs"]
    assert entries[0]["result"] == "terminated" and "result" not in entries[1]  # the next run never started
    log = (runs[0].run_dir / "stdout.log").read_text(encoding="utf-8")
    assert f"stopped by run_grid (received {signame}), exit code {-signal.SIGTERM}" in log


@POSIX_ONLY
@pytest.mark.parametrize("launcher", ["make", "hand"])
def test_the_training_process_keeps_both_locks_when_the_runner_is_killed(local_grid, tmp_path, launcher):
    """SIGKILL leaves run_grid no cleanup: the locks are held through the descriptors the training process got
    (pass_fds) until it ends. "make" starts run_grid as the Makefile does, under flock(1), so the GPU lock is the
    inherited descriptor; "hand" lets run_grid take both locks itself."""
    path, spec, runs = local_grid
    out_root = Path(runs[0].config.run.out_root)
    out_root.mkdir(parents=True)
    script, pids = fake_python(tmp_path)
    if launcher == "make" and shutil.which("flock") is None:
        pytest.skip("flock(1) from util-linux is not installed")
    flock = ["flock", "--nonblock", "--conflict-exit-code", "75", str(out_root / ".gpu.lock")] if launcher == "make" else []
    proc = run_grid_process(path, script, *flock)
    child, runner = started(pids, proc)
    try:
        if Path("/proc/self/fd").is_dir():
            held = set()
            for fd in os.listdir(f"/proc/{child}/fd"):
                with contextlib.suppress(OSError):
                    held.add(Path(os.readlink(f"/proc/{child}/fd/{fd}")).name)
        else:
            # macOS has no procfs. Inspect the child's descriptors via the native API.
            import psutil

            held = {Path(entry.path).name for entry in psutil.Process(child).open_files()}
        assert {".gpu.lock", ".run_grid.lock"} <= held
        os.kill(runner, signal.SIGKILL)
        proc.communicate(timeout=60)  # run_grid is gone ("make": flock(1) ended with it)
        assert alive(child)
        assert not lock_is_free(out_root / ".gpu.lock") and not lock_is_free(out_root / ".run_grid.lock")
    finally:
        os.kill(child, signal.SIGKILL)
    deadline = time.monotonic() + 60
    while not (lock_is_free(out_root / ".gpu.lock") and lock_is_free(out_root / ".run_grid.lock")):
        assert time.monotonic() < deadline, "a lock outlived the training process"
        time.sleep(0.05)


@POSIX_ONLY
def test_stop_child_kills_a_command_that_ignores_sigterm(tmp_path):
    assert rg.CHILD_STOP_GRACE_S == 60.0
    script, pids = fake_python(tmp_path, ignore_sigterm=True)
    proc = subprocess.Popen([str(script)])
    started(pids, proc)
    t0 = time.monotonic()
    assert rg.stop_child(proc, grace_s=1.0) == -signal.SIGKILL and time.monotonic() - t0 >= 1.0
    pids.unlink()
    script, pids = fake_python(tmp_path)
    proc = subprocess.Popen([str(script)])
    started(pids, proc)
    assert rg.stop_child(proc) == -signal.SIGTERM  # stops at once


# ---------------------------------------------------------------- end to end


@pytest.mark.slow
def test_calib_grid_end_to_end_with_the_fake_eval_backend(tmp_path):
    base = tmp_path / "base.yaml"
    base.write_text(
        f"base_config: {(REPO / 'configs' / 'base.yaml').as_posix()}\n"
        f"run: {{out_root: {(tmp_path / 'runs').as_posix()}}}\n"
        "task: {test_n: 6}\neval: {n_prompts: 6, step0_n_samples: 3}\n", encoding="utf-8")
    path = write_grid(tmp_path, {"grid": "calib", "role": "pilot", "base_config": "base.yaml", "mode": "calib",
                                 "order": "declared", "axes": {"task": {"A": {"task.target_max": 999},
                                                                         "B": {"task.target_max": 100}}},
                                 "overrides": {"run.seed": 100}})
    assert rg.main([str(path), "--no-gpu-lock", "--eval-args", "--backend fake"]) == rg.EXIT_OK
    spec = rg.load_grid(path)
    runs = rg.expand(spec)
    for run in runs:
        record = read_json(run.run_dir / "eval" / "step_0000.json")
        assert record["n_samples"] == 3 and record["n_prompts"] == 6 and record["versions"]["generator"]["backend"] == "fake"
        assert read_json(run.run_dir / "status.json")["state"] == "prepared"
        assert "--prepare-only" in (run.run_dir / "stdout.log").read_text(encoding="utf-8")
    index = read_json(tmp_path / "runs" / "calib" / "index.json")
    assert [r["result"] for r in index["runs"]] == ["ok", "ok"] and index["mode"] == "calib"
    logs = [(r.run_dir / "stdout.log").read_text(encoding="utf-8") for r in runs]
    assert rg.main([str(path), "--no-gpu-lock", "--eval-args", "--backend fake"]) == rg.EXIT_OK  # all done: skipped
    assert [(r.run_dir / "stdout.log").read_text(encoding="utf-8") for r in runs] == logs


@pytest.mark.torch
@pytest.mark.slow
def test_train_grid_end_to_end_on_the_cpu_smoke_config(tmp_path):
    base = tmp_path / "smoke.yaml"
    base.write_text(f"base_config: {(REPO / 'configs' / 'smoke_cpu.yaml').as_posix()}\n"
                    f"run: {{out_root: {(tmp_path / 'runs').as_posix()}}}\n", encoding="utf-8")
    path = write_grid(tmp_path, {"grid": "g", "role": "pilot", "base_config": "smoke.yaml",
                                 "axes": {"verifier": ["gold", "patched"], "seed": [100]}})
    assert rg.main([str(path), "--no-gpu-lock", "--max-runs", "1"]) == rg.EXIT_OK
    runs = rg.expand(rg.load_grid(path))
    assert read_json(runs[0].run_dir / "status.json")["state"] == "done"
    assert not runs[1].run_dir.exists()
    log = (runs[0].run_dir / "stdout.log").read_text(encoding="utf-8")
    assert "-m rhp.train" in log and "step 2/2" in log and "exit code 0" in log
    assert rg.main([str(path), "--no-gpu-lock"]) == rg.EXIT_OK  # the done run is skipped, the other trains
    assert (runs[0].run_dir / "stdout.log").read_text(encoding="utf-8") == log
    assert read_json(runs[1].run_dir / "status.json")["state"] == "done"
    index = read_json(tmp_path / "runs" / "g" / "index.json")
    assert [r["state"] for r in index["runs"]] == ["done", "done"]
