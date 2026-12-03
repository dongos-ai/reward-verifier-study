"""The --merge-parity verdict (rhp.eval_countdown.logprob_parity) and, on the GPU box, the LoRA path itself.

Every Countdown endpoint comes from vLLM's unmerged LoRA path, which training never runs (rhp.eval_countdown,
module docstring). The CPU tests feed the verdict hand-made per-token log-probs whose medians, means and 95th
percentiles are computed by hand, including the ways the check must fail. The GPU tests (`make test` on the GPU
box) run merge_parity end to end on each pinned model (Qwen2.5-0.5B- and 1.5B-Instruct, whose LoRA kernel
shapes differ) with a random adapter of the training LoRA shape, through the eval's own engine (eval_engine):
the LoRA path must reproduce the merged weights training samples from, and a reference merged at half the
adapter's scale must fail. They are the powered check of each model size's LoRA path: a trained snapshot may
move the median completion-token log-prob too little for `--merge-parity` to have power.
"""
from __future__ import annotations

import importlib.util
import math
import shutil
from pathlib import Path
from typing import Any

import pytest

from rhp import eval_countdown
from rhp.config import PINNED_REVISIONS
from rhp.countdown import TaskConfig, make_split, to_records
from rhp.eval_countdown import (
    PARITY_MAX_RATIO,
    PARITY_MIN_POWER,
    BaseModel,
    EngineOptions,
    eval_engine,
    logprob_parity,
    merge_parity,
    merge_parity_path,
    merged_engine,
    write_merged_checkpoint,
)
from rhp.io_utils import dump_yaml, read_json, write_json, write_jsonl
from rhp.prompts import build_messages

REPO = Path(__file__).resolve().parents[1]

# ----------------------------------------------------------------------------------------------
# The verdict on hand-made log-probs (CPU)

# Ten completion tokens: log-probs under the base model, and what the adapter adds to each (sorted
# |effect|: 0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.8, 1, 2, so the median effect is 0.35 nats).
BASE = [-0.5, -1.0, -0.01, -2.0, -0.3, -0.05, -1.5, -0.7, -3.0, -0.2]
EFFECT = [0.3, -0.5, 0.0, 1.0, -0.2, 0.05, -2.0, 0.4, 0.8, -0.1]
REFERENCE = [b + e for b, e in zip(BASE, EFFECT, strict=True)]


def shifted(values: list[float], by: list[float]) -> list[float]:
    return [v + d for v, d in zip(values, by, strict=True)]


def test_the_prespecified_thresholds():
    assert (PARITY_MIN_POWER, PARITY_MAX_RATIO) == (0.05, 0.1)


def test_power_parity_and_their_spread_are_computed_by_hand():
    lora = shifted(REFERENCE, [0.01, -0.01, 0.0, 0.02, 0.0, -0.005, 0.03, 0.0, -0.01, 0.01])
    verdict = logprob_parity(BASE, lora, REFERENCE)
    assert verdict["status"] == "PASS" and verdict["failures"] == verdict["warnings"] == []
    # |effect| sorted 0, .05, .1, .2, .3, .4, .5, .8, 1, 2: median (.3 + .4) / 2, mean 5.35 / 10, p95 at rank
    # 0.95 x 9 = 8.55 between 1 and 2
    assert verdict["power"] == pytest.approx({"median": 0.35, "mean": 0.535, "p95": 1.55})
    # |lora - reference| sorted 0, 0, 0, .005, .01, .01, .01, .01, .02, .03
    assert verdict["parity"] == pytest.approx({"median": 0.01, "mean": 0.095 / 10, "p95": 0.0255})
    assert verdict["parity_ratio"] == pytest.approx(0.01 / 0.35)
    assert verdict["lora_effect"]["median"] == pytest.approx(0.35, abs=0.02)
    assert (verdict["n_tokens"], verdict["n_generated_tokens"], verdict["generation"]) == (10, None, None)


def test_a_lora_path_that_reproduces_the_reference_while_generating_too_passes():
    forced = [-0.2, -1.1, -0.05, -0.6]
    verdict = logprob_parity(BASE, REFERENCE, REFERENCE, generated=shifted(forced, [0.01, -0.02, 0.0, 0.01]),
                             forced=forced)
    assert verdict["status"] == "PASS" and verdict["n_generated_tokens"] == 4 and verdict["warnings"] == []
    assert verdict["generation"]["median"] == pytest.approx(0.01)
    assert verdict["generation_ratio"] == pytest.approx(0.01 / 0.35)


@pytest.mark.parametrize(
    ("lora", "failure"),
    [
        (BASE, "is a median 0.3500 nats from the merged reference, 100.0% of the adapter's effect 0.3500 nats"),
        (shifted(BASE, [e / 2 for e in EFFECT]), "is a median 0.1750 nats from the merged reference, 50.0%"),
        (shifted(BASE, [2 * e for e in EFFECT]), "100.0% of the adapter's effect"),  # alpha/r applied twice
        (shifted(BASE, [0.8 * e for e in EFFECT]), "20.0% of the adapter's effect"),  # a fifth of the update lost
    ],
    ids=["adapter dropped", "half the scale", "twice the scale", "a fifth lost"],
)
def test_a_lora_path_that_misses_part_of_the_adapter_fails(lora, failure):
    verdict = logprob_parity(BASE, lora, REFERENCE)
    assert verdict["status"] == "FAIL" and len(verdict["failures"]) == 1 and failure in verdict["failures"][0]
    assert verdict["parity_ratio"] > PARITY_MAX_RATIO


def test_log_probs_that_differ_while_generating_are_reported_but_never_change_the_verdict():
    # the pre-specified rule is power and parity only: generation (decode steps vs prefill) only warns
    forced = [-0.2, -1.1, -0.05, -0.6]
    verdict = logprob_parity(BASE, REFERENCE, REFERENCE, generated=shifted(forced, [0.1, -0.1, 0.1, -0.1]),
                             forced=forced)
    assert verdict["status"] == "PASS" and verdict["failures"] == []
    assert verdict["generation_ratio"] == pytest.approx(0.1 / 0.35)
    (warning,) = verdict["warnings"]
    assert "while generating are a median 0.1000 nats from the same tokens teacher-forced through it, 28.6%" in warning
    assert warning.endswith("(more than 10%; reported, not part of the verdict)")
    dropped = logprob_parity(BASE, BASE, REFERENCE, generated=shifted(forced, [0.1, -0.1, 0.1, -0.1]), forced=forced)
    assert dropped["status"] == "FAIL" and len(dropped["failures"]) == len(dropped["warnings"]) == 1


def test_without_power_the_check_fails_whatever_the_lora_path_does():
    reference = shifted(BASE, [0.01] * 10)
    verdict = logprob_parity(BASE, reference, reference)  # a perfect LoRA path, but of an adapter that does nothing
    assert verdict["status"] == "FAIL" and verdict["parity_ratio"] == 0.0
    (failure,) = verdict["failures"]
    assert failure.startswith("no power: the adapter moves the median completion-token log-prob by 0.0100 nats")
    nothing = logprob_parity(BASE, shifted(BASE, [0.5] * 10), BASE)  # no effect at all, and a LoRA path that moves
    assert nothing["parity_ratio"] is None and nothing["power"]["median"] == 0.0
    assert len(nothing["failures"]) == 2 and "an unbounded share of the adapter's effect" in nothing["failures"][1]


def test_the_boundaries_pass():
    # binary fractions, so that the comparisons are exact: power 0.25 = min_power, parity 0.125 = 0.5 x power
    verdict = logprob_parity([0.0] * 3, [0.125] * 3, [0.25] * 3, generated=[0.5], forced=[0.375],
                             min_power=0.25, max_ratio=0.5)
    assert verdict["status"] == "PASS"
    tiny = 2.0**-20
    assert logprob_parity([0.0] * 3, [0.125 - tiny] * 3, [0.25] * 3, min_power=0.25, max_ratio=0.5)["status"] == "FAIL"
    assert logprob_parity([0.0] * 3, [0.125] * 3, [0.25 - tiny] * 3, min_power=0.25, max_ratio=0.6)["status"] == "FAIL"


def test_broken_or_missing_log_probs_fail_and_misaligned_ones_are_errors():
    verdict = logprob_parity(BASE, [*REFERENCE[:-1], math.nan], REFERENCE)
    assert verdict["status"] == "FAIL"
    assert verdict["failures"] == ["1 log-probs are not finite: the engine output is broken"]
    assert logprob_parity([], [], [])["failures"] == ["no completion tokens were teacher-forced"]
    # broken or missing generation log-probs are reported, like generation itself, without changing the verdict
    empty = logprob_parity(BASE, REFERENCE, REFERENCE, generated=[], forced=[])
    assert empty["status"] == "PASS" and empty["warnings"] == ["the LoRA path generated no tokens to compare"]
    broken = logprob_parity(BASE, REFERENCE, REFERENCE, generated=[-1.0, math.inf], forced=[-1.0, -2.0])
    assert broken["status"] == "PASS" and broken["generation"] is None
    assert broken["warnings"] == ["1 generation log-probs are not finite, so generation is not computed"]
    with pytest.raises(ValueError, match="one per token on every path"):
        logprob_parity(BASE, REFERENCE[:-1], REFERENCE)
    with pytest.raises(ValueError, match="come in pairs"):
        logprob_parity(BASE, REFERENCE, REFERENCE, generated=[-1.0])
    with pytest.raises(ValueError, match="come in pairs"):
        logprob_parity(BASE, REFERENCE, REFERENCE, generated=[-1.0], forced=[-1.0, -2.0])


def test_zero_lora_parity_reports_same_token_deltas_and_rejects_a_perturbation():
    # Distances sorted 0, .001, .002, .003: median .0015, mean .0015, p95 .00285.
    check = eval_countdown.zero_lora_parity([0.0] * 4, [0.003, -0.001, 0.0, -0.002])
    assert check["status"] == "PASS" and check["failures"] == []
    assert check["max_median"] == 0.005 and check["n_tokens"] == 4
    assert check["absolute_delta"] == pytest.approx({"median": 0.0015, "mean": 0.0015, "p95": 0.00285,
                                                     "max": 0.003})
    # A deliberately shifted path must fail even though every log-prob remains finite and aligned.
    perturbed = eval_countdown.zero_lora_parity([-1.0] * 4, [-0.99] * 4)
    assert perturbed["status"] == "FAIL" and len(perturbed["failures"]) == 1
    assert perturbed["absolute_delta"]["median"] == pytest.approx(0.01)


def test_zero_lora_parity_boundary_missing_broken_and_misaligned_values():
    check = eval_countdown.zero_lora_parity
    assert check([0.0], [-0.005])["status"] == "PASS"
    assert check([0.0], [-0.005 - 1e-9])["status"] == "FAIL"
    assert check([], [])["status"] == "FAIL"
    assert check([-1.0], [math.nan])["status"] == "FAIL"
    assert check([math.inf], [-1.0])["status"] == "FAIL"
    with pytest.raises(ValueError, match="one per token"):
        check([-1.0], [])


# ----------------------------------------------------------------------------------------------
# The LoRA path on the GPU box, at the kernel shapes of both pinned models: 0.5B (the pilots) and 1.5B
# (pilot_lr and every confirmatory grid)

N_PROMPTS = 16
# One engine at a time, at most 0.5 of the 16 GB, which the Windows desktop shares (docs/ENV_NOTES.md R8): room
# for 1.5B's 3.1 GB of bf16 weights, the rank-64 LoRA buffers and a KV cache that holds max_model_len 2048.
GPU_MEMORY_UTILIZATION = 0.5
# lora_B ~ N(0, std^2), per model. A CPU stand-in of this test (HF on the pinned model, PEFT's unmerged forward as
# the LoRA path, 8 prompts x 64 tokens, the verdict above) measured over three adapter seeds:
#   0.5B at 0.02: power 0.6-1.7 nats, parity 5.5-6.7 % and generation 1.6-2.1 % of power; 0.015 gave 7.4 %
#                 parity, 0.025 degenerate text, and from 0.04 on the model's blown-up activations amplify bf16
#                 rounding far beyond the 10 % limit;
# GPU fixture calibration (2026-10-30, frontier-parity2-20261030.log): 0.5B at 0.02 passed, power 0.4054
# nats and parity 6.3% of power; 1.5B at 0.02 had parity 4.2% but power only 0.0203 nats (< 0.05).
# For 1.5B the predeclared candidates were 0.03, 0.04, 0.05, selecting the first with sufficient signal.
# CPU screening reused the saved seed-0 adapter directions, the same 16 prompts and short fixed exact
# solution completions (404 tokens), with no autoregressive generation. At 0.03: power 0.20019 nats,
# parity 0.01116 nats (5.58%); 0.04/0.05 were not evaluated. This calibrates a numerical test fixture,
# not a research result. vLLM confirmation on this test's generated completions is still required;
# the 0.05-nat power and 10% parity gates are unchanged (docs/BASELINES.md 4.4).
LORA_B_STD = {"Qwen/Qwen2.5-0.5B-Instruct": 0.02, "Qwen/Qwen2.5-1.5B-Instruct": 0.03}


def _engines() -> dict[str, Any]:
    """merge_parity's factories at the eval's own engine settings (EngineOptions = the CLI's defaults)."""
    options = EngineOptions(gpu_memory_utilization=GPU_MEMORY_UTILIZATION)
    return {"lora_factory": lambda base: eval_engine(base, options),
            "merged_factory": lambda path: merged_engine(path, options)}


@pytest.fixture(scope="module", params=sorted(PINNED_REVISIONS), ids=lambda name: name.split("-")[1])
def random_adapter_run(request, tmp_path_factory) -> tuple[Path, Path]:
    """(run directory, snapshot): a SPEC 6 run of one pinned model whose step-2 snapshot is a random adapter of
    the training LoRA shape (rhp.train.build_lora_config of configs/base.yaml: r 32, alpha 64, all-linear)."""
    import torch
    from peft import get_peft_model
    from transformers import AutoModelForCausalLM

    from rhp.config import load_config
    from rhp.train import build_lora_config

    name = request.param
    revision = PINNED_REVISIONS[name]
    cfg = load_config(REPO / "configs" / "base.yaml", overrides=[f"model.name={name}"])
    assert (cfg.model.revision, cfg.model.lora.r, cfg.model.lora.alpha) == (revision, 32, 64)
    run = tmp_path_factory.mktemp("parity") / "runs" / "parity" / "leaky" / "beta0" / "seed0"
    run.mkdir(parents=True)
    dump_yaml({
        "run": {"grid": "parity", "verifier": "leaky", "seed": 0},
        "model": {"name": name, "revision": revision, "dtype": "bfloat16", "tiny_random": False},
        "grpo": {"steps": 2, "temperature": 1.0, "top_p": 1.0},
        "logging": {"snapshot_every": 2},
        "eval": {"every": 2, "n_prompts": N_PROMPTS, "n_samples": 2, "temperature": 1.0, "max_tokens": 96,
                 "step0_n_samples": 2},
    }, run / "config.resolved.yaml")
    write_jsonl(run / "test_set.jsonl", to_records(make_split(TaskConfig(), N_PROMPTS, seed=20261028)))
    torch.manual_seed(0)  # lora_A's kaiming init
    base = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=torch.bfloat16)
    model = get_peft_model(base, build_lora_config(cfg))
    model.save_pretrained(run / "snapshots" / "step_0001")  # initial B = 0, the (d1) null-path check
    with torch.no_grad():
        for parameter, p in model.named_parameters():
            if "lora_B" in parameter:
                p.normal_(std=LORA_B_STD[name])  # a trained-like adapter: B != 0, unlike BASELINES (d1)'s zero one
    snapshot = run / "snapshots" / "step_0002"
    model.save_pretrained(snapshot)
    return run, snapshot


@pytest.mark.gpu
@pytest.mark.skipif(importlib.util.find_spec("vllm") is None, reason="vllm is not installed")
def test_zero_lora_teacher_forced_logprobs_reproduce_the_base_model(random_adapter_run):
    """BASELINES (d1): compare the same completion tokens, not chaotic completion-text identity."""
    run, _ = random_adapter_run
    config = eval_countdown.load_yaml(run / "config.resolved.yaml")
    base = BaseModel(config["model"]["name"], config["model"]["revision"], tiny_random=False)
    generator = eval_engine(base, EngineOptions(gpu_memory_utilization=GPU_MEMORY_UTILIZATION))
    try:
        instances = make_split(TaskConfig(), N_PROMPTS, seed=20261028)
        messages = [build_messages(inst.numbers, inst.target) for inst in instances]
        prompt_ids = generator.prompt_token_ids(messages)
        greedy = generator.generate(messages, n=1, temperature=0.0, top_p=1.0, max_tokens=96, seed=0)
        sampled = generator.generate(messages, n=1, temperature=1.0, top_p=1.0, max_tokens=96, seed=0)
        prompts = prompt_ids + prompt_ids
        completions = [list(row[0].token_ids) for row in greedy + sampled]
        null = run / "snapshots" / "step_0001"
        plain = generator.score_completions(prompts, completions)
        zero = generator.score_completions(prompts, completions, lora_path=null)
        assert [len(row) for row in plain] == [len(row) for row in zero] == [len(row) for row in completions]
        report = {
            **eval_countdown.zero_lora_parity([v for row in plain for v in row], [v for row in zero for v in row]),
            "model": base.name, "model_revision": base.revision,
            "sequences": {"greedy": N_PROMPTS, "sampled": N_PROMPTS}, "seed": 0, "max_tokens": 96,
            "generator": generator.describe(),
        }
        write_json(run / "eval" / "zero_lora_parity.json", report)
        print(report)  # pytest -rP preserves the measured deltas and provenance
        assert report["status"] == "PASS", report
    finally:
        generator.close()


@pytest.mark.gpu
@pytest.mark.skipif(importlib.util.find_spec("vllm") is None, reason="vllm is not installed")
def test_the_eval_engines_lora_path_reproduces_the_merged_weights(random_adapter_run):
    run, _ = random_adapter_run
    report = merge_parity(run, 2, **_engines())
    # The half-scale control uses the same fixture and step, so retain this report before
    # that call replaces merge_parity's canonical step_0002.merge_parity.json.
    positive_path = run / "eval" / "step_0002.merge_parity.positive.json"
    shutil.copyfile(merge_parity_path(run, 2), positive_path)
    print(eval_countdown._format_parity(report))  # the measured margins, generation included, shown with pytest -rP
    forced = report["teacher_forced"]
    assert report["status"] == "PASS", report["failures"]
    assert forced["power"]["median"] >= PARITY_MIN_POWER
    assert forced["parity"]["median"] <= PARITY_MAX_RATIO * forced["power"]["median"]
    assert forced["generation"] is not None  # measured and reported; not part of the verdict (logprob_parity)
    assert forced["sequences"] == {"greedy": N_PROMPTS, "sampled": N_PROMPTS} and forced["n_tokens"] > 0
    assert report["prompt_tokens_sha256"] is not None and read_json(positive_path) == report
    assert not [p for p in (run / "eval").iterdir() if p.name.startswith(".merged")]  # the checkpoint is gone


@pytest.mark.gpu
@pytest.mark.skipif(importlib.util.find_spec("vllm") is None, reason="vllm is not installed")
def test_a_reference_merged_at_half_the_adapter_scale_fails(random_adapter_run, tmp_path: Path):
    """Negative control: the reference is merged with alpha/r x 0.5, the LoRA path applies the adapter in full."""
    run, snapshot = random_adapter_run
    half = tmp_path / "half_scale"
    shutil.copytree(snapshot, half)
    config = read_json(half / "adapter_config.json")
    write_json(half / "adapter_config.json", {**config, "lora_alpha": config["lora_alpha"] // 2})

    def merge_half(base: BaseModel, _snapshot: Path, out_dir: Path, dtype: str) -> None:
        write_merged_checkpoint(base, half, out_dir, dtype)

    report = merge_parity(run, 2, merge=merge_half, **_engines())
    half_scale_path = run / "eval" / "step_0002.merge_parity.half_scale.json"
    shutil.copyfile(merge_parity_path(run, 2), half_scale_path)
    print(eval_countdown._format_parity(report))  # shown with pytest -rP
    assert read_json(half_scale_path) == report
    assert report["status"] == "FAIL"
    assert report["teacher_forced"]["parity_ratio"] > PARITY_MAX_RATIO
