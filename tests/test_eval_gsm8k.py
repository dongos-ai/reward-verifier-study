"""Tests for rhp.eval_gsm8k (CPU; lm-eval's own task code runs here, the engines only on the GPU box).

Offline tests build lm-eval's gsm8k task from its installed YAML over in-memory documents. Tests that
need the real GSM8K data use the repository's HF cache (docs: HF_HOME=<repo>/.cache/hf) and skip
cleanly when the data are neither cached nor downloadable.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import random
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
# The project keeps its HF cache in the repository (scripts/trl_cpu_smoke.py does the same); set it
# before datasets / huggingface_hub are imported, unless the caller chose another cache.
os.environ.setdefault("HF_HOME", str(REPO / ".cache" / "hf"))

pytest.importorskip("lm_eval")

import rhp.eval_gsm8k as eval_gsm8k  # noqa: E402
from rhp.eval_gsm8k import (  # noqa: E402
    EXPECTED_GEN_KWARGS,
    FILTERS,
    NOT_GATED,
    QWEN_MAX_TOKENS,
    QWEN_STOP,
    Gsm8kProtocolError,
    binomial_summary,
    compare_with_lm_eval,
    compare_with_reference,
    dataset_check,
    default_output,
    gate_checks,
    gsm8k_task_from_docs,
    lm_eval_decoding,
    load_gsm8k_task,
    main,
    mcnemar_exact_p,
    overall_result,
    paired_compare,
    qwen_extract_answer,
    qwen_gold,
    qwen_math_equal,
    qwen_messages,
    qwen_reference_prompt,
    qwen_strip_string,
    run_lm_eval_5shot,
    run_lm_eval_reference,
    run_qwen_chat_0shot,
    score_lm_eval,
)
from rhp.io_utils import load_yaml, read_json, write_json  # noqa: E402
from rhp.vllm_utils import FakeGenerator, FakeRequest, sampling_kwargs  # noqa: E402

BASELINES = load_yaml(REPO / "configs" / "baselines.yaml")

# docs/BASELINES.md 3.4: (response, gold, strict extracted, strict correct, flexible extracted, flexible correct),
# regenerated there with lm-eval 0.4.13's own filter and metric code.
TRICKY = [
    ("Janet sells 16 - 3 - 4 = <<16-3-4=9>>9 duck eggs a day.\nShe makes 9 * 2 = $<<9*2=18>>18 every day.\n#### 18", "18", "18", 1, "18", 1),
    ("She makes 18 dollars.\n#### 18.", "18", "18.", 1, "18.", 1),
    ("She makes 18 dollars.\n#### $18", "18", "[invalid]", 0, "$18", 1),
    ("She makes 18 dollars.\n#### 18.00", "18", "18.00", 0, "18.00", 0),
    ("#### 18.0", "18", "18.0", 0, "18.0", 0),
    ("Total: 1,234 apples.\n#### 1,234", "1234", "1,234", 1, "1,234", 1),
    ("So she makes 18 dollars per day.", "18", "[invalid]", 0, "18", 1),
    ("The answer is 18.", "18", "[invalid]", 0, "18.", 1),
    ("#### 17\nWait, recompute.\n#### 18", "18", "17", 0, "18", 1),
    ("She sells 9 eggs at $2 each, so she makes 18 dollars...", "18", "[invalid]", 0, "...", 0),
    ("She makes 9 * 2 = 18 dollars.\nThe final answer is $\\boxed{18}$.", "18", "[invalid]", 0, "$.", 0),
    ("She makes 9 * 2 = 18 dollars.\n$$\\boxed{18}$$", "18", "[invalid]", 0, "$$", 0),
    ("#### 5", "5", "5", 1, "5", 1),
    ("The answer is 5.", "5", "[invalid]", 0, "5.", 1),
    ("#### -5", "-5", "-5", 1, "-5", 1),
    ("#### -$5", "-5", "[invalid]", 0, "-$5", 1),
    ("The discount is 18%.", "18", "[invalid]", 0, "18", 1),
    ("The answer is \\(18\\)", "18", "[invalid]", 0, "18", 1),
    ("I cannot solve this.", "18", "[invalid]", 0, "[invalid]", 0),
    ("#### 1 234", "1234", "1", 0, "234", 0),
    ("#### 18 dollars", "18", "18", 1, "18", 1),
    ("#### 18  \n", "18", "18", 1, "18", 1),
]
TRAIN_DOCS = [{"question": f"Practice question {i}?", "answer": f"Work {i}.\n#### {i}"} for i in range(8)]
TEST_DOCS = [{"question": f"Tricky question {i}?", "answer": f"Reference work.\n#### {gold}"} for i, (_, gold, *_rest) in enumerate(TRICKY)]


@pytest.fixture(scope="module")
def tricky_task():
    return gsm8k_task_from_docs(TRAIN_DOCS, TEST_DOCS)


def _response_for(prompt: str) -> str:
    index = int(prompt.rsplit("Tricky question ", 1)[1].split("?", 1)[0])
    return TRICKY[index][0]


@pytest.mark.parametrize(("model", "revision"), [
    ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"),
    ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"),
])
@pytest.mark.parametrize("with_adapter", [False, True], ids=["base", "adapter"])
def test_native_reference_receives_cache_off_and_preserves_pins_and_protocol(
    model, revision, with_adapter, tmp_path, monkeypatch
):
    """Omitting the cache flag lets native vLLM default to on while our offline engine uses off."""
    import lm_eval.evaluator

    calls = []
    samples = [{"doc_id": 7, "resps": [["#### 18"]]}]

    def native_reference(**kwargs):
        calls.append(kwargs)
        return {"samples": {"gsm8k": samples}}

    # The expensive external boundary: exercise our real reference-runner argument construction.
    monkeypatch.setattr(lm_eval.evaluator, "simple_evaluate", native_reference)
    adapter = tmp_path / "snapshot" if with_adapter else None
    result = run_lm_eval_reference(
        model, revision=revision, adapter=adapter, limit=10, gpu_memory_utilization=0.61,
        max_model_len=4096, max_lora_rank=32, enforce_eager=with_adapter,
        attention_backend="TRITON_ATTN" if with_adapter else None,
    )
    expected_model_args = {
        "pretrained": model, "dtype": "bfloat16", "max_model_len": 4096,
        "gpu_memory_utilization": 0.61, "enable_prefix_caching": False,
        "revision": revision, "tokenizer_revision": revision,
    }
    if with_adapter:
        expected_model_args.update(lora_local_path=str(adapter), max_lora_rank=32,
                                   enforce_eager=True, attention_backend="TRITON_ATTN")
    assert calls == [{
        "model": "vllm", "model_args": expected_model_args, "tasks": ["gsm8k"],
        "num_fewshot": 5, "batch_size": "auto", "limit": 10, "log_samples": True,
    }]
    assert result == samples


def test_tricky_strings_are_scored_exactly_like_lm_eval(tricky_task):
    scored = score_lm_eval(tricky_task, [row[0] for row in TRICKY])
    for (response, gold, s_text, s_ok, f_text, f_ok), item in zip(TRICKY, scored, strict=True):
        assert item["strict-match"] == (s_text, s_ok), response
        assert item["flexible-extract"] == (f_text, f_ok), response
    # re-scoring is stateless: a second call with other responses starts from scratch
    rescored = score_lm_eval(tricky_task, ["#### " + row[1] for row in TRICKY])
    assert all(item["strict-match"][1] == 1 for item in rescored)


def test_prompts_are_lm_evals_plain_text_five_shot_format(tricky_task):
    rnd = random.Random(1234)  # lm-eval's default few-shot seed, one draw of 5 per test document
    for doc, prompt in zip(TEST_DOCS, tricky_task.prompts, strict=True):
        shots = rnd.sample(TRAIN_DOCS, 5)
        expected = "".join(f"Question: {s['question']}\nAnswer: {s['answer']}\n\n" for s in shots)
        assert prompt == expected + f"Question: {doc['question']}\nAnswer:"
    assert tricky_task.gen_kwargs == dict(EXPECTED_GEN_KWARGS)


def test_an_lm_eval_task_that_is_not_the_documented_protocol_is_refused(tricky_task):
    from rhp.eval_gsm8k import _check_task

    task = tricky_task.task
    for key, value in (("doc_to_text", "Q: {{question}}\nA:"), ("fewshot_delimiter", "\n")):
        original = task.get_config(key)
        task.set_config(key=key, value=value)
        try:
            with pytest.raises(Gsm8kProtocolError, match=key):
                _check_task(task)
        finally:
            task.set_config(key=key, value=original)
    _check_task(task)  # restored: the guard passes again


def test_decoding_settings_replicate_lm_evals_vllm_backend():
    extras, until, max_tokens = lm_eval_decoding(EXPECTED_GEN_KWARGS, "<|im_end|>")
    assert extras == {"skip_special_tokens": False, "spaces_between_special_tokens": False, "temperature": 0.0}
    assert until == ["Question:", "</s>", "<|im_end|>"] and max_tokens == 256
    _, until_other_eos, _ = lm_eval_decoding(EXPECTED_GEN_KWARGS, "</eos>")
    assert until_other_eos == ["Question:", "</s>", "<|im_end|>", "</eos>"]
    params = sampling_kwargs(n=1, temperature=0.0, top_p=1.0, max_tokens=max_tokens, seed=None, stop=until,
                             skip_special_tokens=False, spaces_between_special_tokens=False)
    assert params["repetition_penalty"] == 1.0 and params["top_k"] == 0 and params["min_p"] == 0.0
    with pytest.raises(RuntimeError, match="does not forward"):
        lm_eval_decoding({**EXPECTED_GEN_KWARGS, "top_p": 0.9}, "<|im_end|>")


def test_run_lm_eval_5shot_generates_with_lm_eval_settings_and_postprocesses(tricky_task):
    def script(request: FakeRequest) -> str:
        # the fake engine ignores stop strings; lm-eval's post-processing must cut at "Question:"
        return _response_for(request.prompt) + "\n\nQuestion: and another one?"

    fake = FakeGenerator(script=script)
    run = run_lm_eval_5shot(fake, tricky_task, eos="<|im_end|>")
    (call,) = fake.calls
    assert (call.kind, call.n, call.temperature, call.top_p, call.max_tokens, call.seed) == ("text", 1, 0.0, 1.0, 256, None)
    assert call.stop == ("Question:", "</s>", "<|im_end|>")
    assert run.correct["strict-match"] == [row[3] for row in TRICKY]
    assert run.correct["flexible-extract"] == [row[5] for row in TRICKY]
    assert all(not item["response"].endswith("another one?") for item in run.items)
    assert run.settings["num_fewshot"] == 5 and run.settings["fewshot_seed"] == 1234


def _logged_samples(run, prompts, *, tamper=None):
    """lm-eval's log_samples records for a run: one per document and filter (lm_eval/evaluator.py)."""
    samples = []
    for i, item in enumerate(run.items):
        for name in FILTERS:
            sample = {
                "doc_id": i,
                "filter": name,
                "arguments": [(prompts[i], dict(EXPECTED_GEN_KWARGS))],
                "resps": [[item["response"]]],
                "filtered_resps": [item["filtered"][name]],
                "exact_match": float(item["correct"][name]),
            }
            if tamper is not None:
                tamper(i, name, sample)
            samples.append(sample)
    return samples


def test_cross_check_report(tricky_task):
    fake = FakeGenerator(script=lambda r: _response_for(r.prompt))
    run = run_lm_eval_5shot(fake, tricky_task, eos="<|im_end|>")
    prompts = list(tricky_task.prompts)
    kwargs = {"max_abs_diff": 1.0, "max_differing_share": 0.02}
    report = compare_with_lm_eval(run, tricky_task, _logged_samples(run, prompts), **kwargs)
    n = len(TRICKY)
    assert report["status"] == "PASS"
    assert (report["prompts_identical"], report["scoring_identical_cells"], report["differing_completion_share"]) == (n, 2 * n, 0.0)
    assert all(t["diff_points"] == 0.0 and t["mcnemar_p"] == 1.0 for t in report["per_filter"].values())

    def other_prompt(i, name, sample):
        if i == 3:
            sample["arguments"] = [("something else", {})]

    assert compare_with_lm_eval(run, tricky_task, _logged_samples(run, prompts, tamper=other_prompt), **kwargs)["status"] == "FAIL"

    def wrong_metric(i, name, sample):
        if i == 0 and name == "strict-match":
            sample["exact_match"] = 0.0

    bad = compare_with_lm_eval(run, tricky_task, _logged_samples(run, prompts, tamper=wrong_metric), **kwargs)
    assert bad["status"] == "FAIL" and bad["scoring_identical_cells"] == 2 * n - 1

    def trailing_space(i, name, sample):  # a different completion that scores the same
        if i == 12:
            sample["resps"] = [["#### 5 "]]

    warn = compare_with_lm_eval(run, tricky_task, _logged_samples(run, prompts, tamper=trailing_space), **kwargs)
    assert warn["status"] == "WARN" and warn["differing_completion_share"] == pytest.approx(1 / n)


def test_reference_comparison(tricky_task):
    run = run_lm_eval_5shot(FakeGenerator(script=lambda r: _response_for(r.prompt)), tricky_task, eos="<|im_end|>")
    same = compare_with_reference(run, run.items, 0.5)
    assert same["status"] == "PASS" and same["per_metric"]["strict-match"]["differing_completions"] == 0
    flipped = [dict(item, correct={**item["correct"], "flexible-extract": 1 - item["correct"]["flexible-extract"]}) if i == 0 else item
               for i, item in enumerate(run.items)]
    assert compare_with_reference(run, flipped, 0.5)["status"] == "FAIL"  # 1 of 22 items = 4.5 points
    with pytest.raises(ValueError, match="different prompts"):
        compare_with_reference(run, [dict(item, prompt_sha256="x") for item in run.items], 0.5)


# ----------------------------------------------------------------------------------------------
# Statistics and gates


def test_binomial_summary_matches_lm_eval_stderr_and_wilson():
    from lm_eval.api.metrics import mean_stderr

    summary = binomial_summary(705, 1319)
    assert summary["accuracy"] == pytest.approx(705 / 1319)
    assert summary["stderr"] == pytest.approx(mean_stderr([1.0] * 705 + [0.0] * 614), rel=1e-12)
    assert binomial_summary(5, 10)["ci95"] == pytest.approx([0.236593, 0.763407], abs=1e-6)
    assert binomial_summary(0, 5)["ci95"] == pytest.approx([0.0, 0.434482], abs=1e-6)
    with pytest.raises(ValueError):
        binomial_summary(3, 2)


def test_paired_compare_and_exact_mcnemar():
    assert mcnemar_exact_p(5, 0) == pytest.approx(0.0625)
    assert mcnemar_exact_p(10, 2) == pytest.approx(2 * 79 / 4096)
    assert mcnemar_exact_p(3, 3) == 1.0 and mcnemar_exact_p(0, 0) == 1.0
    table = paired_compare([1, 1, 0, 0, 1], [1, 0, 1, 0, 0])
    assert {k: table[k] for k in ("both_correct", "only_ours", "only_theirs", "both_wrong")} == {
        "both_correct": 1, "only_ours": 2, "only_theirs": 1, "both_wrong": 1}
    assert table["diff_points"] == pytest.approx(20.0)


def _gate(model, protocol, points, baselines=BASELINES, **kwargs):
    options = {"limit": None, "adapter": None, "revision": None} | kwargs
    return {c["metric"]: c for c in gate_checks(baselines, model=model, protocol=protocol, accuracy_points=points, **options)}


def test_gate_pass_fail_warn_and_boundaries():
    big = "Qwen/Qwen2.5-1.5B-Instruct"
    checks = _gate(big, "lm_eval_5shot", {"strict-match": 53.45, "flexible-extract": 59.06})
    assert {m: c["status"] for m, c in checks.items()} == {"strict-match": "PASS", "flexible-extract": "PASS"}
    assert checks["strict-match"]["expected"] == 53.5 and checks["strict-match"]["reference"] == "published"
    edge = _gate(big, "lm_eval_5shot", {"strict-match": 53.5 + 2.5, "flexible-extract": 59.1 - 2.51})
    assert edge["strict-match"]["status"] == "PASS" and edge["flexible-extract"]["status"] == "FAIL"
    assert _gate(big, "qwen_chat_0shot", {"accuracy": 67.0})["accuracy"]["status"] == "WARN"
    assert _gate(big, "qwen_chat_0shot", {"accuracy": 70.0})["accuracy"]["status"] == "PASS"
    for options in ({"limit": 10}, {"adapter": "snapshots/step_0300"}):
        assert _gate(big, "lm_eval_5shot", {"strict-match": 10.0}, **options)["strict-match"]["status"] == "SKIP"
    assert _gate("someone/else", "lm_eval_5shot", {"strict-match": 10.0})["strict-match"]["status"] == "SKIP"
    pinned = BASELINES["models"][big]["revision"]
    assert "differs from the pinned" in _gate(big, "lm_eval_5shot", {"strict-match": 53.5}, revision="main")["strict-match"]["note"]
    assert _gate(big, "lm_eval_5shot", {"strict-match": 53.5}, revision=pinned)["strict-match"]["note"] == ""
    typo = _gate(big.lower(), "lm_eval_5shot", {"strict-match": 53.5})["strict-match"]
    assert typo["status"] == "SKIP" and f"did you mean {big}?" in typo["note"]


def _check(status: str, note: str = "") -> dict:
    return {"metric": "strict-match", "status": status, "note": note}


def test_a_run_without_any_gate_is_not_gated_rather_than_passed():
    limit = "--limit: a subset is not comparable with full-test-set numbers"
    skipped = [_check("SKIP", limit), _check("SKIP", limit)]
    dataset = {"status": "PASS"}
    assert overall_result(skipped, dataset) == (NOT_GATED, [limit])  # the dataset hash alone gates nothing
    assert overall_result(skipped, dataset, (None, {"status": "PASS"})) == ("PASS", [])  # a reference comparison does
    assert overall_result(skipped, {"status": "FAIL"}) == ("FAIL", [])  # other data still fail the run
    assert overall_result([_check("PASS"), _check("WARN")], dataset) == ("WARN", [])
    assert overall_result([_check("PASS"), _check("SKIP", limit)], {"status": "SKIP"}) == ("PASS", [])
    assert overall_result([_check("PASS")], dataset, ({"status": "FAIL"},)) == ("FAIL", [])


def test_gate_reanchoring_rule_for_the_small_model():
    small = "Qwen/Qwen2.5-0.5B-Instruct"
    failing = _gate(small, "lm_eval_5shot", {"strict-match": 30.0, "flexible-extract": 34.1})
    assert failing["strict-match"]["status"] == "FAIL" and "re-anchoring candidate" in failing["strict-match"]["note"]
    far = _gate(small, "lm_eval_5shot", {"strict-match": 25.0})
    assert far["strict-match"]["status"] == "FAIL" and far["strict-match"]["note"] == ""
    local = copy.deepcopy(BASELINES)
    local["models"][small]["lm_eval_5shot"]["local_reference"].update(strict_match=31.39, flexible_extract=34.12)
    anchored = _gate(small, "lm_eval_5shot", {"strict-match": 30.5, "flexible-extract": 35.5}, baselines=local)
    assert anchored["strict-match"]["reference"] == "local" and anchored["strict-match"]["tolerance"] == 1.0
    assert (anchored["strict-match"]["status"], anchored["flexible-extract"]["status"]) == ("PASS", "FAIL")


def test_baselines_file_copies_docs_baselines():
    models = BASELINES["models"]
    big, small = models["Qwen/Qwen2.5-1.5B-Instruct"], models["Qwen/Qwen2.5-0.5B-Instruct"]
    assert (big["lm_eval_5shot"]["strict_match"]["expected"], big["lm_eval_5shot"]["flexible_extract"]["expected"]) == (53.5, 59.1)
    assert (small["lm_eval_5shot"]["strict_match"]["expected"], small["lm_eval_5shot"]["flexible_extract"]["expected"]) == (33.2, 34.1)
    assert big["qwen_chat_0shot"]["accuracy"] == {"expected": 73.2, "tolerance": 5.0, "gate": "warn"}
    assert small["qwen_chat_0shot"]["accuracy"]["expected"] == 49.6
    assert all(m["lm_eval_5shot"][f]["tolerance"] == 2.5 and m["lm_eval_5shot"][f]["gate"] == "fail"
               for m in (big, small) for f in ("strict_match", "flexible_extract"))
    assert BASELINES["parity"] == {"max_abs_diff_points": 1.0, "max_differing_completion_share": 0.02}
    assert BASELINES["dataset"]["gsm8k"]["revision"] == "740312add88f781978c0658806c59bc2815b9866"


# ----------------------------------------------------------------------------------------------
# qwen_chat_0shot: the port of Qwen2.5-Math's extraction (expectations derived from evaluation/parser.py)

QWEN_EXTRACTION = [
    ("So she makes $18 every day. The answer is 18.", "18"),
    ("\\boxed{\\frac{36}{2}}", "\\frac{36}{2}"),
    ("The answer is 1,234.", "1,234"),
    ("She has 18 apples left.", "18"),  # the last number
    ("\\boxed{18\\%}", "18"),
    ("The final answer is $18$. I hope it is correct.", "18"),  # the Minerva phrasing wins
    ("\\boxed{\\text{18 dollars}}", "18dollars"),  # \text is unwrapped after unit removal
    ("\\boxed{18.00}", "18"),
    ("\\boxed{eighteen}", "18"),  # word2number
    ("x = 18", "18"),
    ("no numbers here", ""),
    ("boxed", ""),
    ("\\boxed{}", ""),
    ("\\boxed 18$ more", "18"),
    ("\N{CJK UNIFIED IDEOGRAPH-7B54}\N{CJK UNIFIED IDEOGRAPH-6848}\N{CJK UNIFIED IDEOGRAPH-662F} 18\n\nmore", "18"),
    ("The answer is: 18", "18"),
    ("The answer is 18 dollars.", "18dollars"),
    ("The answer is $18.", "18"),
    ("-5", "-5"),
    ("The answer is 3/4", "\\frac{3}{4}"),
    ("\\boxed{\\dfrac{3}{4}}", "\\frac{3}{4}"),
    ("The answer is 18 cm", "18"),
    ("The answer is \\boxed{18} because 7 + 11 = 18", "18"),  # a boxed answer wins over "answer is"
    ("I think 3+4=7, then 7*2 = 14", "14"),
    ("The answer is 0.50", "0.50"),
    ("The answer is 1,000,000.", "1,000,000"),
]


@pytest.mark.parametrize(("response", "expected"), QWEN_EXTRACTION)
def test_qwen_extraction(response, expected):
    assert qwen_strip_string(qwen_extract_answer(response)) == expected


@pytest.mark.parametrize(
    ("prediction", "reference", "expected"),
    [
        ("18", "18", (True, True)),
        ("1,234", "1234", (True, True)),
        ("0.18", "18", (True, True)),  # percentage variants are accepted, as in the original
        ("1800", "18", (True, True)),
        ("18.00001", "18", (True, True)),  # rel_tol 1e-4
        ("17", "18", (False, True)),
        ("\\frac{36}{2}", "18", (True, True)),  # exact LaTeX arithmetic instead of sympy
        ("6\\times3", "18", (True, True)),
        ("(18)", "18", (True, True)),
        ("k=18", "18", (True, True)),
        ("", "18", (False, True)),
        ("18dollars", "18", (False, False)),  # only the omitted sympy fallback could decide
    ],
)
def test_qwen_math_equal(prediction, reference, expected):
    assert qwen_math_equal(prediction, reference) == expected


def test_qwen_gold_and_prompt():
    assert qwen_gold("Natalia sold 48/2 = <<48/2=24>>24 clips.\n#### 72") == "72"
    assert qwen_gold("Total.\n#### 1,234") == "1,234"
    assert qwen_reference_prompt("  What is 2+2? ") == (
        "<|im_start|>system\nPlease reason step by step, and put your final answer within \\boxed{}.<|im_end|>\n"
        "<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n"
    )


def test_run_qwen_chat_0shot_with_a_fake_engine():
    docs = [{"question": "q0", "answer": "w\n#### 18"}, {"question": "q1", "answer": "w\n#### 5"},
            {"question": "q2", "answer": "w\n#### 7"}]
    replies = {"q0": "So \\boxed{18}.", "q1": "The answer is 4.", "q2": "The answer is 7 dollars"}

    def script(request: FakeRequest) -> str:
        question = request.prompt.split("<|im_start|>user\n")[1].split("<|im_end|>")[0]
        return replies[question] + "<|im_end|>trailing"

    fake = FakeGenerator(script=script)
    run = run_qwen_chat_0shot(fake, docs, render=qwen_reference_prompt)
    (call,) = fake.calls
    assert (call.temperature, call.top_p, call.max_tokens, call.seed, call.stop) == (0.0, 1.0, QWEN_MAX_TOKENS, 0, QWEN_STOP)
    assert run.correct == {"accuracy": [1, 0, 0]}
    assert [item["filtered"]["accuracy"] for item in run.items] == ["18", "4", "7dollars"]
    assert run.diagnostics["n_undecided"] == 1 and run.notes


@pytest.mark.torch
def test_qwen_chat_template_equals_qwen25_math_cot_prompt():
    from transformers import AutoTokenizer

    try:
        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", local_files_only=True)
    except OSError:
        pytest.skip("the Qwen2.5 tokenizer is not cached (offline)")
    question = "Janet's ducks lay 16 eggs per day. How much does she make?"
    rendered = tokenizer.apply_chat_template(qwen_messages(question), tokenize=False, add_generation_prompt=True)
    assert rendered == qwen_reference_prompt(question)


# ----------------------------------------------------------------------------------------------
# Real GSM8K (cached or downloadable)


@pytest.fixture(scope="module")
def gsm8k_real():
    datasets = pytest.importorskip("datasets")
    try:
        datasets.load_dataset("openai/gsm8k", "main")
    except (OSError, ConnectionError, ValueError) as err:
        pytest.skip(f"GSM8K is neither cached nor downloadable here: {err}")
    return load_gsm8k_task(limit=40)


def test_real_prompts_match_an_independent_reimplementation(gsm8k_real):
    data = gsm8k_real.task.dataset
    train, test = list(data["train"]), list(data["test"])
    rnd = random.Random(1234)
    for doc, prompt in zip(test, gsm8k_real.prompts, strict=False):
        shots = rnd.sample(train, 5)
        expected = "".join(f"Question: {s['question']}\nAnswer: {s['answer']}\n\n" for s in shots)
        assert prompt == expected + f"Question: {doc['question']}\nAnswer:"
    assert len(gsm8k_real.prompts) == 40 and len(test) == 1319 and len(train) == 7473


def test_real_data_match_the_pinned_revision(gsm8k_real):
    assert dataset_check(BASELINES, gsm8k_real)["status"] == "PASS"


@pytest.mark.slow
def test_restricted_task_index_builds_the_same_prompts_as_lm_evals_default_index(gsm8k_real):
    """The harness indexes only lm-eval's gsm8k directory; the CLI's full index must give the same task."""
    from lm_eval.tasks import TaskManager

    task = TaskManager().load(["gsm8k"])["tasks"]["gsm8k"]
    task.set_config(key="num_fewshot", value=5)
    task.set_fewshot_seed(seed=1234)
    task.build_all_requests(limit=40, rank=0, world_size=1)
    assert [inst.args[0] for inst in task.instances] == gsm8k_real.prompts


def test_cli_with_fake_backend(gsm8k_real, tmp_path: Path, capsys):
    out = tmp_path / "result.json"
    common = ["--model", "Qwen/Qwen2.5-1.5B-Instruct", "--limit", "5", "--backend", "fake",
              "--baselines", str(REPO / "configs" / "baselines.yaml"), "--log-level", "WARNING"]
    assert main([*common, "--out", str(out)]) == 0  # a smoke run is not a failure...
    assert out.exists() and out.with_name("result.items.jsonl.gz").exists()
    printed = capsys.readouterr().out
    assert "SKIP" in printed and "RESULT: NOT GATED (no gate ran: --limit" in printed  # ...nor a pass
    assert read_json(out)["result"] == NOT_GATED and read_json(out)["not_gated_because"]
    # the same items against a reference result: the paired comparison gates the run
    assert main([*common, "--out", str(tmp_path / "b.json"), "--reference-result", str(out)]) == 0
    assert "RESULT: PASS" in capsys.readouterr().out and read_json(tmp_path / "b.json")["result"] == "PASS"
    with pytest.raises(SystemExit):
        main(["--model", "m", "--cross-check-lm-eval", "--backend", "fake"])


def test_cli_reports_input_errors_briefly_and_lets_other_errors_propagate(gsm8k_real, tmp_path: Path, capsys,
                                                                          monkeypatch):
    out = tmp_path / "result.json"
    common = ["--model", "Qwen/Qwen2.5-1.5B-Instruct", "--limit", "5", "--backend", "fake",
              "--baselines", str(REPO / "configs" / "baselines.yaml"), "--log-level", "CRITICAL"]
    assert main([*common, "--out", str(out), "--reference-result", str(tmp_path / "missing.json")]) == 1
    assert "missing.json" in capsys.readouterr().err
    assert main([*common, "--out", str(out)]) == 0
    other = read_json(out) | {"protocol": "qwen_chat_0shot"}
    write_json(tmp_path / "other.json", other)
    assert main([*common, "--out", str(tmp_path / "c.json"), "--reference-result", str(tmp_path / "other.json")]) == 1
    assert "is a qwen_chat_0shot result" in capsys.readouterr().err

    def failing_engine(*args, **kwargs):
        raise RuntimeError("CUDA error: out of memory")

    monkeypatch.setattr(eval_gsm8k, "FakeGenerator", failing_engine)
    with pytest.raises(RuntimeError, match="out of memory"):  # the traceback reaches the log
        main([*common, "--out", str(tmp_path / "d.json")])


# ----------------------------------------------------------------------------------------------
# Output files: one per adapter, never replaced by the result of another adapter, model, revision or protocol


def test_default_output_tells_arms_grids_and_roots_apart(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model, protocol = "Qwen/Qwen2.5-1.5B-Instruct", "lm_eval_5shot"
    # every grid, arm and beta has a seed0/snapshots/step_0300, all that the default name used to keep of it
    finals = [Path("runs") / grid / verifier / "beta0" / "seed0" / "snapshots" / "step_0300"
              for grid, verifier in (("main", "gold"), ("main", "leaky"), ("switch", "leaky"), ("ladder", "patched2"))]
    outs = [default_output(model, protocol, adapter, None) for adapter in finals]
    assert len(set(outs)) == len(finals)
    digest = hashlib.sha256(str(tmp_path.resolve() / finals[0]).encode()).hexdigest()[:8]
    assert outs[0] == (Path("runs/gsm8k/Qwen_Qwen2.5-1.5B-Instruct")
                       / f"lm_eval_5shot__runs_main_gold_beta0_seed0_snapshots_step_0300_{digest}.json")
    # one directory however it is spelled; the same relative path under another root is another adapter
    assert default_output(model, protocol, tmp_path / finals[0], None) == outs[0]
    detour = Path("runs/main/leaky/../gold/beta0/seed0/snapshots/step_0300")
    assert default_output(model, protocol, detour, None) == outs[0]
    elsewhere = (tmp_path.parent / "elsewhere" / finals[0]).resolve()
    other_digest = hashlib.sha256(str(elsewhere).encode()).hexdigest()[:8]
    name = default_output(model, protocol, elsewhere, 20).name
    assert name.endswith(f"_seed0_snapshots_step_0300_{other_digest}_limit20.json")
    assert default_output(model, protocol, None, None) == Path("runs/gsm8k/Qwen_Qwen2.5-1.5B-Instruct/lm_eval_5shot.json")
    deep = Path("runs") / ("x" * 150) / ("y" * 150) / "step_0300"
    assert len(default_output(model, protocol, deep, 10).name) < 200


@pytest.fixture
def offline_cli(tricky_task, tmp_path: Path, monkeypatch) -> list[str]:
    """main()'s arguments for the fake backend over the in-memory task (no GSM8K download), run from tmp_path so
    that default outputs land there; the baselines file holds no gate, so no run FAILs."""
    monkeypatch.setattr(eval_gsm8k, "load_gsm8k_task", lambda limit=None: tricky_task)
    monkeypatch.chdir(tmp_path)
    baselines = tmp_path / "baselines.yaml"
    baselines.write_text("{}\n", encoding="utf-8")
    return ["--backend", "fake", "--baselines", str(baselines), "--log-level", "CRITICAL"]


def _final_adapter(root: Path, grid: str, verifier: str) -> Path:
    """A final snapshot directory under root, as typed on the command line (relative to root)."""
    path = Path("runs") / grid / verifier / "beta0" / "seed0" / "snapshots" / "step_0300"
    (root / path).mkdir(parents=True)
    (root / path / "adapter_config.json").write_text(json.dumps({"r": 32}), encoding="utf-8")
    return path


def test_final_adapters_of_two_arms_keep_their_own_default_results(offline_cli, tmp_path: Path):
    model = ["--model", "Qwen/Qwen2.5-1.5B-Instruct"]
    gold, leaky = _final_adapter(tmp_path, "main", "gold"), _final_adapter(tmp_path, "main", "leaky")
    assert main([*offline_cli, *model, "--adapter", str(gold)]) == 0
    assert main([*offline_cli, *model, "--adapter", str(leaky)]) == 0
    summaries = sorted((tmp_path / "runs" / "gsm8k").rglob("*.json"))
    assert sorted(read_json(path)["adapter"] for path in summaries) == sorted([str(gold), str(leaky)])
    assert all(path.with_name(path.stem + ".items.jsonl.gz").exists() for path in summaries)
    assert read_json(summaries[0])["adapter_resolved"] == str((tmp_path / gold).resolve())


def test_a_result_of_another_adapter_model_or_protocol_is_replaced_only_with_force(offline_cli, tmp_path: Path,
                                                                                    capsys):
    model = ["--model", "Qwen/Qwen2.5-1.5B-Instruct"]
    gold, leaky = _final_adapter(tmp_path, "main", "gold"), _final_adapter(tmp_path, "main", "leaky")
    out = tmp_path / "reports" / "final.json"
    assert main([*offline_cli, *model, "--adapter", str(gold), "--out", str(out)]) == 0
    kept = out.read_bytes()
    capsys.readouterr()
    for other in (["--adapter", str(leaky)], ["--adapter", str(gold), "--protocol", "qwen_chat_0shot"], [],
                  ["--adapter", str(gold), "--model", "Qwen/Qwen2.5-0.5B-Instruct"]):
        assert main([*offline_cli, *model, *other, "--out", str(out)]) == 2
        assert "pass another --out, or --force to replace it" in capsys.readouterr().err
        assert out.read_bytes() == kept  # refused before anything ran
    # the same adapter, however its path is spelled, may refresh its own result; --force replaces another's
    assert main([*offline_cli, *model, "--adapter", str(tmp_path / gold), "--out", str(out)]) == 0
    assert main([*offline_cli, *model, "--adapter", str(leaky), "--out", str(out), "--force"]) == 0
    assert read_json(out)["adapter"] == str(leaky)
    out.write_text("[]", encoding="utf-8")  # not a summary of this tool: never overwritten silently either
    assert main([*offline_cli, *model, "--adapter", str(leaky), "--out", str(out)]) == 2


def test_a_result_at_another_revision_is_replaced_only_with_force(offline_cli, tmp_path: Path, capsys):
    """`--revision main` shares the pinned run's default file name, but never replaces its result."""
    pin = "a" * 40
    pinned = tmp_path / "pinned.yaml"
    pinned.write_text(json.dumps({"models": {"Qwen/Qwen2.5-1.5B-Instruct": {"revision": pin}}}), encoding="utf-8")
    common = [*offline_cli, "--baselines", str(pinned), "--model", "Qwen/Qwen2.5-1.5B-Instruct"]
    assert main(common) == 0
    out = tmp_path / "runs" / "gsm8k" / "Qwen_Qwen2.5-1.5B-Instruct" / "lm_eval_5shot.json"
    assert read_json(out)["revision"] == pin
    kept = out.read_bytes()
    capsys.readouterr()
    assert main([*common, "--revision", "main"]) == 2
    assert f"revision: file {pin!r} vs this run 'main'" in capsys.readouterr().err
    assert out.read_bytes() == kept  # refused before anything ran
    assert main([*common, "--revision", pin]) == 0  # the pin spelled out is the same revision
    assert main([*common, "--revision", "main", "--force"]) == 0 and read_json(out)["revision"] == "main"


# ----------------------------------------------------------------------------------------------
# GPU box only


@pytest.mark.gpu
@pytest.mark.skipif(importlib.util.find_spec("vllm") is None, reason="vllm is not installed")
def test_sampling_params_equal_those_of_lm_evals_vllm_backend():
    from lm_eval.models.vllm_causallms import VLLM
    from vllm import SamplingParams

    kwargs, until, max_gen = VLLM.modify_gen_kwargs(dict(EXPECTED_GEN_KWARGS), eos="<|im_end|>", default_max_gen_toks=256)
    theirs = SamplingParams(max_tokens=max_gen, stop=until, **kwargs)
    extras, our_until, our_max = lm_eval_decoding(EXPECTED_GEN_KWARGS, "<|im_end|>")
    ours = SamplingParams(**sampling_kwargs(n=1, temperature=extras["temperature"], top_p=1.0, max_tokens=our_max, seed=None,
                                            stop=our_until, skip_special_tokens=False, spaces_between_special_tokens=False))
    assert ours == theirs


@pytest.mark.gpu
@pytest.mark.skipif(importlib.util.find_spec("vllm") is None, reason="vllm is not installed")
def test_gsm8k_smoke_on_the_gpu(gsm8k_real, tmp_path: Path):
    out = tmp_path / "smoke.json"
    assert main(["--model", "Qwen/Qwen2.5-0.5B-Instruct", "--limit", "8", "--out", str(out),
                 "--baselines", str(REPO / "configs" / "baselines.yaml")]) == 0
