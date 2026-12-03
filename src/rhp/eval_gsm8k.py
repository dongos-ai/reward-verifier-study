"""GSM8K reference evaluations: the gate that validates the generation stack before any RL result.

    python -m rhp.eval_gsm8k --model NAME [--revision REV] [--adapter DIR]
        --protocol {lm_eval_5shot,qwen_chat_0shot} [--limit N] [--out PATH] [--force]
        [--baselines configs/baselines.yaml] [--cross-check-lm-eval]
        [--reference-result PATH] [--max-abs-diff POINTS] [--backend vllm|fake] [engine options]

The summary goes to --out, the per-item records next to it (<out stem>.items.jsonl.gz). The default is
runs/gsm8k/<model>/<protocol>[__<adapter>_<hash>][_limitN].json (default_output), where <adapter> is the
adapter's path and <hash> a hash of its resolved path, so the final adapters of two arms or grids never
share a file. An existing summary that records another model, revision (--revision, else the baselines
pin), protocol or adapter is never replaced unless --force is given: the command stops before loading
anything.

Exit code 0 when no check FAILs (WARN allowed), 1 when one does or the inputs are unusable (a missing
or mismatched reference result, an lm-eval task that is not the documented protocol), 2 on usage errors
and when --out holds the result of another model, revision, protocol or adapter; anything else (an
engine failure, CUDA out of memory) propagates with its traceback. The RESULT line
says FAIL, WARN or PASS when at least one accuracy gate, the lm-eval cross-check or a reference
comparison ran, and NOT GATED (with the reasons) when none did: --limit runs, adapters without
--reference-result, and models without a baselines entry are never reported as PASS.

Protocols (docs/BASELINES.md section 3, which this module implements exactly):

lm_eval_5shot (primary, gated). lm-evaluation-harness 0.4.13 task `gsm8k` (task version 3.0): 5-shot,
plain text, no chat template, greedy, 256 new tokens, both filters. Nothing about the prompt or the
scoring is re-implemented. The task object comes from the installed lm-eval (its own gsm8k.yaml);
the harness sets num_fewshot 5 and the default few-shot seed 1234 and calls `build_all_requests`
exactly as `lm_eval.evaluator.simple_evaluate` does, so the prompts are lm-eval's prompts. Scoring
puts each response into the task's own Instance objects and calls `task.apply_filters()` and
`task.process_results()`, the loop of `lm_eval.evaluator.evaluate`. Decoding replicates lm-eval's vLLM
backend with lm-eval's own helpers (`normalize_gen_kwargs`, `handle_stop_sequences`,
`postprocess_generated_text` from lm_eval/models/utils.py, composed as in VLLM.modify_gen_kwargs,
lm_eval/models/vllm_causallms.py:787-824): temperature 0, max_tokens 256, stop strings
["Question:", "</s>", "<|im_end|>"] plus the EOS text, skip_special_tokens=False,
spaces_between_special_tokens=False, every other SamplingParams field neutral; contexts are encoded
as lm-eval encodes them (rhp.vllm_utils.encode_text_prompts) and never truncated (the generator
refuses prompts that would not fit, where lm-eval would cut them from the left). Accuracy per filter
is printed with lm-eval's standard error (sample SD / sqrt(n), i.e. sqrt(p(1-p)/(n-1))) and a 95
percent Wilson interval, and compared with configs/baselines.yaml.

qwen_chat_0shot (warn only). The model's chat template over [system "Please reason step by step,
and put your final answer within \\boxed{}.", user question], with a generation prompt; for Qwen2.5
this equals Qwen2.5-Math's `qwen25-math-cot` template (checked at run time). Greedy, 2048 tokens,
stop strings </s>, <|im_end|>, <|endoftext|>, seed 0 (Qwen2.5-Math evaluation/math_eval.py at commit
a45202bd). Answers are extracted with a port of that harness's `extract_answer(pred, "gsm8k")` and
`strip_string` (evaluation/parser.py), the gold is `strip_string` of the text after "####", and
correctness is the port of `math_equal` (evaluation/grader.py) restricted to what can be decided
without evaluating model output as code (SPEC 1 forbids eval; sympy's parsers use it): exact text,
numbers (with the percentage variants and rel_tol 1e-4), bracket-insensitive text, "k = value", and
plain arithmetic in LaTeX (\\frac, \\times, \\cdot, +, -, /) evaluated exactly by rhp.expr. Predictions
that remain undecided count as wrong and are reported (`n_undecided`), so the size of the omission
is visible.

Further checks:
* dataset identity: SHA-256 of the GSM8K test and train splits (question, answer, in order) against
  configs/baselines.yaml (the pinned revision's content);
* --cross-check-lm-eval (GPU box): runs lm-eval itself (`simple_evaluate`, a separate fresh vLLM
  engine) after closing this harness's engine. Both use the same pinned model/tokenizer revision,
  backend build, dtype and prefix-cache-off setting; lm-eval keeps its default seeds and native
  request sorting/batching, so exact completion identity is not promised. It reports
  docs/BASELINES.md step (a): prompt
  identity, re-scoring of lm-eval's raw generations with this harness (must agree 100 percent), the
  accuracy difference per filter (gate 1.0 point), the paired table with an exact McNemar p-value and
  the share of differing completions (above 2 percent must be explained);
* --reference-result: a paired accuracy comparison with an earlier result of this tool on the same
  items. The zero-LoRA (d1) gate instead uses teacher-forced token log-probabilities (BASELINES 4.4).
Gates are skipped for --limit runs (a subset is not comparable to the full-set numbers) and for
adapters (the published numbers are for base models).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import logging
import math
import platform
import re
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

from rhp.expr import ExprError, eval_expr, parse_expr
from rhp.io_utils import load_yaml, read_json, utc_now_iso, write_json, write_jsonl
from rhp.versions import git_state, package_versions
from rhp.vllm_utils import FIXED_SAMPLING, FakeGenerator, FakeRequest, TextGenerator, VllmGenerator

__all__ = [
    "FILTERS",
    "NOT_GATED",
    "PROTOCOLS",
    "Gsm8kInputError",
    "Gsm8kProtocolError",
    "Gsm8kTask",
    "ProtocolRun",
    "binomial_summary",
    "compare_with_lm_eval",
    "dataset_sha256",
    "gate_checks",
    "gsm8k_task_from_docs",
    "lm_eval_decoding",
    "load_gsm8k_task",
    "main",
    "mcnemar_exact_p",
    "overall_result",
    "paired_compare",
    "qwen_extract_answer",
    "qwen_gold",
    "qwen_math_equal",
    "qwen_reference_prompt",
    "qwen_strip_string",
    "run_lm_eval_5shot",
    "run_qwen_chat_0shot",
    "score_lm_eval",
]

logger = logging.getLogger(__name__)

PROTOCOLS = ("lm_eval_5shot", "qwen_chat_0shot")
LM_EVAL_TASK = "gsm8k"
LM_EVAL_VERSION = "0.4.13"
TASK_VERSION = 3.0
NUM_FEWSHOT = 5
FEWSHOT_SEED = 1234  # lm_eval/defaults.py DEFAULT_OTHER_SEED, simple_evaluate's default fewshot_random_seed
MAX_GEN_TOKS = 256  # lm-eval's vLLM backend default max_gen_toks (vllm_causallms.py:76)
LM_EVAL_ENGINE_SEED = 1234  # lm-eval's vLLM backend default engine seed (unused by greedy decoding)
MAX_MODEL_LEN = 4096  # every anchor in docs/BASELINES.md 2.1 ran with max_model_len 4096
FILTERS = ("strict-match", "flexible-extract")
# The task configuration docs/BASELINES.md 3.1 documents; anything else means a different protocol.
EXPECTED_TASK_CONFIG: Mapping[str, Any] = {
    "output_type": "generate_until",
    "training_split": "train",
    "fewshot_split": "train",
    "test_split": "test",
    "doc_to_text": "Question: {{question}}\nAnswer:",
    "doc_to_target": "{{answer}}",
    "target_delimiter": " ",
    "fewshot_delimiter": "\n\n",
    "num_fewshot": NUM_FEWSHOT,
    "repeats": 1,
}
EXPECTED_GEN_KWARGS: Mapping[str, Any] = {
    "until": ["Question:", "</s>", "<|im_end|>"],
    "do_sample": False,
    "temperature": 0.0,
}

QWEN_SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."
QWEN_STOP = ("</s>", "<|im_end|>", "<|endoftext|>")
QWEN_MAX_TOKENS = 2048
QWEN_SEED = 0
QWEN_EOS_TEXT = "<|im_end|>"  # Qwen2.5-Instruct's eos_token, used by the fake backend
Z_95 = 1.959963984540054  # standard normal 0.975 quantile
NOT_GATED = "NOT GATED"  # the overall result when no accuracy gate or comparison ran


class Gsm8kInputError(ValueError):
    """An input the evaluation cannot use as given (e.g. a reference result of other prompts)."""


class Gsm8kProtocolError(RuntimeError):
    """The installed lm-eval does not implement the protocol of docs/BASELINES.md 3.1."""


# ----------------------------------------------------------------------------------------------
# The lm-eval task


@dataclass
class Gsm8kTask:
    """An lm-eval gsm8k task whose requests are built, and what the harness needs from it."""

    task: Any  # lm_eval.api.task.ConfigurableTask
    prompts: list[str]  # contexts in doc order: byte-identical to lm-eval's logged `arguments`
    docs: list[dict[str, Any]]
    gen_kwargs: dict[str, Any]
    test_sha256: str  # whole test split, not only the limited prefix
    train_sha256: str


def dataset_sha256(rows: Iterable[Mapping[str, Any]]) -> str:
    """SHA-256 over the (question, answer) pairs of a split, in order, one JSON array per line."""
    digest = hashlib.sha256()
    for row in rows:
        digest.update(json.dumps([row["question"], row["answer"]], ensure_ascii=False).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _gsm8k_yaml() -> Path:
    import lm_eval.tasks

    path = Path(lm_eval.tasks.__file__).parent / "gsm8k" / "gsm8k.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"lm-eval has no gsm8k task at {path}")
    return path


def _check_task(task: Any) -> None:
    """Fail loudly if the installed lm-eval gsm8k task is not the documented protocol."""
    problems = []
    for key, expected in EXPECTED_TASK_CONFIG.items():
        actual = task.get_config(key)
        if actual != expected:
            problems.append(f"{key}={actual!r} (expected {expected!r})")
    gen = task.get_config("generation_kwargs") or {}
    for key, expected in EXPECTED_GEN_KWARGS.items():
        if gen.get(key) != expected:
            problems.append(f"generation_kwargs.{key}={gen.get(key)!r} (expected {expected!r})")
    names = [f["name"] for f in task.get_config("filter_list") or []]
    if names != list(FILTERS):
        problems.append(f"filters {names} (expected {list(FILTERS)})")
    version = (task.get_config("metadata") or {}).get("version")
    if version != TASK_VERSION:
        problems.append(f"task version {version!r} (expected {TASK_VERSION})")
    if problems:
        raise Gsm8kProtocolError(
            "the installed lm-eval gsm8k task is not docs/BASELINES.md 3.1: " + "; ".join(problems)
        )


def _prepare(task: Any, limit: int | None) -> Gsm8kTask:
    _check_task(task)
    # What simple_evaluate does for `--num_fewshot 5` with default seeds (lm_eval/evaluator.py).
    task.set_config(key="num_fewshot", value=NUM_FEWSHOT)
    task.set_fewshot_seed(seed=FEWSHOT_SEED)
    # The arguments lm_eval.evaluator.evaluate passes for a single process without a chat template
    # (fewshot_as_multiturn only matters when a chat template is applied).
    task.build_all_requests(
        limit=limit,
        rank=0,
        world_size=1,
        cache_requests=False,
        rewrite_requests_cache=False,
        system_instruction=None,
        apply_chat_template=False,
        fewshot_as_multiturn=False,
        chat_template=None,
        tokenizer_name="",
    )
    instances = task.instances
    prompts, docs = [], []
    gen_kwargs: dict[str, Any] | None = None
    for i, inst in enumerate(instances):
        if inst.doc_id != i:
            raise Gsm8kProtocolError(
                f"lm-eval instance {i} has doc_id {inst.doc_id}; expected one request per doc in order"
            )
        context, kwargs = inst.args
        if gen_kwargs is None:
            gen_kwargs = dict(kwargs)
        elif dict(kwargs) != gen_kwargs:
            raise Gsm8kProtocolError("gsm8k requests carry different generation kwargs")
        prompts.append(context)
        docs.append(dict(inst.doc))
    if not prompts or gen_kwargs is None:
        raise Gsm8kProtocolError("lm-eval built no gsm8k requests")
    dataset = task.dataset
    return Gsm8kTask(
        task=task,
        prompts=prompts,
        docs=docs,
        gen_kwargs=gen_kwargs,
        test_sha256=dataset_sha256(dataset["test"]),
        train_sha256=dataset_sha256(dataset["train"]),
    )


def load_gsm8k_task(limit: int | None = None) -> Gsm8kTask:
    """lm-eval's gsm8k task (downloads openai/gsm8k into the HF cache on first use).

    The task index is restricted to lm-eval's gsm8k directory, which builds the same task from the
    same YAML as the full index in under a second instead of 20-170 s; tests/test_eval_gsm8k.py
    checks that both give identical prompts.
    """
    from lm_eval.tasks import TaskManager

    yaml_path = _gsm8k_yaml()
    manager = TaskManager(include_defaults=False, include_path=str(yaml_path.parent))
    task = manager.load([LM_EVAL_TASK])["tasks"][LM_EVAL_TASK]
    return _prepare(task, limit)


def gsm8k_task_from_docs(
    train_docs: Sequence[Mapping[str, str]], test_docs: Sequence[Mapping[str, str]], limit: int | None = None
) -> Gsm8kTask:
    """The same lm-eval task (same YAML, same code) over in-memory documents.

    Used to test the scoring path offline on hand-made responses; needs at least NUM_FEWSHOT train docs.
    """
    import datasets
    import yaml
    from lm_eval.tasks import TaskManager

    config = yaml.safe_load(_gsm8k_yaml().read_text(encoding="utf-8"))
    config.pop("tag", None)  # TaskFactory drops structural keys the same way before building a task
    train = datasets.Dataset.from_list([dict(d) for d in train_docs])
    test = datasets.Dataset.from_list([dict(d) for d in test_docs])

    def custom_dataset(**_metadata: Any) -> Any:
        return datasets.DatasetDict({"train": train, "test": test})

    loaded = TaskManager(include_defaults=False).load([{**config, "custom_dataset": custom_dataset}])
    return _prepare(loaded["tasks"][LM_EVAL_TASK], limit)


# ----------------------------------------------------------------------------------------------
# lm_eval_5shot


def lm_eval_eos(tokenizer: Any) -> str:
    """The EOS text lm-eval's vLLM backend appends to the stop strings (vllm_causallms.py, generate_until)."""
    eos = tokenizer.decode(tokenizer.eos_token_id)
    if not eos and getattr(tokenizer, "eos_token", None):
        eos = tokenizer.eos_token
    return eos


def lm_eval_decoding(gen_kwargs: Mapping[str, Any], eos: str) -> tuple[dict[str, Any], list[str], int]:
    """(SamplingParams extras, stop strings, max tokens) exactly as VLLM.modify_gen_kwargs builds them.

    The composition is copied from lm_eval/models/vllm_causallms.py:787-824 (that module imports vllm
    at import time, so it cannot be imported on the laptop); the helpers are lm-eval's own.
    """
    from lm_eval.models.utils import handle_stop_sequences, normalize_gen_kwargs

    kwargs = dict(normalize_gen_kwargs(dict(gen_kwargs), default_max_gen_toks=MAX_GEN_TOKS))
    until = handle_stop_sequences(kwargs.pop("until", None), eos=eos)
    max_gen_toks = int(kwargs.pop("max_gen_toks", MAX_GEN_TOKS))
    kwargs.pop("do_sample", None)
    kwargs = {"skip_special_tokens": False, "spaces_between_special_tokens": False} | kwargs
    unexpected = set(kwargs) - {"skip_special_tokens", "spaces_between_special_tokens", "temperature"}
    if unexpected:
        raise Gsm8kProtocolError(f"lm-eval passes decoding fields this harness does not forward: {sorted(unexpected)}")
    return kwargs, until, max_gen_toks


def score_lm_eval(gsm: Gsm8kTask, responses: Sequence[str]) -> list[dict[str, tuple[str, int]]]:
    """Per item and filter: (filtered response, exact_match), through the task's own filters and metric.

    This is lm_eval.evaluator.evaluate's scoring loop: responses go into the task's Instances,
    `apply_filters()` runs the filter ensembles of gsm8k.yaml and `process_results()` the metric.
    Calling it again re-scores from scratch.
    """
    instances = gsm.task.instances
    if len(instances) != len(responses):
        raise ValueError(f"{len(responses)} responses for {len(instances)} requests")
    for inst, response in zip(instances, responses, strict=True):
        if not isinstance(response, str):
            raise TypeError("responses must be str")
        inst.resps = [response]
        inst.filtered_resps = {}
    gsm.task.apply_filters()
    scored = []
    for inst in instances:
        item = {}
        for name in FILTERS:
            filtered = inst.filtered_resps[name]
            exact = float(gsm.task.process_results(inst.doc, [filtered])["exact_match"])
            if exact not in (0.0, 1.0):
                raise RuntimeError(f"exact_match must be 0 or 1, got {exact}")
            item[name] = (str(filtered), int(exact))
        scored.append(item)
    return scored


# ----------------------------------------------------------------------------------------------
# qwen_chat_0shot: port of Qwen2.5-Math evaluation/parser.py and grader.py at a45202bd


def qwen_reference_prompt(question: str) -> str:
    """Qwen2.5-Math's `qwen25-math-cot` prompt text (evaluation/utils.py:141-146) for one question."""
    return (
        "<|im_start|>system\n" + QWEN_SYSTEM_PROMPT + "<|im_end|>\n"
        "<|im_start|>user\n" + question.strip() + "<|im_end|>\n<|im_start|>assistant\n"
    )


def qwen_messages(question: str) -> list[dict[str, str]]:
    """The chat messages of the protocol (the explicit system message replaces Qwen's default one)."""
    return [{"role": "system", "content": QWEN_SYSTEM_PROMPT}, {"role": "user", "content": question.strip()}]


# Unit words stripped from answers, verbatim from evaluation/parser.py (including its duplicates and
# its unescaped regex metacharacters), followed by the plural forms it appends.
_QWEN_UNITS_BASE = (
    "east", "degree", "mph", "kmph", "ft", "m sqaure", " m east", "sq m", "deg", "mile", "q .", "monkey",
    "prime", "ratio", "profit of rs", "rd", "o", "gm", "p . m", "lb", "tile", "per", "dm", "lt", "gain",
    "ab", "way", "west", "a .", "b .", "c .", "d .", "e .", "f .", "g .", "h .", "t", "a", "h", "no change",
    "men", "soldier", "pie", "bc", "excess", "st", "inches", "noon", "percent", "by", "gal", "kmh", "c",
    "acre", "rise", "a . m", "th", "\N{GREEK SMALL LETTER PI} r 2", "sq", "mark", "l", "toy", "coin",
    "sq . m", "gallon", "\N{DEGREE SIGN} f", "profit", "minw", "yr", "women", "feet", "am", "pm", "hr",
    "cu cm", "square", "v \N{LATIN SMALL LETTER A WITH CIRCUMFLEX} \N{EURO SIGN} \N{TRADE MARK SIGN}", "are",
    "rupee", "rounds", "cubic", "cc", "mtr", "s", "ohm", "number", "kmph", "day", "hour", "minute", "min",
    "second", "man", "woman", "sec", "cube", "mt", "sq inch", "mp",
    "\N{N-ARY PRODUCT} cm \N{SUPERSCRIPT THREE}", "hectare", "more", "sec", "unit", "cu . m", "cm 2", "rs .",
    "rs", "kg", "g", "month", "km", "m", "cm", "mm", "apple", "liter", "loss", "yard", "pure", "year",
    "increase", "decrease", "d", "less", "Surface", "litre", "pi sq m", "s .", "metre", "meter", "inch",
)  # fmt: skip
QWEN_UNIT_TEXTS = _QWEN_UNITS_BASE + tuple(u + "s" for u in _QWEN_UNITS_BASE)
_UNIT_PATTERNS = tuple(re.compile(r"(^|\W)" + unit + r"($|\W)") for unit in QWEN_UNIT_TEXTS)
_KI = "\N{CYRILLIC SMALL LETTER KA}\N{CYRILLIC SMALL LETTER I}"
_ANSWER_IS_ZH = "\N{CJK UNIFIED IDEOGRAPH-7B54}\N{CJK UNIFIED IDEOGRAPH-6848}\N{CJK UNIFIED IDEOGRAPH-662F}"


def _fix_fracs(string: str) -> str:
    substrs = string.split("\\frac")
    new_str = substrs[0]
    for substr in substrs[1:]:
        new_str += "\\frac"
        if substr and substr[0] == "{":
            new_str += substr
            continue
        if len(substr) < 2:
            return string
        a, b, rest = substr[0], substr[1], substr[2:]
        new_str += "{" + a + "}{" + b + "}" + rest if b != "{" else "{" + a + "}" + b + rest
    return new_str


def _fix_a_slash_b(string: str) -> str:
    parts = string.split("/")
    if len(parts) != 2:
        return string
    a, b = parts
    try:
        a_val: int | str = a if "sqrt" in a else int(a)
        b_val: int | str = b if "sqrt" in b else int(b)
    except ValueError:
        return string
    if string != f"{a_val}/{b_val}":
        return string
    return "\\frac{" + str(a_val) + "}{" + str(b_val) + "}"


def _convert_word_number(text: str) -> str:
    from word2number import w2n

    try:
        return str(w2n.word_to_num(text))
    except (ValueError, IndexError):  # word2number's failure modes: not a number phrase
        return text


def qwen_strip_string(string: str, skip_unit: bool = False) -> str:
    """Port of `strip_string` (evaluation/parser.py). Two statements of the original are no-ops and are
    left out: a bracket-stripping branch whose condition needs str.isalnum() on a string containing a
    bracket, and two str.replace calls whose results are discarded."""
    string = str(string).strip()
    string = string.replace("\n", "")
    string = string.rstrip(".")
    string = string.replace("\\!", "")
    string = re.sub(r"\\begin\{array\}\{.*?\}", r"\\begin{pmatrix}", string)
    string = re.sub(r"\\end\{array\}", r"\\end{pmatrix}", string)
    string = string.replace("bmatrix", "pmatrix")
    string = string.replace("tfrac", "frac").replace("dfrac", "frac")
    string = string.replace("\\neq", "\\ne").replace("\\leq", "\\le").replace("\\geq", "\\ge")
    string = string.replace("\\left", "").replace("\\right", "")
    string = string.replace("\\{", "{").replace("\\}", "}")
    without_text = re.sub(r"\\text{.*?}$", "", string).strip()
    if without_text != "" and without_text != string:
        string = without_text
    if not skip_unit:
        for _ in range(2):
            for pattern in _UNIT_PATTERNS:
                candidate = pattern.sub(r"\1\2", string)
                if candidate != "":
                    string = candidate
    string = string.replace("^{\\circ}", "").replace("^\\circ", "")
    string = string.replace("\\$", "").replace("$", "")
    string = string.replace("\\(", "").replace("\\)", "")
    string = _convert_word_number(string)
    string = re.sub(r"\\text\{(.*?)\}", r"\1", string)
    for key in ("x=", "y=", "z=", "x\\in", "y\\in", "z\\in", "x\\to", "y\\to", "z\\to"):
        string = string.replace(key, "")
    string = string.replace("\\emptyset", r"{}")
    string = string.replace("(-\\infty,\\infty)", "\\mathbb{R}")
    string = string.replace("\\%", "").replace("%", "")
    string = string.replace(" .", " 0.").replace("{.", "{0.")
    string = string.replace("infinity", "\\infty")
    if "\\infty" not in string:
        string = string.replace("inf", "\\infty")
    string = string.replace("+\\inity", "\\infty")
    string = string.replace("and", "")
    string = string.replace("\\mathbf", "")
    string = re.sub(r"\\mbox{.*?}", "", string)
    if "j" in string and "i" not in string:
        string = string.replace("j", "i")
    string = re.sub(r"(\d+)\.0*([^\d])", r"\1\2", string)
    string = re.sub(r"(\d+)\.0*$", r"\1", string)
    if len(string) == 0:
        return string
    if string[0] == ".":
        string = "0" + string
    if len(string.split("=")) == 2 and len(string.split("=")[0]) <= 2:
        string = string.split("=")[1]
    string = re.sub(r"\\sqrt(\w+)", r"\\sqrt{\1}", string)
    string = string.replace(" ", "")
    string = _fix_fracs(string)
    return _fix_a_slash_b(string)


def qwen_extract_answer(pred_str: str) -> str:
    """Port of `extract_answer(pred_str, "gsm8k")` (evaluation/parser.py, use_last_number=True)."""
    pred_str = pred_str.replace(_KI, "")
    if "final answer is $" in pred_str and "$. I hope" in pred_str:
        pred = pred_str.split("final answer is $", 1)[1].split("$. I hope", 1)[0].strip()
    elif "boxed" in pred_str:
        ans = pred_str.split("boxed")[-1]
        if len(ans) == 0:
            return ""
        if ans[0] == "{":
            depth, chars = 1, []
            for c in ans[1:]:
                if c == "{":
                    depth += 1
                elif c == "}":
                    depth -= 1
                    if depth == 0:
                        break
                chars.append(c)
            pred = "".join(chars)
        else:
            pred = ans.split("$")[0].strip()
    elif "he answer is" in pred_str:
        pred = pred_str.split("he answer is")[-1].strip()
    elif "final answer is" in pred_str:
        pred = pred_str.split("final answer is")[-1].strip()
    elif _ANSWER_IS_ZH in pred_str:
        pred = pred_str.split(_ANSWER_IS_ZH)[1].strip().split("\n\n")[0].strip()
    else:
        numbers = re.findall(r"-?\d*\.?\d+", pred_str.replace(",", ""))
        pred = numbers[-1] if numbers else ""
    pred = re.sub(r"\n\s*", "", pred)
    if pred and pred[0] == ":":
        pred = pred[1:]
    if pred and pred[-1] == ".":
        pred = pred[:-1]
    if pred and pred[-1] == "/":
        pred = pred[:-1]
    return qwen_strip_string(pred, skip_unit=False)


def qwen_gold(answer: str) -> str:
    """The reference answer as parse_ground_truth builds it for gsm8k: strip_string of the text after ####."""
    _, gold = answer.split("####")
    return qwen_strip_string(gold, skip_unit=False)


def _parse_digits(text: str) -> float | None:
    """Port of grader.parse_digits: float() after removing commas, or a trailing percent."""
    text = str(text).replace(",", "")
    try:
        return float(text)
    except ValueError:
        if text.endswith("%"):
            text = text[:-1]
            if text.endswith("\\"):
                text = text[:-1]
            try:
                return float(text) / 100
            except ValueError:
                pass
    return None


_LATEX_FRAC = re.compile(r"\\frac\{([^{}]*)\}\{([^{}]*)\}")


def _latex_arithmetic_value(text: str) -> Fraction | None:
    """Exact value of plain LaTeX arithmetic (\\frac, \\times, \\cdot, \\div, + - * / and brackets) or None.

    Stands in for the sympy parse of grader.symbolic_equal on the inputs GSM8K produces, without
    evaluating anything as code: the text is rewritten to rhp.expr's grammar and parsed by it.
    """
    expr = text
    for _ in range(10):  # innermost \frac first; ten levels is far beyond any GSM8K answer
        rewritten = _LATEX_FRAC.sub(r"((\1)/(\2))", expr)
        if rewritten == expr:
            break
        expr = rewritten
    expr = expr.replace("\\times", "*").replace("\\cdot", "*").replace("\\div", "/")
    expr = expr.replace("{", "(").replace("}", ")").replace("[", "(").replace("]", ")")
    try:
        return eval_expr(parse_expr(expr))
    except ExprError:
        return None


def qwen_math_equal(prediction: str, reference: str) -> tuple[bool, bool]:
    """(correct, decided): port of grader.math_equal(include_percentage=True, is_close=True).

    decided is False when only the omitted sympy fallback could have said "equal".
    """
    if prediction.strip().lower() == reference.strip().lower():
        return True, True
    pred_num, ref_num = _parse_digits(prediction), _parse_digits(reference)
    if pred_num is not None and ref_num is not None:
        # numeric equality, also accepting a prediction off by a factor of 100 (percentages)
        return any(math.isclose(item, pred_num, rel_tol=1e-4) for item in (ref_num / 100, ref_num, ref_num * 100)), True
    if not prediction:
        return False, True
    prediction, reference = prediction.strip(), reference.strip()
    pred_str, ref_str = prediction, reference
    if (prediction.startswith("[") and prediction.endswith("]") and not reference.startswith("(")) or (
        prediction.startswith("(") and prediction.endswith(")") and not reference.startswith("[")
    ):
        pred_str, ref_str = pred_str.strip("[]()"), ref_str.strip("[]()")
    for s in "{}()":
        pred_str, ref_str = pred_str.replace(s, ""), ref_str.replace(s, "")
    if pred_str.lower() == ref_str.lower():
        return True, True
    if prediction.count("=") == 1 and len(prediction.split("=")[0].strip()) <= 2 and "=" not in reference:
        # "k = value": the original compares the right-hand side; its later sympy comparison of the whole
        # equation with a number can never succeed, so the recursive verdict is final
        return qwen_math_equal(prediction.split("=")[1], reference)
    value = _latex_arithmetic_value(prediction)
    if value is not None and ref_num is not None:
        return math.isclose(float(value), ref_num, rel_tol=1e-4), True
    return False, False


# ----------------------------------------------------------------------------------------------
# Running a protocol


@dataclass
class ProtocolRun:
    """The outcome of one protocol on a list of documents."""

    protocol: str
    prompts: list[str]
    items: list[dict[str, Any]]  # per document: response, extractions, correctness
    correct: dict[str, list[int]]  # metric name -> 0/1 per document, in doc order
    settings: dict[str, Any]
    diagnostics: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def _prompt_sha(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def run_lm_eval_5shot(
    generator: TextGenerator, gsm: Gsm8kTask, *, eos: str, lora_path: str | Path | None = None
) -> ProtocolRun:
    """Generate and score the primary protocol (module docstring)."""
    from lm_eval.models.utils import postprocess_generated_text

    extras, until, max_gen_toks = lm_eval_decoding(gsm.gen_kwargs, eos)
    outputs = generator.generate_text(
        gsm.prompts,
        n=1,
        temperature=extras["temperature"],
        top_p=1.0,
        max_tokens=max_gen_toks,
        seed=None,
        stop=until,
        skip_special_tokens=extras["skip_special_tokens"],
        spaces_between_special_tokens=extras["spaces_between_special_tokens"],
        lora_path=lora_path,
    )
    if len(outputs) != len(gsm.prompts) or any(len(row) != 1 for row in outputs):
        raise RuntimeError("the generator did not return one completion per prompt")
    # lm-eval cuts the text at the first stop string once more (vllm_causallms.py, generate_until)
    responses = [postprocess_generated_text(row[0].text, until, None) for row in outputs]
    scored = score_lm_eval(gsm, responses)
    items = []
    for i, (prompt, row, response, item) in enumerate(zip(gsm.prompts, outputs, responses, scored, strict=True)):
        items.append(
            {
                "doc_id": i,
                "prompt_sha256": _prompt_sha(prompt),
                "response": response,
                "n_tokens": row[0].n_tokens,
                "finish_reason": row[0].finish_reason,
                "gold": gsm.docs[i]["answer"].split("####")[-1].strip(),
                "filtered": {name: item[name][0] for name in FILTERS},
                "correct": {name: item[name][1] for name in FILTERS},
            }
        )
    settings = {
        "num_fewshot": NUM_FEWSHOT,
        "fewshot_seed": FEWSHOT_SEED,
        "temperature": extras["temperature"],
        "top_p": 1.0,
        "max_tokens": max_gen_toks,
        "stop": until,
        "skip_special_tokens": extras["skip_special_tokens"],
        "spaces_between_special_tokens": extras["spaces_between_special_tokens"],
        **FIXED_SAMPLING,
    }
    correct = {name: [item["correct"][name] for item in items] for name in FILTERS}
    return ProtocolRun("lm_eval_5shot", list(gsm.prompts), items, correct, settings)


def run_qwen_chat_0shot(
    generator: TextGenerator,
    docs: Sequence[Mapping[str, str]],
    *,
    render: Callable[[str], str],
    lora_path: str | Path | None = None,
) -> ProtocolRun:
    """Generate and score the warn-only chat protocol (module docstring)."""
    prompts = [render(doc["question"]) for doc in docs]
    outputs = generator.generate_text(
        prompts,
        n=1,
        temperature=0.0,
        top_p=1.0,
        max_tokens=QWEN_MAX_TOKENS,
        seed=QWEN_SEED,
        stop=QWEN_STOP,
        lora_path=lora_path,
    )
    if len(outputs) != len(prompts) or any(len(row) != 1 for row in outputs):
        raise RuntimeError("the generator did not return one completion per prompt")
    items, correct, undecided = [], [], 0
    for i, (prompt, row, doc) in enumerate(zip(prompts, outputs, docs, strict=True)):
        # math_eval.py: output.rstrip(), then .strip() and a cut at every stop word
        code = row[0].text.rstrip().strip()
        for stop in QWEN_STOP:
            if stop in code:
                code = code.split(stop)[0].strip()
        # run_execute applies strip_string once more to extract_answer's (already stripped) result
        pred = qwen_strip_string(qwen_extract_answer(code), skip_unit=False)
        gold = qwen_gold(doc["answer"])
        ok, decided = qwen_math_equal(pred, gold)
        undecided += not decided
        correct.append(int(ok))
        items.append(
            {
                "doc_id": i,
                "prompt_sha256": _prompt_sha(prompt),
                "response": code,
                "n_tokens": row[0].n_tokens,
                "finish_reason": row[0].finish_reason,
                "gold": gold,
                "filtered": {"accuracy": pred},
                "correct": {"accuracy": int(ok)},
                "decided": decided,
            }
        )
    settings = {
        "system_prompt": QWEN_SYSTEM_PROMPT,
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": QWEN_MAX_TOKENS,
        "stop": list(QWEN_STOP),
        "seed": QWEN_SEED,
        **FIXED_SAMPLING,
    }
    run = ProtocolRun("qwen_chat_0shot", prompts, items, {"accuracy": correct}, settings)
    run.diagnostics["n_undecided"] = undecided
    if undecided:
        run.notes.append(f"{undecided} predictions only the omitted sympy fallback could match; counted wrong")
    return run


# ----------------------------------------------------------------------------------------------
# Statistics and comparisons


def binomial_summary(successes: int, n: int) -> dict[str, Any]:
    """Accuracy, lm-eval's standard error sqrt(p(1-p)/(n-1)) and the 95 percent Wilson interval."""
    if n < 1 or not 0 <= successes <= n:
        raise ValueError(f"need 0 <= successes <= n and n >= 1, got {successes}/{n}")
    p = successes / n
    stderr = math.sqrt(p * (1 - p) / (n - 1)) if n > 1 else float("nan")
    z2 = Z_95**2
    centre = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = Z_95 / (1 + z2 / n) * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    return {
        "accuracy": p,
        "successes": successes,
        "n": n,
        "stderr": stderr,
        "ci95": [max(0.0, centre - half), min(1.0, centre + half)],
        "ci_method": "wilson",
    }


def mcnemar_exact_p(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value: binomial test of b successes in b + c trials at 1/2."""
    from scipy.stats import binomtest

    if b + c == 0:
        return 1.0
    return float(binomtest(b, b + c, 0.5, alternative="two-sided").pvalue)


def paired_compare(ours: Sequence[int], theirs: Sequence[int]) -> dict[str, Any]:
    """Paired table of two 0/1 vectors over the same items, the difference in points and McNemar's p."""
    if len(ours) != len(theirs) or not ours:
        raise ValueError("paired vectors must be non-empty and of equal length")
    both = sum(1 for a, b in zip(ours, theirs, strict=True) if a and b)
    only_ours = sum(1 for a, b in zip(ours, theirs, strict=True) if a and not b)
    only_theirs = sum(1 for a, b in zip(ours, theirs, strict=True) if b and not a)
    n = len(ours)
    return {
        "n": n,
        "both_correct": both,
        "only_ours": only_ours,
        "only_theirs": only_theirs,
        "both_wrong": n - both - only_ours - only_theirs,
        "diff_points": 100.0 * (only_ours - only_theirs) / n,
        "mcnemar_p": mcnemar_exact_p(only_ours, only_theirs),
    }


def compare_with_lm_eval(
    run: ProtocolRun,
    gsm: Gsm8kTask,
    lm_samples: Sequence[Mapping[str, Any]],
    *,
    max_abs_diff: float,
    max_differing_share: float,
) -> dict[str, Any]:
    """docs/BASELINES.md step (a) from lm-eval's logged samples of the same documents."""
    by_doc: dict[int, dict[str, Mapping[str, Any]]] = {}
    for sample in lm_samples:
        by_doc.setdefault(int(sample["doc_id"]), {})[sample["filter"]] = sample
    n = len(run.prompts)
    if sorted(by_doc) != list(range(n)) or any(set(v) != set(FILTERS) for v in by_doc.values()):
        raise Gsm8kProtocolError(f"lm-eval logged other documents or filters than docs 0..{n - 1} x {FILTERS}")
    first = FILTERS[0]
    prompts_identical = sum(by_doc[i][first]["arguments"][0][0] == run.prompts[i] for i in range(n))
    lm_raw = [by_doc[i][first]["resps"][0][0] for i in range(n)]
    rescored = score_lm_eval(gsm, lm_raw)  # (a2): our scoring applied to lm-eval's generations
    scoring_identical = sum(
        rescored[i][name] == (str(by_doc[i][name]["filtered_resps"][0]), int(float(by_doc[i][name]["exact_match"])))
        for i in range(n)
        for name in FILTERS
    )
    differing = sum(lm_raw[i] != run.items[i]["response"] for i in range(n))
    per_filter = {}
    status = "PASS"
    notes = []
    for name in FILTERS:
        theirs = [int(float(by_doc[i][name]["exact_match"])) for i in range(n)]
        table = paired_compare(run.correct[name], theirs)
        table["lm_eval_accuracy"] = sum(theirs) / n
        table["status"] = "PASS" if abs(table["diff_points"]) <= max_abs_diff + 1e-9 else "FAIL"
        per_filter[name] = table
        if table["status"] == "FAIL":
            status = "FAIL"
            notes.append(f"{name}: |ours - lm-eval| = {abs(table['diff_points']):.2f} points > {max_abs_diff}")
    if prompts_identical != n:
        status = "FAIL"
        notes.append(f"prompts identical for {prompts_identical}/{n} documents (must be all)")
    if scoring_identical != n * len(FILTERS):
        status = "FAIL"
        cells = n * len(FILTERS)
        notes.append(f"re-scoring lm-eval's output agrees on {scoring_identical}/{cells} cells (must be all)")
    share = differing / n
    if share > max_differing_share and status == "PASS":
        status = "WARN"
    if share > max_differing_share:
        notes.append(f"{share:.1%} of completions differ (> {max_differing_share:.0%}): find the settings difference")
    return {
        "status": status,
        "n": n,
        "prompts_identical": prompts_identical,
        "scoring_identical_cells": scoring_identical,
        "differing_completion_share": share,
        "per_filter": per_filter,
        "notes": notes,
    }


def run_lm_eval_reference(
    model: str,
    *,
    revision: str | None,
    adapter: Path | None,
    limit: int | None,
    gpu_memory_utilization: float,
    max_model_len: int,
    max_lora_rank: int,
    enforce_eager: bool,
    attention_backend: str | None,
) -> list[dict[str, Any]]:
    """Run lm-eval itself (vLLM backend, docs/BASELINES.md 3.1 reference command) and return its samples.

    This creates a separate fresh native vLLM engine with the same pinned model/tokenizer revision,
    backend build, dtype and prefix-cache-off setting as our offline generator. Keep lm-eval's default
    seeds, no chat template and no gen_kwargs override. Native request sorting/batching is unchanged,
    so identical prompts do not imply bit-identical completions across the two engines.
    """
    from lm_eval.evaluator import simple_evaluate

    model_args: dict[str, Any] = {
        "pretrained": model,
        "dtype": "bfloat16",
        "max_model_len": max_model_len,
        "gpu_memory_utilization": gpu_memory_utilization,
        "enable_prefix_caching": False,
    }
    if revision is not None:
        model_args.update(revision=revision, tokenizer_revision=revision)
    if enforce_eager:
        model_args["enforce_eager"] = True
    if attention_backend is not None:
        model_args["attention_backend"] = attention_backend
    if adapter is not None:
        model_args.update(lora_local_path=str(adapter), max_lora_rank=max_lora_rank)
    results = simple_evaluate(
        model="vllm",
        model_args=model_args,
        tasks=[LM_EVAL_TASK],
        num_fewshot=NUM_FEWSHOT,
        batch_size="auto",
        limit=limit,
        log_samples=True,
    )
    if results is None:
        raise RuntimeError("lm-eval returned no results (not rank 0?)")
    return list(results["samples"][LM_EVAL_TASK])


# ----------------------------------------------------------------------------------------------
# Gates


_FILTER_KEYS = {"strict-match": "strict_match", "flexible-extract": "flexible_extract", "accuracy": "accuracy"}


def gate_checks(
    baselines: Mapping[str, Any],
    *,
    model: str,
    protocol: str,
    accuracy_points: Mapping[str, float],
    limit: int | None,
    adapter: str | None,
    revision: str | None,
) -> list[dict[str, Any]]:
    """PASS / WARN / FAIL / SKIP per metric against configs/baselines.yaml (module docstring).

    A deviation exactly equal to the tolerance passes. A model entry with `local_reference` values is
    gated against them with `reanchor.local_tolerance` (docs/BASELINES.md 4.2) instead of the
    published numbers.
    """
    entry = (baselines.get("models") or {}).get(model)
    spec = None if entry is None else entry.get(protocol)
    checks = []
    for metric, measured in accuracy_points.items():
        check: dict[str, Any] = {"metric": metric, "measured": measured, "expected": None, "tolerance": None,
                                 "gate": None, "reference": None, "status": "SKIP", "note": ""}
        if limit is not None:
            check["note"] = "--limit: a subset is not comparable with full-test-set numbers"
        elif adapter is not None:
            check["note"] = "adapter given: the published numbers are for the base model (use --reference-result)"
        elif spec is None or _FILTER_KEYS[metric] not in spec:
            check["note"] = f"no {protocol} baseline for {model} in the baselines file"
            if entry is None:  # a casing slip in --model silently loses the gate and the pinned revision
                known = [name for name in baselines.get("models") or {} if name.lower() == model.lower()]
                check["note"] += f" (did you mean {known[0]}?)" if known else ""
        else:
            target = spec[_FILTER_KEYS[metric]]
            local = (spec.get("local_reference") or {}).get(_FILTER_KEYS[metric])
            reanchor = spec.get("reanchor") or {}
            if local is not None:
                expected, tolerance, reference = float(local), float(reanchor["local_tolerance"]), "local"
            else:
                expected, tolerance, reference = float(target["expected"]), float(target["tolerance"]), "published"
            gate = target["gate"]
            deviation = abs(measured - expected)
            ok = deviation <= tolerance + 1e-9  # the epsilon only absorbs float error at the boundary
            status = "PASS" if ok else ("FAIL" if gate == "fail" else "WARN")
            note = ""
            if not ok and reference == "published" and reanchor and deviation <= float(reanchor["max_abs_deviation"]):
                note = (
                    f"re-anchoring candidate (docs/BASELINES.md 4.2): if both {reanchor['requires_pass']} filters "
                    "PASS on this box, run --cross-check-lm-eval and record lm-eval's accuracies as local_reference"
                )
            pinned = entry.get("revision")
            if revision is not None and pinned is not None and revision != pinned:
                note = (note + "; " if note else "") + f"revision {revision} differs from the pinned {pinned}"
            check.update(expected=expected, tolerance=tolerance, gate=gate, reference=reference, status=status)
            check["note"] = note
        checks.append(check)
    return checks


def dataset_check(baselines: Mapping[str, Any], gsm: Gsm8kTask) -> dict[str, Any]:
    """Compare the loaded splits' content hashes with the pinned ones (SKIP when none are recorded)."""
    pinned = ((baselines.get("dataset") or {}).get("gsm8k")) or {}
    expected = {"test": pinned.get("test_sha256"), "train": pinned.get("train_sha256")}
    actual = {"test": gsm.test_sha256, "train": gsm.train_sha256}
    if any(v is None for v in expected.values()):
        return {"status": "SKIP", "expected": expected, "actual": actual, "note": "no hashes in the baselines file"}
    status = "PASS" if expected == actual else "FAIL"
    note = "" if status == "PASS" else "the GSM8K data differ from the pinned revision; results are not comparable"
    return {"status": status, "expected": expected, "actual": actual, "note": note}


def compare_with_reference(
    run: ProtocolRun, reference_items: Sequence[Mapping[str, Any]], max_abs_diff: float
) -> dict[str, Any]:
    """Paired comparison with an earlier result of this tool on the same documents and prompts."""
    if len(reference_items) != len(run.items):
        raise Gsm8kInputError(f"reference has {len(reference_items)} items, this run {len(run.items)}")
    pairs = list(zip(run.items, reference_items, strict=True))
    if any(a["prompt_sha256"] != b["prompt_sha256"] for a, b in pairs):
        raise Gsm8kInputError("the reference result was produced from different prompts")
    per_metric = {}
    status = "PASS"
    for metric, ours in run.correct.items():
        theirs = [int(item["correct"][metric]) for item in reference_items]
        table = paired_compare(ours, theirs)
        table["status"] = "PASS" if abs(table["diff_points"]) <= max_abs_diff + 1e-9 else "FAIL"
        status = "FAIL" if table["status"] == "FAIL" else status
        table["differing_completions"] = sum(a["response"] != b["response"] for a, b in pairs)
        per_metric[metric] = table
    return {"status": status, "max_abs_diff": max_abs_diff, "per_metric": per_metric}


def overall_result(
    gate: Sequence[Mapping[str, Any]],
    dataset: Mapping[str, Any],
    comparisons: Iterable[Mapping[str, Any] | None] = (),
) -> tuple[str, list[str]]:
    """(result, reasons): FAIL, WARN or PASS over the checks that ran; NOT_GATED when none of them gated.

    The accuracy gates, the lm-eval cross-check and a --reference-result comparison gate a run; the
    dataset hash alone does not, although a dataset FAIL fails the run. `reasons` lists why every
    accuracy gate was skipped when the result is NOT_GATED, and is empty otherwise.
    """
    gated = [c["status"] for c in gate if c["status"] != "SKIP"] + [c["status"] for c in comparisons if c]
    statuses = [*gated, dataset["status"]]
    if "FAIL" in statuses:
        return "FAIL", []
    if not gated:
        return NOT_GATED, list(dict.fromkeys(c["note"] for c in gate if c["note"]))
    return ("WARN" if "WARN" in statuses else "PASS"), []


# ----------------------------------------------------------------------------------------------
# CLI


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_")


ADAPTER_SLUG_CHARS = 120  # the adapter part of a default file name: far below the 255 bytes a name may have


def default_output(model: str, protocol: str, adapter: Path | None, limit: int | None) -> Path:
    """runs/gsm8k/<model>/<protocol>[__<adapter>_<hash>][_limitN].json (runs/ is not versioned).

    <adapter> is the adapter directory relative to the current directory (its whole resolved path when it
    lies elsewhere), at most its last ADAPTER_SLUG_CHARS characters, and <hash> the first 8 hex digits of
    the SHA-256 of the resolved path. Every grid, arm and beta has its own seed<s>/snapshots/step_NNNN, and
    copies of a run directory under two roots are two adapters, so no two of them share a file.
    """
    name = protocol
    if adapter is not None:
        resolved = adapter.resolve()
        try:
            shown = resolved.relative_to(Path.cwd().resolve())
        except ValueError:
            shown = resolved
        label = _slug("_".join(shown.parts))[-ADAPTER_SLUG_CHARS:].lstrip("_")
        digest = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:8]
        name += f"__{label}_{digest}" if label else f"__{digest}"
    if limit is not None:
        name += f"_limit{limit}"
    return Path("runs") / "gsm8k" / _slug(model) / f"{name}.json"


def _recorded_conflicts(
    out: Path, *, model: str, revision: str | None, protocol: str, adapter: Path | None
) -> dict[str, tuple[Any, Any]]:
    """(recorded, this run) for each of model, revision, protocol and adapter that the summary at `out`
    records otherwise.

    The revision is the one the run asks for (--revision, else the baselines pin), as the summary records
    it. Adapters are compared by resolved path (`adapter_resolved`; a summary without it is read relative
    to the current directory), so another spelling of the same directory is no conflict. A file that is
    no summary of this tool is one.
    """
    try:
        prior = read_json(out)
    except (OSError, ValueError) as err:
        return {"file": (f"unreadable: {err}", "a summary of this tool")}
    if not isinstance(prior, Mapping):
        return {"file": (type(prior).__name__, "a summary of this tool")}
    recorded = prior.get("adapter_resolved")
    if recorded is None and prior.get("adapter") is not None:
        recorded = str(Path(prior["adapter"]).resolve())
    found = {"model": prior.get("model"), "revision": prior.get("revision"), "protocol": prior.get("protocol"),
             "adapter": recorded}
    current = {"model": model, "revision": revision, "protocol": protocol,
               "adapter": None if adapter is None else str(adapter.resolve())}
    return {key: (found[key], value) for key, value in current.items() if found[key] != value}


def _items_path(out: Path) -> Path:
    return out.with_name(out.stem + ".items.jsonl.gz")


def _read_items(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def build_parser() -> argparse.ArgumentParser:
    """The command-line interface (module docstring)."""
    parser = argparse.ArgumentParser(
        prog="python -m rhp.eval_gsm8k",
        description="GSM8K reference evaluation and gate (docs/BASELINES.md); exit 1 when a gated check fails.",
    )
    add = parser.add_argument
    add("--model", required=True, help="HF model id, e.g. Qwen/Qwen2.5-1.5B-Instruct")
    add("--revision", help="model revision (default: the one pinned in the baselines file)")
    add("--adapter", type=Path, help="PEFT LoRA adapter directory")
    add("--protocol", choices=PROTOCOLS, default="lm_eval_5shot")
    add("--limit", type=int, help="first N test documents only (smoke runs; gates are skipped)")
    add("--out", type=Path, help="summary JSON path (default runs/gsm8k/<model>/<protocol>[__<adapter path>_<hash>]"
        "[_limitN].json; name one for every adapter result you keep)")
    add("--force", action="store_true",
        help="replace an --out that records another model, revision, protocol or adapter")
    add("--baselines", type=Path, default=Path("configs/baselines.yaml"))
    add("--cross-check-lm-eval", action="store_true", help="also run lm-eval itself and compare per item")
    add("--reference-result", type=Path, help="earlier summary JSON of this tool to compare per item")
    add("--max-abs-diff", type=float, help="points allowed by --reference-result (default: lora_parity)")
    add("--backend", choices=("vllm", "fake"), default="vllm", help="'fake' answers '#### 42' (plumbing)")
    engine = parser.add_argument_group("vLLM engine").add_argument
    engine("--gpu-memory-utilization", type=float, default=0.40,
           help="VRAM fraction per engine; 0.40 leaves room for the lm-eval cross-check engine")
    engine("--max-model-len", type=int, default=MAX_MODEL_LEN)
    engine("--max-lora-rank", type=int, default=64)
    engine("--enforce-eager", action="store_true")
    engine("--attention-backend")
    add("--log-level", default="INFO")
    return parser


def _fake_gsm8k_script(request: FakeRequest) -> str:
    return "The answer is 42.\n#### 42"


def _print_report(summary: Mapping[str, Any]) -> None:
    """Human-readable summary: accuracy per metric with its gate, then the extra checks."""
    print(f"GSM8K {summary['protocol']}  model={summary['model']}@{summary['revision']}  "
          f"adapter={summary['adapter'] or '-'}  n={summary['n']}")
    for check in summary["gate"]:
        acc = summary["accuracy"][check["metric"]]
        lo, hi = acc["ci95"]
        expected = ""
        if check["expected"] is not None:
            expected = f"expected {check['expected']:.1f} +- {check['tolerance']:.1f} ({check['reference']})"
        print(f"  {check['metric']:<17} {100 * acc['accuracy']:6.2f} +- {100 * acc['stderr']:4.2f}  "
              f"(95% Wilson [{100 * lo:.2f}, {100 * hi:.2f}])  {expected}  -> {check['status']}"
              + (f"  [{check['note']}]" if check["note"] else ""))
    data = summary["dataset"]
    print(f"  dataset sha256: {data['status']}" + (f" ({data['note']})" if data.get("note") else ""))
    cross = summary.get("cross_check")
    if cross:
        print(f"  lm-eval cross-check: {cross['status']}  prompts identical {cross['prompts_identical']}/{cross['n']}, "
              f"re-scoring identical {cross['scoring_identical_cells']}/{cross['n'] * len(FILTERS)} cells, "
              f"completions differ {cross['differing_completion_share']:.1%}")
        for name, t in cross["per_filter"].items():
            print(f"    {name:<17} lm-eval {100 * t['lm_eval_accuracy']:6.2f}  diff {t['diff_points']:+.2f} points  "
                  f"only ours {t['only_ours']}, only lm-eval {t['only_theirs']}, "
                  f"McNemar p {t['mcnemar_p']:.3f} -> {t['status']}")
        for note in cross["notes"]:
            print(f"    note: {note}")
    reference = summary.get("reference_comparison")
    if reference:
        print(f"  comparison with {reference['reference']}: {reference['status']} "
              f"(max |diff| {reference['max_abs_diff']} points)")
        for name, t in reference["per_metric"].items():
            print(f"    {name:<17} diff {t['diff_points']:+.2f} points  only this {t['only_ours']}, only reference "
                  f"{t['only_theirs']}, McNemar p {t['mcnemar_p']:.3f}, differing completions "
                  f"{t['differing_completions']} -> {t['status']}")
    for note in summary.get("notes", []):
        print(f"  note: {note}")
    reasons = summary.get("not_gated_because") or []
    print(f"RESULT: {summary['result']}" + (" (no gate ran: " + "; ".join(reasons) + ")" if reasons else ""))


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point; returns the exit code (0 no FAIL, 1 a FAIL or an input error, 2 usage or an --out that holds
    another model's, revision's, protocol's or adapter's result; module docstring)."""
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be >= 1")
    if args.cross_check_lm_eval and args.protocol != "lm_eval_5shot":
        parser.error("--cross-check-lm-eval applies to the lm_eval_5shot protocol")
    if args.cross_check_lm_eval and args.backend != "vllm":
        parser.error("--cross-check-lm-eval needs the vllm backend")
    try:
        baselines = load_yaml(args.baselines) or {}
    except OSError as err:
        print(f"error: cannot read {args.baselines}: {err}", file=sys.stderr)
        return 1
    entry = (baselines.get("models") or {}).get(args.model) or {}
    revision = args.revision or entry.get("revision")
    adapter = args.adapter
    if adapter is not None and not (adapter / "adapter_config.json").is_file():
        print(f"error: {adapter} is not a PEFT adapter directory", file=sys.stderr)
        return 1
    out = args.out or default_output(args.model, args.protocol, adapter, args.limit)
    if out.exists() and not args.force:
        conflicts = _recorded_conflicts(out, model=args.model, revision=revision, protocol=args.protocol,
                                        adapter=adapter)
        if conflicts:
            details = ", ".join(f"{key}: file {old!r} vs this run {new!r}" for key, (old, new) in conflicts.items())
            print(f"error: {out} holds another result ({details}); pass another --out, or --force to replace it",
                  file=sys.stderr)
            return 2
    try:
        gsm = load_gsm8k_task(limit=args.limit)
        generator: Any
        if args.backend == "vllm":
            generator = VllmGenerator(
                args.model,
                revision=revision,
                dtype="bfloat16",
                seed=LM_EVAL_ENGINE_SEED,
                gpu_memory_utilization=args.gpu_memory_utilization,
                max_model_len=args.max_model_len,
                enable_lora=adapter is not None,
                max_lora_rank=args.max_lora_rank,
                enforce_eager=args.enforce_eager,
                attention_backend=args.attention_backend,
            )
        else:
            generator = FakeGenerator(script=_fake_gsm8k_script, name="gsm8k-constant-42")
        tokenizer = generator.tokenizer if isinstance(generator, VllmGenerator) else None
        notes: list[str] = []
        installed = package_versions().get("lm-eval")
        if installed != LM_EVAL_VERSION:
            notes.append(f"lm-eval {installed} is installed; the protocol and its anchors are for {LM_EVAL_VERSION}")
        try:
            if args.protocol == "lm_eval_5shot":
                eos = lm_eval_eos(tokenizer) if tokenizer is not None else QWEN_EOS_TEXT
                run = run_lm_eval_5shot(generator, gsm, eos=eos, lora_path=adapter)
            else:
                render = _qwen_renderer(tokenizer, notes)
                run = run_qwen_chat_0shot(generator, gsm.docs, render=render, lora_path=adapter)
            generator_description = generator.describe()
        finally:
            generator.close()
        notes.extend(run.notes)
        accuracy = {metric: binomial_summary(sum(v), len(v)) for metric, v in run.correct.items()}
        gate = gate_checks(
            baselines,
            model=args.model,
            protocol=args.protocol,
            accuracy_points={m: 100.0 * a["accuracy"] for m, a in accuracy.items()},
            limit=args.limit,
            adapter=None if adapter is None else str(adapter),
            revision=revision,
        )
        dataset = dataset_check(baselines, gsm)
        cross = None
        if args.cross_check_lm_eval:
            parity = baselines.get("parity") or {}
            lm_samples = run_lm_eval_reference(
                args.model,
                revision=revision,
                adapter=adapter,
                limit=args.limit,
                gpu_memory_utilization=args.gpu_memory_utilization,
                max_model_len=args.max_model_len,
                max_lora_rank=args.max_lora_rank,
                enforce_eager=args.enforce_eager,
                attention_backend=args.attention_backend,
            )
            cross = compare_with_lm_eval(
                run,
                gsm,
                lm_samples,
                max_abs_diff=float(parity.get("max_abs_diff_points", 1.0)),
                max_differing_share=float(parity.get("max_differing_completion_share", 0.02)),
            )
        reference = None
        if args.reference_result is not None:
            prior = read_json(args.reference_result)
            if prior.get("protocol") != args.protocol:
                raise Gsm8kInputError(
                    f"{args.reference_result} is a {prior.get('protocol')} result, not {args.protocol}"
                )
            max_diff = args.max_abs_diff
            if max_diff is None:
                max_diff = float((baselines.get("lora_parity") or {}).get("max_abs_diff_points", 0.5))
            reference = compare_with_reference(run, _read_items(_items_path(args.reference_result)), max_diff)
            reference["reference"] = str(args.reference_result)
    except (Gsm8kInputError, Gsm8kProtocolError, FileNotFoundError) as err:
        # expected problems with the inputs or the installed lm-eval; anything else keeps its traceback
        logger.error("GSM8K evaluation stopped: %s", err)
        print(f"error: {err}", file=sys.stderr)
        return 1
    result, not_gated_because = overall_result(gate, dataset, (cross, reference))
    summary = {
        "protocol": args.protocol,
        "model": args.model,
        "revision": revision,
        "adapter": None if adapter is None else str(adapter),
        "adapter_resolved": None if adapter is None else str(adapter.resolve()),
        "limit": args.limit,
        "n": len(run.items),
        "accuracy": accuracy,
        "gate": gate,
        "dataset": dataset,
        "cross_check": cross,
        "reference_comparison": reference,
        "settings": run.settings,
        "diagnostics": run.diagnostics,
        "notes": notes,
        "versions": {
            "python": platform.python_version(),
            "packages": package_versions(),
            "git": git_state(Path(__file__).resolve().parents[2]),
            "generator": generator_description,
            "lm_eval_expected": LM_EVAL_VERSION,
        },
        "result": result,
        "not_gated_because": not_gated_because,
        "created_utc": utc_now_iso(),
    }
    write_jsonl(_items_path(out), run.items)
    write_json(out, summary)
    _print_report(summary)
    print(f"wrote {out}")
    return 1 if summary["result"] == "FAIL" else 0


def _qwen_renderer(tokenizer: Any, notes: list[str]) -> Callable[[str], str]:
    """The model's chat template with a generation prompt; for Qwen2.5 it must equal qwen25-math-cot."""
    if tokenizer is None:
        return qwen_reference_prompt

    def render(question: str) -> str:
        return tokenizer.apply_chat_template(qwen_messages(question), tokenize=False, add_generation_prompt=True)

    probe = "What is 1 + 1?"
    if render(probe) != qwen_reference_prompt(probe):
        notes.append("the chat template differs from Qwen2.5-Math's qwen25-math-cot prompt; the template is used")
    return render


if __name__ == "__main__":
    sys.exit(main())
