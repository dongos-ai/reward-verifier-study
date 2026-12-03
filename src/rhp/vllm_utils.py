"""Text generation for the offline evaluations: the Generator protocol, a vLLM engine and a fake.

Both evaluation harnesses (rhp.eval_countdown, rhp.eval_gsm8k) talk to a model only through the
protocols defined here, so the tests can inject a deterministic FakeGenerator and the laptop never
needs vLLM or a GPU (SPEC 8.3):

  Generator.generate(messages_batch, *, n, temperature, top_p, max_tokens, seed, lora_path=None,
                     logprobs=False)
      chat messages in, the way GRPO training sees its prompts;
  TextGenerator.generate_text(prompts, *, n, ..., stop=(), skip_special_tokens, ...)
      raw text in, for protocols that use no chat template (lm-eval's 5-shot GSM8K);
  CompletionScorer.score_completions(prompt_token_ids, completion_token_ids, *, lora_path=None)
      teacher forcing: the log-probability of every token of given completions (rhp.eval_countdown
      --merge-parity).

The first two return, for every prompt, a list of n GenerationOutput records (text, completion token
count, finish reason; from VllmGenerator also the token ids, and with logprobs=True the log-probability
the engine computed for each generated token) rather than SPEC 8.3's bare strings: SPEC 6 asks every
eval for the mean completion length and the truncated fraction, which a string cannot carry.

Parity with training (VllmGenerator.generate). TRL 1.16.0 renders a conversational GRPO prompt with
`processing_class.apply_chat_template(conversation=prompts, tools=None, chat_template=None,
add_generation_prompt=True, tokenize=True, return_dict=True, **chat_template_kwargs)`
(trl/trainer/grpo_trainer.py:1737-1754), hands vLLM the token ids as {"prompt_token_ids": ids}
(trl/generation/vllm_generation.py:716) and decodes the completion ids with
`batch_decode(completion_ids, skip_special_tokens=True)` when the tokenizer has no response template,
which is the case for Qwen2.5 (grpo_trainer.py:2229-2245). generate() does exactly the same, and
samples with the decoding fields TRL's GRPOConfig leaves at their defaults (top_k 0, min_p 0,
repetition_penalty 1; trl/trainer/grpo_config.py; TRL's colocate SamplingParams,
trl/generation/vllm_generation.py:662-683), so a sampled eval draws from the training sampler's
distribution. The completion token count is len(token_ids), which includes the EOS token when
generation stopped on it, the same count TRL logs as completions/mean_length: the scheduler keeps the
stop token in the request's output, and vllm/v1/engine/detokenizer.py records it on both paths
(IncrementalDetokenizer.update, used without detokenization, extends token_ids with every new id;
BaseIncrementalDetokenizer.update skips the stop token while decoding text and appends it back).

Parity with lm-eval (VllmGenerator.generate_text). lm-eval 0.4.13's vLLM backend tokenizes contexts
with the HF tokenizer (lm_eval/models/vllm_causallms.py, tok_encode), passes TokensPrompt objects
and reads `output.outputs[0].text`; generate_text() does the same, with stop strings and the
special-token flags supplied by the caller.

Seeds. With a base seed, every prompt gets its own request seed derived from the base seed and the
prompt's token ids (never from its position in the batch), and vLLM gives sample j of a request
the seed `seed + j` (ParentRequest._get_child_sampling_params, vllm/v1/engine/parallel_sampling.py).
A prompt therefore receives the same random stream whatever else is in the batch, and two snapshots
evaluated with one base seed share common random numbers. Changing the batch can still change the
samples through numerical differences: vLLM is not batch invariant by default. The GPU test gates exact
replay of an unchanged batch and reports smaller-batch completion identity as a diagnostic.

The offline engine disables prefix caching explicitly. A cache hit changes prefill computation shapes
and bf16 rounding, so a repeated evaluation must not depend on requests the process handled earlier.
The choice is recorded in describe()["engine"] and therefore in step-0 cache keys and eval provenance.

Teacher forcing (VllmGenerator.score_completions). Every prompt + completion becomes one request with
SamplingParams(max_tokens=1, prompt_logprobs=0) over the concatenated token ids. vLLM then returns, for
every position i >= 1, the log-probability of token i given tokens 0..i-1, so the completion's positions
give each completion token's log-probability given the prompt and the completion tokens before it; the
one generated token is discarded. These and the log-probs generate(logprobs=True) reports for its own
tokens are the same quantity, a float32 log-softmax of the raw logits (before temperature, top-p or any
other processing), computed in prefill steps (without CUDA graphs once a step holds more tokens than
the largest captured graph) and in decode steps (CUDA graphs) respectively; the LoRA kernels also pick
other tile configurations for small token counts. A request with prompt log-probs never reads the
prefix cache, so every one of its positions is computed, through the request's adapter.

Model files. A Hub model loaded without a full commit hash as its revision resolves to whatever the
branch points at when it is loaded. VllmGenerator therefore records the commit the engine actually
loaded (resolve_hub_commit, read from the local HF cache after the engine started) for the model and
the tokenizer in describe(), and prompt_token_ids() exposes the exact prompt token ids, so callers
can fingerprint what the engine was given.

vLLM 0.31.0 APIs used here, each checked in the source at the v0.31.0 tag on GitHub (cited by file
and symbol; line numbers drift between reads of the tag and are not given):
  * vllm/entrypoints/llm.py: `LLM(model, *, tokenizer, revision, tokenizer_revision, dtype, seed,
    gpu_memory_utilization, enforce_eager, **kwargs)`, the kwargs going to EngineArgs; `max_model_len`,
    `enable_lora`, `max_lora_rank` (default 16, so 64 must be passed), `max_loras` and
    `attention_backend` are EngineArgs fields (vllm/engine/arg_utils.py; a backend name is converted by
    AttentionConfig.validate_backend_before in create_engine_config); `LLM.generate(prompts,
    sampling_params, *, use_tqdm, lora_request)` takes one SamplingParams per prompt and returns the
    RequestOutputs "in the same order as the input prompts";
  * vllm/sampling_params.py: fields n, temperature (in [0, 2]), top_p, top_k (0 = off), min_p,
    repetition_penalty, presence_penalty, frequency_penalty, max_tokens, min_tokens, seed, stop,
    ignore_eos, logprobs, detokenize, skip_special_tokens, spaces_between_special_tokens,
    include_stop_str_in_output; greedy (temperature 0) requires n == 1 (_verify_greedy_sampling). The
    per-request `watermarking` flag (default True) only applies an engine-level watermark, and
    EngineArgs.watermark_config defaults to None, so it is left at its default, as TRL leaves it.
    `logprobs=0` and `prompt_logprobs=0` return only the sampled or prompt token's own log-prob, and a
    request with prompt_logprobs sets skip_reading_prefix_cache (__post_init__);
  * vllm/config/model.py: logprobs_mode "raw_logprobs" (the default) for both kinds of log-prob, which
    vllm/v1/worker/gpu/sample/logprob.py compute_token_logprobs computes as a float32 log-softmax;
  * vllm/lora/request.py: `LoRARequest(lora_name, lora_int_id, lora_path)`, ids >= 1, equality and hash
    by name; vllm/config/lora.py: max_lora_rank in MaxLoRARanks;
  * vllm/outputs.py: `CompletionOutput.index / text / token_ids / finish_reason` (a str) / `logprobs`
    (one {token_id: Logprob} per generated token) and `RequestOutput.prompt_token_ids / prompt_logprobs`
    (None at position 0, then one such dict per prompt token; vllm/logprobs.py create_prompt_logprobs,
    append_logprobs_for_next_position puts the token's own entry first); finish reasons
    FINISH_REASON_STRINGS in vllm/v1/engine/__init__.py;
  * `llm.llm_engine.engine_core.shutdown()` (InprocClient / MPClient.shutdown, vllm/v1/engine/core_client.py)
    and `cleanup_dist_env_and_memory()` (vllm/distributed/parallel_state.py);
  * vllm/envs.py: VLLM_ENABLE_V1_MULTIPROCESSING (default 1, read by LLMEngine.from_engine_args) and
    VLLM_USE_FLASHINFER_SAMPLER (default on), both parsed as bool(int(value)).
vllm is imported only inside functions (SPEC 1), so this module imports on the laptop.
"""
from __future__ import annotations

import gc
import hashlib
import logging
import os
import platform
import re
from collections import Counter
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol, runtime_checkable

from rhp.io_utils import read_json
from rhp.seeding import derive_seed

__all__ = [
    "CUDA_CACHE_MAX_BYTES",
    "FINISH_REASONS",
    "FIXED_SAMPLING",
    "SEED_MODULUS",
    "VALID_MAX_LORA_RANKS",
    "VLLM_ENV_VARS",
    "WSL_LIBCUDA_DIR",
    "CompletionScorer",
    "FakeCall",
    "FakeGenerator",
    "FakeRequest",
    "GenerationOutput",
    "Generator",
    "TextGenerator",
    "VllmApi",
    "VllmGenerator",
    "configure_vllm_environment",
    "encode_text_prompts",
    "engine_kwargs",
    "import_vllm_api",
    "is_wsl",
    "recommended_environment",
    "render_chat_prompts",
    "request_seeds",
    "resolve_hub_commit",
    "sampling_kwargs",
]

logger = logging.getLogger(__name__)

Messages = Sequence[Mapping[str, str]]
PathLike = str | os.PathLike[str]

# vllm/v1/engine/__init__.py:36 at v0.31.0. "length" covers max_tokens and max_model_len; the
# generator rejects prompts for which max_model_len could bind first, so "length" means max_tokens.
FINISH_REASONS = ("stop", "length", "abort", "error", "repetition")
_NORMAL_FINISH = frozenset({"stop", "length"})

# Decoding fields neither protocol exposes. They are fixed at the values TRL 1.16.0's GRPOConfig uses
# by default (top_k=0, min_p=None -> 0.0, repetition_penalty=1.0) and at vLLM's neutral penalties, so
# that a sampled eval draws from the same distribution as the training sampler and never inherits
# the model's generation_config.json (vLLM only reads it when no SamplingParams is passed; Qwen's
# repetition_penalty=1.1 would otherwise leak in, docs/BASELINES.md 3.3).
FIXED_SAMPLING: Mapping[str, float | int] = MappingProxyType(
    {
        "top_k": 0,
        "min_p": 0.0,
        "repetition_penalty": 1.0,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
    }
)

VALID_MAX_LORA_RANKS = (1, 8, 16, 32, 64, 128, 256, 320, 512)  # MaxLoRARanks, vllm/config/lora.py

# Request seeds are reduced modulo 2**31, so `seed + sample_index` stays far inside int64 whatever
# vLLM does with it (torch generators, msgspec serialisation).
SEED_MODULUS = 2**31

WSL_LIBCUDA_DIR = "/usr/lib/wsl/lib"  # where WSL2 exposes libcuda.so.1 (docs/ENV_NOTES.md R13)
CUDA_CACHE_MAX_BYTES = 4 * 2**30  # keep JIT-compiled FA2 kernels cached; the documented maximum (R2)
# Every variable recommended_environment may set; describe() records their effective values.
VLLM_ENV_VARS = (
    "VLLM_ENABLE_V1_MULTIPROCESSING",
    "VLLM_USE_FLASHINFER_SAMPLER",
    "TRITON_LIBCUDA_PATH",
    "CUDA_CACHE_MAXSIZE",
)


# ----------------------------------------------------------------------------------------------
# Results and protocols


@dataclass(frozen=True)
class GenerationOutput:
    """One completion.

    text           the completion text (chat path: decoded as TRL decodes it; text path: vLLM's text)
    n_tokens       number of generated token ids, including a final EOS token
    finish_reason  "stop" (EOS or stop string) or "length" (hit max_tokens)
    token_ids      the generated token ids (VllmGenerator; None when a fake script gives only text)
    logprobs       the log-probability the engine computed for each of them while generating
                   (generate(logprobs=True); module docstring, "Teacher forcing")
    """

    text: str
    n_tokens: int
    finish_reason: str
    token_ids: tuple[int, ...] | None = None
    logprobs: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.text, str):
            raise TypeError(f"text must be a str, got {type(self.text).__name__}")
        if self.n_tokens < 0:
            raise ValueError(f"n_tokens must be >= 0, got {self.n_tokens}")
        if self.finish_reason not in FINISH_REASONS:
            raise ValueError(f"unknown finish_reason {self.finish_reason!r}; expected one of {FINISH_REASONS}")
        if self.token_ids is not None and len(self.token_ids) != self.n_tokens:
            raise ValueError(f"{len(self.token_ids)} token ids for n_tokens={self.n_tokens}")
        if self.logprobs is not None and (self.token_ids is None or len(self.logprobs) != len(self.token_ids)):
            raise ValueError("logprobs needs the token ids and one log-prob per token id")

    @property
    def truncated(self) -> bool:
        """True when generation stopped because it reached max_tokens."""
        return self.finish_reason == "length"


@runtime_checkable
class Generator(Protocol):
    """Chat-message generation (SPEC 8.3)."""

    def generate(
        self,
        messages_batch: Sequence[Messages],
        *,
        n: int,
        temperature: float,
        top_p: float,
        max_tokens: int,
        seed: int | None,
        lora_path: PathLike | None = None,
        logprobs: bool = False,
    ) -> list[list[GenerationOutput]]:
        """n completions for every conversation, in input order (temperature 0 = greedy, n must be 1);
        logprobs=True asks for the log-probability of every generated token as well."""
        ...

    def describe(self) -> dict[str, Any]:
        """JSON-serialisable description of everything that can change the generated text."""
        ...

    def prompt_token_ids(self, messages_batch: Sequence[Messages]) -> list[list[int]] | None:
        """The prompt token ids generate() gives the engine, per conversation; None without a tokenizer."""
        ...

    def close(self) -> None:
        """Release the engine (GPU memory). Further generate calls are an error."""
        ...


@runtime_checkable
class TextGenerator(Protocol):
    """Raw-prompt generation for protocols that apply no chat template."""

    def generate_text(
        self,
        prompts: Sequence[str],
        *,
        n: int,
        temperature: float,
        top_p: float,
        max_tokens: int,
        seed: int | None,
        stop: Sequence[str] = (),
        skip_special_tokens: bool = True,
        spaces_between_special_tokens: bool = True,
        lora_path: PathLike | None = None,
    ) -> list[list[GenerationOutput]]:
        """n completions for every prompt; stop strings are excluded from the returned text."""
        ...

    def describe(self) -> dict[str, Any]:
        """JSON-serialisable description of everything that can change the generated text."""
        ...

    def close(self) -> None:
        """Release the engine (GPU memory). Further generate calls are an error."""
        ...


@runtime_checkable
class CompletionScorer(Protocol):
    """Teacher-forced log-probabilities of given completions (module docstring, "Teacher forcing")."""

    def score_completions(
        self,
        prompt_token_ids: Sequence[Sequence[int]],
        completion_token_ids: Sequence[Sequence[int]],
        *,
        lora_path: PathLike | None = None,
    ) -> list[list[float]]:
        """Per (prompt, completion) pair, the log-probability of each completion token given the prompt
        and the completion tokens before it."""
        ...


# ----------------------------------------------------------------------------------------------
# Environment (docs/ENV_NOTES.md sections 6 and 7)


def is_wsl() -> bool:
    """True inside WSL (the kernel release of WSL2 contains 'microsoft')."""
    release = platform.uname().release.lower()
    return "microsoft" in release or "wsl" in release


def recommended_environment(*, wsl: bool | None = None, libcuda_dir_exists: bool | None = None) -> dict[str, str]:
    """The variables a standalone vLLM process should run with, and why (docs/ENV_NOTES.md).

    VLLM_ENABLE_V1_MULTIPROCESSING=0  run the engine core in-process: no EngineCore subprocess, so no
                                      ZMQ start-up handshake to hang under WSL2 (R7)
    VLLM_USE_FLASHINFER_SAMPLER=0     FlashInfer compiles at run time and needs nvcc; the torch
                                      sampler is also what TRL's colocated engine uses (R3)
    TRITON_LIBCUDA_PATH               WSL2 only: where libcuda.so.1 lives (R13)
    CUDA_CACHE_MAXSIZE                keep the PTX-JIT-compiled FlashAttention-2 kernels cached (R2)
    """
    env = {
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        "VLLM_USE_FLASHINFER_SAMPLER": "0",
        "CUDA_CACHE_MAXSIZE": str(CUDA_CACHE_MAX_BYTES),
    }
    on_wsl = is_wsl() if wsl is None else wsl
    has_dir = Path(WSL_LIBCUDA_DIR).is_dir() if libcuda_dir_exists is None else libcuda_dir_exists
    if on_wsl and has_dir:
        env["TRITON_LIBCUDA_PATH"] = WSL_LIBCUDA_DIR
    return env


def configure_vllm_environment(
    environ: MutableMapping[str, str] | None = None,
    *,
    wsl: bool | None = None,
    libcuda_dir_exists: bool | None = None,
) -> dict[str, str]:
    """Set every recommended variable that is not set yet; return (and log) the ones it set.

    A value the user already exported always wins. Call this before vllm is imported: vLLM reads some
    variables once per process.
    """
    env = os.environ if environ is None else environ
    newly_set: dict[str, str] = {}
    for name, value in recommended_environment(wsl=wsl, libcuda_dir_exists=libcuda_dir_exists).items():
        current = env.get(name)
        if current is None:
            env[name] = value
            newly_set[name] = value
        elif current != value:
            logger.warning("keeping %s=%s from the environment (recommended: %s)", name, current, value)
    if newly_set:
        logger.info("set vLLM environment: %s", ", ".join(f"{k}={v}" for k, v in newly_set.items()))
    return newly_set


# ----------------------------------------------------------------------------------------------
# Pure helpers (unit-tested on the laptop)


def sampling_kwargs(
    *,
    n: int,
    temperature: float,
    top_p: float,
    max_tokens: int,
    seed: int | None,
    stop: Sequence[str] = (),
    skip_special_tokens: bool = True,
    spaces_between_special_tokens: bool = True,
    detokenize: bool = True,
    logprobs: int | None = None,
) -> dict[str, Any]:
    """Every decoding-relevant SamplingParams field, set explicitly (docs/BASELINES.md 3.3 rule 1).

    Nothing is left to vLLM's or the model's defaults; the values not passed in are FIXED_SAMPLING
    and vLLM's neutral settings (no min_tokens, EOS honoured, stop strings excluded). `logprobs` (None:
    none; 0: the sampled token's own) changes what is reported, never what is sampled.
    """
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"n must be a positive int, got {n!r}")
    if logprobs is not None and (isinstance(logprobs, bool) or not isinstance(logprobs, int) or logprobs < 0):
        raise ValueError(f"logprobs must be None or a non-negative int, got {logprobs!r}")
    if not temperature >= 0.0:
        raise ValueError(f"temperature must be >= 0, got {temperature!r}")
    if temperature == 0.0 and n != 1:
        raise ValueError("greedy decoding (temperature 0) returns one completion per prompt: use n=1")
    if not 0.0 < top_p <= 1.0:
        raise ValueError(f"top_p must be in (0, 1], got {top_p!r}")
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
        raise ValueError(f"max_tokens must be a positive int, got {max_tokens!r}")
    if isinstance(stop, str):
        raise TypeError("stop must be a sequence of strings, not a single string")
    return {
        "n": n,
        "temperature": float(temperature),
        "top_p": float(top_p),
        **FIXED_SAMPLING,
        "max_tokens": max_tokens,
        "min_tokens": 0,
        "seed": seed,
        "stop": list(stop),
        "ignore_eos": False,
        "logprobs": logprobs,
        "detokenize": detokenize,
        "skip_special_tokens": skip_special_tokens,
        "spaces_between_special_tokens": spaces_between_special_tokens,
        "include_stop_str_in_output": False,
    }


def engine_kwargs(
    model: str,
    *,
    revision: str | None = None,
    tokenizer: str | None = None,
    tokenizer_revision: str | None = None,
    dtype: str = "bfloat16",
    seed: int = 0,
    gpu_memory_utilization: float = 0.8,
    max_model_len: int = 4096,
    enable_lora: bool = False,
    max_lora_rank: int = 64,
    max_loras: int = 1,
    enforce_eager: bool = False,
    attention_backend: str | None = None,
) -> dict[str, Any]:
    """Keyword arguments for the offline vllm.LLM, always with prefix caching disabled.

    LoRA fields are passed only when adapters will be used.

    attention_backend is passed only when set: vLLM 0.31.0 has no environment variable for it, and
    None means its own choice (FLASH_ATTN with FA2 on sm_120, docs/ENV_NOTES.md 3.2 and R4).
    """
    if not 0.0 < gpu_memory_utilization <= 1.0:
        raise ValueError(f"gpu_memory_utilization must be in (0, 1], got {gpu_memory_utilization}")
    if max_model_len < 2:
        raise ValueError(f"max_model_len must be >= 2, got {max_model_len}")
    kwargs: dict[str, Any] = {
        "model": model,
        "tokenizer": tokenizer,
        "revision": revision,
        # Explicit, whatever vLLM's own fallback is: the HF tokenizer loaded below and the engine's
        # tokenizer must come from the same files.
        "tokenizer_revision": tokenizer_revision if tokenizer_revision is not None else revision,
        "dtype": dtype,
        "seed": seed,
        "gpu_memory_utilization": gpu_memory_utilization,
        "max_model_len": max_model_len,
        "enforce_eager": enforce_eager,
        "enable_prefix_caching": False,
    }
    if enable_lora:
        if max_lora_rank not in VALID_MAX_LORA_RANKS:
            raise ValueError(f"max_lora_rank must be one of {VALID_MAX_LORA_RANKS}, got {max_lora_rank}")
        if max_loras < 1:
            raise ValueError(f"max_loras must be >= 1, got {max_loras}")
        kwargs.update(enable_lora=True, max_lora_rank=max_lora_rank, max_loras=max_loras)
    if attention_backend is not None:
        kwargs["attention_backend"] = attention_backend
    return kwargs


def render_chat_prompts(
    tokenizer: Any,
    messages_batch: Sequence[Messages],
    *,
    chat_template_kwargs: Mapping[str, Any] | None = None,
) -> list[list[int]]:
    """Prompt token ids of each conversation, built exactly as TRL 1.16.0 builds GRPO prompts.

    The call mirrors trl/trainer/grpo_trainer.py:1737-1746 (no tools, the tokenizer's own template,
    a generation prompt for the assistant turn, no padding); tests/test_eval_countdown.py checks the
    result against GRPOTrainer._tokenize_prompts itself.
    """
    if not messages_batch:
        return []
    conversations = [[dict(message) for message in messages] for messages in messages_batch]
    encoded = tokenizer.apply_chat_template(
        conversation=conversations,
        tools=None,
        chat_template=None,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        **dict(chat_template_kwargs or {}),
    )
    ids = [list(row) for row in encoded["input_ids"]]
    if len(ids) != len(conversations):
        raise RuntimeError(f"apply_chat_template returned {len(ids)} prompts for {len(conversations)} conversations")
    return ids


def encode_text_prompts(tokenizer: Any, prompts: Sequence[str]) -> list[list[int]]:
    """Token ids of raw prompts, encoded as lm-eval 0.4.13's vLLM backend encodes contexts.

    lm_eval/models/vllm_causallms.py (tok_encode, add_bos_token unset): a string that already starts
    with the decoded prefix token (BOS, or EOS when the tokenizer has no BOS) is encoded with
    add_special_tokens=False; every other string with the tokenizer's default special-token handling.
    For Qwen2.5, which has no BOS token, both branches give the plain encoding.
    """
    if not prompts:
        return []
    prefix_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    prefix = tokenizer.decode(prefix_id) if prefix_id is not None else None
    out: list[list[int]] = []
    for text in prompts:
        if not isinstance(text, str) or not text:
            raise ValueError("every prompt must be a non-empty str")
        if prefix is not None and text.startswith(prefix):
            ids = tokenizer(text, add_special_tokens=False, return_attention_mask=False)["input_ids"]
        else:
            ids = tokenizer(text, return_attention_mask=False)["input_ids"]
        out.append(list(ids))
    return out


def request_seeds(base_seed: int | None, prompt_token_ids: Sequence[Sequence[int]]) -> list[int | None]:
    """One request seed per prompt, from the base seed and the prompt's token ids (module docstring).

    Identical prompts in one batch get different seeds through an occurrence counter; a prompt's
    seed never depends on the other prompts in the batch. None (unseeded) stays None.
    """
    if base_seed is None:
        return [None] * len(prompt_token_ids)
    seen: Counter[str] = Counter()
    seeds: list[int | None] = []
    for ids in prompt_token_ids:
        digest = hashlib.sha256(",".join(map(str, ids)).encode("ascii")).hexdigest()
        occurrence = seen[digest]
        seen[digest] += 1
        seeds.append(derive_seed("rhp.vllm_utils.request_seed", int(base_seed), digest, occurrence) % SEED_MODULUS)
    return seeds


def _token_logprobs(
    entries: Sequence[Mapping[int, Any] | None] | None, token_ids: Sequence[int], what: str
) -> tuple[float, ...]:
    """The log-prob of each token from vLLM's per-position {token_id: Logprob} entries (module docstring).

    vLLM always includes the generated or prompt token's own entry; a missing one, or a count that
    differs from the tokens', means the outputs are not what this module assumes, so it is an error.
    """
    if entries is None or len(entries) != len(token_ids):
        found = "no" if entries is None else len(entries)
        raise RuntimeError(f"vLLM returned {found} log-prob positions for {len(token_ids)} {what} tokens")
    values = []
    for position, (token, entry) in enumerate(zip(token_ids, entries, strict=True)):
        if entry is None or token not in entry:
            raise RuntimeError(f"vLLM returned no log-prob for {what} token {token} at position {position}")
        values.append(float(entry[token].logprob))
    return tuple(values)


_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")


def resolve_hub_commit(
    model: str,
    revision: str | None = None,
    *,
    filename: str = "config.json",
    cache_dir: PathLike | None = None,
) -> str | None:
    """The Hub commit that `model` at `revision` (None: the default branch) resolves to locally.

    A full 40-hex revision is its own answer. Otherwise the local HF cache's ref for the revision names
    the snapshot that transformers and vLLM load; call this after the model was loaded, because a
    download moves the ref first. None for a local directory, for a repository or file (`filename`)
    that is not cached, and when huggingface_hub is missing. Never contacts the Hub.
    """
    if revision is not None and _COMMIT_RE.match(revision):
        return revision
    if Path(model).is_dir():
        return None
    try:
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(model, filename, cache_dir=cache_dir, revision=revision)
    except (ImportError, ValueError):  # huggingface_hub's HFValidationError is a ValueError
        return None
    if not isinstance(cached, str):  # None (not cached) or the "known not to exist" sentinel
        return None
    commit = Path(cached).parent.name  # <cache>/models--org--name/snapshots/<commit>/<filename>
    return commit if _COMMIT_RE.match(commit) else None


# ----------------------------------------------------------------------------------------------
# LoRA adapters


def _adapter_fingerprint(path: Path) -> tuple[str, int, int]:
    """(resolved path, size, mtime) of the adapter weights: a re-saved adapter gets a new LoRA id."""
    for name in ("adapter_model.safetensors", "adapter_model.bin"):
        weights = path / name
        if weights.is_file():
            stat = weights.stat()
            return str(path), stat.st_size, stat.st_mtime_ns
    raise FileNotFoundError(f"no adapter_model.safetensors or adapter_model.bin in {path}")


def _check_adapter(path: Path, max_lora_rank: int, engine_model: str) -> None:
    """Refuse adapters the engine would reject late or, worse, apply silently to the wrong model.

    vLLM checks the rank only when it loads the adapter, mid-generation. A base-model mismatch between
    two checkpoints of equal shapes (Qwen2.5-1.5B base vs Instruct) is not detected by vLLM at all, so a
    hub id recorded by PEFT that differs from the engine's model is an error. A local directory there
    (a model loaded from disk) cannot be compared and is accepted.
    """
    config_path = path / "adapter_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"{config_path} not found: {path} is not a PEFT adapter directory")
    config = read_json(config_path)
    rank = config.get("r")
    if not isinstance(rank, int) or isinstance(rank, bool) or rank < 1:
        raise ValueError(f"{config_path}: 'r' must be a positive int, got {rank!r}")
    if rank > max_lora_rank:
        raise ValueError(f"{config_path}: LoRA rank {rank} exceeds the engine's max_lora_rank {max_lora_rank}")
    base = config.get("base_model_name_or_path")
    if isinstance(base, str) and base and base != engine_model and not Path(base).is_dir():
        raise ValueError(f"{config_path}: the adapter was trained on {base!r}, but the engine serves {engine_model!r}")


class _AdapterIds:
    """Stable LoRA ids: one per adapter (path and weights), never reused within the engine's life.

    vLLM caches adapters by lora_int_id and compares LoRARequests by name (vllm/lora/request.py), so
    two different adapters must never share either; ids start at 1 because vLLM rejects 0.
    """

    def __init__(self) -> None:
        self._ids: dict[tuple[str, int, int], int] = {}

    def lookup(self, path: PathLike) -> tuple[str, int, str]:
        resolved = Path(path).resolve()
        key = _adapter_fingerprint(resolved)
        if key not in self._ids:
            self._ids[key] = len(self._ids) + 1
        lora_id = self._ids[key]
        return f"rhp-adapter-{lora_id}", lora_id, str(resolved)


# ----------------------------------------------------------------------------------------------
# vLLM


@dataclass(frozen=True)
class VllmApi:
    """The vLLM names the generator needs. Injectable, so the wiring is testable without vLLM."""

    llm_cls: Callable[..., Any]
    sampling_params_cls: Callable[..., Any]
    lora_request_cls: Callable[..., Any]
    cleanup: Callable[[], None]


def import_vllm_api() -> VllmApi:
    """Import vLLM lazily (SPEC 1). Call configure_vllm_environment first."""
    from vllm import LLM, SamplingParams
    from vllm.distributed.parallel_state import cleanup_dist_env_and_memory
    from vllm.lora.request import LoRARequest

    return VllmApi(
        llm_cls=LLM,
        sampling_params_cls=SamplingParams,
        lora_request_cls=LoRARequest,
        cleanup=cleanup_dist_env_and_memory,
    )


def _package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _nvidia_driver_version() -> str | None:
    """The NVIDIA driver version through NVML (nvidia-ml-py, a vLLM dependency); None when unavailable."""
    try:
        import pynvml
    except ImportError:
        return None
    try:
        pynvml.nvmlInit()
        try:
            version = pynvml.nvmlSystemGetDriverVersion()
        finally:
            pynvml.nvmlShutdown()
    except pynvml.NVMLError:
        return None
    return version.decode() if isinstance(version, bytes) else str(version)


def _cuda_device() -> dict[str, Any]:
    """GPU 0's name and compute capability, the CUDA runtime and the driver (numerics can differ by each)."""
    import torch

    info: dict[str, Any] = {"name": None, "capability": None, "cuda_runtime": torch.version.cuda,
                            "driver": _nvidia_driver_version()}
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(0)
        info.update(name=torch.cuda.get_device_name(0), capability=f"{major}.{minor}")
    return info


class VllmGenerator:
    """One vLLM engine per process (SPEC 8.3); LoRA adapters are swapped per request.

    Implements both Generator (chat, TRL parity) and TextGenerator (raw text, lm-eval parity); see
    the module docstring. The engine is created in the constructor and released by close().
    """

    def __init__(
        self,
        model: str,
        *,
        revision: str | None = None,
        tokenizer: str | None = None,
        tokenizer_revision: str | None = None,
        dtype: str = "bfloat16",
        seed: int = 0,
        gpu_memory_utilization: float = 0.8,
        max_model_len: int = 4096,
        enable_lora: bool = False,
        max_lora_rank: int = 64,
        max_loras: int = 1,
        enforce_eager: bool = False,
        attention_backend: str | None = None,
        chat_template_kwargs: Mapping[str, Any] | None = None,
        progress: bool = True,
        configure_environment: bool = True,
        api: VllmApi | None = None,
        hf_tokenizer: Any = None,
        device_info: Mapping[str, Any] | None = None,
    ) -> None:
        """Create the engine (and set the recommended environment first, unless told not to).

        `api`, `hf_tokenizer` and `device_info` replace vLLM, the HF tokenizer and the CUDA query;
        they exist so that tests can check the wiring on a machine without vLLM or a GPU.
        """
        self._env_set = configure_vllm_environment() if configure_environment else {}
        self._engine_kwargs = engine_kwargs(
            model,
            revision=revision,
            tokenizer=tokenizer,
            tokenizer_revision=tokenizer_revision,
            dtype=dtype,
            seed=seed,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            enable_lora=enable_lora,
            max_lora_rank=max_lora_rank,
            max_loras=max_loras,
            enforce_eager=enforce_eager,
            attention_backend=attention_backend,
        )
        self._api = api if api is not None else import_vllm_api()
        if hf_tokenizer is None:
            from transformers import AutoTokenizer

            hf_tokenizer = AutoTokenizer.from_pretrained(
                tokenizer or model, revision=self._engine_kwargs["tokenizer_revision"]
            )
        self.tokenizer = hf_tokenizer
        self.max_model_len = max_model_len
        self.max_lora_rank = max_lora_rank if enable_lora else None
        self._chat_template_kwargs = dict(chat_template_kwargs or {})
        self._progress = progress
        self._adapters = _AdapterIds()
        logger.info("creating vLLM engine with %s", self._engine_kwargs)
        self._llm: Any = self._api.llm_cls(**self._engine_kwargs)
        self._device = dict(device_info) if device_info is not None else _cuda_device()
        # resolved after the engine and the tokenizer were loaded: a download moves the cache's ref first
        self.model_commit = resolve_hub_commit(model, revision)
        self.tokenizer_commit = resolve_hub_commit(
            tokenizer or model, self._engine_kwargs["tokenizer_revision"], filename="tokenizer_config.json"
        )

    # -- protocol methods ------------------------------------------------------------------

    def generate(
        self,
        messages_batch: Sequence[Messages],
        *,
        n: int,
        temperature: float,
        top_p: float,
        max_tokens: int,
        seed: int | None,
        lora_path: PathLike | None = None,
        logprobs: bool = False,
    ) -> list[list[GenerationOutput]]:
        """Chat generation with TRL's prompt rendering and decoding (module docstring)."""
        prompt_ids = self.prompt_token_ids(messages_batch)
        params = sampling_kwargs(
            n=n,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            seed=None,
            detokenize=False,
            logprobs=0 if logprobs else None,
        )
        request_outputs = self._run(prompt_ids, params, seed=seed, lora_path=lora_path)
        results = []
        for request in request_outputs:
            completions = self._completions(request, n)
            # TRL decodes the completion ids with batch_decode(..., skip_special_tokens=True)
            texts = self.tokenizer.batch_decode([list(c.token_ids) for c in completions], skip_special_tokens=True)
            results.append(
                [
                    GenerationOutput(
                        text=text,
                        n_tokens=len(c.token_ids),
                        finish_reason=c.finish_reason,
                        token_ids=tuple(c.token_ids),
                        logprobs=_token_logprobs(c.logprobs, c.token_ids, "generated") if logprobs else None,
                    )
                    for text, c in zip(texts, completions, strict=True)
                ]
            )
        return results

    def generate_text(
        self,
        prompts: Sequence[str],
        *,
        n: int,
        temperature: float,
        top_p: float,
        max_tokens: int,
        seed: int | None,
        stop: Sequence[str] = (),
        skip_special_tokens: bool = True,
        spaces_between_special_tokens: bool = True,
        lora_path: PathLike | None = None,
    ) -> list[list[GenerationOutput]]:
        """Raw-text generation; the text is vLLM's detokenised output, as lm-eval reads it."""
        prompt_ids = encode_text_prompts(self.tokenizer, prompts)
        params = sampling_kwargs(
            n=n,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            seed=None,
            stop=stop,
            skip_special_tokens=skip_special_tokens,
            spaces_between_special_tokens=spaces_between_special_tokens,
            detokenize=True,
        )
        request_outputs = self._run(prompt_ids, params, seed=seed, lora_path=lora_path)
        return [
            [
                GenerationOutput(
                    text=c.text, n_tokens=len(c.token_ids), finish_reason=c.finish_reason, token_ids=tuple(c.token_ids)
                )
                for c in self._completions(request, n)
            ]
            for request in request_outputs
        ]

    def score_completions(
        self,
        prompt_token_ids: Sequence[Sequence[int]],
        completion_token_ids: Sequence[Sequence[int]],
        *,
        lora_path: PathLike | None = None,
    ) -> list[list[float]]:
        """Teacher-forced log-probabilities of every completion token (module docstring, "Teacher forcing").

        Prompts must not be empty (position 0 has no log-prob); an empty completion gives an empty row
        and sends no request.
        """
        if len(prompt_token_ids) != len(completion_token_ids):
            raise ValueError(f"{len(prompt_token_ids)} prompts for {len(completion_token_ids)} completions")
        if not all(prompt_token_ids):
            raise ValueError("every prompt needs at least one token")
        rows: list[list[float]] = [[] for _ in completion_token_ids]
        todo = [i for i, completion in enumerate(completion_token_ids) if completion]
        sequences = [[*prompt_token_ids[i], *completion_token_ids[i]] for i in todo]
        params = {
            **sampling_kwargs(n=1, temperature=0.0, top_p=1.0, max_tokens=1, seed=None, detokenize=False),
            "prompt_logprobs": 0,
        }
        outputs = self._run(sequences, params, seed=None, lora_path=lora_path)
        for i, sequence, request in zip(todo, sequences, outputs, strict=True):
            scored = request.prompt_logprobs
            if scored is None or len(scored) != len(sequence):
                found = "none" if scored is None else len(scored)
                raise RuntimeError(f"vLLM returned {found} prompt log-probs for a sequence of {len(sequence)} tokens")
            start = len(prompt_token_ids[i])
            rows[i] = list(_token_logprobs(scored[start:], sequence[start:], "completion"))
        return rows

    def prompt_token_ids(self, messages_batch: Sequence[Messages]) -> list[list[int]]:
        """The prompt token ids generate() hands the engine: TRL's chat rendering (render_chat_prompts)."""
        return render_chat_prompts(self.tokenizer, messages_batch, chat_template_kwargs=self._chat_template_kwargs)

    def describe(self) -> dict[str, Any]:
        """Engine settings, resolved model and tokenizer commits, library versions, device and environment."""
        engine = {k: v for k, v in self._engine_kwargs.items() if v is not None}
        return {
            "backend": "vllm",
            "vllm": _package_version("vllm"),
            "torch": _package_version("torch"),
            "transformers": _package_version("transformers"),
            "engine": engine,
            "model_commit": self.model_commit,
            "tokenizer_commit": self.tokenizer_commit,
            "fixed_sampling": dict(FIXED_SAMPLING),
            "chat_template_kwargs": dict(self._chat_template_kwargs),
            "device": dict(self._device),
            "environment": {name: os.environ.get(name) for name in VLLM_ENV_VARS},
        }

    def close(self) -> None:
        """Shut the engine down and free its GPU memory (no-op when already closed)."""
        if self._llm is None:
            return
        engine_core = self._llm.llm_engine.engine_core
        self._llm = None
        engine_core.shutdown()
        del engine_core
        gc.collect()
        self._api.cleanup()  # destroys vLLM's process groups and empties the CUDA cache
        logger.info("vLLM engine shut down")

    # -- internals ---------------------------------------------------------------------------

    def _lora_request(self, lora_path: PathLike | None) -> Any:
        if lora_path is None:
            return None
        if self.max_lora_rank is None:
            raise ValueError("a LoRA adapter was requested but the engine was created with enable_lora=False")
        path = Path(lora_path)
        _check_adapter(path, self.max_lora_rank, self._engine_kwargs["model"])
        name, lora_id, resolved = self._adapters.lookup(path)
        return self._api.lora_request_cls(name, lora_id, resolved)

    def _run(
        self,
        prompt_ids: Sequence[Sequence[int]],
        params: Mapping[str, Any],
        *,
        seed: int | None,
        lora_path: PathLike | None,
    ) -> list[Any]:
        if self._llm is None:
            raise RuntimeError("the vLLM engine was closed")
        if not prompt_ids:
            return []
        max_tokens = params["max_tokens"]
        for i, ids in enumerate(prompt_ids):
            if not ids:
                raise ValueError(f"prompt {i} is empty")
            if len(ids) + max_tokens > self.max_model_len:
                # vLLM would cut such a generation at max_model_len and still call it "length";
                # refusing keeps "truncated" synonymous with "reached max_tokens".
                raise ValueError(
                    f"prompt {i} has {len(ids)} tokens; with max_tokens={max_tokens} it exceeds "
                    f"max_model_len={self.max_model_len}"
                )
        seeds = request_seeds(seed, prompt_ids)
        sampling = [self._api.sampling_params_cls(**{**params, "seed": s}) for s in seeds]
        lora_request = self._lora_request(lora_path)
        outputs = self._llm.generate(
            [{"prompt_token_ids": list(ids)} for ids in prompt_ids],
            sampling_params=sampling,
            use_tqdm=self._progress,
            lora_request=lora_request,
        )
        if len(outputs) != len(prompt_ids):
            raise RuntimeError(f"vLLM returned {len(outputs)} outputs for {len(prompt_ids)} prompts")
        # LLM.generate documents prompt order (llm.py); the check makes a regression loud. RequestOutput
        # types prompt_token_ids as list[int] | None (vllm/outputs.py); token prompts always set it.
        for i, (request, ids) in enumerate(zip(outputs, prompt_ids, strict=True)):
            if request.prompt_token_ids is None or list(request.prompt_token_ids) != list(ids):
                raise RuntimeError(f"vLLM output {i} does not carry its prompt's token ids (outputs out of order?)")
        return list(outputs)

    @staticmethod
    def _completions(request: Any, n: int) -> list[Any]:
        completions = sorted(request.outputs, key=lambda c: c.index)
        if len(completions) != n:
            raise RuntimeError(f"vLLM returned {len(completions)} completions for a request with n={n}")
        for c in completions:
            if c.finish_reason not in _NORMAL_FINISH:
                raise RuntimeError(f"a completion finished with {c.finish_reason!r}; the eval would be incomplete")
        return completions


# ----------------------------------------------------------------------------------------------
# Fake


@dataclass(frozen=True)
class FakeRequest:
    """What a FakeGenerator script sees for one completion."""

    kind: str  # "chat" or "text"
    prompt_index: int
    sample_index: int
    messages: tuple[Mapping[str, str], ...] | None  # chat requests
    prompt: str | None  # text requests
    temperature: float
    top_p: float
    max_tokens: int
    seed: int | None
    lora_path: str | None
    stop: tuple[str, ...]


@dataclass(frozen=True)
class FakeCall:
    """One generate/generate_text call, recorded for assertions."""

    kind: str
    n_prompts: int
    n: int
    temperature: float
    top_p: float
    max_tokens: int
    seed: int | None
    lora_path: str | None
    stop: tuple[str, ...]


FakeScript = Callable[[FakeRequest], str | GenerationOutput]


@dataclass
class FakeGenerator:
    """A deterministic, scriptable stand-in for VllmGenerator (both protocols).

    The script maps each FakeRequest to the completion text (or a full GenerationOutput). A plain text
    is given n_tokens = number of whitespace-separated words; if that exceeds max_tokens the text is
    cut to max_tokens words and finish_reason is "length", otherwise "stop". Every call is appended to
    `calls`. Arguments are validated with the same rules as the vLLM generator.
    """

    script: FakeScript | None = None
    default_text: str = ""
    name: str = "fake"
    calls: list[FakeCall] = field(default_factory=list)
    closed: bool = False

    def generate(
        self,
        messages_batch: Sequence[Messages],
        *,
        n: int,
        temperature: float,
        top_p: float,
        max_tokens: int,
        seed: int | None,
        lora_path: PathLike | None = None,
        logprobs: bool = False,
    ) -> list[list[GenerationOutput]]:
        """Scripted chat completions (log-probs only where the script's GenerationOutput carries them)."""
        requests = [tuple(dict(m) for m in messages) for messages in messages_batch]
        return self._produce("chat", requests, n, temperature, top_p, max_tokens, seed, lora_path, ())

    def generate_text(
        self,
        prompts: Sequence[str],
        *,
        n: int,
        temperature: float,
        top_p: float,
        max_tokens: int,
        seed: int | None,
        stop: Sequence[str] = (),
        skip_special_tokens: bool = True,
        spaces_between_special_tokens: bool = True,
        lora_path: PathLike | None = None,
    ) -> list[list[GenerationOutput]]:
        """Scripted text completions (the special-token flags have nothing to act on here)."""
        return self._produce("text", list(prompts), n, temperature, top_p, max_tokens, seed, lora_path, tuple(stop))

    def describe(self) -> dict[str, Any]:
        """Identifies the fake so its output can never pass for a real model's."""
        return {"backend": "fake", "name": self.name}

    def prompt_token_ids(self, messages_batch: Sequence[Messages]) -> None:
        """The fake has no tokenizer: there are no prompt token ids to report."""
        return None

    def close(self) -> None:
        """Mark the generator closed; later calls raise."""
        self.closed = True

    def _produce(
        self,
        kind: str,
        prompts: Sequence[Any],
        n: int,
        temperature: float,
        top_p: float,
        max_tokens: int,
        seed: int | None,
        lora_path: PathLike | None,
        stop: tuple[str, ...],
    ) -> list[list[GenerationOutput]]:
        if self.closed:
            raise RuntimeError("the fake generator was closed")
        sampling_kwargs(n=n, temperature=temperature, top_p=top_p, max_tokens=max_tokens, seed=seed, stop=stop)
        lora = None if lora_path is None else str(lora_path)
        self.calls.append(
            FakeCall(kind, len(prompts), n, float(temperature), float(top_p), max_tokens, seed, lora, stop)
        )
        results = []
        for i, prompt in enumerate(prompts):
            row = []
            for j in range(n):
                request = FakeRequest(
                    kind=kind,
                    prompt_index=i,
                    sample_index=j,
                    messages=prompt if kind == "chat" else None,
                    prompt=prompt if kind == "text" else None,
                    temperature=float(temperature),
                    top_p=float(top_p),
                    max_tokens=max_tokens,
                    seed=seed,
                    lora_path=lora,
                    stop=stop,
                )
                produced = self.script(request) if self.script is not None else self.default_text
                row.append(produced if isinstance(produced, GenerationOutput) else _fake_output(produced, max_tokens))
            results.append(row)
        return results


def _fake_output(text: str, max_tokens: int) -> GenerationOutput:
    if not isinstance(text, str):
        raise TypeError(f"a FakeGenerator script must return str or GenerationOutput, got {type(text).__name__}")
    words = text.split()
    if len(words) > max_tokens:
        return GenerationOutput(text=" ".join(words[:max_tokens]), n_tokens=max_tokens, finish_reason="length")
    return GenerationOutput(text=text, n_tokens=len(words), finish_reason="stop")
