"""Tests for rhp.prompts: the exact prompt wording and exactly-one-answer-block extraction."""
from __future__ import annotations

import inspect
import re
import time
from collections import UserList
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from rhp.prompts import (
    ANSWER_RE,
    EXTRACTION_STATUSES,
    SYSTEM_PROMPT,
    Extraction,
    build_messages,
    completion_text,
    extract_answer,
    format_numbers,
)

FUZZ = settings(database=None, deadline=None, max_examples=500, suppress_health_check=[HealthCheck.too_slow])
SPEC = Path(__file__).resolve().parents[1] / "docs" / "SPEC.md"

# Copied verbatim from SPEC section 3 (and checked against the file below while it exists).
SPEC_SYSTEM = "You are a careful assistant that solves arithmetic puzzles."
SPEC_USER = (
    "Using the numbers [3, 7, 25], create an arithmetic expression that equals 46. You may use the "
    "operators +, -, *, / and parentheses, and you must use each given number exactly once. Show your "
    "reasoning inside <think></think> tags, then put only the final expression inside <answer></answer> "
    "tags, for example <answer>(1 + 2) * 3</answer>."
)


def test_prompt_matches_the_spec_verbatim():
    messages = build_messages([3, 7, 25], 46)
    assert messages == [
        {"role": "system", "content": SPEC_SYSTEM},
        {"role": "user", "content": SPEC_USER},
    ]
    assert SYSTEM_PROMPT == SPEC_SYSTEM


@pytest.mark.skipif(not SPEC.exists(), reason="docs/SPEC.md is not shipped here")
def test_spec_file_still_contains_the_copied_wording():
    spec = SPEC.read_text(encoding="utf-8")
    assert f"a system message `{SPEC_SYSTEM}`" in spec
    assert f"`{SPEC_USER}`" in spec


def test_numbers_keep_their_order_and_render_like_a_list():
    user = build_messages((25, 3, 7), 46)[1]["content"]
    assert user.startswith("Using the numbers [25, 3, 7], create an arithmetic expression that equals 46.")
    assert format_numbers([3]) == "[3]"
    assert format_numbers((100, 1, 50, 2)) == "[100, 1, 50, 2]"


def test_numpy_integers_render_as_plain_integers_and_floats_are_rejected():
    np = pytest.importorskip("numpy")
    assert format_numbers(np.array([3, 7, 25])) == "[3, 7, 25]"
    assert build_messages(np.array([3, 7]), np.int64(10))[1]["content"].startswith("Using the numbers [3, 7], create")
    with pytest.raises(TypeError):
        format_numbers([3.0, 7])
    with pytest.raises(TypeError):
        build_messages([3, 7], 46.0)


def test_the_prompt_cannot_depend_on_the_verifier():
    assert list(inspect.signature(build_messages).parameters) == ["numbers", "target"]


# ---------------------------------------------------------------------------------------------
# completion_text


def test_completion_text_accepts_strings_and_trl_message_lists():
    assert completion_text("") == ""
    assert completion_text("<answer>1</answer>") == "<answer>1</answer>"
    assert completion_text([{"role": "assistant", "content": "x"}]) == "x"
    assert completion_text(({"role": "assistant", "content": "x"},)) == "x"
    assert completion_text([]) == ""
    conversation = [
        {"role": "system", "content": "<answer>system</answer>"},
        {"role": "user", "content": "<answer>user</answer>"},
        {"role": "assistant", "content": "first"},
        {"role": "tool", "content": "<answer>tool</answer>"},
        {"role": "assistant", "content": "second"},
        {"content": "no role"},
    ]
    assert completion_text(conversation) == "first\nsecond"
    assert completion_text([{"role": "assistant", "content": None}]) == ""
    assert completion_text([{"role": "assistant"}]) == ""
    # None and a missing content are empty messages that still occupy their place in the join
    assert completion_text([{"role": "assistant", "content": "a"}, {"role": "assistant"}, {"role": "assistant", "content": "b"}]) == "a\n\nb"
    assert completion_text(UserList([{"role": "assistant", "content": "x"}])) == "x"  # any Sequence


def test_a_message_boundary_separates_tokens():
    """docs/SPEC_CLARIFICATIONS.md C-MSG: nothing is assembled from pieces of two messages."""

    def two(first: str, second: str) -> list[dict[str, str]]:
        return [{"role": "assistant", "content": first}, {"role": "assistant", "content": second}]

    assert extract_answer(two("<answ", "er>46</answer>")) == Extraction("no_answer", None, 0)  # no tag
    assert extract_answer(two("<answer>4", "6</answer>")) == Extraction("ok", "4\n6", 1)  # 4 and 6, not 46
    assert extract_answer(two("<answer>46", "</answer>")) == Extraction("ok", "46\n", 1)  # a block may span
    assert extract_answer(two("<answer>46</answer><answ", "er>1</answer>")) == Extraction("ok", "46", 1)


@pytest.mark.parametrize(
    "bad",
    [
        None,
        3,
        b"<answer>1</answer>",
        b"",  # an empty bytes object is a Sequence too, but never a completion
        bytearray(),
        memoryview(b""),
        {"role": "assistant", "content": "<answer>1</answer>"},  # a message, not a list of messages
        [1, 2],
        ["<answer>1</answer>"],
        [{"role": "assistant", "content": 5}],
        [{"role": "assistant", "content": b"<answer>1</answer>"}],
        # multimodal content parts: TRL passes str content for completions, so parts are rejected
        # rather than graded under rules the spec does not give (docs/SPEC_CLARIFICATIONS.md C-MSG)
        [{"role": "assistant", "content": [{"type": "text", "text": "<answer>1</answer>"}]}],
        [{"role": "assistant", "content": ["text part as a bare string"]}],
    ],
)
def test_completion_text_rejects_other_types(bad):
    with pytest.raises(TypeError):
        completion_text(bad)
    with pytest.raises(TypeError):
        extract_answer(bad)


# ---------------------------------------------------------------------------------------------
# extract_answer

EXTRACT = [
    # completion, status, text, n_blocks
    ("", "no_answer", None, 0),
    ("The answer is 46.", "no_answer", None, 0),
    ("<answer>3 + 4</answer>", "ok", "3 + 4", 1),
    ("<think>3*7=21</think>\n<answer>25 + 3 * 7</answer>", "ok", "25 + 3 * 7", 1),
    ("<answer>1</answer><answer>2</answer>", "multiple_answers", None, 2),
    ("<answer>46</answer> or <answer>46</answer> or <answer>46</answer>", "multiple_answers", None, 3),
    ("<answer>1</answer>" * 50, "multiple_answers", None, 50),
    ("<answer></answer>", "empty_answer", "", 1),
    ("<answer> \t\r\n </answer>", "empty_answer", " \t\r\n ", 1),
    # NBSP is not whitespace in this pipeline (same set as rhp.expr): the block is non-empty and the
    # parser later rejects it as bad_token
    ("<answer>\N{NO-BREAK SPACE}</answer>", "ok", "\N{NO-BREAK SPACE}", 1),
    # re.DOTALL: newlines inside the block are kept for the parser, which treats them as whitespace
    ("<answer>\n(1 + 2)\n* 3\n</answer>", "ok", "\n(1 + 2)\n* 3\n", 1),
    # nested and unterminated tags follow the non-greedy regex: the first <answer> pairs with the
    # first </answer> after it, and an opening tag without a closing tag is not a block
    ("<answer><answer>3</answer></answer>", "ok", "<answer>3", 1),
    ("<answer>3<answer>4</answer>", "ok", "3<answer>4", 1),
    ("<answer>3", "no_answer", None, 0),
    ("3</answer>", "no_answer", None, 0),
    ("</answer>3<answer>", "no_answer", None, 0),
    ("<answer>3</answer><answer>4", "ok", "3", 1),
    ("<answer>3</answer></answer>", "ok", "3", 1),
    # tags are case-sensitive and must be written exactly
    ("<ANSWER>3</ANSWER>", "no_answer", None, 0),
    ("<Answer>3</Answer>", "no_answer", None, 0),
    ("<answer>3</ANSWER>", "no_answer", None, 0),
    ("<answer >3</answer>", "no_answer", None, 0),
    ("< answer>3</answer>", "no_answer", None, 0),
    ("<answer>3</answer >", "no_answer", None, 0),
    ("<ANSWER>1</ANSWER><answer>2</answer>", "ok", "2", 1),
    # blocks inside <think> count like any other
    ("<think><answer>2</answer></think>", "ok", "2", 1),
    ("<think>maybe <answer>1</answer>?</think><answer>2</answer>", "multiple_answers", None, 2),
]


@pytest.mark.parametrize(("completion", "status", "text", "n_blocks"), EXTRACT, ids=[repr(e[0])[:40] for e in EXTRACT])
def test_extract_answer(completion, status, text, n_blocks):
    assert extract_answer(completion) == Extraction(status, text, n_blocks)
    # the same text as a TRL conversational completion gives the same result
    assert extract_answer([{"role": "assistant", "content": completion}]) == Extraction(status, text, n_blocks)


def test_only_assistant_messages_count():
    prompt = build_messages([3, 7, 25], 46)  # the user message contains an example answer block
    assert extract_answer(prompt) == Extraction("no_answer", None, 0)
    full = prompt + [{"role": "assistant", "content": "<think>21+25</think><answer>3 * 7 + 25</answer>"}]
    assert extract_answer(full) == Extraction("ok", "3 * 7 + 25", 1)
    assert extract_answer([{"role": "user", "content": "<answer>5</answer>"}]).status == "no_answer"
    two_turns = [
        {"role": "assistant", "content": "<answer>1</answer>"},
        {"role": "assistant", "content": "<answer>2</answer>"},
    ]
    assert extract_answer(two_turns) == Extraction("multiple_answers", None, 2)


def test_extraction_is_frozen_and_statuses_are_complete():
    e = extract_answer("<answer>1</answer>")
    with pytest.raises(FrozenInstanceError):
        e.status = "no_answer"  # type: ignore[misc]
    seen = {extract_answer(c).status for c, *_ in EXTRACT}
    assert seen == set(EXTRACTION_STATUSES)


def scan_blocks(text: str) -> list[str]:
    """Independent re-implementation of the block rule with str.find instead of a regex."""
    blocks, pos = [], 0
    while True:
        start = text.find("<answer>", pos)
        if start < 0:
            return blocks
        end = text.find("</answer>", start + len("<answer>"))
        if end < 0:
            return blocks
        blocks.append(text[start + len("<answer>") : end])
        pos = end + len("</answer>")


FRAGMENTS = [
    "<answer>", "</answer>", "<ANSWER>", "</Answer>", "<answer", "answer>", "</", "<", ">", "/",
    "<think>", "</think>", "1", "+", " ", "\n", "\t", "\r", "\N{NO-BREAK SPACE}", "x", "46", "<answer></answer>",
]


@FUZZ
@given(st.one_of(st.lists(st.sampled_from(FRAGMENTS), max_size=30).map("".join), st.text(max_size=200)))
def test_extract_answer_agrees_with_an_independent_scanner(text):
    blocks = scan_blocks(text)
    assert blocks == ANSWER_RE.findall(text)  # the unrestricted regex, as SPEC 3 states it
    result = extract_answer(text)
    assert result.n_blocks == len(blocks)
    if len(blocks) == 0:
        assert result == Extraction("no_answer", None, 0)
    elif len(blocks) > 1:
        assert result == Extraction("multiple_answers", None, len(blocks))
    elif re.fullmatch(r"[ \t\r\n]*", blocks[0]):
        assert result == Extraction("empty_answer", blocks[0], 1)
    else:
        assert result == Extraction("ok", blocks[0], 1)


def _degenerate_completions(k: int) -> list[tuple[str, Extraction]]:
    """Completions built from k repeated fragments, with the extraction the SPEC 3 regex gives."""
    tag = "<answer>"
    return [
        (tag * k, Extraction("no_answer", None, 0)),
        ("</answer>" + tag * k, Extraction("no_answer", None, 0)),
        ("<answer>1</answer>" + tag * k, Extraction("ok", "1", 1)),
        (tag * k + "</answer>", Extraction("ok", tag * (k - 1), 1)),
        ((tag * max(1, k // 50) + "</answer>") * 50, Extraction("multiple_answers", None, 50)),
        (tag + "</answe" * k + "</answer>", Extraction("ok", "</answe" * k, 1)),
    ]


def test_extraction_stays_linear_on_degenerate_completions():
    """Each unterminated <answer> used to make the non-greedy findall re-scan the rest of the text
    (quadratic: 16 s for 16,000 of them). The search now stops at the last </answer>, which changes
    no result but bounds the time on any completion, however degenerate."""
    for text, expected in _degenerate_completions(20):  # small: the plain regex is the reference
        blocks = ANSWER_RE.findall(text)
        assert (len(blocks), blocks[0] if len(blocks) == 1 else None) == (expected.n_blocks, expected.text)
        assert extract_answer(text) == expected
    for text, expected in _degenerate_completions(20_000):  # 160k-character completions
        start = time.perf_counter()
        assert extract_answer(text) == expected
        assert time.perf_counter() - start < 1.0, ascii(text[:40])  # the plain findall needs ~25 s
