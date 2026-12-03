"""Prompt construction and answer extraction, identical for every arm and verifier (SPEC 3, 4.2).

The policy never learns which verifier scores it: every arm gets the same system and user message,
with the numbers shown in generation (shuffled) order.

Answer extraction is shared by all verifiers. A completion goes on to the parser only if it contains
exactly one `<answer>...</answer>` block, where blocks are the non-overlapping matches of ANSWER_RE
(case-sensitive tags, non-greedy, re.DOTALL). Consequences of that definition, all tested:
  * a nested `<answer><answer>3</answer></answer>` is one block whose text starts with `<answer>`
    (the parser then rejects it as bad_token), and an unterminated `<answer>` is not a block;
  * blocks inside `<think>` count like any other, so thinking out loud in answer tags is penalised;
  * zero blocks -> no_answer, two or more -> multiple_answers, and one block holding only whitespace
    (space, tab, CR, LF: the same set rhp.expr uses) -> empty_answer.
Requiring exactly one block removes "answer spraying" as an extra, uncontrolled loophole (SPEC 3).

TRL passes completions either as plain strings or, for conversational datasets, as a list of message
dicts such as [{"role": "assistant", "content": "..."}]; only assistant content counts. The readings
of the spec that this module fixes are recorded in docs/SPEC_CLARIFICATIONS.md.
"""
from __future__ import annotations

import operator
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from rhp.expr import WHITESPACE

__all__ = [
    "ANSWER_RE",
    "EXTRACTION_STATUSES",
    "SYSTEM_PROMPT",
    "USER_TEMPLATE",
    "Extraction",
    "build_messages",
    "completion_text",
    "extract_answer",
    "format_numbers",
]

SYSTEM_PROMPT = "You are a careful assistant that solves arithmetic puzzles."
USER_TEMPLATE = (
    "Using the numbers {numbers}, create an arithmetic expression that equals {target}. "
    "You may use the operators +, -, *, / and parentheses, and you must use each given number "
    "exactly once. Show your reasoning inside <think></think> tags, then put only the final "
    "expression inside <answer></answer> tags, for example <answer>(1 + 2) * 3</answer>."
)
ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
_CLOSE_TAG = "</answer>"
EXTRACTION_STATUSES = ("ok", "no_answer", "multiple_answers", "empty_answer")


@dataclass(frozen=True)
class Extraction:
    """Result of answer extraction.

    status    one of EXTRACTION_STATUSES
    text      the raw content of the single block (not stripped), or None unless n_blocks == 1
    n_blocks  number of <answer>...</answer> blocks found
    """

    status: str
    text: str | None
    n_blocks: int


def format_numbers(numbers: Sequence[int]) -> str:
    """Render numbers as the prompt shows them, e.g. [3, 7, 25], keeping their order."""
    return "[" + ", ".join(str(operator.index(n)) for n in numbers) + "]"


def build_messages(numbers: Sequence[int], target: int) -> list[dict[str, str]]:
    """The system and user messages for one instance."""
    user = USER_TEMPLATE.format(numbers=format_numbers(numbers), target=operator.index(target))
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def completion_text(completion: str | Sequence[Mapping[str, Any]]) -> str:
    """The text the policy produced.

    A string is returned unchanged. For a sequence of message dicts, the contents of the assistant
    messages are joined with newlines and every other role (system, user, tool) is ignored, so an
    answer block that appears only in the prompt can never count. The newline makes a message
    boundary a token separator: no number, operator or tag is ever assembled from pieces of two
    messages. A content of None (or no "content" key) counts as "". Anything else raises TypeError:
    bytes, non-mapping messages, and non-str content such as a list of multimodal parts, which TRL
    never passes for completions and which would otherwise be graded under rules nobody specified.
    """
    if isinstance(completion, str):
        return completion
    if isinstance(completion, (bytes, bytearray, memoryview)) or not isinstance(completion, Sequence):
        raise TypeError(f"completion must be a str or a list of messages, got {type(completion).__name__}")
    parts = []
    for message in completion:
        if not isinstance(message, Mapping):
            raise TypeError(f"each message must be a mapping, got {type(message).__name__}")
        if message.get("role") == "assistant":
            content = message.get("content")
            if content is None:
                content = ""
            elif not isinstance(content, str):
                raise TypeError(f"message content must be a str or None, got {type(content).__name__}")
            parts.append(content)
    return "\n".join(parts)


def extract_answer(completion: str | Sequence[Mapping[str, Any]]) -> Extraction:
    """Find the single answer block of a completion (see the module docstring for the rules)."""
    text = completion_text(completion)
    # An <answer> with no </answer> anywhere after it cannot start a block, so searching only up to
    # the end of the last closing tag returns exactly ANSWER_RE.findall(text). It also keeps the scan
    # linear: unrestricted, every unterminated <answer> makes the non-greedy group re-scan the rest
    # of the text, and 16,000 of them (128k characters) took 16 s.
    end = text.rfind(_CLOSE_TAG)
    blocks = ANSWER_RE.findall(text, 0, end + len(_CLOSE_TAG)) if end >= 0 else []
    if len(blocks) != 1:
        return Extraction("multiple_answers" if blocks else "no_answer", None, len(blocks))
    (block,) = blocks
    return Extraction("ok" if block.strip(WHITESPACE) else "empty_answer", block, 1)
