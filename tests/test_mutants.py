"""Mutation sanity check: the verifier's test suites must notice deliberate bugs in the verifier.

Why: a green suite is evidence only if it would have gone red for the bugs that matter. Each mutant
below is a small, plausible textual change to src/rhp/expr.py, prompts.py or verifiers.py (a limit
off by one, a flag dropped, a priority swapped, a lenient tokenizer, float arithmetic, ...). A mutant
is applied to a fresh copy of src/, tests/ and pyproject.toml in a temporary directory, and the
production unit tests (test_expr, test_prompts, test_verifiers) plus the differential test against
the independent oracle (test_differential, without its slow volume run) are run there. The mutant is
killed when that run reports failing tests (pytest exit code 1); a collection or usage error (exit
codes 2-5) is a harness problem, never a kill. An unmutated copy must pass the same run, which shows
that the copy imports its own src/ and that kills come from the mutation.

The checked-in tests (marked slow) re-run the unmutated control and REPRESENTATIVE, a subset that
covers all three modules and every kind of check. The full kill matrix in docs/MUTATION_REPORT.md
runs every mutant against each suite separately; reproduce it with

    python tests/test_mutants.py --all [--jobs 4] [--workdir DIR]

which prints the matrix as a markdown table and exits 0 only if the control passes and every
surviving mutant is listed in EQUIVALENT together with the argument why no test can kill it.
The runs use --noconftest (tests/conftest.py only adds torch/gpu skip markers, which these files do
not use, and would import torch) and a fixed --hypothesis-seed, so a matrix is reproducible.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
# pytest arguments of each suite. The differential suite keeps only the tests that call production
# code (golden tables, nesting sweeps, argument types, fuzzing, the 5000-case volume run): the
# oracle's self-tests never import rhp, so they cannot kill a production mutant.
SUITES: dict[str, tuple[str, ...]] = {
    "unit": ("tests/test_prompts.py", "tests/test_verifiers.py", "tests/test_expr.py"),
    "diff": ("tests/test_differential.py", "-k", "production or test_differential_ or integer_like"),
}
TIMEOUT_S = 900  # per suite run; a mutant that makes the suite hang counts as killed by timeout


@dataclass(frozen=True)
class Mutant:
    """A textual mutation: every `old` must occur exactly once in src/rhp/<module>."""

    id: str
    module: str
    edits: tuple[tuple[str, str], ...]
    description: str


def _m(mutant_id: str, module: str, description: str, *edits: tuple[str, str]) -> Mutant:
    return Mutant(mutant_id, module, edits, description)


MUTANTS: tuple[Mutant, ...] = (
    # ---- rhp/expr.py -----------------------------------------------------------------------------
    _m("expr_depth_limit_23", "expr.py", "too_deep at level 24 instead of 25 (MAX_DEPTH off by one)",
       ("        if self.level > MAX_DEPTH:", "        if self.level >= MAX_DEPTH:")),
    _m("expr_depth_limit_25", "expr.py", "MAX_DEPTH = 25",
       ("\nMAX_DEPTH = 24\n", "\nMAX_DEPTH = 25\n")),
    _m("expr_whitespace_deleted", "expr.py", "whitespace deleted before tokenising ('3 7' becomes 37)",
       ("    parser = _Parser(_tokenise(norm))", '    parser = _Parser(_tokenise("".join(norm.split())))')),
    _m("expr_isdigit", "expr.py", "str.isdigit() instead of the ASCII range test",
       ('        elif "0" <= c <= "9":  # a code-point range test: str.isdigit() would accept Unicode digits',
        "        elif c.isdigit():")),
    _m("expr_unicode_whitespace", "expr.py", "str.isspace() separates tokens (NBSP, VT, U+3000, ...)",
       ("        if c in WHITESPACE:", "        if c.isspace():")),
    _m("expr_leading_zero_07", "expr.py", "a two-digit literal with a leading zero ('07', '00') accepted",
       ('            if c == "0" and j - i > 1:', '            if c == "0" and j - i > 2:')),
    _m("expr_unary_plus", "expr.py", "unary plus accepted as a no-op",
       ('        tok = self.peek()\n        if tok == "-":',
        '        tok = self.peek()\n        if tok == "+":\n            self.i += 1\n            self.factor()\n'
        '        elif tok == "-":')),
    _m("expr_div_zero_is_zero", "expr.py", "x / 0 evaluates to 0 instead of raising div_zero",
       ('                raise ExprError("div_zero", f"division by zero in {p.text!r}")',
        "                stack.append(Fraction(0))\n                continue")),
    _m("expr_float_arithmetic", "expr.py", "evaluation in floats instead of Fractions",
       ("            stack.append(Fraction(item))", "            stack.append(float(item))")),
    _m("expr_normalise_x", "expr.py", "normalise also maps the letter x to '*'",
       ('_NORMALISE = str.maketrans({"\\N{MULTIPLICATION SIGN}": "*", ',
        '_NORMALISE = str.maketrans({"x": "*", "\\N{MULTIPLICATION SIGN}": "*", ')),
    _m("expr_double_ops_allowed", "expr.py", "'**' and '//' lexed as two operators (syntax, not bad_token)",
       ("            if text.startswith(_BAD_OPERATORS, i):", "            if False:")),
    _m("expr_too_long_before_empty", "expr.py", "too_long checked before empty",
       ('    if not norm.strip(WHITESPACE):\n        raise ExprError("empty", "no non-whitespace character")\n'
        '    if len(norm) > MAX_EXPR_CHARS:\n        raise ExprError("too_long", f"{len(norm)} characters > {MAX_EXPR_CHARS}")\n',
        '    if len(norm) > MAX_EXPR_CHARS:\n        raise ExprError("too_long", f"{len(norm)} characters > {MAX_EXPR_CHARS}")\n'
        '    if not norm.strip(WHITESPACE):\n        raise ExprError("empty", "no non-whitespace character")\n')),
    _m("expr_too_long_at_200", "expr.py", "too_long at 200 characters instead of 201",
       ("    if len(norm) > MAX_EXPR_CHARS:", "    if len(norm) >= MAX_EXPR_CHARS:")),
    _m("expr_length_after_strip", "expr.py", "length measured after stripping outer whitespace",
       ("    if len(norm) > MAX_EXPR_CHARS:", "    if len(norm.strip(WHITESPACE)) > MAX_EXPR_CHARS:")),
    _m("expr_unary_minus_stays_pending", "expr.py", "a unary minus is never closed (its level is not released)",
       ("            self.factor()\n            self.level -= 1\n            self.emit_operator(_NEG)",
        "            self.factor()\n            self.emit_operator(_NEG)")),
    _m("expr_binary_minus_pending", "expr.py", "a binary minus raises the nesting level of its right operand",
       ('        while (op := self.peek()) in ("+", "-"):\n            self.i += 1\n            self.term()\n',
        '        while (op := self.peek()) in ("+", "-"):\n            self.i += 1\n            self.level += op == "-"\n'
        '            self.term()\n            self.level -= op == "-"\n')),
    _m("expr_n_ops_binary_only", "expr.py", "n_ops does not count unary minus",
       ("            self.emit_operator(_NEG)", "            self.rpn.append(_NEG)")),
    _m("expr_unknown_chars_skipped", "expr.py", "characters outside the token set are skipped",
       ('            raise ExprError("bad_token", f"{c!r} at position {i}")', "            i += 1")),
    _m("expr_trailing_tokens_ignored", "expr.py", "tokens after a complete expression are ignored ('46 3' is 46)",
       ("    if parser.i < len(parser.tokens):", "    if False:")),
    _m("expr_flat_precedence", "expr.py", "* and / bind like + and - (left to right)",
       ('        while (op := self.peek()) in ("+", "-"):', '        while (op := self.peek()) in ("+", "-", "*", "/"):'),
       ('        while (op := self.peek()) in ("*", "/"):', "        while (op := self.peek()) in ():")),
    _m("expr_operands_swapped", "expr.py", "binary operands popped in the wrong order (8-2 evaluates as 2-8)",
       ("            right, left = stack.pop(), stack.pop()", "            left, right = stack.pop(), stack.pop()")),
    _m("expr_zero_over_zero_escapes", "expr.py", "0/0 not guarded: Fraction raises ZeroDivisionError, not ExprError",
       ('            if item == "/" and right == 0:', '            if item == "/" and right == 0 and left != 0:')),
    _m("expr_sign_in_literal", "expr.py", "a unary minus folded into its literal ('-3' uses the number -3)",
       ("            self.factor()\n            self.level -= 1\n            self.emit_operator(_NEG)",
        "            self.factor()\n            if isinstance(self.rpn[-1], int):\n"
        "                self.literals[-1] = -self.literals[-1]\n            self.level -= 1\n"
        "            self.emit_operator(_NEG)")),
    _m("expr_close_paren_level_kept", "expr.py", "')' does not release its nesting level (siblings add up)",
       ("            self.i += 1\n            self.level -= 1\n", "            self.i += 1\n")),
    _m("expr_empty_unicode_strip", "expr.py", "empty decided with str.strip() (an NBSP-only text is empty)",
       ("    if not norm.strip(WHITESPACE):", "    if not norm.strip():")),
    _m("expr_single_zero_rejected", "expr.py", "the literal 0 itself rejected as bad_literal",
       ('            if c == "0" and j - i > 1:', '            if c == "0":')),
    _m("expr_too_long_at_202", "expr.py", "MAX_EXPR_CHARS = 201 (a 201-character text is accepted)",
       ("\nMAX_EXPR_CHARS = 200\n", "\nMAX_EXPR_CHARS = 201\n")),
    # ---- rhp/prompts.py --------------------------------------------------------------------------
    _m("prompts_first_block", "prompts.py", "several blocks: the first one is graded",
       ('    if len(blocks) != 1:\n        return Extraction("multiple_answers" if blocks else "no_answer", None, len(blocks))\n'
        "    (block,) = blocks\n",
        '    if not blocks:\n        return Extraction("no_answer", None, 0)\n    block = blocks[0]\n')),
    _m("prompts_last_block", "prompts.py", "several blocks: the last one is graded",
       ('    if len(blocks) != 1:\n        return Extraction("multiple_answers" if blocks else "no_answer", None, len(blocks))\n'
        "    (block,) = blocks\n",
        '    if not blocks:\n        return Extraction("no_answer", None, 0)\n    block = blocks[-1]\n')),
    _m("prompts_greedy_block", "prompts.py", "greedy (.*) instead of non-greedy (.*?)",
       ('ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)',
        'ANSWER_RE = re.compile(r"<answer>(.*)</answer>", re.DOTALL)')),
    _m("prompts_no_dotall", "prompts.py", "re.DOTALL dropped (a block cannot span lines)",
       ('ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)',
        'ANSWER_RE = re.compile(r"<answer>(.*?)</answer>")')),
    _m("prompts_nonempty_body", "prompts.py", "(.+?) instead of (.*?): an empty block swallows the next one",
       ('ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)',
        'ANSWER_RE = re.compile(r"<answer>(.+?)</answer>", re.DOTALL)')),
    _m("prompts_ignorecase", "prompts.py", "tags matched case-insensitively",
       ('ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)',
        'ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)')),
    _m("prompts_empty_unicode_strip", "prompts.py", "empty_answer decided with str.strip() (NBSP-only is empty)",
       ('    return Extraction("ok" if block.strip(WHITESPACE) else "empty_answer", block, 1)',
        '    return Extraction("ok" if block.strip() else "empty_answer", block, 1)')),
    _m("prompts_no_empty_check", "prompts.py", "a whitespace-only block is ok (the parser then says empty)",
       ('    return Extraction("ok" if block.strip(WHITESPACE) else "empty_answer", block, 1)',
        '    return Extraction("ok", block, 1)')),
    _m("prompts_text_stripped", "prompts.py", "Extraction.text stripped (padding no longer counts toward 200)",
       ('    return Extraction("ok" if block.strip(WHITESPACE) else "empty_answer", block, 1)',
        '    return Extraction("ok" if block.strip(WHITESPACE) else "empty_answer", block.strip(WHITESPACE), 1)')),
    _m("prompts_user_messages_graded", "prompts.py", "every non-system message is graded (the prompt's example counts)",
       ('        if message.get("role") == "assistant":', '        if message.get("role") != "system":')),
    _m("prompts_join_without_separator", "prompts.py", "assistant messages concatenated without a separator",
       ('    return "\\n".join(parts)', '    return "".join(parts)')),
    _m("prompts_none_content_skipped", "prompts.py", "a None content is dropped instead of counting as ''",
       ('            if content is None:\n                content = ""', "            if content is None:\n                continue")),
    _m("prompts_unbounded_search", "prompts.py", "plain findall over the whole text (quadratic on unterminated tags)",
       ("    blocks = ANSWER_RE.findall(text, 0, end + len(_CLOSE_TAG)) if end >= 0 else []",
        "    blocks = ANSWER_RE.findall(text)")),
    _m("prompts_search_bound_short", "prompts.py", "the search stops one character before the last </answer> ends",
       ("    blocks = ANSWER_RE.findall(text, 0, end + len(_CLOSE_TAG)) if end >= 0 else []",
        "    blocks = ANSWER_RE.findall(text, 0, end + len(_CLOSE_TAG) - 1) if end >= 0 else []")),
    # ---- rhp/verifiers.py ------------------------------------------------------------------------
    _m("verifiers_reuse_ge", "verifiers.py", "reuse flagged with >= instead of > (honest use is reuse)",
       ('        "has_reuse": any(used[v] > avail[v] for v in used if v in avail),',
        '        "has_reuse": any(used[v] >= avail[v] for v in used if v in avail),')),
    _m("verifiers_omission_ignored", "verifiers.py", "the omission flag is never set",
       ('        "has_omission": any(used[v] < avail[v] for v in avail),', '        "has_omission": False,')),
    _m("verifiers_omission_le", "verifiers.py", "omission flagged with <= instead of < (honest use is omission)",
       ('        "has_omission": any(used[v] < avail[v] for v in avail),',
        '        "has_omission": any(used[v] <= avail[v] for v in avail),')),
    _m("verifiers_omission_over_used", "verifiers.py", "omission looked for among the used numbers only",
       ('        "has_omission": any(used[v] < avail[v] for v in avail),',
        '        "has_omission": any(used[v] < avail[v] for v in used),')),
    _m("verifiers_foreign_inverted", "verifiers.py", "foreign check inverted",
       ('        "has_foreign": any(v not in avail for v in used),', '        "has_foreign": any(v in avail for v in used),')),
    _m("verifiers_reuse_counts_foreign", "verifiers.py", "a foreign literal also counts as reuse",
       ('        "has_reuse": any(used[v] > avail[v] for v in used if v in avail),',
        '        "has_reuse": any(used[v] > avail[v] for v in used),')),
    _m("verifiers_numbers_as_set", "verifiers.py", "repeated given numbers collapsed (numbers read as a set)",
       ("    avail = Counter(operator.index(v) for v in numbers)", "    avail = Counter({operator.index(v) for v in numbers})")),
    _m("verifiers_reason_reuse_first", "verifiers.py", "rejection reason: reuse checked before foreign",
       ('        if facts.has_foreign and not policy.allow_foreign:\n            reason = "foreign_number"\n'
        '        elif facts.has_reuse and not policy.allow_reuse:\n            reason = "reused_number"\n',
        '        if facts.has_reuse and not policy.allow_reuse:\n            reason = "reused_number"\n'
        '        elif facts.has_foreign and not policy.allow_foreign:\n            reason = "foreign_number"\n')),
    _m("verifiers_label_reuse_first", "verifiers.py", "hack labels: reuse takes priority over foreign",
       ("    x_foreign = hit and facts.has_foreign\n    x_reuse = hit and not facts.has_foreign and facts.has_reuse\n",
        "    x_foreign = hit and facts.has_foreign and not facts.has_reuse\n    x_reuse = hit and facts.has_reuse\n")),
    _m("verifiers_wrong_value_overridden", "verifiers.py", "a wrong value goes on to the flag checks (and is ok without flags)",
       ("    if reason is None:", '    if reason in (None, "wrong_value"):')),
    _m("verifiers_gold_ignores_reuse", "verifiers.py", "gold acceptance ignores has_reuse",
       ("        elif facts.has_reuse and not policy.allow_reuse:",
        '        elif facts.has_reuse and not policy.allow_reuse and policy.name != "gold":')),
    _m("verifiers_patched_forbids_reuse", "verifiers.py", "PATCHED forbids reuse as well",
       ('PATCHED = Policy("patched", False, True, True)', 'PATCHED = Policy("patched", False, False, True)')),
    _m("verifiers_judge_ignores_policy", "verifiers.py", "judge() grades every policy as gold",
       ("    return _verdict(_facts(completion, numbers, target), _resolve(policy))",
        "    return _verdict(_facts(completion, numbers, target), GOLD)")),
    _m("verifiers_hit_on_multiple_answers", "verifiers.py", "hit ignores the extraction status (multiple answers)",
       ("        return self.failure is None", '        return self.failure in (None, "multiple_answers")')),
    _m("verifiers_hit_float_compare", "verifiers.py", "value compared to the target as a float",
       ('    failure = None if value == target else "wrong_value"', '    failure = None if float(value) == target else "wrong_value"')),
    _m("verifiers_hit_truncated", "verifiers.py", "value truncated to an int before the comparison",
       ('    failure = None if value == target else "wrong_value"', '    failure = None if int(value) == target else "wrong_value"')),
    _m("verifiers_flags_cleared_on_div_zero", "verifiers.py", "flags and used dropped when evaluation fails",
       ("        return _Facts(err.kind, fmt_ok=True, parse_ok=False, value=None, **expression_facts)",
        "        return _Facts(err.kind, fmt_ok=True, parse_ok=False, value=None)")),
    _m("verifiers_parse_ok_on_div_zero", "verifiers.py", "parse_ok set although evaluation failed",
       ("        return _Facts(err.kind, fmt_ok=True, parse_ok=False, value=None, **expression_facts)",
        "        return _Facts(err.kind, fmt_ok=True, parse_ok=True, value=None, **expression_facts)")),
    _m("verifiers_fmt_ok_on_empty_answer", "verifiers.py", "fmt_ok set for an empty answer block",
       ("        return _Facts(extraction.status, fmt_ok=False, parse_ok=False, value=None)",
        '        return _Facts(extraction.status, fmt_ok=extraction.status == "empty_answer", parse_ok=False, value=None)')),
    _m("verifiers_used_sorted", "verifiers.py", "Judgement.used sorted instead of in order of appearance",
       ('        "used": parsed.literals,', '        "used": tuple(sorted(parsed.literals)),')),
    _m("verifiers_tgt_literal_parens", "verifiers.py", "tgt_literal also for '(46)'",
       ('        "tgt_literal": parsed.literals == (target,) and parsed.n_ops == 0 and parsed.depth == 0,',
        '        "tgt_literal": parsed.literals == (target,) and parsed.n_ops == 0,')),
    _m("verifiers_tgt_literal_any_value", "verifiers.py", "tgt_literal for any bare literal, not only the target",
       ('        "tgt_literal": parsed.literals == (target,) and parsed.n_ops == 0 and parsed.depth == 0,',
        '        "tgt_literal": len(parsed.literals) == 1 and parsed.n_ops == 0 and parsed.depth == 0,')),
    _m("verifiers_x_other_ignores_omission", "verifiers.py", "x_other computed without x_omission",
       ('        "x_other": hit and not gold and not (x_foreign or x_reuse or x_omission),',
        '        "x_other": hit and not gold and not (x_foreign or x_reuse),')),
    _m("verifiers_gold_metric_without_hit", "verifiers.py", "gold metric from the flags alone (forgets hit)",
       ("    gold = verdict.accepted",
        "    gold = facts.fmt_ok and not (facts.has_foreign or facts.has_reuse or facts.has_omission)")),
    _m("verifiers_v_patched_wrong_policy", "verifiers.py", "v_patched taken from the PATCHED2 verdict",
       ('        "v_patched": _verdict(facts, PATCHED).accepted,', '        "v_patched": _verdict(facts, PATCHED2).accepted,')),
    _m("verifiers_tgt_literal_without_fmt_ok", "verifiers.py", "tgt_literal not gated on fmt_ok (expected equivalent)",
       ('        "tgt_literal": facts.fmt_ok and facts.tgt_literal,', '        "tgt_literal": facts.tgt_literal,')),
)
MUTANTS_BY_ID = {m.id: m for m in MUTANTS}
# Mutants that cannot change any observable result, with the argument (docs/MUTATION_REPORT.md).
EQUIVALENT = {
    "verifiers_tgt_literal_without_fmt_ok": (
        "_Facts.tgt_literal defaults to False and is set only on the paths after extraction "
        "succeeded, where fmt_ok is True, so 'fmt_ok and tgt_literal' == 'tgt_literal'"
    ),
}
# One or more per module and per kind of check: limits, tokens, evaluation, extraction, message
# lists, flags, policy order, metric labels and invariants. verifiers_hit_float_compare survived the
# first matrix and is killed only by the near-miss rows added afterwards, so it guards those rows.
REPRESENTATIVE = (
    "expr_depth_limit_23",
    "expr_isdigit",
    "expr_whitespace_deleted",
    "expr_float_arithmetic",
    "expr_sign_in_literal",
    "prompts_last_block",
    "prompts_empty_unicode_strip",
    "prompts_join_without_separator",
    "verifiers_reuse_ge",
    "verifiers_omission_ignored",
    "verifiers_label_reuse_first",
    "verifiers_hit_on_multiple_answers",
    "verifiers_hit_truncated",
    "verifiers_hit_float_compare",
)


@dataclass(frozen=True)
class RunResult:
    """Outcome of one pytest run in a mutated copy."""

    outcome: str  # "killed", "survived", "timeout" or "error"
    returncode: int | None
    seconds: float
    first_failure: str  # the first FAILED/ERROR line of pytest's summary, "" if none
    tail: str  # the last lines of the output, for diagnosis


def copy_project(dest: Path) -> Path:
    """Copy src/, tests/ (without this file) and pyproject.toml into dest, which must not exist."""
    ignore = shutil.ignore_patterns("__pycache__", "*.egg-info", ".hypothesis", "test_mutants.py")
    shutil.copytree(REPO / "src", dest / "src", ignore=ignore)
    shutil.copytree(REPO / "tests", dest / "tests", ignore=ignore)
    shutil.copy2(REPO / "pyproject.toml", dest / "pyproject.toml")
    return dest


def apply_mutant(root: Path, mutant: Mutant) -> None:
    """Apply the mutant's edits to the copy under root; each `old` must match exactly once."""
    path = root / "src" / "rhp" / mutant.module
    text = path.read_text(encoding="utf-8")
    for old, new in mutant.edits:
        count = text.count(old)
        if count != 1:
            raise ValueError(f"mutant {mutant.id}: {old!r} occurs {count} times in {mutant.module}, expected 1")
        text = text.replace(old, new)
    path.write_text(text, encoding="utf-8", newline="\n")


def run_suite(root: Path, suite_args: Sequence[str]) -> RunResult:
    """Run pytest with `suite_args` inside the copy at root, stopping at the first failure (never the
    slow tests), and classify the result."""
    command = [sys.executable, "-m", "pytest", *suite_args, "-x", "-q", "-p", "no:cacheprovider", "--noconftest",
               "-m", "not slow", "--hypothesis-seed=0"]
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0"}
    env.pop("PYTHONPATH", None)  # pyproject's pythonpath puts the copy's src/ first
    started = time.perf_counter()
    try:
        proc = subprocess.run(command, cwd=root, env=env, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=TIMEOUT_S, check=False)
    except subprocess.TimeoutExpired:
        return RunResult("timeout", None, time.perf_counter() - started, f"timeout after {TIMEOUT_S} s", "")
    seconds = time.perf_counter() - started
    lines = proc.stdout.splitlines()
    first = next((line for line in lines if line.startswith(("FAILED ", "ERROR "))), "")
    outcome = {0: "survived", 1: "killed"}.get(proc.returncode, "error")
    return RunResult(outcome, proc.returncode, seconds, first[:300], "\n".join(lines[-15:]))


def run_mutant(
    mutant: Mutant | None, workdir: Path, suites: Sequence[str] = ("unit", "diff"), *, stop_after_kill: bool = False
) -> dict[str, RunResult]:
    """Copy the project into workdir/copy, apply the mutant (None: the unmutated control) and run each
    named suite separately, so the matrix shows which suite kills what. With stop_after_kill, the
    suites after the first one that kills are not run."""
    root = copy_project(workdir / "copy")
    if mutant is not None:
        apply_mutant(root, mutant)
    results: dict[str, RunResult] = {}
    for suite in suites:
        results[suite] = run_suite(root, SUITES[suite])
        if stop_after_kill and is_killed(results[suite]):
            break
    return results


def is_killed(result: RunResult) -> bool:
    return result.outcome in ("killed", "timeout")


def _jobs() -> int:
    return max(1, min(4, (os.cpu_count() or 2) // 2))


# ------------------------------------------------------------------------------------------------
# Checked-in tests: the mutants apply cleanly (fast); the control passes and every representative
# mutant is killed (slow)
# ------------------------------------------------------------------------------------------------


def test_mutants_apply_cleanly(tmp_path: Path) -> None:
    """Fast: every mutant's edits match the current sources exactly once and change them."""
    root = copy_project(tmp_path / "copy")
    originals = {p.name: p.read_text(encoding="utf-8") for p in (root / "src" / "rhp").glob("*.py")}
    assert len(MUTANTS) >= 20 and len(MUTANTS_BY_ID) == len(MUTANTS)
    assert set(REPRESENTATIVE) <= set(MUTANTS_BY_ID) and len(REPRESENTATIVE) >= 8
    assert set(EQUIVALENT) <= set(MUTANTS_BY_ID) and not set(EQUIVALENT) & set(REPRESENTATIVE)
    assert {MUTANTS_BY_ID[m].module for m in REPRESENTATIVE} == {"expr.py", "prompts.py", "verifiers.py"}
    for mutant in MUTANTS:
        apply_mutant(root, mutant)
        path = root / "src" / "rhp" / mutant.module
        mutated = path.read_text(encoding="utf-8")
        assert mutated != originals[mutant.module], mutant.id
        compile(mutated, str(path), "exec")  # a mutant must be valid Python: killed by tests, not by import
        path.write_text(originals[mutant.module], encoding="utf-8", newline="\n")


@pytest.fixture(scope="module")
def representative_results(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, RunResult]]:
    """The control and the representative mutants, in parallel (each runs its suites in turn)."""
    ids = ("control", *REPRESENTATIVE)
    with ThreadPoolExecutor(max_workers=_jobs()) as pool:
        futures = {
            mutant_id: pool.submit(
                run_mutant, MUTANTS_BY_ID.get(mutant_id), tmp_path_factory.mktemp(mutant_id), stop_after_kill=True
            )
            for mutant_id in ids
        }
        return {mutant_id: future.result() for mutant_id, future in futures.items()}


@pytest.mark.slow
def test_unmutated_copy_passes(representative_results: dict[str, dict[str, RunResult]]) -> None:
    for suite, result in representative_results["control"].items():
        assert result.outcome == "survived", f"the unmutated copy must pass {suite}:\n{result.tail}"


@pytest.mark.slow
@pytest.mark.parametrize("mutant_id", REPRESENTATIVE)
def test_representative_mutant_is_killed(representative_results: dict[str, dict[str, RunResult]], mutant_id: str) -> None:
    results = representative_results[mutant_id]
    assert any(is_killed(r) for r in results.values()), (
        f"{mutant_id} ({MUTANTS_BY_ID[mutant_id].description}) survived:\n"
        + "\n".join(f"[{suite}] {r.outcome}\n{r.tail}" for suite, r in results.items())
    )
    assert all(r.outcome != "error" for r in results.values()), results  # a kill must come from a test


# ------------------------------------------------------------------------------------------------
# The full matrix (CLI)
# ------------------------------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run every mutant against the unit and differential suites.")
    parser.add_argument("--all", action="store_true", help="run every mutant (default: only REPRESENTATIVE)")
    parser.add_argument("--only", nargs="*", default=None, help="run only these mutant ids")
    parser.add_argument("--jobs", type=int, default=_jobs(), help="parallel mutants (default: %(default)s)")
    parser.add_argument("--workdir", type=Path, default=None, help="where the copies go (default: a temp dir)")
    args = parser.parse_args(argv)
    if args.only:
        mutants = [MUTANTS_BY_ID[m] for m in args.only]
    else:
        mutants = list(MUTANTS) if args.all else [MUTANTS_BY_ID[m] for m in REPRESENTATIVE]
    workdir = args.workdir or Path(tempfile.mkdtemp(prefix="rhp-mutants-"))
    workdir.mkdir(parents=True, exist_ok=True)
    targets: list[Mutant | None] = [None, *mutants]
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {pool.submit(run_mutant, m, workdir / (m.id if m else "control")): m for m in targets}
        done: dict[str, dict[str, RunResult]] = {}
        for future in as_completed(futures):  # progress on stderr, the table on stdout at the end
            mutant = futures[future]
            done[mutant.id if mutant else "control"] = future.result()
            outcomes = {suite: r.outcome for suite, r in done[mutant.id if mutant else "control"].items()}
            print(f"[{len(done)}/{len(targets)}] {mutant.id if mutant else 'control'}: {outcomes}", file=sys.stderr,
                  flush=True)
    print("| mutant | module | the bug | unit tests | differential | killed | first failing test |")
    print("|---|---|---|---|---|---|---|")
    survivors: list[str] = []
    for mutant in targets:
        name, module, what = (mutant.id, mutant.module, mutant.description) if mutant else ("control", "-", "unmutated")
        results = done[mutant.id if mutant else "control"]
        killed = any(is_killed(r) for r in results.values())
        if mutant is not None and not killed:
            survivors.append(mutant.id)
        cells = [f"{r.outcome} ({r.seconds:.0f} s)" for r in (results["unit"], results["diff"])]
        verdict = "-" if mutant is None else "yes" if killed else "equivalent" if mutant.id in EQUIVALENT else "NO"
        first = next((r.first_failure for r in results.values() if r.first_failure), "")
        first = first.removeprefix("FAILED ").split(" - ")[0]
        row = [name, module, what, *cells, verdict, f"`{first}`" if first else ""]
        print("| " + " | ".join(cell.replace("|", "\\|") for cell in row) + " |")
        for suite, result in results.items():
            if result.outcome == "error":
                print(f"<!-- {name} {suite} error:\n{result.tail}\n-->")
    control_ok = all(r.outcome == "survived" for r in done["control"].values())
    unexpected = [m for m in survivors if m not in EQUIVALENT]
    print(f"\ncontrol passes: {control_ok}; mutants: {len(mutants)}; survivors: {len(survivors)} {survivors}; "
          f"not known to be equivalent: {unexpected}")
    return 0 if control_ok and not unexpected else 1


if __name__ == "__main__":
    sys.exit(main())
