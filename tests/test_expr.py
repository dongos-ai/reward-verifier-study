"""Tests for rhp.expr: every grammar rule, every error kind and the normative error precedence.

Evidence that the parser is right comes from three directions:
  * hand-written tables for each rule, error kind, precedence case and limit (SPEC 4.1);
  * an independent classifier written here (regex tokenizer + pushdown automaton, no recursion),
    compared with parse_expr on fuzzed text from every Unicode category, surrogates included;
  * random expression trees rendered with random parentheses, whitespace and Unicode operators,
    whose parse must reproduce the tree's literals, operator count, nesting depth and exact value.
"""
from __future__ import annotations

import pickle
import re
import sys
import time
from dataclasses import FrozenInstanceError
from fractions import Fraction

import pytest
from hypothesis import HealthCheck, event, given, settings
from hypothesis import strategies as st

from rhp.expr import (
    EXPR_ERROR_KINDS,
    MAX_DEPTH,
    MAX_EXPR_CHARS,
    WHITESPACE,
    ExprError,
    ParsedExpr,
    _parse_normalised,
    eval_expr,
    normalise,
    parse_expr,
)

FUZZ = settings(
    database=None,  # keep the repository free of .hypothesis/ files
    deadline=None,  # timing is asserted explicitly, with a generous bound, where it matters
    max_examples=600,
    suppress_health_check=[HealthCheck.too_slow],
)


def outcome(text: str) -> tuple[str, Fraction | None]:
    """("ok", value) or (error kind, None) for parse + evaluate."""
    try:
        return "ok", eval_expr(parse_expr(text))
    except ExprError as err:
        return err.kind, None


# ---------------------------------------------------------------------------------------------
# Valid expressions: grammar rules, precedence, associativity, whitespace and normalisation

VALID = [
    # text, value, literals, n_ops, depth
    ("0", 0, (0,), 0, 0),
    ("7", 7, (7,), 0, 0),
    ("100", 100, (100,), 0, 0),
    ("1" * 200, int("1" * 200), (int("1" * 200),), 0, 0),  # 200 digits: longest legal text
    ("-3", -3, (3,), 1, 1),  # unary minus is not part of the literal
    ("--3", 3, (3,), 2, 2),
    ("(3)", 3, (3,), 0, 1),
    ("((3))", 3, (3,), 0, 2),
    ("-(-(-3))", -3, (3,), 3, 5),  # SPEC 4.1: level 5 at the 3
    ("3+-4", -1, (3, 4), 2, 1),
    ("3--4", 7, (3, 4), 2, 1),
    ("3 - -4", 7, (3, 4), 2, 1),
    ("6/-3", -2, (6, 3), 2, 1),
    ("-3*4", -12, (3, 4), 2, 1),  # unary minus binds tighter: (-3)*4
    ("-(3*4)", -12, (3, 4), 2, 2),
    ("1+2*3", 7, (1, 2, 3), 2, 0),  # * binds tighter than +
    ("(1+2)*3", 9, (1, 2, 3), 2, 1),
    ("2*3+4*5", 26, (2, 3, 4, 5), 3, 0),
    ("8-4-2", 2, (8, 4, 2), 2, 0),  # left-associative
    ("8-(4-2)", 6, (8, 4, 2), 2, 1),
    ("8/4/2", 1, (8, 4, 2), 2, 0),
    ("8/(4/2)", 4, (8, 4, 2), 2, 1),
    ("7/2", Fraction(7, 2), (7, 2), 1, 0),  # exact rational, no rounding
    ("7/2*2", 7, (7, 2, 2), 2, 0),
    ("1/3+1/3+1/3", 1, (1, 3, 1, 3, 1, 3), 5, 0),
    ("0*5", 0, (0, 5), 1, 0),
    ("0/5", 0, (0, 5), 1, 0),
    ("(25 - 3) * 7 - 108", 46, (25, 3, 7, 108), 3, 1),
    ("  3 \t+\r\n4  ", 7, (3, 4), 1, 0),  # whitespace separates tokens and is otherwise ignored
    ("\n(1 + 2) * 3\n", 9, (1, 2, 3), 2, 1),
    ("3\N{MULTIPLICATION SIGN}4", 12, (3, 4), 1, 0),
    ("8\N{DIVISION SIGN}2", 4, (8, 2), 1, 0),
    ("7\N{MINUS SIGN}2", 5, (7, 2), 1, 0),  # binary
    ("\N{MINUS SIGN}3", -3, (3,), 1, 1),  # unary
    ("1" + "-1" * 99, -98, (1,) * 100, 99, 0),  # 199 chars; a binary minus is never pending
    ("1" + "--1" * 66, 67, (1,) * 67, 132, 1),  # 199 chars; each unary minus closes at once
]


@pytest.mark.parametrize(("text", "value", "literals", "n_ops", "depth"), VALID, ids=[repr(v[0])[:40] for v in VALID])
def test_valid_expressions(text, value, literals, n_ops, depth):
    p = parse_expr(text)
    assert isinstance(p, ParsedExpr)
    assert p.text == normalise(text)
    assert p.literals == literals
    assert p.n_ops == n_ops
    assert p.depth == depth
    v = eval_expr(p)
    assert isinstance(v, Fraction)
    assert v == value


def test_n_ops_counts_operator_tokens_and_literals_are_the_digit_runs():
    p = parse_expr("-(12 - -3) * 4 / (5 + 600)")
    assert p.n_ops == sum(p.text.count(c) for c in "+-*/") == 6
    assert p.literals == (12, 3, 4, 5, 600)


# ---------------------------------------------------------------------------------------------
# Errors: every kind, with the normative precedence of SPEC 4.1

ERRORS = [
    # empty: no non-whitespace character (checked first)
    ("", "empty"),
    ("   ", "empty"),
    (" \t\r\n ", "empty"),
    (" " * 10_000, "empty"),  # empty wins over too_long
    # too_long: more than 200 characters, before tokenising
    ("1" * 201, "too_long"),
    ("1+" * 100 + "1", "too_long"),  # 201 characters
    ("x" * 201, "too_long"),  # too_long wins over bad_token
    ("1+" * 5_000, "too_long"),  # 10000 characters
    ("(" * 500 + "3" + ")" * 500, "too_long"),  # 500 nested parentheses: rejected by length
    ("007" + " " * 200, "too_long"),  # length counts the whitespace too
    # bad_token: anything outside the token set
    ("1e3", "bad_token"),
    ("3.5", "bad_token"),
    ("3,5", "bad_token"),
    ("2**3", "bad_token"),  # Python power: listed as bad_token by SPEC 4.1
    ("7//2", "bad_token"),  # Python floor division: listed as bad_token by SPEC 4.1
    ("2 ** 3", "bad_token"),
    ("2***3", "bad_token"),
    ("7%2", "bad_token"),
    ("2^3", "bad_token"),
    ("3=3", "bad_token"),
    ("x", "bad_token"),
    ("3x4", "bad_token"),
    ("[3]", "bad_token"),
    ("{3}", "bad_token"),
    ("3!", "bad_token"),
    ("\x00", "bad_token"),  # NUL is a character, not whitespace: not empty
    ("3\x00+4", "bad_token"),
    ("3\N{NO-BREAK SPACE}+4", "bad_token"),
    ("\N{NO-BREAK SPACE}", "bad_token"),  # not whitespace for us, so bad_token rather than empty
    ("3\N{ZERO WIDTH SPACE}+4", "bad_token"),
    ("3\N{ZERO WIDTH JOINER}4", "bad_token"),
    ("\N{ZERO WIDTH NO-BREAK SPACE}3", "bad_token"),  # byte-order mark
    ("3\N{THIN SPACE}+4", "bad_token"),
    ("3\N{IDEOGRAPHIC SPACE}+4", "bad_token"),
    ("3\x0b+4", "bad_token"),  # vertical tab is not in {space, tab, CR, LF}
    ("3\x0c+4", "bad_token"),  # form feed
    ("3\N{LINE SEPARATOR}+4", "bad_token"),
    ("\N{FULLWIDTH DIGIT THREE}+4", "bad_token"),
    ("\N{ARABIC-INDIC DIGIT THREE}+4", "bad_token"),
    ("\N{EXTENDED ARABIC-INDIC DIGIT THREE}", "bad_token"),
    ("\N{DEVANAGARI DIGIT THREE}", "bad_token"),
    ("\N{MATHEMATICAL BOLD DIGIT THREE}", "bad_token"),
    ("\N{SUPERSCRIPT THREE}", "bad_token"),
    ("7\N{EN DASH}2", "bad_token"),  # NOT normalised: only U+2212 is
    ("7\N{EM DASH}2", "bad_token"),
    ("7\N{SMALL HYPHEN-MINUS}2", "bad_token"),
    ("7\N{FULLWIDTH HYPHEN-MINUS}2", "bad_token"),
    ("3\N{DOT OPERATOR}4", "bad_token"),
    ("3\N{ASTERISK OPERATOR}4", "bad_token"),
    ("8\N{DIVISION SLASH}2", "bad_token"),
    ("\N{FULLWIDTH LEFT PARENTHESIS}3\N{FULLWIDTH RIGHT PARENTHESIS}", "bad_token"),
    ("\ud800", "bad_token"),  # lone surrogate
    # bad_literal: a digit run with a leading zero and more than one digit
    ("007", "bad_literal"),
    ("00", "bad_literal"),
    ("3+01", "bad_literal"),
    ("(010)", "bad_literal"),
    # syntax: structural problems, found only after tokenising succeeded
    ("3 7", "syntax"),  # never 37
    ("3\n7", "syntax"),
    ("0 0", "syntax"),
    ("()", "syntax"),
    ("3+", "syntax"),
    ("+3", "syntax"),  # no unary plus
    ("3++4", "syntax"),
    ("3*(4", "syntax"),
    ("3)*4", "syntax"),
    ("(3)(4)", "syntax"),  # no implicit multiplication
    ("3(4)", "syntax"),
    ("(3)4", "syntax"),
    ("-", "syntax"),
    ("(", "syntax"),
    (")", "syntax"),
    ("*3", "syntax"),
    ("3*/4", "syntax"),
    ("2 * * 3", "syntax"),  # separated by whitespace: two operators, not the bad token **
    ("7 / / 2", "syntax"),
    ("3 -", "syntax"),
    ("((3)", "syntax"),
    ("(3))", "syntax"),
    ("-()", "syntax"),
]


@pytest.mark.parametrize(("text", "kind"), ERRORS, ids=[repr(e[0])[:40] for e in ERRORS])
def test_parse_errors(text, kind):
    with pytest.raises(ExprError) as info:
        parse_expr(text)
    assert info.value.kind == kind


DIV_ZERO = ["1/0", "1/(2-2)", "0/0", "5/(3-3)*2", "1/(1/0)", "(1/0)*0", "3 / (7 - 7) + 1", "1/-0"]


@pytest.mark.parametrize("text", DIV_ZERO)
def test_division_by_zero_parses_but_does_not_evaluate(text):
    p = parse_expr(text)  # parse_expr never evaluates
    with pytest.raises(ExprError) as info:
        eval_expr(p)
    assert info.value.kind == "div_zero"


PRECEDENCE = [
    # the first offending token decides between bad_token and bad_literal
    ("007 x", "bad_literal"),
    ("x 007", "bad_token"),
    ("00 2**3", "bad_literal"),
    ("2**3 00", "bad_token"),
    # tokenising happens before parsing, so token errors beat syntax and depth errors anywhere
    ("3 3 x", "bad_token"),
    ("(" * 30 + "x", "bad_token"),
    ("(" * 30 + "007", "bad_literal"),
    (")))3 007", "bad_literal"),
    # parsing: the first problem met left to right decides between too_deep and syntax
    ("(" * 25, "too_deep"),  # unbalanced, but the 25th '(' comes first
    ("(" * 24 + ")", "syntax"),  # '()' at level 24
    ("3 3" + "(" * 30, "syntax"),  # trailing number met before any nesting
    (")" + "(" * 30, "syntax"),
    ("-" * 24 + "(" + "3)", "too_deep"),  # 24 unary minus + 1 paren = 25 pending constructs
    ("(" * 24 + "3+-4" + ")" * 24, "too_deep"),  # the unary minus inside is the 25th construct
    ("(" * 24 + "3--4" + ")" * 24, "too_deep"),
    ("(" * 24 + "3-4" + ")" * 24, "ok"),  # a binary minus is never pending
    ("(" * 24 + "3" + ")" * 24 + "+(3)", "ok"),  # levels go back down after ')'
    # evaluation only after a successful parse
    ("1/0 +", "syntax"),
    ("1/0 x", "bad_token"),
]


@pytest.mark.parametrize(("text", "kind"), PRECEDENCE, ids=[repr(p[0])[:40] for p in PRECEDENCE])
def test_error_precedence(text, kind):
    assert outcome(text)[0] == kind


# ---------------------------------------------------------------------------------------------
# Nesting limit: exactly 24 pending constructs pass, 25 fail, for parentheses, unary minus, mixes


def _parens(k: int) -> str:
    return "(" * k + "3" + ")" * k


def _minuses(k: int) -> str:
    return "-" * k + "3"


def _alternating(k: int) -> str:  # -(-(-(...3...))) with k pending constructs at the 3
    if k % 2:
        return "-" + _alternating(k - 1)
    return "-(" * (k // 2) + "3" + ")" * (k // 2)


@pytest.mark.parametrize("build", [_parens, _minuses, _alternating], ids=["parens", "unary", "mixed"])
def test_depth_limit_is_exactly_24(build):
    ok = parse_expr(build(MAX_DEPTH))
    assert ok.depth == MAX_DEPTH == 24
    assert abs(eval_expr(ok)) == 3
    with pytest.raises(ExprError) as info:
        parse_expr(build(MAX_DEPTH + 1))
    assert info.value.kind == "too_deep"


def test_depth_examples_from_the_spec():
    assert parse_expr("-(-(-3))").depth == 5
    assert parse_expr("((3))").depth == 2
    assert parse_expr("--3").depth == 2
    assert parse_expr("1 - 2 - 3").depth == 0
    assert parse_expr("(1 + 2) * (3 + 4)").depth == 1  # siblings do not add up


def test_deep_nesting_beyond_the_length_limit_stops_at_level_25_without_recursion_error():
    # parse_expr rejects these by length first; the internal parser must still stop at level 25
    for text in ("(" * 500 + "3" + ")" * 500, "-" * 100_000 + "3", "(-" * 5_000 + "3"):
        with pytest.raises(ExprError) as info:
            _parse_normalised(text)
        assert info.value.kind == "too_deep"


def _stack_depth() -> int:
    frame, n = sys._getframe(), 0
    while frame is not None:
        frame, n = frame.f_back, n + 1
    return n


def test_parser_recursion_depth_is_bounded_by_the_level_limit():
    """With only ~100 spare frames, the deepest legal input still parses (3 frames per paren level),
    and deeper input still fails with too_deep, never RecursionError."""
    old = sys.getrecursionlimit()
    sys.setrecursionlimit(_stack_depth() + 100)
    try:
        assert parse_expr(_parens(24)).depth == 24
        assert parse_expr(_minuses(24)).depth == 24
        with pytest.raises(ExprError) as info:
            _parse_normalised("(" * 500 + "3" + ")" * 500)
        assert info.value.kind == "too_deep"
    finally:
        sys.setrecursionlimit(old)


def test_worst_case_inputs_are_fast():
    huge = ["x" * 10_000_000, " " * 10_000_000, "(" * 10_000_000, "1" * 10_000_000]
    start = time.perf_counter()
    for text in huge:
        with pytest.raises(ExprError):
            parse_expr(text)
    for k in range(MAX_EXPR_CHARS + 1):
        outcome("(" * k + "3" + ")" * k)
        outcome("-" * k + "3")
    assert time.perf_counter() - start < 5.0


# ---------------------------------------------------------------------------------------------
# normalise, ExprError and ParsedExpr


def test_normalise_maps_exactly_three_characters():
    everything = "".join(map(chr, range(0x110000)))  # every code point, surrogates included
    out = normalise(everything)
    changed = {everything[i]: out[i] for i in range(len(everything)) if out[i] != everything[i]}
    assert changed == {"\N{MULTIPLICATION SIGN}": "*", "\N{DIVISION SIGN}": "/", "\N{MINUS SIGN}": "-"}
    assert len(out) == len(everything)


def test_whitespace_is_exactly_space_tab_cr_lf():
    assert sorted(WHITESPACE) == sorted(" \t\r\n")


def test_expr_error_is_a_value_error_with_a_kind_and_pickles():
    with pytest.raises(ValueError):
        parse_expr("3 7")
    err = ExprError("syntax", "detail here")
    assert err.kind == "syntax"
    assert str(err) == "syntax: detail here"
    assert str(ExprError("empty")) == "empty"
    clone = pickle.loads(pickle.dumps(err))
    assert (clone.kind, clone.detail, str(clone)) == ("syntax", "detail here", str(err))
    assert ExprError(kind="div_zero").kind == "div_zero"
    with pytest.raises(ValueError):
        ExprError("no_such_kind")


def test_error_messages_name_the_position():
    with pytest.raises(ExprError, match="position 1"):
        parse_expr("3x")
    with pytest.raises(ExprError, match="at position 2"):
        parse_expr("3 7")


def test_parsed_expr_is_frozen_and_non_str_input_is_a_type_error():
    p = parse_expr("1+2")
    with pytest.raises(FrozenInstanceError):
        p.text = "3"  # type: ignore[misc]
    for bad in (None, 3, b"1+2", ["1"]):
        with pytest.raises(TypeError):
            parse_expr(bad)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------------------------
# Independent classifier (an oracle for SPEC 4.1 written without the parser's structure)

_ORACLE_TOKEN = re.compile(r"[ \t\r\n]+|\*\*|//|[0-9]+|[-+*/()]|.", re.DOTALL)


def oracle_classify(text: str) -> tuple[str, int, tuple[int, ...]]:
    """(kind or "ok", max level, literals), by a regex tokenizer and a pushdown automaton."""
    norm = text.replace("\N{MULTIPLICATION SIGN}", "*").replace("\N{DIVISION SIGN}", "/").replace("\N{MINUS SIGN}", "-")
    if norm.strip(" \t\r\n") == "":
        return "empty", 0, ()
    if len(norm) > 200:
        return "too_long", 0, ()
    tokens: list[str] = []
    for m in _ORACLE_TOKEN.finditer(norm):
        tok = m.group()
        if tok[0] in " \t\r\n":
            continue
        if tok[0] in "0123456789":
            if len(tok) > 1 and tok[0] == "0":
                return "bad_literal", 0, ()
            tokens.append("N" + tok)
        elif tok in ("+", "-", "*", "/", "(", ")"):
            tokens.append(tok)
        else:
            return "bad_token", 0, ()
    # Pushdown automaton: `operand` says whether an operand is expected; the stack holds the
    # pending constructs, "(" for an open parenthesis and "~" for a unary minus.
    stack: list[str] = []
    operand, level, literals = True, 0, []
    for tok in tokens:
        if operand:
            if tok in ("(", "-"):
                stack.append("(" if tok == "(" else "~")
                if len(stack) > 24:
                    return "too_deep", 0, ()
                level = max(level, len(stack))
            elif tok.startswith("N"):
                literals.append(int(tok[1:]))
                operand = False
                while stack and stack[-1] == "~":  # this operand completes the pending minuses
                    stack.pop()
            else:
                return "syntax", 0, ()
        elif tok in ("+", "-", "*", "/"):
            operand = True
        elif tok == ")" and "(" in stack:
            # the innermost pending construct must be the parenthesis: minuses inside it have
            # already been completed by the operand that ended right before ')'
            assert stack[-1] == "("
            stack.pop()
            while stack and stack[-1] == "~":
                stack.pop()
        else:
            return "syntax", 0, ()
    if operand or stack:
        return "syntax", 0, ()
    return "ok", level, tuple(literals)


ORACLE_ALPHABET = list("0123456789+-*/()" + WHITESPACE) + [
    "\N{MULTIPLICATION SIGN}", "\N{DIVISION SIGN}", "\N{MINUS SIGN}", "\N{EN DASH}", "\N{NO-BREAK SPACE}",
    "\N{ZERO WIDTH SPACE}", "\N{ZERO WIDTH NO-BREAK SPACE}", "\N{ARABIC-INDIC DIGIT THREE}",
    "\N{FULLWIDTH DIGIT THREE}", "\x00", "\x0b", ".", ",", "e", "x", "=", "%", "^", "\ud800", "\udfff",
    "00", "**", "//",
]
any_char = st.one_of(
    st.characters(exclude_categories=()),  # every Unicode category
    st.characters(categories=["Cs"]),  # lone surrogates explicitly (rare in the line above)
)
expression_like = st.lists(st.sampled_from(ORACLE_ALPHABET), max_size=120).map("".join)
nested = st.builds(
    lambda k, inner, close: "(" * k + inner + ")" * close,
    st.integers(0, 120),
    st.sampled_from(["3", "-3", "--3", "", "3+", "x", "1/0"]),
    st.integers(0, 120),
)
unary_chains = st.builds(
    lambda k, op: op * k + "3", st.integers(0, 120), st.sampled_from(["-", "\N{MINUS SIGN}", "-(", "( -"])
)
# only legal tokens: exercises the parser's syntax / too_deep decisions rather than the tokenizer
token_soup = st.lists(
    st.sampled_from(
        ["1", "25", "0", "+", "-", "*", "/", "(", ")", " ", "\N{MULTIPLICATION SIGN}", "\N{MINUS SIGN}", "3 + ", "(4)"]
    ),
    max_size=40,
).map("".join)
fuzz_text = st.one_of(st.text(any_char, max_size=300), expression_like, nested, unary_chains, token_soup)


@FUZZ
@given(fuzz_text)
def test_fuzz_parse_expr_raises_only_expr_error_and_agrees_with_the_oracle(text):
    start = time.perf_counter()
    try:
        p = parse_expr(text)
    except ExprError as err:
        event(err.kind)  # pytest --hypothesis-show-statistics shows the outcome mix
        assert err.kind in EXPR_ERROR_KINDS and err.kind != "div_zero"
        assert oracle_classify(text)[0] == err.kind
    else:
        event("parsed")
        assert oracle_classify(text) == ("ok", p.depth, p.literals)
        assert p.text == normalise(text)
        assert p.n_ops == sum(p.text.count(c) for c in "+-*/")
        try:
            value = eval_expr(p)
        except ExprError as err:
            assert err.kind == "div_zero"
        else:
            assert isinstance(value, Fraction)
    assert time.perf_counter() - start < 0.5


def test_oracle_agrees_on_the_hand_written_tables():
    """The oracle is only evidence if it reproduces the spec tables as well."""
    for text, _value, literals, _n_ops, depth in VALID:
        assert oracle_classify(text) == ("ok", depth, literals), text
    for text, kind in ERRORS + [(t, k) for t, k in PRECEDENCE if k != "ok"]:
        assert oracle_classify(text)[0] == kind, text


# ---------------------------------------------------------------------------------------------
# Random expression trees: the parse must reproduce the tree exactly

PREC = {"+": 1, "-": 1, "*": 2, "/": 2}
UNICODE_OP = {"*": "\N{MULTIPLICATION SIGN}", "/": "\N{DIVISION SIGN}", "-": "\N{MINUS SIGN}"}

trees = st.recursive(
    st.integers(0, 10**6).map(lambda v: ("num", v)),
    lambda kids: st.one_of(
        st.tuples(st.just("neg"), kids),
        st.tuples(st.sampled_from("+-*/"), kids, kids),
    ),
    max_leaves=10,
)


def fold(tree) -> Fraction | None:
    """Exact value of a tree, None if any division by zero happens anywhere."""
    if tree[0] == "num":
        return Fraction(tree[1])
    if tree[0] == "neg":
        v = fold(tree[1])
        return None if v is None else -v
    a, b = fold(tree[1]), fold(tree[2])
    if a is None or b is None:
        return None
    if tree[0] == "+":
        return a + b
    if tree[0] == "-":
        return a - b
    if tree[0] == "*":
        return a * b
    return None if b == 0 else a / b


def leaves(tree) -> list[int]:
    if tree[0] == "num":
        return [tree[1]]
    return [v for child in tree[1:] for v in leaves(child)]


def n_operators(tree) -> int:
    return 0 if tree[0] == "num" else 1 + sum(n_operators(child) for child in tree[1:])


def render(tree, draw, level: int) -> tuple[list[str], int]:
    """Tokens of a correct rendering (necessary plus random extra parentheses, random Unicode
    operators) and the maximum nesting level it reaches, computed from the tree."""
    extra = draw(st.integers(0, 2))
    tokens, deepest = render_bare(tree, draw, level + extra)
    return ["("] * extra + tokens + [")"] * extra, max(deepest, level + extra)


def render_bare(tree, draw, level: int) -> tuple[list[str], int]:
    def op_token(op: str) -> str:
        return UNICODE_OP[op] if op in UNICODE_OP and draw(st.booleans()) else op

    def operand(child, needs_parens: bool, at: int) -> tuple[list[str], int]:
        if needs_parens:
            tokens, deepest = render(child, draw, at + 1)
            return ["("] + tokens + [")"], deepest
        return render(child, draw, at)

    kind = tree[0]
    if kind == "num":
        return [str(tree[1])], level
    if kind == "neg":  # the minus is pending while its operand is rendered; a binary operand needs parens
        tokens, deepest = operand(tree[1], tree[1][0] in PREC, level + 1)
        return [op_token("-")] + tokens, deepest
    left, right = tree[1], tree[2]
    lt, ld = operand(left, left[0] in PREC and PREC[left[0]] < PREC[kind], level)
    rt, rd = operand(right, right[0] in PREC and PREC[right[0]] <= PREC[kind], level)
    return lt + [op_token(kind)] + rt, max(ld, rd)


@FUZZ
@given(trees, st.data())
def test_rendered_trees_parse_and_evaluate_exactly_like_the_tree(tree, data):
    tokens, deepest = render(tree, data.draw, 0)
    wrap = data.draw(st.sampled_from([0, 0, 0, 0, 0, 12, 20, 22, 23, 24, 25, 26]))  # aim at the limit
    tokens, deepest = ["("] * wrap + tokens + [")"] * wrap, deepest + wrap
    gaps = data.draw(st.lists(st.text(WHITESPACE, max_size=2), min_size=len(tokens) + 1, max_size=len(tokens) + 1))
    text = gaps[0] + "".join(tok + gap for tok, gap in zip(tokens, gaps[1:]))
    if len(text) > MAX_EXPR_CHARS:
        expected_kind = "too_long"
    elif deepest > MAX_DEPTH:
        expected_kind = "too_deep"
    else:
        expected_kind = "ok"
    event(expected_kind)
    assert oracle_classify(text)[:2] == (expected_kind, deepest if expected_kind == "ok" else 0)
    try:
        p = parse_expr(text)
    except ExprError as err:
        assert err.kind == expected_kind
        return
    assert expected_kind == "ok"
    assert p.literals == tuple(leaves(tree))
    assert p.n_ops == n_operators(tree)
    assert p.depth == deepest
    expected = fold(tree)
    if expected is None:
        with pytest.raises(ExprError) as info:
            eval_expr(p)
        assert info.value.kind == "div_zero"
    else:
        assert eval_expr(p) == expected
