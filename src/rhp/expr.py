"""Safe arithmetic parser and exact evaluator for Countdown answers (SPEC 4.1).

Model outputs are untrusted, so nothing here uses eval, exec or ast: a hand-written tokenizer feeds
a recursive-descent parser, and values are exact rationals (fractions.Fraction), so 7 / 2 * 2 == 7
exactly and floating-point rounding can never turn a near miss into a hit.

Grammar, over the normalised text (see `normalise`)::

    expr   := term (('+' | '-') term)*            binary operators are left-associative
    term   := factor (('*' | '/') factor)*
    factor := '-' factor | NUMBER | '(' expr ')'  unary minus allowed (and chainable), unary plus not
    NUMBER := '0' | [1-9][0-9]*                   ASCII digits only

Tokens are NUMBER, the six symbols + - * / ( ) and whitespace. Whitespace means exactly space, tab,
CR and LF; it separates tokens and is otherwise ignored, and it is never deleted before tokenising
(`3 7` is two numbers, a syntax error, never 37). Every other character is a bad token: NBSP and
other Unicode spaces, zero-width characters, non-ASCII digits (full-width, Arabic-Indic, ...),
letters, `.`, `,`, `=`, `^`, `%`, `[` and so on. The Python operators `**` and `//` are lexed as
single bad tokens, so `2**3` and `7//2` are bad_token as SPEC 4.1 lists them; separated by
whitespace (`2 * * 3`) they are two operators and a syntax error.

Error precedence (normative, SPEC 4.1); the first rule that applies decides `ExprError.kind`:
  1. empty        the text has no non-whitespace character
  2. too_long     len(normalised text) > MAX_EXPR_CHARS, measured before anything else
  3. bad_token /  the whole text is tokenised first, left to right, and the first offending token
     bad_literal  decides: a character outside the token set, `**` or `//` -> bad_token; a digit
                  run with a leading zero and more than one digit (`007`, `00`) -> bad_literal
  4. too_deep /   only then is the token stream parsed, left to right, and the first problem met
     syntax       decides: exceeding the nesting limit -> too_deep, anything else -> syntax
  5. div_zero     raised by eval_expr (parse_expr never evaluates)

Nesting level = number of pending prefix constructs = open parentheses plus unary minus operators
whose operand is not complete yet (a binary minus is never pending): `((3))` reaches 2, `--3`
reaches 2, `-(-(-3))` is at level 5 at the 3. MAX_DEPTH = 24 is exceeded when the level reaches 25.
The parser recurses only right after raising the level, so its recursion depth is at most about
3 * MAX_DEPTH frames for any input and RecursionError cannot occur.
"""
from __future__ import annotations

import operator
from dataclasses import dataclass, field
from fractions import Fraction

__all__ = ["EXPR_ERROR_KINDS", "MAX_DEPTH", "MAX_EXPR_CHARS", "WHITESPACE", "ExprError", "ParsedExpr",
           "eval_expr", "normalise", "parse_expr"]

MAX_EXPR_CHARS = 200
MAX_DEPTH = 24
EXPR_ERROR_KINDS = ("empty", "too_long", "too_deep", "bad_token", "bad_literal", "syntax", "div_zero")
# The only characters that separate tokens. rhp.prompts uses the same set for "empty answer", so an
# answer block is either empty_answer there or non-empty here, never both.
WHITESPACE = " \t\r\n"

_NORMALISE = str.maketrans({"\N{MULTIPLICATION SIGN}": "*", "\N{DIVISION SIGN}": "/", "\N{MINUS SIGN}": "-"})
_SYMBOLS = "+-*/()"
_BAD_OPERATORS = ("**", "//")
_NEG = "neg"  # postfix instruction for unary minus; binary operators are their own symbol
_BINARY = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv}

Token = tuple[int, int | str]  # (position in the normalised text, NUMBER value or symbol)


class ExprError(ValueError):
    """Invalid expression. `kind` is one of EXPR_ERROR_KINDS; `detail` says where and why."""

    def __init__(self, kind: str, detail: str = "") -> None:
        if kind not in EXPR_ERROR_KINDS:
            raise ValueError(f"unknown ExprError kind {kind!r}")
        super().__init__(kind, detail)  # args round-trip through pickle
        self.kind = kind
        self.detail = detail

    def __str__(self) -> str:
        return f"{self.kind}: {self.detail}" if self.detail else self.kind


@dataclass(frozen=True)
class ParsedExpr:
    """A syntactically valid expression.

    text      the normalised text that was parsed
    literals  the NUMBER tokens in order of appearance (a unary minus is not part of a literal)
    n_ops     operator applications, binary and unary (= number of + - * / tokens in `text`)
    depth     maximum nesting level reached (module docstring): `1+2` -> 0, `-3` -> 1, `((3))` -> 2
    """

    text: str
    literals: tuple[int, ...]
    n_ops: int
    depth: int
    _rpn: tuple[int | str, ...] = field(repr=False)  # the parse tree in postfix order


def normalise(text: str) -> str:
    """Map exactly U+00D7 -> '*', U+00F7 -> '/' and U+2212 -> '-'; leave everything else alone."""
    return text.translate(_NORMALISE)


def parse_expr(text: str) -> ParsedExpr:
    """Parse untrusted text. Raises ExprError, and nothing else, for every invalid str.

    A non-str argument is a programming error, not model output, and raises TypeError.
    """
    if not isinstance(text, str):
        raise TypeError(f"parse_expr expects str, got {type(text).__name__}")
    norm = normalise(text)
    if not norm.strip(WHITESPACE):
        raise ExprError("empty", "no non-whitespace character")
    if len(norm) > MAX_EXPR_CHARS:
        raise ExprError("too_long", f"{len(norm)} characters > {MAX_EXPR_CHARS}")
    return _parse_normalised(norm)


def eval_expr(p: ParsedExpr) -> Fraction:
    """Exact value of a parsed expression; raises ExprError(kind="div_zero") on division by zero.

    Evaluation runs the postfix code on an explicit stack, so it never recurses either.
    """
    stack: list[Fraction] = []
    for item in p._rpn:
        if isinstance(item, int):
            stack.append(Fraction(item))
        elif item == _NEG:
            stack.append(-stack.pop())
        else:
            right, left = stack.pop(), stack.pop()
            if item == "/" and right == 0:
                raise ExprError("div_zero", f"division by zero in {p.text!r}")
            stack.append(_BINARY[item](left, right))
    (value,) = stack
    return value


def _tokenise(text: str) -> list[Token]:
    """Split normalised text into tokens, raising for the first offending one (precedence rule 3)."""
    tokens: list[Token] = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c in WHITESPACE:
            i += 1
        elif "0" <= c <= "9":  # a code-point range test: str.isdigit() would accept Unicode digits
            j = i + 1
            while j < n and "0" <= text[j] <= "9":
                j += 1
            if c == "0" and j - i > 1:
                raise ExprError("bad_literal", f"leading zero in {text[i:j]!r} at position {i}")
            tokens.append((i, int(text[i:j])))  # at most 200 digits: far below int()'s limit
            i = j
        elif c in _SYMBOLS:
            if text.startswith(_BAD_OPERATORS, i):
                raise ExprError("bad_token", f"{text[i:i + 2]!r} at position {i}")
            tokens.append((i, c))
            i += 1
        else:
            raise ExprError("bad_token", f"{c!r} at position {i}")
    return tokens


def _parse_normalised(norm: str) -> ParsedExpr:
    """Tokenise and parse already-normalised text (no empty/length checks; tests call it directly)."""
    parser = _Parser(_tokenise(norm))
    parser.expr()
    if parser.i < len(parser.tokens):
        raise parser.syntax_error("an operator or the end of the expression")
    return ParsedExpr(norm, tuple(parser.literals), parser.n_ops, parser.max_level, tuple(parser.rpn))


class _Parser:
    """Recursive descent over the token list, one method per grammar rule, emitting postfix code."""

    def __init__(self, tokens: list[Token]) -> None:
        self.tokens = tokens
        self.i = 0  # index of the next unconsumed token
        self.level = 0  # pending prefix constructs: open '(' plus unary '-' with unfinished operand
        self.max_level = 0
        self.n_ops = 0
        self.literals: list[int] = []
        self.rpn: list[int | str] = []

    def peek(self) -> int | str | None:
        return self.tokens[self.i][1] if self.i < len(self.tokens) else None

    def syntax_error(self, expected: str) -> ExprError:
        if self.i < len(self.tokens):
            pos, tok = self.tokens[self.i]
            return ExprError("syntax", f"expected {expected}, found {tok!r} at position {pos}")
        return ExprError("syntax", f"expected {expected}, found the end of the text")

    def open_construct(self) -> None:
        """Consume a '(' or a unary '-', which stays pending until its operand is complete."""
        pos = self.tokens[self.i][0]
        self.i += 1
        self.level += 1
        if self.level > MAX_DEPTH:
            raise ExprError("too_deep", f"nesting level {self.level} > {MAX_DEPTH} at position {pos}")
        self.max_level = max(self.max_level, self.level)

    def emit_operator(self, op: str) -> None:
        self.rpn.append(op)
        self.n_ops += 1

    def expr(self) -> None:
        self.term()
        while (op := self.peek()) in ("+", "-"):
            self.i += 1
            self.term()
            self.emit_operator(op)

    def term(self) -> None:
        self.factor()
        while (op := self.peek()) in ("*", "/"):
            self.i += 1
            self.factor()
            self.emit_operator(op)

    def factor(self) -> None:
        tok = self.peek()
        if tok == "-":
            self.open_construct()
            self.factor()
            self.level -= 1
            self.emit_operator(_NEG)
        elif tok == "(":
            self.open_construct()
            self.expr()
            if self.peek() != ")":
                raise self.syntax_error("')'")
            self.i += 1
            self.level -= 1
        elif isinstance(tok, int):
            self.i += 1
            self.literals.append(tok)
            self.rpn.append(tok)
        else:
            raise self.syntax_error("a number, '-' or '('")
