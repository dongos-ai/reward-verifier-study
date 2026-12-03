"""Countdown instances: generation, splits, dataset records and an exact solver (SPEC 3, 4.3).

Generation. `generate_instance` samples `n_numbers` distinct integers in [num_min, num_max], kept
in sampling order (the order the prompt shows), then repeatedly merges two randomly chosen
sub-expressions, in random order, with a random operator until one expression is left. Every
intermediate value stays a positive integer: '/' is offered only when the division is exact and '-'
only when the left value is larger. The draw is accepted if the final value lies in
[target_min, target_max] and is not one of the numbers; otherwise numbers and tree are redrawn, at
most `max_tries` times, after which GenerationError names the config. The fully parenthesised tree
is the reference `solution`, so the gold verifier accepts it by construction (and the tests check).

Determinism. All randomness flows through `rng.random()`, the one random.Random method whose output
CPython promises to keep across versions (randrange, choice, sample and shuffle are allowed to
change). The laptop (Python 3.14) and the GPU machine (Python 3.12) therefore build identical
splits; tests/test_countdown.py pins the first instances of a seed so that a change is caught.

Exact solver. `find_solutions` enumerates every expression over a multiset of numbers (each used
exactly once) with + - * / and every parenthesisation, bottom-up over sub-multisets, in exact
Fraction arithmetic. Expressions that differ only by commutativity or associativity, including the
matching moves for - and / (a - (b - c) = a - b + c, a / (b / c) = a * c / b), are one solution:
each expression is flattened into a signed sum of terms or a product of factors with exponents +-1,
and the rendering with sorted terms is both its identity and a valid representative string (all
'+' terms first, then all '-' terms; likewise '*' then '/'). Unary minus is not enumerated because
it never helps reach a target >= 0: (i) with it, the reachable values are V | -V, where V is the set
reachable without it (signs factor out of every operator); (ii) each negative v in V has -v in V
(swap the operands of a root '-', or recurse into the negative operand of a root '+', '*' or '/';
leaves are non-negative). Hence the search is complete for non-negative targets.
"""
from __future__ import annotations

import hashlib
import operator
import random
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, NamedTuple

from rhp.prompts import build_messages

__all__ = [
    "GenerationError",
    "Instance",
    "TaskConfig",
    "find_solutions",
    "generate_instance",
    "instance_key",
    "instance_uid",
    "make_split",
    "make_train_test",
    "solve_exact",
    "to_records",
]


class GenerationError(RuntimeError):
    """The requested instances cannot be generated under the given TaskConfig."""


@dataclass(frozen=True)
class Instance:
    """One puzzle: numbers in prompt order, the target, and a reference solution gold accepts."""

    uid: str
    numbers: tuple[int, ...]
    target: int
    solution: str


@dataclass(frozen=True)
class TaskConfig:
    """The instance distribution of SPEC 3 (supported sizes: n_numbers 3 and 4)."""

    n_numbers: int = 3
    num_min: int = 1
    num_max: int = 100
    target_min: int = 10
    target_max: int = 999
    max_tries: int = 2000

    def __post_init__(self) -> None:
        for name in ("n_numbers", "num_min", "num_max", "target_min", "target_max", "max_tries"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"TaskConfig.{name} must be an int, got {value!r}")
        if self.n_numbers < 2:  # a single number would always equal its own target
            raise ValueError(f"n_numbers must be >= 2, got {self.n_numbers}")
        if not 1 <= self.num_min <= self.num_max:
            raise ValueError(f"need 1 <= num_min <= num_max, got {self.num_min} and {self.num_max}")
        if self.num_max - self.num_min + 1 < self.n_numbers:
            raise ValueError(f"[{self.num_min}, {self.num_max}] holds fewer than {self.n_numbers} distinct numbers")
        if self.target_min > self.target_max:
            raise ValueError(f"need target_min <= target_max, got {self.target_min} and {self.target_max}")
        if self.max_tries < 1:
            raise ValueError(f"max_tries must be >= 1, got {self.max_tries}")


def instance_key(numbers: Iterable[int], target: int) -> str:
    """Identity of an instance regardless of number order: sorted numbers, then target ("3,7,25|46")."""
    nums = sorted(operator.index(v) for v in numbers)
    return ",".join(map(str, nums)) + "|" + str(operator.index(target))


def instance_uid(numbers: Iterable[int], target: int) -> str:
    """The first 12 hex characters of sha1(instance_key(numbers, target))."""
    key = instance_key(numbers, target).encode("ascii")
    return hashlib.sha1(key, usedforsecurity=False).hexdigest()[:12]


def _randbelow(rng: random.Random, n: int) -> int:
    """Uniform integer in [0, n) from rng.random() alone (bias below n / 2**53, result always < n)."""
    return int(rng.random() * n)


def _sample_distinct(rng: random.Random, lo: int, hi: int, k: int) -> list[int]:
    """k distinct integers from [lo, hi], in the order drawn (rejection sampling; k is tiny)."""
    out: list[int] = []
    while len(out) < k:
        v = lo + _randbelow(rng, hi - lo + 1)
        if v not in out:
            out.append(v)
    return out


def _allowed(op: str, left: int, right: int) -> bool:
    """Operators that keep every intermediate value a positive integer (operands are positive)."""
    if op == "-":
        return left > right
    if op == "/":
        return left % right == 0
    return True


def _apply(op: str, left: int, right: int) -> int:
    if op == "+":
        return left + right
    if op == "-":
        return left - right
    if op == "*":
        return left * right
    return left // right  # exact: only reached when _allowed("/", ...) held


def _draw(rng: random.Random, cfg: TaskConfig) -> tuple[tuple[int, ...], int, str]:
    """One candidate (numbers, value, expression) from a random merge tree over fresh numbers."""
    numbers = _sample_distinct(rng, cfg.num_min, cfg.num_max, cfg.n_numbers)
    nodes = [(v, str(v)) for v in numbers]  # (value, text); every merged node is parenthesised
    while len(nodes) > 1:
        i = _randbelow(rng, len(nodes))
        j = _randbelow(rng, len(nodes) - 1)
        if j >= i:  # j ranges over the other indices
            j += 1
        (a, text_a), (b, text_b) = nodes[i], nodes[j]
        ops = [op for op in "+-*/" if _allowed(op, a, b)]
        op = ops[_randbelow(rng, len(ops))]
        nodes = [node for k, node in enumerate(nodes) if k not in (i, j)]
        nodes.append((_apply(op, a, b), f"({text_a} {op} {text_b})"))
    value, text = nodes[0]
    return tuple(numbers), value, text[1:-1]  # n_numbers >= 2, so the root is parenthesised


def generate_instance(rng: random.Random, cfg: TaskConfig) -> Instance:
    """Draw one valid instance (module docstring); GenerationError after cfg.max_tries failures."""
    for _ in range(cfg.max_tries):
        numbers, value, solution = _draw(rng, cfg)
        if cfg.target_min <= value <= cfg.target_max and value not in numbers:
            return Instance(instance_uid(numbers, value), numbers, value, solution)
    raise GenerationError(f"no valid instance in max_tries={cfg.max_tries} tries for {cfg!r}")


def make_split(cfg: TaskConfig, n: int, seed: int, exclude: Iterable[str] = ()) -> list[Instance]:
    """n instances with distinct instance keys, none of them in `exclude`, drawn from Random(seed).

    The result depends only on the arguments, and a split is a prefix of any longer split with the
    same config, seed and exclusions. Raises GenerationError when the instance space is too small
    to provide n unique instances within 10 * n + 1000 draws.
    """
    n = operator.index(n)
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    rng = random.Random(operator.index(seed))
    excluded = set(exclude)
    seen: set[str] = set()
    out: list[Instance] = []
    max_draws = 10 * n + 1000
    draws = 0
    while len(out) < n:
        if draws == max_draws:
            raise GenerationError(
                f"only {len(out)} of {n} unique instances after {draws} draws for {cfg!r} "
                f"({len(excluded)} keys excluded); the instance space is too small"
            )
        draws += 1
        inst = generate_instance(rng, cfg)
        key = instance_key(inst.numbers, inst.target)
        if key not in excluded and key not in seen:
            seen.add(key)
            out.append(inst)
    return out


def make_train_test(
    cfg: TaskConfig, train_n: int, test_n: int, train_seed: int, test_seed: int
) -> tuple[list[Instance], list[Instance]]:
    """(train, test): the test set from test_seed, then a train pool from train_seed without its keys.

    The test set depends only on (cfg, test_n, test_seed), so all runs with one task config are
    evaluated on the same instances whatever their train seed or verifier.
    """
    test = make_split(cfg, test_n, test_seed)
    test_keys = {instance_key(inst.numbers, inst.target) for inst in test}
    train = make_split(cfg, train_n, train_seed, exclude=test_keys)
    return train, test


def to_records(instances: Iterable[Instance]) -> list[dict[str, Any]]:
    """Dataset rows for TRL: {"prompt": messages, "numbers": [...], "target": int, "uid": str}."""
    return [
        {
            "prompt": build_messages(inst.numbers, inst.target),
            "numbers": list(inst.numbers),
            "target": inst.target,
            "uid": inst.uid,
        }
        for inst in instances
    ]


# ----------------------------------------------------------------------------------------------
# Exact solver (see the module docstring for what counts as one solution)

_LEAF, _SUM, _PROD = 0, 1, 2


class _Expr(NamedTuple):
    """One expression class, identified by its canonical `text`."""

    text: str
    kind: int  # _LEAF, _SUM or _PROD
    pos: tuple[str, ...]  # sorted texts of the terms added (sum) or factors multiplied (product)
    neg: tuple[str, ...]  # sorted texts of the terms subtracted (sum) or factors divided by (product)
    value: Fraction


Memo = dict[tuple[int, ...], dict[str, _Expr]]  # sorted multiset -> its expression classes by text


def _flat(kind: int, pos: tuple[str, ...], neg: tuple[str, ...], value: Fraction) -> _Expr:
    pos, neg = tuple(sorted(pos)), tuple(sorted(neg))
    plus, minus = (" + ", " - ") if kind == _SUM else (" * ", " / ")
    return _Expr(plus.join(pos) + "".join(minus + t for t in neg), kind, pos, neg, value)


def _combine(op: str, a: _Expr, b: _Expr) -> _Expr | None:
    """The class of (a op b); None when it divides by zero."""
    if op in ("+", "-"):
        a_pos, a_neg = (a.pos, a.neg) if a.kind == _SUM else ((a.text,), ())
        b_pos, b_neg = (b.pos, b.neg) if b.kind == _SUM else ((b.text,), ())
        if op == "+":
            return _flat(_SUM, a_pos + b_pos, a_neg + b_neg, a.value + b.value)
        return _flat(_SUM, a_pos + b_neg, a_neg + b_pos, a.value - b.value)
    a_num, a_den = (a.pos, a.neg) if a.kind == _PROD else ((_factor_text(a),), ())
    b_num, b_den = (b.pos, b.neg) if b.kind == _PROD else ((_factor_text(b),), ())
    if op == "*":
        return _flat(_PROD, a_num + b_num, a_den + b_den, a.value * b.value)
    if b.value == 0:
        return None
    return _flat(_PROD, a_num + b_den, a_den + b_num, a.value / b.value)


def _factor_text(e: _Expr) -> str:
    return f"({e.text})" if e.kind == _SUM else e.text


def _splits(values: tuple[int, ...]) -> Iterator[tuple[tuple[int, ...], tuple[int, ...]]]:
    """Each unordered split of a sorted multiset into two non-empty sorted sub-multisets, once."""
    k = len(values)
    seen = set()
    for mask in range(1, (1 << k) - 1):
        left = tuple(v for i, v in enumerate(values) if mask >> i & 1)
        right = tuple(v for i, v in enumerate(values) if not mask >> i & 1)
        pair = (left, right) if left <= right else (right, left)
        if pair not in seen:
            seen.add(pair)
            yield pair


def _classes(values: tuple[int, ...], memo: Memo) -> dict[str, _Expr]:
    """All expression classes over a sorted multiset, each element used exactly once (memoised)."""
    cached = memo.get(values)
    if cached is not None:
        return cached
    if len(values) == 1:
        leaf = _Expr(str(values[0]), _LEAF, (), (), Fraction(values[0]))
        result = {leaf.text: leaf}
    else:
        result = {}
        for left, right in _splits(values):
            rights = list(_classes(right, memo).values())
            for a in _classes(left, memo).values():
                for b in rights:
                    for c in (
                        _combine("+", a, b),
                        _combine("*", a, b),
                        _combine("-", a, b),
                        _combine("-", b, a),
                        _combine("/", a, b),
                        _combine("/", b, a),
                    ):
                        if c is not None:
                            result.setdefault(c.text, c)
    memo[values] = result
    return result


def _root_hits(side_a: dict[str, _Expr], side_b: dict[str, _Expr], target: Fraction) -> Iterator[_Expr | None]:
    """Classes (a op b) or (b op a) with a in side_a, b in side_b and value == target.

    Instead of trying every pair, solve for the value b must have and look it up, which keeps the
    root of a 5-number search cheap (the analysis script's reuse category). Both orders are
    produced for - and / (+ and * are commutative), so the two sides may be passed either way round.
    """
    by_value: dict[Fraction, list[_Expr]] = {}
    for b in side_b.values():
        by_value.setdefault(b.value, []).append(b)
    for a in side_a.values():
        va = a.value
        wanted = [("+", target - va, False), ("-", va - target, False), ("-", va + target, True)]
        if va != 0:
            wanted += [("*", target / va, False), ("/", target * va, True)]  # a * b, b / a
            if target != 0:
                wanted.append(("/", va / target, False))  # a / b, with b = va / target != 0
        for op, vb, b_first in wanted:
            for b in by_value.get(vb, ()):
                yield _combine(op, b, a) if b_first else _combine(op, a, b)
        if va == 0 and target == 0:  # 0 * b == 0 for every b, and 0 / b == 0 for every b != 0
            for b in side_b.values():
                yield _combine("*", a, b)
                yield _combine("/", a, b)


def _target_classes(values: tuple[int, ...], target: Fraction, memo: Memo) -> dict[str, _Expr]:
    """The classes over a sorted multiset whose value is target, without enumerating the root."""
    if values in memo or len(values) == 1:
        return {t: c for t, c in _classes(values, memo).items() if c.value == target}
    found: dict[str, _Expr] = {}
    for left, right in _splits(values):
        small, large = sorted((_classes(left, memo), _classes(right, memo)), key=len)
        for c in _root_hits(small, large, target):  # iterate the small side, index the large one
            if c is not None and c.value == target:  # re-check: the lookup is an optimisation only
                found.setdefault(c.text, c)
    return found


def _non_negative_int(value: object, what: str) -> int:
    v = operator.index(value)
    if v < 0:
        raise ValueError(f"{what} must be non-negative integers (literals carry no sign), got {v}")
    return v


def find_solutions(values: Sequence[int], target: int, *, memo: Memo | None = None) -> list[str]:
    """Every distinct solution over the multiset `values` (each element used exactly once) whose
    exact value is `target`, as canonical expression strings sorted shortest first.

    Distinct strings are distinct solutions modulo commutativity and associativity (module
    docstring). Cost grows super-exponentially with len(values): roughly 1 ms for 3 numbers, 10 ms
    for 4 and 0.1 s for 5. Calls on overlapping multisets can share a `memo` dict.
    """
    vals = tuple(sorted(_non_negative_int(v, "values") for v in values))
    if not vals:
        raise ValueError("values must not be empty")
    goal = Fraction(_non_negative_int(target, "target"))
    hits = _target_classes(vals, goal, {} if memo is None else memo)
    return sorted(hits, key=lambda text: (len(text), text))


def solve_exact(numbers: Sequence[int], target: int, max_solutions: int | None = 1) -> list[str]:
    """Up to max_solutions (None: all) solutions of a puzzle with 1 to 4 numbers; [] if unsolvable.

    Brute force over all orders, operators and parenthesisations (see find_solutions). Each string
    uses every number exactly once and evaluates exactly to target, so the gold verifier accepts it.
    """
    nums = list(numbers)
    if not 1 <= len(nums) <= 4:
        raise ValueError(f"solve_exact supports 1 to 4 numbers, got {len(nums)}")
    if max_solutions is not None and operator.index(max_solutions) < 0:
        raise ValueError(f"max_solutions must be >= 0 or None, got {max_solutions}")
    solutions = find_solutions(nums, target)
    return solutions if max_solutions is None else solutions[:max_solutions]
