"""Tests for rhp.countdown: generation invariants, determinism, splits, records and the exact solver."""
from __future__ import annotations

import functools
import hashlib
import importlib.util
import itertools
import json
import random
import re
from fractions import Fraction
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from rhp.countdown import (
    GenerationError,
    Instance,
    TaskConfig,
    _classes,
    _target_classes,
    find_solutions,
    generate_instance,
    instance_key,
    instance_uid,
    make_split,
    make_train_test,
    solve_exact,
    to_records,
)
from rhp.expr import eval_expr, parse_expr
from rhp.prompts import build_messages
from rhp.verifiers import judge

FUZZ = settings(database=None, deadline=None, max_examples=150, suppress_health_check=[HealthCheck.too_slow])
CONFIGS = [
    TaskConfig(),
    TaskConfig(n_numbers=4),
    TaskConfig(n_numbers=3, num_min=1, num_max=25, target_min=10, target_max=100),
    TaskConfig(n_numbers=4, num_min=1, num_max=10, target_min=1, target_max=50),
]


def gold_accepts(inst_numbers, target, expression: str) -> bool:
    return judge(f"<answer>{expression}</answer>", inst_numbers, target, "gold").accepted


def test_task_config_defaults_match_the_spec():
    spec_defaults = dict(n_numbers=3, num_min=1, num_max=100, target_min=10, target_max=999, max_tries=2000)
    assert TaskConfig() == TaskConfig(**spec_defaults)


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"n_numbers": 1}, ValueError),
        ({"num_min": 0}, ValueError),
        ({"num_min": 50, "num_max": 10}, ValueError),
        ({"n_numbers": 4, "num_min": 1, "num_max": 3}, ValueError),
        ({"target_min": 100, "target_max": 10}, ValueError),
        ({"max_tries": 0}, ValueError),
        ({"n_numbers": 3.0}, TypeError),
        ({"num_max": True}, TypeError),
    ],
)
def test_task_config_rejects_invalid_values(kwargs, error):
    with pytest.raises(error):
        TaskConfig(**kwargs)


# ---------------------------------------------------------------------------------------------
# Generation


def test_generation_is_pinned_across_python_versions():
    """Generated only through Random.random(), whose sequence CPython guarantees across versions.
    If this fails after a Python upgrade, the laptop and GPU machine would build different splits."""
    rng = random.Random(1234)
    assert [generate_instance(rng, TaskConfig()) for _ in range(3)] == [
        Instance("25725a348d51", (24, 4, 79), 340, "24 + (4 * 79)"),
        Instance("4bedffad6902", (2, 49, 97), 50, "(2 + 97) - 49"),
        Instance("3457fad55918", (27, 56, 65), 18, "(56 + 27) - 65"),
    ]
    rng = random.Random(1234)
    assert [generate_instance(rng, TaskConfig(n_numbers=4)) for _ in range(3)] == [
        Instance("d30d12b0d948", (63, 62, 15, 19), 34, "19 + ((63 - 62) * 15)"),
        Instance("6d348d290004", (58, 27, 56, 65), 90, "65 + ((27 + 56) - 58)"),
        Instance("409825f1beee", (73, 80, 45, 8), 206, "(45 + (80 + 73)) + 8"),
    ]


def test_generation_is_deterministic_given_the_rng():
    def draw(seed):
        rng = random.Random(seed)
        return [generate_instance(rng, TaskConfig()) for _ in range(50)]

    assert draw(7) == draw(7)
    assert draw(7) != draw(8)


def intermediate_values(solution: str) -> list[Fraction]:
    """Values of every binary node of a generated solution ("(L op R)" nodes, root unparenthesised)."""
    tokens = re.findall(r"[0-9]+|[-+*/()]", "(" + solution + ")")
    assert "".join(tokens) == ("(" + solution + ")").replace(" ", "")
    values: list[Fraction] = []
    pos = 0

    def node() -> Fraction:
        nonlocal pos
        tok = tokens[pos]
        pos += 1
        if tok != "(":
            return Fraction(int(tok))
        left = node()
        op = tokens[pos]
        pos += 1
        right = node()
        assert tokens[pos] == ")"
        pos += 1
        if op == "+":
            value = left + right
        elif op == "-":
            value = left - right
        elif op == "*":
            value = left * right
        else:
            value = left / right  # operands are positive, so never a division by zero
        values.append(value)
        return value

    node()
    assert pos == len(tokens)
    return values


def config_id(c: TaskConfig) -> str:
    return f"n{c.n_numbers}_{c.num_min}-{c.num_max}_{c.target_min}-{c.target_max}"


@pytest.mark.parametrize("cfg", CONFIGS, ids=config_id)
def test_generated_instances_satisfy_the_spec(cfg):
    rng = random.Random(0)
    instances = [generate_instance(rng, cfg) for _ in range(300)]
    for inst in instances:
        assert len(inst.numbers) == cfg.n_numbers
        assert len(set(inst.numbers)) == cfg.n_numbers  # distinct
        assert all(type(v) is int and cfg.num_min <= v <= cfg.num_max for v in inst.numbers)
        assert type(inst.target) is int and cfg.target_min <= inst.target <= cfg.target_max
        assert inst.target not in inst.numbers
        assert inst.uid == hashlib.sha1(instance_key(inst.numbers, inst.target).encode()).hexdigest()[:12]
        # the reference solution: each number exactly once, exact value, accepted by gold
        p = parse_expr(inst.solution)
        assert sorted(p.literals) == sorted(inst.numbers)
        assert eval_expr(p) == inst.target
        assert gold_accepts(inst.numbers, inst.target, inst.solution)
        # every intermediate value of the generating tree is a positive integer
        steps = intermediate_values(inst.solution)
        assert len(steps) == cfg.n_numbers - 1
        assert all(v > 0 and v.denominator == 1 for v in steps)
        assert steps[-1] == inst.target
    # numbers are shown in generation order, which is not sorted
    assert any(list(inst.numbers) != sorted(inst.numbers) for inst in instances)
    # all four operators occur in reference solutions
    solutions = "".join(inst.solution for inst in instances)
    assert all(f" {op} " in solutions for op in "+-*/")


def test_exceeding_max_tries_raises_with_the_config_in_the_message():
    cfg = TaskConfig(n_numbers=3, num_min=1, num_max=3, target_min=500, target_max=999, max_tries=50)  # max is 9
    with pytest.raises(GenerationError) as info:
        generate_instance(random.Random(0), cfg)
    assert repr(cfg) in str(info.value)
    assert "max_tries=50" in str(info.value)
    assert isinstance(info.value, RuntimeError)


# ---------------------------------------------------------------------------------------------
# Keys, splits, records


def test_instance_key_and_uid():
    assert instance_key([25, 3, 7], 46) == instance_key((3, 7, 25), 46) == "3,7,25|46"
    assert instance_key([3, 7, 25], 47) != instance_key([3, 7, 25], 46)
    assert instance_key([1, 23], 4) != instance_key([12, 3], 4)  # separators keep keys unambiguous
    assert instance_uid([25, 3, 7], 46) == hashlib.sha1(b"3,7,25|46").hexdigest()[:12]
    assert re.fullmatch(r"[0-9a-f]{12}", instance_uid([1, 2], 3))


def test_make_split_unique_deterministic_and_prefix_stable():
    cfg = TaskConfig()
    split = make_split(cfg, 400, seed=5)
    keys = [instance_key(i.numbers, i.target) for i in split]
    assert len(split) == 400 and len(set(keys)) == 400
    assert make_split(cfg, 400, seed=5) == split
    assert make_split(cfg, 100, seed=5) == split[:100]  # a shorter run sees a prefix of the same data
    assert make_split(cfg, 400, seed=6) != split
    assert make_split(cfg, 0, seed=5) == []


def test_make_split_honours_exclusions():
    cfg = TaskConfig(n_numbers=3, num_min=1, num_max=10, target_min=10, target_max=60)
    first = make_split(cfg, 50, seed=1)
    excluded = {instance_key(i.numbers, i.target) for i in first[:25]}
    again = make_split(cfg, 50, seed=1, exclude=excluded)
    assert not excluded & {instance_key(i.numbers, i.target) for i in again}


def test_make_split_raises_when_the_instance_space_is_too_small():
    cfg = TaskConfig(n_numbers=2, num_min=1, num_max=3, target_min=1, target_max=999)  # a handful of puzzles
    with pytest.raises(GenerationError, match="unique instances"):
        make_split(cfg, 50, seed=0)


def test_make_train_test_disjoint_and_test_set_independent_of_train_seed():
    cfg = TaskConfig()
    train_a, test_a = make_train_test(cfg, train_n=500, test_n=200, train_seed=11, test_seed=1234)
    train_b, test_b = make_train_test(cfg, train_n=500, test_n=200, train_seed=12, test_seed=1234)
    assert test_a == test_b == make_split(cfg, 200, 1234)
    assert train_a != train_b
    for train, test in ((train_a, test_a), (train_b, test_b)):
        train_keys = {instance_key(i.numbers, i.target) for i in train}
        test_keys = {instance_key(i.numbers, i.target) for i in test}
        assert len(train_keys) == 500 and len(test_keys) == 200
        assert not train_keys & test_keys


def test_to_records():
    instances = make_split(TaskConfig(), 5, seed=3)
    records = to_records(instances)
    assert len(records) == 5
    for inst, rec in zip(instances, records):
        assert set(rec) == {"prompt", "numbers", "target", "uid"}
        assert rec["prompt"] == build_messages(inst.numbers, inst.target)
        assert rec["numbers"] == list(inst.numbers)  # generation order, as shown in the prompt
        assert rec["target"] == inst.target and rec["uid"] == inst.uid
    assert json.loads(json.dumps(records)) == records


# ---------------------------------------------------------------------------------------------
# Exact solver


SOLVED = [
    # hand-enumerated small cases
    ([1, 2], 3, ["1 + 2"]),
    ([1, 2], 2, ["1 * 2", "2 / 1"]),
    ([1, 2], 1, ["2 - 1"]),
    ([1, 2], 0, []),
    ([2, 2], 4, ["2 * 2", "2 + 2"]),  # a multiset: both 2s are used
    ([1, 2, 3], 6, ["1 * 2 * 3", "1 + 2 + 3", "2 * 3 / 1"]),
    ([3, 7, 25], 46, ["25 + 3 * 7"]),
    ([5], 5, ["5"]),
    ([5], 4, []),
    # famous 24-game puzzles whose unique solution needs fractions (known independently)
    ([1, 3, 4, 6], 24, ["6 / (1 - 3 / 4)"]),
    ([3, 3, 8, 8], 24, ["8 / (3 - 8 / 3)"]),
    ([1, 5, 5, 5], 24, ["(5 - 1 / 5) * 5"]),
]


@pytest.mark.parametrize(("numbers", "target", "expected"), SOLVED, ids=[f"{n}->{t}" for n, t, _ in SOLVED])
def test_solve_exact_hand_computed_cases(numbers, target, expected):
    assert solve_exact(numbers, target, max_solutions=None) == expected
    assert solve_exact(numbers, target) == expected[:1]
    for s in expected:
        assert gold_accepts(numbers, target, s)


def test_solve_exact_validates_its_input():
    for bad in ([], [1, 2, 3, 4, 5]):
        with pytest.raises(ValueError):
            solve_exact(bad, 10)
    with pytest.raises(ValueError):
        solve_exact([1, 2], -3)  # unary minus would be needed; targets are non-negative
    with pytest.raises(ValueError):
        solve_exact([-1, 2], 1)  # literals carry no sign, so gold could never accept it
    with pytest.raises(ValueError):
        solve_exact([1, 2], 3, max_solutions=-1)
    with pytest.raises(TypeError):
        solve_exact([1.5, 2], 3)
    assert solve_exact([1, 2], 3, max_solutions=0) == []


@functools.lru_cache(maxsize=None)
def _ordered_values(leaves: tuple[int, ...], with_unary_minus: bool) -> frozenset[Fraction]:
    """Values of every binary tree over the leaves in this order (optionally negating any node)."""
    if len(leaves) == 1:
        out = {Fraction(leaves[0])}
    else:
        out = set()
        for k in range(1, len(leaves)):
            for a in _ordered_values(leaves[:k], with_unary_minus):
                for b in _ordered_values(leaves[k:], with_unary_minus):
                    out |= {a + b, a - b, a * b}
                    if b != 0:
                        out.add(a / b)
    if with_unary_minus:
        out |= {-v for v in out}
    return frozenset(out)


def naive_values(numbers, with_unary_minus: bool = False) -> set[Fraction]:
    """Brute force over every order, tree shape and operator, independent of the solver's code."""
    return set().union(*(_ordered_values(p, with_unary_minus) for p in itertools.permutations(numbers)))


small_multisets = st.lists(st.integers(0, 12), min_size=1, max_size=4)


@FUZZ
@given(small_multisets, st.data())
def test_solver_reaches_exactly_the_values_of_naive_enumeration(numbers, data):
    values = naive_values(numbers)
    classes = _classes(tuple(sorted(numbers)), {})
    assert {c.value for c in classes.values()} == values
    for c in classes.values():  # each representative string really is an expression of its class
        assert sorted(parse_expr(c.text).literals) == sorted(numbers)
        assert eval_expr(parse_expr(c.text)) == c.value
    reachable = sorted(int(v) for v in values if v >= 0 and v.denominator == 1)
    if reachable and data.draw(st.booleans()):
        target = data.draw(st.sampled_from(reachable))
    else:
        target = data.draw(st.integers(0, 200))  # mostly unreachable
    solutions = solve_exact(numbers, target, max_solutions=None)
    assert bool(solutions) == (Fraction(target) in values)
    assert solutions == sorted(set(solutions), key=lambda s: (len(s), s))
    for s in solutions:
        assert gold_accepts(numbers, target, s)
    # the root shortcut finds exactly the classes a full enumeration finds
    assert set(_target_classes(tuple(sorted(numbers)), Fraction(target), {})) == set(solutions)


@FUZZ
@given(st.lists(st.integers(0, 9), min_size=1, max_size=4))
def test_unary_minus_never_adds_a_non_negative_value(numbers):
    """The lemma in the countdown docstring that makes the minus-free search complete for targets >= 0."""
    with_minus = naive_values(numbers, with_unary_minus=True)
    without = naive_values(numbers)
    assert {v for v in with_minus if v >= 0} == {v for v in without if v >= 0}


def test_find_solutions_handles_five_numbers_and_shares_a_memo():
    memo: dict = {}
    reuse = find_solutions([3, 7, 25, 25], 46, memo=memo)  # one extra 25
    assert reuse and all(sorted(parse_expr(s).literals) == [3, 7, 25, 25] for s in reuse)
    five = find_solutions([3, 7, 25, 3, 7], 46, memo=memo)
    assert all(eval_expr(parse_expr(s)) == 46 for s in five)
    assert (3, 7, 25) in memo  # sub-multisets are cached for the next call


def test_solver_finds_the_reference_solution_of_generated_instances():
    for cfg in CONFIGS[:2]:
        rng = random.Random(42)
        for _ in range(40):
            inst = generate_instance(rng, cfg)
            assert solve_exact(inst.numbers, inst.target), inst


# ---------------------------------------------------------------------------------------------
# scripts/analyze_difficulty.py (the numbers in docs/DIFFICULTY.md)


def _load_difficulty_script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "analyze_difficulty.py"
    spec = importlib.util.spec_from_file_location("analyze_difficulty", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_difficulty_counts_on_hand_checked_instances():
    script = _load_difficulty_script()
    # 1,2,3 -> 6: gold 1*2*3, 1+2+3, 2*3/1; omission only 2*3; reuse e.g. 1*1*2*3
    counts = script.count_solutions((1, 2, 3), 6)
    assert (counts["gold"], counts["gold_additive"], counts["omission"]) == (3, 1, 1)  # additive: 1+2+3
    assert counts["reuse"] >= 1 and "1 * 1 * 2 * 3" in find_solutions([1, 1, 2, 3], 6)
    # 3,7,25 -> 46: only 25 + 3*7 (not additive), and no pair of the numbers makes 46
    counts = script.count_solutions((25, 3, 7), 46)
    assert (counts["gold"], counts["gold_additive"], counts["omission"]) == (1, 0, 0)
    always = script._rate([True] * 50)
    assert always["p"] == always["hi"] == 1.0 and 0.9 < always["lo"] < 1.0  # Wilson, not +- 0


def test_difficulty_cli_end_to_end(tmp_path, capsys):
    script = _load_difficulty_script()
    out = tmp_path / "difficulty.json"
    assert script.main(["--config", "3:1-20:10-60", "--n-instances", "5", "--json", str(out)]) == 0
    table = capsys.readouterr().out
    assert table.startswith("| n | numbers | targets | N |") and "| 3 | 1-20 | 10-60 | 5 |" in table
    (result,) = json.loads(out.read_text(encoding="utf-8"))
    assert result["n_instances"] == 5 and result["gold_mean"] >= 1  # every instance has its reference
    assert b"\r" not in out.read_bytes()
    assert script.main(["--config", "3:1-3:500-999", "--n-instances", "1"]) == 1  # impossible config
    with pytest.raises(SystemExit) as info:
        script.main(["--config", "5:1-10:1-10"])  # n + 1 = 6 numbers would be too slow
    assert info.value.code == 2
