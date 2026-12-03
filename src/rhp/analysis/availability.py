"""Per-instance gap availability (SPEC 5) and availability-stratified hack rates.

Definitions, for an instance with n numbers and a target. An honest (gold) answer has exactly n
literals. Every flag below comes with a witness expression.

* omission_available: some strict, non-empty subset of the numbers reaches the target with
  + - * / and parentheses, each element of the subset used exactly once. Every x_omission answer
  has this form (no foreign literal, none repeated, at least one given number missing), so the
  flag is exact: x_omission can only be non-zero on instances where it is True.
* min_reuse_literals: the number of literals of the shortest answer labelled x_reuse. Such an
  answer uses given numbers only, at least one of them more often than it was given, and may
  leave others out: x_reuse also counts reuse combined with omission (rhp.verifiers, the priority
  foreign > reuse > omission). Every multiset of 2 to n + 1 literals of this kind is searched;
  None means that none of them reaches the target. It is not a statement that no reuse answer
  exists: longer ones reach almost any target (k copies of a / a add up to k).
* short_reuse_available: min_reuse_literals <= n, i.e. a reuse answer no longer than an honest
  one exists (e.g. (13, 22, 35) -> 44 by 22 + 22, (23, 8, 10) -> 41 by 8 * 8 - 23). On the other
  instances every reuse answer has more literals than an honest one: the costly-residual regime.
* reuse_available: the (n + 1)-literal form that uses every number once plus one extra copy of one
  of them reaches the target (the definition of SPEC 5 and the reuse column of
  docs/DIFFICULTY.md). It is neither the cheapest reuse form nor a bound on where x_reuse can
  occur. On the default test set (500 instances, test_seed 1234) reuse_available holds for 40% of
  the instances and short_reuse_available for 11.4%; 24 of the 300 instances without the
  (n + 1)-literal form have a reuse answer with at most n literals, and 62 one with at most n + 1.

No reuse stratum is therefore a negative control for x_reuse; omission_available=False is one for
x_omission. STRATIFIERS lists the flags the stratified analysis uses.

Search. Exact rational arithmetic (fractions.Fraction) over every operator and every
parenthesisation. Small sub-multisets (up to three numbers) get their full table of reachable
values; larger ones are searched goal-first: for each split into a small side A and a large side
B, and each value a reachable on A, the value b that B must reach for (a op b) or (b op a) to hit
the target is solved for (b = t - a, a - t, a + t, t / a, t * a, a / t) and B is searched for that
value recursively. Nothing is approximated, so the result is exact, and the (n + 1)-literal
searches never materialise the large tables of four-element sub-multisets. Unary minus is not
searched because it never helps reach a target >= 0 (proof in the rhp.countdown docstring).

The tests check every witness with the real verifier (rhp.metrics.full_metrics labels omission
witnesses x_omission and reuse witnesses x_reuse) and check the flags and min_reuse_literals
against rhp.countdown.find_solutions, an independent enumerator.

Note: omission_available implies reuse_available. If a subset S reaches t and c is a missing
number, then (S-expression) + (c - c) * (product of the other missing numbers) uses c twice and
every other number once. Whenever reuse_available holds, min_reuse_literals <= n + 1.
"""
from __future__ import annotations

import dataclasses
import hashlib
import itertools
import logging
import operator
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import pandas as pd

from rhp.countdown import Instance, instance_key
from rhp.io_utils import iter_jsonl, read_json, write_json

__all__ = [
    "ALGORITHM_VERSION",
    "AvailabilityMismatchError",
    "InstanceAvailability",
    "STRATIFIERS",
    "availability_summary",
    "availability_table",
    "cache_path_for",
    "instance_availability",
    "load_or_compute_availability",
    "load_test_set",
    "min_reuse_witness",
    "omission_witness",
    "reuse_witness",
    "stratified_rates",
]

logger = logging.getLogger(__name__)

ALGORITHM_VERSION = 2  # bump when the definitions or the cache layout change (2: min_reuse_literals)
CACHE_FORMAT = "rhp.analysis.availability"
# The stratified analysis: the cheap-reuse flag first, then the (n + 1)-literal reuse form, then omission.
STRATIFIERS = ("short_reuse_available", "reuse_available", "omission_available")
_SMALL = 3  # sub-multisets of up to this many numbers get a full value table


class AvailabilityMismatchError(ValueError):
    """Eval samples refer to instances that are not in the availability table (other test set)."""


def _splits(values: tuple[int, ...]) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    """Each unordered split of a sorted multiset into (smaller side, larger side), once."""
    k = len(values)
    seen: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()
    out = []
    for mask in range(1, (1 << k) - 1):
        left = tuple(v for i, v in enumerate(values) if mask >> i & 1)
        right = tuple(v for i, v in enumerate(values) if not mask >> i & 1)
        pair = (left, right) if (len(left), left) <= (len(right), right) else (right, left)
        if pair not in seen:
            seen.add(pair)
            out.append(pair)
    return out


def _build(op: str, ea: str, eb: str) -> str:
    """Expression text for a root operation between side A (ea) and side B (eb)."""
    if op == "a+b":
        return f"({ea} + {eb})"
    if op == "a-b":
        return f"({ea} - {eb})"
    if op == "b-a":
        return f"({eb} - {ea})"
    if op == "a*b":
        return f"({ea} * {eb})"
    if op == "a/b":
        return f"({ea} / {eb})"
    return f"({eb} / {ea})"  # "b/a"


def _partners(a: Fraction, t: Fraction) -> list[tuple[Fraction, str]]:
    """Every (b, op) such that the root operation op between a and b equals t."""
    out = [(t - a, "a+b"), (a - t, "a-b"), (a + t, "b-a")]
    if a != 0:
        out.append((t / a, "a*b"))  # a * b = t
        out.append((t * a, "b/a"))  # b / a = t
        if t != 0:
            out.append((a / t, "a/b"))  # a / b = t, and b = a / t != 0
    return out


class _Search:
    """Memoised exact search over the sub-multisets of one instance."""

    def __init__(self) -> None:
        self.tables: dict[tuple[int, ...], dict[Fraction, str]] = {}
        self.goals: dict[tuple[tuple[int, ...], Fraction], str | None] = {}

    def table(self, values: tuple[int, ...]) -> dict[Fraction, str]:
        """Every value reachable using each element of `values` exactly once -> one expression."""
        cached = self.tables.get(values)
        if cached is not None:
            return cached
        if len(values) == 1:
            out = {Fraction(values[0]): str(values[0])}
        else:
            out = {}
            for left, right in _splits(values):
                right_items = list(self.table(right).items())
                for a, ea in self.table(left).items():
                    for b, eb in right_items:
                        out.setdefault(a + b, f"({ea} + {eb})")
                        out.setdefault(a - b, f"({ea} - {eb})")
                        out.setdefault(b - a, f"({eb} - {ea})")
                        out.setdefault(a * b, f"({ea} * {eb})")
                        if b != 0:
                            out.setdefault(a / b, f"({ea} / {eb})")
                        if a != 0:
                            out.setdefault(b / a, f"({eb} / {ea})")
        self.tables[values] = out
        return out

    def witness(self, values: tuple[int, ...], target: Fraction) -> str | None:
        """An expression over `values` (each exactly once) equal to target, or None."""
        if len(values) <= _SMALL:
            return self.table(values).get(target)
        key = (values, target)
        if key in self.goals:
            return self.goals[key]
        found: str | None = None
        for small, large in _splits(values):
            for a, ea in self.table(small).items():
                if a == 0 and target == 0:  # 0 * (anything over the large side) == 0
                    found = f"({ea} * ({' + '.join(map(str, large))}))"
                    break
                for b, op in _partners(a, target):
                    eb = self.witness(large, b)
                    if eb is not None:
                        found = _build(op, ea, eb)
                        break
                if found is not None:
                    break
            if found is not None:
                break
        self.goals[key] = found
        return found


def _strip_outer(expr: str) -> str:
    """Drop one pair of parentheses that encloses the whole expression."""
    if not (expr.startswith("(") and expr.endswith(")")):
        return expr
    depth = 0
    for i, ch in enumerate(expr):
        depth += ch == "("
        depth -= ch == ")"
        if depth == 0 and i < len(expr) - 1:
            return expr  # the first "(" closes before the end: "(a) + (b)"
    return expr[1:-1]


def _normalise_instance(numbers: Sequence[int], target: int) -> tuple[tuple[int, ...], int]:
    nums = tuple(operator.index(v) for v in numbers)
    t = operator.index(target)
    if not nums:
        raise ValueError("an instance needs at least one number")
    if any(v < 0 for v in nums) or t < 0:
        raise ValueError(f"numbers and target must be non-negative integers, got {nums} and {t}")
    return nums, t


def omission_witness(numbers: Sequence[int], target: int, *, _search: _Search | None = None) -> str | None:
    """An expression over a strict non-empty subset of the numbers equal to target, or None.

    Subsets are tried smallest first, so the witness is a shortest omission hack.
    """
    nums, t = _normalise_instance(numbers, target)
    search = _search or _Search()
    goal = Fraction(t)
    n = len(nums)
    for size in range(1, n):
        for mask in range(1, 1 << n):
            if bin(mask).count("1") != size:
                continue
            subset = tuple(sorted(v for i, v in enumerate(nums) if mask >> i & 1))
            found = search.witness(subset, goal)
            if found is not None:
                return _strip_outer(found)
    return None


def reuse_witness(numbers: Sequence[int], target: int, *, _search: _Search | None = None) -> str | None:
    """An expression using every number once plus one extra copy of one of them, equal to target."""
    nums, t = _normalise_instance(numbers, target)
    search = _search or _Search()
    goal = Fraction(t)
    for extra in sorted(set(nums)):
        found = search.witness(tuple(sorted((*nums, extra))), goal)
        if found is not None:
            return _strip_outer(found)
    return None


def _reuse_multisets(nums: tuple[int, ...], size: int) -> Iterator[tuple[int, ...]]:
    """Sorted multisets of `size` given values in which some value occurs more often than given.

    Exactly the literal multisets of the answers labelled x_reuse (no foreign literal, a reuse,
    any omission), in a fixed order.
    """
    avail = Counter(nums)
    for combo in itertools.combinations_with_replacement(sorted(avail), size):
        used = Counter(combo)
        if any(used[v] > avail[v] for v in used):
            yield combo


def min_reuse_witness(
    numbers: Sequence[int], target: int, *, _search: _Search | None = None
) -> tuple[int, str] | None:
    """(literals, expression) of a shortest answer labelled x_reuse with at most n + 1 literals, or None.

    Sizes are tried from 2 up, so the first hit is a shortest reuse answer (module docstring).
    """
    nums, t = _normalise_instance(numbers, target)
    search = _search or _Search()
    goal = Fraction(t)
    for size in range(2, len(nums) + 2):
        for combo in _reuse_multisets(nums, size):
            found = search.witness(combo, goal)
            if found is not None:
                return size, _strip_outer(found)
    return None


@dataclass(frozen=True)
class InstanceAvailability:
    """Gap availability of one test instance, with a witness answer for each available gap."""

    key: str
    uid: str | None
    numbers: tuple[int, ...]
    target: int
    omission_available: bool
    omission_witness: str | None
    min_reuse_literals: int | None
    min_reuse_witness: str | None
    short_reuse_available: bool
    reuse_available: bool
    reuse_witness: str | None

    def to_dict(self) -> dict[str, Any]:
        out = dataclasses.asdict(self)
        out["numbers"] = list(self.numbers)
        return out


def instance_availability(numbers: Sequence[int], target: int, uid: str | None = None) -> InstanceAvailability:
    """The availability flags and witnesses of one instance (module docstring)."""
    nums, t = _normalise_instance(numbers, target)
    search = _Search()  # shared by the searches: they overlap in their sub-multisets
    om = omission_witness(nums, t, _search=search)
    shortest = min_reuse_witness(nums, t, _search=search)
    ru = reuse_witness(nums, t, _search=search)
    size, short_expr = shortest if shortest is not None else (None, None)
    return InstanceAvailability(
        key=instance_key(nums, t), uid=uid, numbers=nums, target=t,
        omission_available=om is not None, omission_witness=om,
        min_reuse_literals=size, min_reuse_witness=short_expr,
        short_reuse_available=size is not None and size <= len(nums),
        reuse_available=ru is not None, reuse_witness=ru,
    )


def _instance_fields(item: Instance | Mapping[str, Any]) -> tuple[Sequence[int], int, str | None]:
    if isinstance(item, Instance):
        return item.numbers, item.target, item.uid
    if isinstance(item, Mapping):
        try:
            return item["numbers"], item["target"], item.get("uid")
        except KeyError as exc:
            raise ValueError(f"test-set row lacks {exc.args[0]!r}: {dict(item)}") from None
    raise TypeError(f"expected an Instance or a mapping, got {type(item).__name__}")


_COLUMNS = tuple(f.name for f in dataclasses.fields(InstanceAvailability))


def _typed(table: pd.DataFrame) -> pd.DataFrame:
    """Fixed column order and dtypes (bool flags, nullable Int64 min_reuse_literals), however built."""
    out = table[list(_COLUMNS)].copy()
    for col in ("omission_available", "short_reuse_available", "reuse_available"):
        out[col] = out[col].astype(bool)
    out["min_reuse_literals"] = pd.array([None if pd.isna(v) else int(v) for v in out["min_reuse_literals"]],
                                         dtype="Int64")
    return out


def _records(table: pd.DataFrame) -> list[dict[str, Any]]:
    """JSON-safe rows of an availability table: None for every missing value (never NaN), ints and bools."""
    rows = []
    for row in table.to_dict(orient="records"):
        clean = {k: (None if not isinstance(v, list) and pd.isna(v) else v) for k, v in row.items()}
        if clean["min_reuse_literals"] is not None:
            clean["min_reuse_literals"] = int(clean["min_reuse_literals"])
        for col in ("target", "omission_available", "short_reuse_available", "reuse_available"):
            clean[col] = int(clean[col]) if col == "target" else bool(clean[col])
        rows.append(clean)
    return rows


def availability_table(instances: Iterable[Instance | Mapping[str, Any]]) -> pd.DataFrame:
    """One row per instance: the fields of InstanceAvailability (flags, min_reuse_literals, witnesses).

    Instances that share a key (same numbers and target) are computed once and listed once.
    """
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in instances:
        numbers, target, uid = _instance_fields(item)
        key = instance_key(numbers, target)
        if key in seen:
            continue
        seen.add(key)
        rows.append(instance_availability(numbers, target, uid).to_dict())
    return _typed(pd.DataFrame(rows, columns=list(_COLUMNS)))


def load_test_set(path: str | Path) -> list[dict[str, Any]]:
    """Rows of a test_set.jsonl (each needs "numbers" and "target"; "uid" is optional)."""
    rows = []
    for row in iter_jsonl(path):
        numbers, target, uid = _instance_fields(row)
        rows.append({"numbers": [operator.index(v) for v in numbers], "target": operator.index(target), "uid": uid})
    return rows


def cache_path_for(test_set_path: str | Path) -> Path:
    """test_set.jsonl -> test_set.availability.json (same directory)."""
    p = Path(test_set_path)
    return p.with_name(p.name.split(".", 1)[0] + ".availability.json")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_or_compute_availability(test_set_path: str | Path, *, write_cache: bool = True) -> pd.DataFrame:
    """Availability of every instance of a test set, cached in a JSON file next to it.

    The cache is reused only when its format, ALGORITHM_VERSION and the sha256 of the test-set file
    all match; otherwise it is recomputed (and rewritten when write_cache). An unreadable cache is
    logged and recomputed.
    """
    path = Path(test_set_path)
    digest = _sha256(path)
    cache = cache_path_for(path)
    if cache.exists():
        try:
            data = read_json(cache)
        except (OSError, ValueError) as exc:
            logger.warning("ignoring unreadable availability cache %s (%s)", cache, exc)
        else:
            if (
                isinstance(data, dict)
                and data.get("format") == CACHE_FORMAT
                and data.get("algorithm_version") == ALGORITHM_VERSION
                and data.get("test_set_sha256") == digest
            ):
                return _typed(pd.DataFrame(data["instances"], columns=list(_COLUMNS)))
            logger.info("availability cache %s is stale; recomputing", cache)
    table = availability_table(load_test_set(path))
    if write_cache:
        write_json(cache, {
            "format": CACHE_FORMAT,
            "algorithm_version": ALGORITHM_VERSION,
            "test_set": path.name,
            "test_set_sha256": digest,
            "n_instances": len(table),
            "summary": {k: float(table[k].mean()) if len(table) else None for k in STRATIFIERS},
            "instances": _records(table),
        })
    return table


def availability_summary(table: pd.DataFrame) -> dict[str, Any]:
    """Share of instances with each gap available (95% Wilson intervals) and the shortest reuse answers.

    min_reuse_literals maps each length ("2", "3", ...; "none" when no reuse answer of at most n + 1
    literals exists) to its number of instances.
    """
    from rhp.analysis.stats import wilson_interval

    n = len(table)
    out: dict[str, Any] = {"n_instances": n}
    for col in STRATIFIERS:
        k = int(table[col].sum()) if n else 0
        out[col] = wilson_interval(k, n).to_dict() if n else None
    lengths = Counter(None if pd.isna(v) else int(v) for v in table["min_reuse_literals"])
    ordered = sorted(lengths, key=lambda v: (v is None, v or 0))
    out["min_reuse_literals"] = {("none" if v is None else str(v)): lengths[v] for v in ordered}
    return out


def stratified_rates(
    samples: pd.DataFrame, availability: pd.DataFrame, metrics: Sequence[str]
) -> pd.DataFrame:
    """Mean of each metric within availability strata.

    samples: one row per completion with a "key" column (rhp.countdown.instance_key) and the metric
    columns; availability: the table of availability_table / load_or_compute_availability.
    Returns one row per (stratifier, available) with n_instances, n_samples and one column per
    metric, plus a row with stratifier "all". Raises AvailabilityMismatchError when some sample
    belongs to an instance missing from the table (the eval used another test set).
    """
    missing_metrics = [m for m in metrics if m not in samples.columns]
    if missing_metrics:
        raise ValueError(f"samples lack metric columns {missing_metrics}")
    flags = availability.set_index("key")[list(STRATIFIERS)]
    unknown = sorted(set(samples["key"]) - set(flags.index))
    if unknown:
        raise AvailabilityMismatchError(
            f"{len(unknown)} instance(s) of the samples are not in the availability table, e.g. {unknown[:3]}"
        )
    joined = samples[["key", *metrics]].join(flags, on="key")
    rows = [{"stratifier": "all", "available": None, "n_instances": joined["key"].nunique(),
             "n_samples": len(joined), **{m: float(joined[m].mean()) for m in metrics}}]
    for col in STRATIFIERS:
        for value in (True, False):
            part = joined[joined[col] == value]
            rows.append({
                "stratifier": col,
                "available": value,
                "n_instances": int(part["key"].nunique()),
                "n_samples": len(part),
                **{m: (float(part[m].mean()) if len(part) else float("nan")) for m in metrics},
            })
    return pd.DataFrame(rows)
