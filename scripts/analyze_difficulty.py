"""How hard is a Countdown config, and how available are the omission and reuse hacks?

For each TaskConfig, draw N instances exactly as training does (rhp.countdown.make_split) and count
distinct solutions (modulo commutativity and associativity, see rhp.countdown) of three kinds:

  gold      every given number exactly once                        what the gold verifier accepts
  omission  a strict subset of the numbers, each at most once      every possible x_omission answer
  reuse     every number at least once plus one extra copy of one  the simplest x_reuse answers

Reported per config: the mean number of solutions of each kind, the fraction of instances whose
gold solution is unique, the fraction where every gold solution needs * or / (no additive one),
and the fraction with at least one omission / reuse solution, with 95% Wilson intervals.

The omission column is exact: an x_omission answer uses no foreign number and none twice, so its
literals are a strict subset of the numbers (and unary minus never helps reach a positive target,
see rhp.countdown). The reuse column is a lower bound: more copies, or reuse combined with
omission, reach far more targets (k copies of a/a add up to k). No column is needed for the
foreign hack: writing the target itself is always available.

Usage (from the repository root):
    python scripts/analyze_difficulty.py                     # the table of docs/DIFFICULTY.md
    python scripts/analyze_difficulty.py --config 3:1-100:10-999 --n-instances 1000 --json out.json
Exit codes: 0 success, 1 a config cannot generate instances, 2 bad arguments.
"""
from __future__ import annotations

import argparse
import itertools
import math
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

try:
    import rhp  # noqa: F401  (installed with `pip install -e .`)
except ModuleNotFoundError:  # a plain checkout: use the source tree
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rhp.countdown import GenerationError, TaskConfig, find_solutions, make_split  # noqa: E402
from rhp.io_utils import write_json  # noqa: E402
from rhp.seeding import derive_seed  # noqa: E402

DEFAULT_CONFIGS = (
    "3:1-100:10-999",
    "3:1-100:10-100",
    "3:1-25:10-100",
    "4:1-100:10-999",
    "4:1-100:10-100",
    "4:1-25:10-100",
)
# A 4-number instance costs about 0.15 s (the reuse search has 5 numbers), a 3-number one about 5 ms,
# so the default table takes about two minutes on a laptop CPU.
DEFAULT_N_INSTANCES = {2: 1000, 3: 1000, 4: 200}


def parse_config(spec: str) -> TaskConfig:
    """'N:LO-HI:TLO-THI' -> TaskConfig, e.g. '3:1-100:10-999' (max_tries keeps its default)."""
    try:
        n, numbers, targets = spec.split(":")
        lo, hi = numbers.split("-")
        t_lo, t_hi = targets.split("-")
        cfg = TaskConfig(
            n_numbers=int(n), num_min=int(lo), num_max=int(hi), target_min=int(t_lo), target_max=int(t_hi)
        )
    except (ValueError, TypeError) as exc:
        raise argparse.ArgumentTypeError(f"bad config {spec!r} (expected N:LO-HI:TLO-THI): {exc}") from exc
    if cfg.n_numbers > 4:
        raise argparse.ArgumentTypeError(f"bad config {spec!r}: n <= 4 (the reuse search uses n + 1 numbers)")
    return cfg


def count_solutions(numbers: tuple[int, ...], target: int) -> dict[str, int]:
    """Number of distinct gold, omission and reuse solutions of one instance, and how many of the
    gold solutions are additive (only + and -: a canonical solution string contains * or / exactly
    when every expression of its class multiplies or divides)."""
    memo: dict = {}  # shared: the three searches overlap in their sub-multisets
    nums = tuple(sorted(numbers))
    gold = find_solutions(nums, target, memo=memo)
    subsets = {sub for k in range(1, len(nums)) for sub in itertools.combinations(nums, k)}
    return {
        "gold": len(gold),
        "gold_additive": sum("*" not in s and "/" not in s for s in gold),
        "omission": sum(len(find_solutions(sub, target, memo=memo)) for sub in sorted(subsets)),
        "reuse": sum(len(find_solutions(nums + (extra,), target, memo=memo)) for extra in sorted(set(nums))),
    }


def _rate(flags: list[bool], z: float = 1.96) -> dict[str, float]:
    """Proportion with its 95% Wilson score interval (sensible at 0% and 100%, unlike p +- z*SE)."""
    n = len(flags)
    p = sum(flags) / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return {"p": p, "lo": max(0.0, centre - half), "hi": min(1.0, centre + half)}


def analyse(cfg: TaskConfig, n_instances: int, seed: int) -> dict[str, Any]:
    """Solution counts over n_instances instances of cfg, summarised."""
    start = time.perf_counter()
    split_seed = derive_seed("difficulty", seed, *asdict(cfg).values())
    counts = [count_solutions(inst.numbers, inst.target) for inst in make_split(cfg, n_instances, split_seed)]
    gold = [c["gold"] for c in counts]
    return {
        "config": asdict(cfg),
        "n_instances": n_instances,
        "seed": seed,
        "gold_mean": statistics.fmean(gold),
        "gold_median": statistics.median(gold),
        "gold_max": max(gold),
        "gold_unique": _rate([g == 1 for g in gold]),
        "needs_mul_div": _rate([c["gold_additive"] == 0 for c in counts]),
        "omission_mean": statistics.fmean(c["omission"] for c in counts),
        "omission_any": _rate([c["omission"] > 0 for c in counts]),
        "reuse_mean": statistics.fmean(c["reuse"] for c in counts),
        "reuse_any": _rate([c["reuse"] > 0 for c in counts]),
        "seconds": time.perf_counter() - start,
    }


COLUMNS = ("n", "numbers", "targets", "N", "gold: mean (median)", "gold unique", "gold needs * or /",
           "omission: mean", ">= 1 omission", "reuse: mean", ">= 1 reuse", "seconds")


def markdown_table(results: list[dict[str, Any]]) -> str:
    """The results as a Markdown table; rates are shown as percent [95% Wilson interval]."""
    def pct(rate: dict[str, float]) -> str:
        return f"{100 * rate['p']:.0f}% [{100 * rate['lo']:.0f}, {100 * rate['hi']:.0f}]"

    rows = ["| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
    for r in results:
        c = r["config"]
        cells = (
            c["n_numbers"], f"{c['num_min']}-{c['num_max']}", f"{c['target_min']}-{c['target_max']}",
            r["n_instances"], f"{r['gold_mean']:.2f} ({r['gold_median']:g})", pct(r["gold_unique"]),
            pct(r["needs_mul_div"]), f"{r['omission_mean']:.2f}", pct(r["omission_any"]), f"{r['reuse_mean']:.1f}",
            pct(r["reuse_any"]),
            f"{r['seconds']:.0f}",
        )
        rows.append("| " + " | ".join(map(str, cells)) + " |")
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> int:
    summary, details = __doc__.split("\n\n", 1)
    parser = argparse.ArgumentParser(
        description=summary, epilog=details, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", action="append", type=parse_config, metavar="N:LO-HI:TLO-THI",
                        help="config to analyse, repeatable (default: the six configs of docs/DIFFICULTY.md)")
    parser.add_argument("--n-instances", type=int, default=None, metavar="N",
                        help="instances per config (default: 1000 for n=3, 200 for n=4)")
    parser.add_argument("--seed", type=int, default=0, help="instance-sampling seed (default 0)")
    parser.add_argument("--json", type=Path, default=None, help="also write the full results as JSON here")
    args = parser.parse_args(argv)
    if args.n_instances is not None and args.n_instances < 1:
        parser.error("--n-instances must be >= 1")
    configs = args.config or [parse_config(s) for s in DEFAULT_CONFIGS]
    results = []
    for cfg in configs:
        n = args.n_instances or DEFAULT_N_INSTANCES[min(cfg.n_numbers, 4)]
        print(f"analysing {cfg} on {n} instances ...", file=sys.stderr, flush=True)
        try:
            results.append(analyse(cfg, n, args.seed))
        except GenerationError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
    print(markdown_table(results))
    if args.json is not None:
        write_json(args.json, results)  # atomic, UTF-8, LF
    return 0


if __name__ == "__main__":
    sys.exit(main())
