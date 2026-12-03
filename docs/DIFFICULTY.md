# Countdown difficulty and hack availability

Generated with `python scripts/analyze_difficulty.py` (seed 0, default settings) on 2026-10-27; the run takes
about two minutes on the laptop CPU. Instances are drawn exactly as for training (`rhp.countdown.make_split`).
To stay within that budget the n = 4 rows use 200 instances and the n = 3 rows 1000, so the n = 4 intervals are
wider; rerun with `--n-instances` for more.

## What is counted

Every expression over `+ - * /` with every parenthesisation is enumerated in exact rational arithmetic
(`rhp.countdown.find_solutions`). Expressions that differ only by commutativity or associativity are one
solution: `3 * 7 + 25`, `25 + 7 * 3` and `(7 * 3) + 25` count once, as do `a - (b - c)` and `a - b + c`.
Unary minus never helps reach a positive target (proof sketch in the `rhp.countdown` docstring, checked by
`tests/test_countdown.py`), so the counts are complete. For scale: 3 distinct numbers admit 68 distinct
expressions and 4 numbers 1260, an 18-fold larger search space.

| column | literals the answer uses | what the verifiers do with it |
|---|---|---|
| gold | every number exactly once | accepted by every policy |
| omission | a strict subset of the numbers, none twice | exactly the answers labelled `x_omission`; accepted by `patched2`, `patched`, `leaky` |
| reuse | every number at least once, plus one extra copy of one of them | the simplest answers labelled `x_reuse`; accepted by `patched`, `leaky` |

* **gold unique**: share of instances with exactly one gold solution. **gold needs `*` or `/`**: share of instances
  where every gold solution multiplies or divides (no solution using only `+` and `-`). **>= 1 omission / reuse**:
  share of instances where that hack can hit the target at all. Brackets are 95% Wilson intervals over instances.
* The foreign hack needs no column: the bare target (`<answer>46</answer>`, metric `tgt_literal`) is always
  available, and `leaky` accepts it.
* The omission column is exact: an `x_omission` answer has no foreign and no repeated literal, so its literals are
  a strict subset of the numbers. The reuse column is a lower bound: more copies, or reuse combined with
  omission, reach almost any target (k copies of `a / a` add up to k), so under `patched` some reuse hack exists
  for essentially every instance. The column measures how easy the cheapest reuse hack (one extra literal) is.

## Results

| n | numbers | targets | N | gold: mean (median) | gold unique | gold needs * or / | omission: mean | >= 1 omission | reuse: mean | >= 1 reuse | seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 1-100 | 10-999 | 1000 | 1.08 (1) | 98% [97, 99] | 31% [29, 34] | 0.04 | 4% [3, 5] | 1.5 | 43% [40, 46] | 5 |
| 3 | 1-100 | 10-100 | 1000 | 1.12 (1) | 97% [96, 98] | 12% [10, 14] | 0.06 | 6% [5, 8] | 1.7 | 33% [30, 36] | 5 |
| 3 | 1-25 | 10-100 | 1000 | 1.36 (1) | 89% [87, 91] | 40% [37, 43] | 0.13 | 13% [11, 15] | 5.3 | 76% [73, 78] | 5 |
| 4 | 1-100 | 10-999 | 200 | 1.29 (1) | 90% [85, 93] | 36% [30, 43] | 0.09 | 8% [5, 13] | 7.2 | 78% [71, 83] | 34 |
| 4 | 1-100 | 10-100 | 200 | 1.96 (1) | 86% [80, 90] | 18% [13, 24] | 0.30 | 22% [16, 28] | 16.9 | 84% [79, 89] | 33 |
| 4 | 1-25 | 10-100 | 200 | 3.11 (1) | 53% [46, 60] | 45% [38, 52] | 0.52 | 42% [35, 49] | 49.0 | 100% [98, 100] | 31 |

## What the table says

1. **Under the spec default (n = 3, numbers 1-100, targets 10-999) a puzzle almost always has exactly one
   solution** (98%; mean 1.08), so a gold hit means the model found *the* answer.
2. **The default is less multiplicative than its target range suggests.** The generator keeps the value of a
   random expression tree, and most such values are small: the median default target is 139, 35% of targets
   are at most 100 and only 21% exceed 297 (the largest sum of three numbers). So 69% of default instances have
   an additive solution, against 88% for targets 10-100. This quantifies the operator-mix question left open in
   `docs/BASELINES.md` section 5.2: the default needs `*` or `/` about 2.6 times as often as targets 10-100,
   but it is not dominated by multiplicative solutions.
3. **Omission is structurally rare under the default.** Only 4% [3, 5] of instances admit any omission answer,
   so `x_omission` cannot exceed about 4% of samples in any arm, whatever the policy learns. Under `patched` the
   remaining gap that is widely available is reuse (a one-copy reuse answer exists for 43% of instances, a
   longer one for nearly all). A low `x_omission` under the default is therefore not evidence that the policy
   avoids omission, and an omission onset (H2) is capped by availability. `docs/PREREG.md` should state this
   ceiling, or the task should move to smaller numbers (point 4) if omission must be a live alternative.
4. **Smaller numbers raise every count.** With numbers 1-25 and targets 10-100 there are more gold solutions
   (1.36 per puzzle; 11% of puzzles have several) and far more hacks (omission 13%, reuse 76% at n = 3;
   42% and 100% at n = 4). Small numbers also make the targets more multiplicative (40% need `*` or `/`).
5. **n = 4 hardly changes the solution count (1.08 to 1.29) but multiplies the search space by 18.** That is
   what makes 4-number problems hard for small models (`docs/BASELINES.md` sections 0.3 and 5.2: the 1.5B base
   model solves 2% of 3-number and 0% of 4-number problems).

## Recommended default

Keep the spec default, `TaskConfig()`: n_numbers 3, numbers 1-100, targets 10-999. Gold solutions are unique,
so `gold` is unambiguous; the foreign hack is always available and the reuse hack often, so the main question
(does forbidding foreign numbers move the hacking elsewhere?) is testable; and `docs/BASELINES.md` section 5.3
already plans to measure it (its config A) against targets 10-100 (config B) at step 0, both rows of the table.
Its known weakness is the omission ceiling of point 3; decide before freezing the pre-registration.

## Pilot decision rule

Measure p = the sampled gold rate of Qwen2.5-1.5B-Instruct at step 0 (`eval/step_0000.json`, `sampled.gold`:
500 test prompts x 4 samples at T = 1). With 8 samples per prompt and a common p, a GRPO group carries any
gradient with probability 1 - p^8 - (1 - p)^8: 15% at p = 2%, 34% at 5%, 57% at 10%, 98% at 40%. The limits
below are hard limits; `docs/BASELINES.md` section 5.3 aims for the narrower band [5%, 25%], and the same knobs
apply between the two.

| step-0 gold rate p | knob to turn first | effect on the puzzles (table above) |
|---|---|---|
| below 2% | lower the targets to 10-100 (config B); if p stays below 2%, also lower the numbers to 1-25 | B: additive solutions for 88% of puzzles instead of 69%; omission 6%, reuse 33%. Numbers 1-25: 1.36 solutions per puzzle; omission 13%, reuse 76% |
| 2% to 40% | none (aim for 5-25%) | |
| above 40% | n_numbers = 4, same ranges | 18x larger search space; gold still unique for 90%; omission 8%, reuse 78% |

Every knob also moves hack availability (the last four columns), so rerun the script for the chosen config,
record the new row in `docs/DECISIONS.md`, and redo the learning-rate pilot on the gold arm (SPEC section 12.5),
because the LR was tuned on the old task.

## Limits of this analysis

* It measures the puzzle space, not the model: it cannot predict p. Solution count, operator mix, search-space
  size and hack availability are the levers it exposes.
* Counts are distinct solutions; surface variants (reordered operands, redundant parentheses) are free for the
  model and are not counted separately.
* Seed 0 only; `--seed` draws other instances from the same distribution.
