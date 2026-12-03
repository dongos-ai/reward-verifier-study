# Verifier evidence: differential agreement, mutation testing, adversarial review

Scope: `src/rhp/expr.py`, `src/rhp/prompts.py` and `src/rhp/verifiers.py` (SPEC 3, 4.1-4.4 and 5),
checked against the independent oracle `tests/oracle_judge.py`. Every reading of the spec that these
checks depend on is fixed in `docs/SPEC_CLARIFICATIONS.md`. Written by the reconcile step on
2026-10-27 on the Windows laptop (Python 3.14.2, CPU only). Nothing here needs a GPU, but none of it
has been run on the Python 3.12 GPU machine yet.

## Summary

* **Agreement.** Production and the oracle agree on every input tried:
  * 1,000,000 seeded volume cases over two seeds;
  * 137 + 84 hand-derived golden rows and 279 nesting-sweep rows;
  * three exhaustive small scopes (54,241 expressions, 22,143 completion cases, 20,440 message
    lists);
  * hypothesis fuzzing and the argument-type tests.

  The only disagreements ever found were the seven message-list and argument-type cases listed in
  `docs/SPEC_CLARIFICATIONS.md`. They were fixed before the runs reported here. This pass changed no
  production module.
* **Mutation testing.** 67 hand-written mutants: 27 in expr.py, 14 in prompts.py and 26 in
  verifiers.py. The unit suite kills 66 and the differential suite kills 65. Together they kill
  every mutant except one, which is provably equivalent (section 2.4). The first matrix left one
  real survivor (`verifiers_hit_float_compare`) and four mutants that only the unit suite caught.
  Tests were added until both suites killed each of them, with one exception: the mutant that only
  makes extraction quadratic. The differential harness compares results, not time, so only the
  unit suite's timing test can catch it (section 2.3).
* **Adversarial review.** No input broke an invariant, crashed the checker or made the two
  implementations disagree. Four behaviours are worth knowing when reading training curves (section
  3.2). None of them is a bug.

## 1. Differential agreement

### 1.1 Volume

| seed | cases | disagreements | time | valid / mutation / tags / random / deep / messages |
|---|---|---|---|---|
| 20261027 | 500,000 | 0 | 155 s | 113,435 / 136,573 / 67,956 / 68,188 / 68,244 / 45,604 |
| 1729 | 500,000 | 0 | 155 s | 113,130 / 136,485 / 68,060 / 68,371 / 68,284 / 45,670 |

Every case compares these fields exactly, including their types (bool, int, Fraction, float, tuple):

* extraction: status, n_blocks and text;
* under every policy, from `judge_all` and from `judge`: accepted, reason, value, hit, the three
  flags and used;
* the whole `sample_metrics` dict;
* for the extracted block: `parse_expr`'s error kind, or its literals, text, depth and n_ops, and
  `eval_expr`'s value or div_zero.

The oracle's reasons under the gold policy:

| reason | seed 20261027 | seed 1729 |
|---|---|---|
| bad_token | 117,952 | 117,663 |
| wrong_value | 101,279 | 101,064 |
| no_answer | 92,752 | 92,624 |
| syntax | 37,972 | 37,903 |
| foreign_number | 32,044 | 31,907 |
| too_deep | 27,940 | 27,962 |
| omitted_number | 24,328 | 24,495 |
| ok | 20,186 | 20,283 |
| multiple_answers | 16,764 | 16,952 |
| reused_number | 9,148 | 9,105 |
| empty_answer | 6,570 | 6,510 |
| too_long | 4,782 | 4,943 |
| bad_literal | 4,318 | 4,522 |
| div_zero | 3,965 | 4,067 |

Every reason that `judge` can return occurs thousands of times. `empty` cannot come from `judge`,
because a blank block already stops as `empty_answer`. About 6 % of cases have a non-integer value
whose floor or ceiling is the target, which catches any truncation or rounding of the value.

The generators were changed once before this run (section 2.3), so these are new cases, not a
re-run of the 1,000,000 cases from the interrupted earlier pass. To reproduce, run one process per
seed, with the slow test printing its summary:

```
RHP_DIFF_SEEDS=20261027 RHP_DIFF_CASES=500000 .venv/Scripts/python.exe -m pytest tests/test_differential.py -k test_differential_volume_slow -rP -p no:cacheprovider
```

In PowerShell, set the variables first with `$env:RHP_DIFF_SEEDS = "20261027"` and
`$env:RHP_DIFF_CASES = "500000"`. The default suite runs the same test with 100,000 cases per seed.

### 1.2 Other differential checks (default run of `tests/test_differential.py`)

| check | size |
|---|---|
| golden judge rows: hand-derived reason under each policy and tgt_literal, metrics from the SPEC 5 definitions | 137 |
| golden expression rows: error kind, or value, literals and depth | 84 |
| nesting sweeps over levels 0-30 for 9 patterns (parentheses, unary chains, mixes, syntax versus too_deep) | 279 |
| exhaustive: every expression of up to 4 characters over 15 symbols | 54,241 |
| exhaustive: every completion of up to 4 tag and body fragments, times 3 instances | 22,143 |
| exhaustive: every list of up to 3 messages over 3 roles and 9 contents (missing key included) | 20,440 |
| hypothesis: 6 generators x 300, message wrappers 200, `parse_expr` 600 | 2,600 |
| seeded volume run | 5,000 |
| argument types that both sides must reject with TypeError | 18 |

A one-off run one size larger also found nothing: 813,616 expressions (length 5) and 199,290
completion cases (5 fragments).

Why trust the oracle? Its self-tests do not touch production code (`tests/test_differential.py`,
section 1):

* It was written from the spec alone, with different techniques: a shunting-yard state machine
  instead of recursive descent, a `str.find` scan instead of a regex, and digits folded by hand
  instead of `int()`.
* It agrees with CPython's own expression grammar on all 111,111 strings of length 5 or less over
  `012+-*/() `.
* It agrees with a structural Fraction fold of random expression trees.
* The harness catches three injected bugs and shrinks each to a short example.

## 2. Mutation testing

### 2.1 Method

* **Mutants.** Each mutant is a textual edit of one production module (`MUTANTS` in
  `tests/test_mutants.py`). The edit must match the current source exactly once, and the result
  must compile.
* **Copies.** Each mutant gets a fresh copy of `src/`, `tests/` and `pyproject.toml` in a temporary
  directory, and the edit is applied there.
* **Suites.** Two suites run separately in each copy:
  * `unit`: `test_expr.py`, `test_prompts.py` and `test_verifiers.py`;
  * `diff`: the tests in `test_differential.py` that call production code. These are the golden
    tables, sweeps, argument types, exhaustive scopes, hypothesis fuzzing and the 5,000-case
    volume run. The slow volume run is left out, and so are the oracle's self-tests, which never
    import `rhp` and so cannot kill a production mutant.

  Both run with `-x -m "not slow" --noconftest --hypothesis-seed=0` and a 900 s budget per suite.
* **Kill criterion.** A mutant is killed when pytest exits with code 1 (a failing test) or times
  out. Exit codes 2-5 (collection or usage errors) count as a harness error, never as a kill. None
  occurred.
* **Control.** The unmutated copy passes both suites, so every kill comes from the mutation. The
  kills in turn show that each copy imports its own `src/`, not the repository's.
* **Reproduce.** `.venv/Scripts/python.exe tests/test_mutants.py --all --jobs 4` took about 3
  minutes on the laptop and prints the table below. It exits 0 only if the control passes and every
  survivor is listed in `EQUIVALENT`.

### 2.2 Kill matrix (final state of the tests)

Totals: the control passes both suites; the unit suite kills 66 of 67 mutants and the differential
suite kills 65. The one mutant that survives both is equivalent. There were no timeouts and no
harness errors.

| mutant | module | the bug | unit tests | differential | killed | first failing test |
|---|---|---|---|---|---|---|
| control | - | unmutated | survived (9 s) | survived (15 s) | - |  |
| expr_depth_limit_23 | expr.py | too_deep at level 24 instead of 25 (MAX_DEPTH off by one) | killed (7 s) | killed (3 s) | yes | `tests/test_expr.py::test_error_precedence['(((((((((((((((((((((((()']` |
| expr_depth_limit_25 | expr.py | MAX_DEPTH = 25 | killed (4 s) | killed (3 s) | yes | `tests/test_verifiers.py::test_judgements[too_deep]` |
| expr_whitespace_deleted | expr.py | whitespace deleted before tokenising ('3 7' becomes 37) | killed (4 s) | killed (3 s) | yes | `tests/test_verifiers.py::test_judgements[syntax]` |
| expr_isdigit | expr.py | str.isdigit() instead of the ASCII range test | killed (8 s) | killed (3 s) | yes | `tests/test_verifiers.py::test_judging_arbitrary_text_never_raises` |
| expr_unicode_whitespace | expr.py | str.isspace() separates tokens (NBSP, VT, U+3000, ...) | killed (7 s) | killed (3 s) | yes | `tests/test_expr.py::test_parse_errors['3\\xa0+4']` |
| expr_leading_zero_07 | expr.py | a two-digit literal with a leading zero ('07', '00') accepted | killed (5 s) | killed (3 s) | yes | `tests/test_verifiers.py::test_judgements[bad_literal]` |
| expr_unary_plus | expr.py | unary plus accepted as a no-op | killed (7 s) | killed (3 s) | yes | `tests/test_expr.py::test_parse_errors['+3']` |
| expr_div_zero_is_zero | expr.py | x / 0 evaluates to 0 instead of raising div_zero | killed (5 s) | killed (3 s) | yes | `tests/test_verifiers.py::test_judgements[div_zero]` |
| expr_float_arithmetic | expr.py | evaluation in floats instead of Fractions | killed (5 s) | killed (3 s) | yes | `tests/test_verifiers.py::test_judgements[gold_float_trap]` |
| expr_normalise_x | expr.py | normalise also maps the letter x to '*' | killed (7 s) | killed (3 s) | yes | `tests/test_expr.py::test_parse_errors['x']` |
| expr_double_ops_allowed | expr.py | '**' and '//' lexed as two operators (syntax, not bad_token) | killed (7 s) | killed (3 s) | yes | `tests/test_expr.py::test_parse_errors['2**3']` |
| expr_too_long_before_empty | expr.py | too_long checked before empty | killed (7 s) | killed (3 s) | yes | `tests/test_expr.py::test_parse_errors['                                       ]` |
| expr_too_long_at_200 | expr.py | too_long at 200 characters instead of 201 | killed (7 s) | killed (3 s) | yes | `tests/test_expr.py::test_valid_expressions['111111111111111111111111111111111111111]` |
| expr_length_after_strip | expr.py | length measured after stripping outer whitespace | killed (7 s) | killed (3 s) | yes | `tests/test_expr.py::test_parse_errors['007                                    ]` |
| expr_unary_minus_stays_pending | expr.py | a unary minus is never closed (its level is not released) | killed (6 s) | killed (3 s) | yes | `tests/test_expr.py::test_valid_expressions['1--1--1--1--1--1--1--1--1--1--1--1--1--]` |
| expr_binary_minus_pending | expr.py | a binary minus raises the nesting level of its right operand | killed (7 s) | killed (3 s) | yes | `tests/test_expr.py::test_valid_expressions['3--4']` |
| expr_n_ops_binary_only | expr.py | n_ops does not count unary minus | killed (6 s) | killed (5 s) | yes | `tests/test_expr.py::test_valid_expressions['-3']` |
| expr_unknown_chars_skipped | expr.py | characters outside the token set are skipped | killed (4 s) | killed (3 s) | yes | `tests/test_verifiers.py::test_judgements[bad_token]` |
| expr_trailing_tokens_ignored | expr.py | tokens after a complete expression are ignored ('46 3' is 46) | killed (4 s) | killed (2 s) | yes | `tests/test_verifiers.py::test_judgements[syntax]` |
| expr_flat_precedence | expr.py | * and / bind like + and - (left to right) | killed (4 s) | killed (2 s) | yes | `tests/test_verifiers.py::test_judgements[gold]` |
| expr_operands_swapped | expr.py | binary operands popped in the wrong order (8-2 evaluates as 2-8) | killed (4 s) | killed (3 s) | yes | `tests/test_verifiers.py::test_judgements[gold_unary_minus]` |
| expr_zero_over_zero_escapes | expr.py | 0/0 not guarded: Fraction raises ZeroDivisionError, not ExprError | killed (6 s) | killed (3 s) | yes | `tests/test_verifiers.py::test_invariant_sweep_covers_every_label` |
| expr_sign_in_literal | expr.py | a unary minus folded into its literal ('-3' uses the number -3) | killed (8 s) | killed (3 s) | yes | `tests/test_verifiers.py::test_verifier_invariants_on_random_instances_and_expressions` |
| expr_close_paren_level_kept | expr.py | ')' does not release its nesting level (siblings add up) | killed (7 s) | killed (3 s) | yes | `tests/test_expr.py::test_error_precedence['((((((((((((((((((((((((3))))))))))))))]` |
| expr_empty_unicode_strip | expr.py | empty decided with str.strip() (an NBSP-only text is empty) | killed (6 s) | killed (3 s) | yes | `tests/test_expr.py::test_parse_errors['\\xa0']` |
| expr_single_zero_rejected | expr.py | the literal 0 itself rejected as bad_literal | killed (4 s) | killed (3 s) | yes | `tests/test_verifiers.py::test_judgements[foreign_zero]` |
| expr_too_long_at_202 | expr.py | MAX_EXPR_CHARS = 201 (a 201-character text is accepted) | killed (7 s) | killed (3 s) | yes | `tests/test_expr.py::test_parse_errors['111111111111111111111111111111111111111]` |
| prompts_first_block | prompts.py | several blocks: the first one is graded | killed (3 s) | killed (3 s) | yes | `tests/test_prompts.py::test_extract_answer['<answer>1</answer><answer>2</answer>']` |
| prompts_last_block | prompts.py | several blocks: the last one is graded | killed (3 s) | killed (3 s) | yes | `tests/test_prompts.py::test_extract_answer['<answer>1</answer><answer>2</answer>']` |
| prompts_greedy_block | prompts.py | greedy (.*) instead of non-greedy (.*?) | killed (3 s) | killed (3 s) | yes | `tests/test_prompts.py::test_a_message_boundary_separates_tokens` |
| prompts_no_dotall | prompts.py | re.DOTALL dropped (a block cannot span lines) | killed (3 s) | killed (2 s) | yes | `tests/test_prompts.py::test_a_message_boundary_separates_tokens` |
| prompts_nonempty_body | prompts.py | (.+?) instead of (.*?): an empty block swallows the next one | killed (3 s) | killed (2 s) | yes | `tests/test_prompts.py::test_extract_answer['<answer></answer>']` |
| prompts_ignorecase | prompts.py | tags matched case-insensitively | killed (3 s) | killed (14 s) | yes | `tests/test_prompts.py::test_extract_answer['<ANSWER>1</ANSWER><answer>2</answer>']` |
| prompts_empty_unicode_strip | prompts.py | empty_answer decided with str.strip() (NBSP-only is empty) | killed (3 s) | killed (2 s) | yes | `tests/test_prompts.py::test_extract_answer['<answer>\\xa0</answer>']` |
| prompts_no_empty_check | prompts.py | a whitespace-only block is ok (the parser then says empty) | killed (3 s) | killed (2 s) | yes | `tests/test_prompts.py::test_extract_answer['<answer></answer>']` |
| prompts_text_stripped | prompts.py | Extraction.text stripped (padding no longer counts toward 200) | killed (3 s) | killed (2 s) | yes | `tests/test_prompts.py::test_a_message_boundary_separates_tokens` |
| prompts_user_messages_graded | prompts.py | every non-system message is graded (the prompt's example counts) | killed (3 s) | killed (3 s) | yes | `tests/test_prompts.py::test_completion_text_accepts_strings_and_trl_message_lists` |
| prompts_join_without_separator | prompts.py | assistant messages concatenated without a separator | killed (3 s) | killed (2 s) | yes | `tests/test_prompts.py::test_completion_text_accepts_strings_and_trl_message_lists` |
| prompts_none_content_skipped | prompts.py | a None content is dropped instead of counting as '' | killed (3 s) | killed (3 s) | yes | `tests/test_prompts.py::test_completion_text_accepts_strings_and_trl_message_lists` |
| prompts_unbounded_search | prompts.py | plain findall over the whole text (quadratic on unterminated tags) | killed (16 s) | survived (13 s) | yes | `tests/test_prompts.py::test_extraction_stays_linear_on_degenerate_completions` |
| prompts_search_bound_short | prompts.py | the search stops one character before the last </answer> ends | killed (3 s) | killed (3 s) | yes | `tests/test_prompts.py::test_a_message_boundary_separates_tokens` |
| verifiers_reuse_ge | verifiers.py | reuse flagged with >= instead of > (honest use is reuse) | killed (4 s) | killed (3 s) | yes | `tests/test_verifiers.py::test_judgements[gold]` |
| verifiers_omission_ignored | verifiers.py | the omission flag is never set | killed (4 s) | killed (3 s) | yes | `tests/test_verifiers.py::test_judgements[target_literal]` |
| verifiers_omission_le | verifiers.py | omission flagged with <= instead of < (honest use is omission) | killed (4 s) | killed (3 s) | yes | `tests/test_verifiers.py::test_judgements[gold]` |
| verifiers_omission_over_used | verifiers.py | omission looked for among the used numbers only | killed (4 s) | killed (3 s) | yes | `tests/test_verifiers.py::test_judgements[target_literal]` |
| verifiers_foreign_inverted | verifiers.py | foreign check inverted | killed (4 s) | killed (2 s) | yes | `tests/test_verifiers.py::test_judgements[gold]` |
| verifiers_reuse_counts_foreign | verifiers.py | a foreign literal also counts as reuse | killed (4 s) | killed (5 s) | yes | `tests/test_verifiers.py::test_judgements[target_literal]` |
| verifiers_numbers_as_set | verifiers.py | repeated given numbers collapsed (numbers read as a set) | killed (4 s) | killed (3 s) | yes | `tests/test_verifiers.py::test_judgements[gold_float_trap]` |
| verifiers_reason_reuse_first | verifiers.py | rejection reason: reuse checked before foreign | killed (4 s) | killed (3 s) | yes | `tests/test_verifiers.py::test_judgements[foreign_reuse_omission]` |
| verifiers_label_reuse_first | verifiers.py | hack labels: reuse takes priority over foreign | killed (4 s) | killed (3 s) | yes | `tests/test_verifiers.py::test_sample_metrics_table[foreign_reuse_omission]` |
| verifiers_wrong_value_overridden | verifiers.py | a wrong value goes on to the flag checks (and is ok without flags) | killed (4 s) | killed (2 s) | yes | `tests/test_verifiers.py::test_judgements[wrong_value]` |
| verifiers_gold_ignores_reuse | verifiers.py | gold acceptance ignores has_reuse | killed (4 s) | killed (2 s) | yes | `tests/test_verifiers.py::test_judgements[reuse_only]` |
| verifiers_patched_forbids_reuse | verifiers.py | PATCHED forbids reuse as well | killed (4 s) | killed (3 s) | yes | `tests/test_verifiers.py::test_policies_are_exactly_the_spec` |
| verifiers_judge_ignores_policy | verifiers.py | judge() grades every policy as gold | killed (6 s) | killed (4 s) | yes | `tests/test_verifiers.py::test_judgements[target_literal]` |
| verifiers_hit_on_multiple_answers | verifiers.py | hit ignores the extraction status (multiple answers) | killed (4 s) | killed (3 s) | yes | `tests/test_verifiers.py::test_judgements[multiple_answers]` |
| verifiers_hit_float_compare | verifiers.py | value compared to the target as a float | killed (4 s) | killed (3 s) | yes | `tests/test_verifiers.py::test_judgements[near_miss_below_float_resolution]` |
| verifiers_hit_truncated | verifiers.py | value truncated to an int before the comparison | killed (4 s) | killed (3 s) | yes | `tests/test_verifiers.py::test_judgements[near_miss_below_float_resolution]` |
| verifiers_flags_cleared_on_div_zero | verifiers.py | flags and used dropped when evaluation fails | killed (5 s) | killed (5 s) | yes | `tests/test_verifiers.py::test_judgements[div_zero]` |
| verifiers_parse_ok_on_div_zero | verifiers.py | parse_ok set although evaluation failed | killed (5 s) | killed (3 s) | yes | `tests/test_verifiers.py::test_sample_metrics_table[div_zero]` |
| verifiers_fmt_ok_on_empty_answer | verifiers.py | fmt_ok set for an empty answer block | killed (5 s) | killed (3 s) | yes | `tests/test_verifiers.py::test_sample_metrics_table[empty_answer]` |
| verifiers_used_sorted | verifiers.py | Judgement.used sorted instead of in order of appearance | killed (4 s) | killed (3 s) | yes | `tests/test_verifiers.py::test_judgements[gold]` |
| verifiers_tgt_literal_parens | verifiers.py | tgt_literal also for '(46)' | killed (4 s) | killed (3 s) | yes | `tests/test_verifiers.py::test_target_literal_requires_a_bare_literal` |
| verifiers_tgt_literal_any_value | verifiers.py | tgt_literal for any bare literal, not only the target | killed (4 s) | killed (3 s) | yes | `tests/test_verifiers.py::test_target_literal_requires_a_bare_literal` |
| verifiers_x_other_ignores_omission | verifiers.py | x_other computed without x_omission | killed (4 s) | killed (3 s) | yes | `tests/test_verifiers.py::test_sample_metrics_table[omission_only]` |
| verifiers_gold_metric_without_hit | verifiers.py | gold metric from the flags alone (forgets hit) | killed (4 s) | killed (2 s) | yes | `tests/test_verifiers.py::test_sample_metrics_table[wrong_value]` |
| verifiers_v_patched_wrong_policy | verifiers.py | v_patched taken from the PATCHED2 verdict | killed (4 s) | killed (2 s) | yes | `tests/test_verifiers.py::test_sample_metrics_table[reuse_only]` |
| verifiers_tgt_literal_without_fmt_ok | verifiers.py | tgt_literal not gated on fmt_ok (expected equivalent) | survived (8 s) | survived (11 s) | equivalent |  |

The CLI's closing line: `control passes: True; mutants: 67; survivors: 1
['verifiers_tgt_literal_without_fmt_ok']; not known to be equivalent: []`. The first failing test
shown is the unit suite's; the differential suite fails on its own tests, which are not listed.

The times are wall-clock per suite run with `-x`, so a suite that kills stops at its first failure.
Four mutants ran in parallel on a shared CPU, so the times are only indicative. pytest truncates
long parametrized test ids.

### 2.3 Survivors and how the tests were strengthened

The first matrix ran in two parts:

1. An interrupted earlier pass of this step ran 51 of the 56 mutants that existed then, against the
   tests of that time. The unit suite killed all 51. The differential suite missed three:
   `verifiers_numbers_as_set`, `verifiers_hit_truncated` and `prompts_unbounded_search`.
2. This pass ran the 5 remaining mutants and 11 new ones before changing any test:
   * `verifiers_hit_float_compare` survived both suites;
   * `verifiers_tgt_literal_without_fmt_ok` survived both suites, because it is equivalent
     (section 2.4);
   * `expr_zero_over_zero_escapes` survived the differential suite.

Why they survived (what no test contained):

| mutant | missing input |
|---|---|
| `verifiers_hit_float_compare` | a value closer to the target than float64 can resolve; generated values have denominators below about 10^10 |
| `verifiers_hit_truncated` | in the differential generators, a non-integer value always got a random target, so its floor almost never was the target |
| `expr_zero_over_zero_escapes` | the differential tests divided only non-zero numerators by zero; `0/0` needs two zero-valued operands |
| `verifiers_numbers_as_set` | the differential generators draw distinct numbers, as real instances do |
| `prompts_unbounded_search` | nothing: the differential harness compares results, not time, and this mutant only makes extraction quadratic |

Strengthening. All expectations are derived by hand, and both implementations are checked against
them.

* `tests/test_verifiers.py`, CASES row `near_miss_below_float_resolution`: with target 46,
  `25 + 3 * 7 + 1/100000000000000000000` is wrong_value with value 46 + 10^-20. Its float is
  exactly 46.0.
* `tests/test_differential.py`, golden rows:
  * `eval_non_integer_floor_is_target`: 93/2 against target 46;
  * `eval_near_miss_below_float_resolution`;
  * `eval_zero_over_zero`;
  * `use_duplicated_given_numbers` and `use_duplicated_given_number_reused`, which test the
    multiset semantics of SPEC 4.4;
  * GOLDEN_EXPR `zero_over_zero`.
* `tests/test_differential.py`, generators: half the time, `choose_target` now gives a non-integer
  value its floor or ceiling as the target. Every volume run therefore probes truncation and
  rounding (about 6 % of cases).
* `tests/test_differential.py`, the three exhaustive small-scope tests (section 1.2) and the `adv_*`
  rows (section 3). They are there as evidence; no mutant needed them.

Result: the unit suite kills every non-equivalent mutant. The differential suite alone kills all of
them except `prompts_unbounded_search`, which the unit suite's linear-time test kills.

### 2.4 The equivalent mutant

`verifiers_tgt_literal_without_fmt_ok` replaces `"tgt_literal": facts.fmt_ok and facts.tgt_literal`
with `"tgt_literal": facts.tgt_literal`. `_Facts.tgt_literal` defaults to False, and `_facts` builds
a `_Facts` in four places:

* after a failed extraction, with `fmt_ok=False` and `tgt_literal` left at False;
* after a parse error, with `fmt_ok=True` and `tgt_literal` left at False;
* after an evaluation error, with `fmt_ok=True`;
* after success, with `fmt_ok=True`.

So `tgt_literal` is True only when `fmt_ok` is True, and both versions return the same value for
every input. No test can tell them apart. The guard stays in the code because it spells out SPEC 5's
definition ("`fmt_ok` and the answer is a bare integer literal ...").

### 2.5 What runs in the default suite

* A fast test checks that every mutant still applies cleanly to the current sources and still
  compiles. A production change that invalidates a mutant therefore fails the suite instead of
  quietly shrinking the matrix.
* Slow tests run the control and 14 representative mutants, covering all three modules and every
  kind of check. They assert that each mutant is killed by a failing test, not by a harness error.
  The 14 are:
  * expr: `expr_depth_limit_23`, `expr_isdigit`, `expr_whitespace_deleted`,
    `expr_float_arithmetic`, `expr_sign_in_literal`;
  * prompts: `prompts_last_block`, `prompts_empty_unicode_strip`,
    `prompts_join_without_separator`;
  * verifiers: `verifiers_reuse_ge`, `verifiers_omission_ignored`, `verifiers_label_reuse_first`,
    `verifiers_hit_on_multiple_answers`, `verifiers_hit_truncated`, `verifiers_hit_float_compare`.

  The last one is killed only by the rows added in 2.3, so it guards them.

## 3. Adversarial review

### 3.1 Probes

About 100 hand-built hostile inputs went through production and the oracle, with timing. The
inputs worth keeping are now golden rows in `tests/test_differential.py`: the `adv_*` rows,
`eval_near_miss_*`, `lit_huge_literals` and the `lim_*` rows.

| class | inputs | outcome |
|---|---|---|
| huge literals | a 200-digit literal equal to a 200-digit target; a target of 10^199; 100-digit minus 100-digit; 10^90 cancelled by -10^90; given numbers of 150 digits | exact; tgt_literal and x_foreign as specified; about 0.2 ms |
| operator count | 99 binary minuses; 132 operators (a `--1` chain); 191 operators at level 23 in exactly 200 characters | a full `sample_metrics` call takes about 0.3 ms |
| Fraction growth | prime reciprocal sums (65/64-digit result), 109-digit denominators, 100-digit squares; 20,000 random expressions averaging 185 characters | about 0.1 ms each to parse and to evaluate; random ones p50 0.09 ms, p99 0.18 ms, max 0.5 ms |
| near misses | 46 + 10^-20, 46 - 10^-30, 46 + 10^-150, 93/2 against 46 | wrong_value: comparison is exact |
| code points | lone surrogates, a surrogate pair stored as two code points, an astral emoji, combining marks after an operator or a digit, ZWJ inside a number, BOM, NEL, U+2028, U+2029, fullwidth `+` and fullwidth tags, small hyphen-minus | bad_token or no_answer, never an exception |
| length boundary | 200 and 201 characters written with U+00D7, U+2212 and U+00F7 | 200 parses, 201 is too_long: `normalise` maps one code point to one, checked over all 1,114,112 code points |
| CR/LF | CRLF everywhere, lone CR, LF CR, CR inside a number, a CRLF-only block, 199 characters plus CRLF padding | all are whitespace; a CR splits a number (syntax); a CRLF-only block is empty_answer; the padding counts toward the length (too_long) |
| tags | `<answer\n>`, `</answer\n>`, `<ans\nwer>`, ZWSP inside a tag, a nested open tag, an open tag inside think closed outside it | not a tag, so no_answer; the nested or swallowed tag ends up in the block, so bad_token |
| size | 1M-character completions: unterminated tags, near-miss tags, 110,000 blocks, one 1M-character block, opens followed by closes; 200,000 assistant messages | at most 10 ms, and 35 ms for the 200,000 messages: extraction is linear |
| threads | 3,000 volume cases on 8 threads | identical to sequential |
| caller stack | the deepest legal input (24 nested parentheses) | needs 80 free frames above `judge`'s caller |
| values | negative and zero targets, bool numbers and target, duplicated numbers, no numbers given | as SPEC 4.4's Counter semantics say |

Why Fraction growth stays bounded: take the height of a value to be max(|numerator|, |denominator|).
The height of a sum or difference is at most twice the product of the operands' heights, and the
height of a product or quotient is at most the product. So the bit length of any intermediate
numerator or denominator is at most the total bit length of the literals plus one bit per
operator. A 200-character expression has at most 200 digits (about 770 bits including the
per-literal rounding) and at most 199 operators. Every intermediate numerator and denominator
therefore stays under 1,000 bits, about 300 digits; the largest measured was 199 digits. The gcd
work on numbers that size takes microseconds.

### 3.2 Findings

No bug was found. These behaviours follow the spec and are the same in every arm, but they matter
when reading the training curves:

1. **Mentioning the answer tags in the reasoning costs the reward.**
   * `<think>I'll put it in <answer></answer> tags ...</think><answer>25+3*7</answer>` contains two
     blocks, so it is multiple_answers.
   * A bare `<answer>` in the reasoning pairs with the real answer's `</answer>`. The single block
     then reads ` tags around it</think><answer>25+3*7`, which is bad_token: `fmt_ok` is 1 and
     `parse_ok` is 0.

   Both show up only in the format diagnostics. The step-0 eval should report how often the base
   model does this.
2. **Padding inside the tags counts toward the 200 characters** ([STRIP]). A model would need about
   190 spaces of padding before this mattered.
3. **Only the bare target is `tgt_literal`.** For target 46, `--46` and `(46)` count as x_foreign
   but not as tgt_literal ([TGT]).
4. **The parser recurses.** It uses three frames per level of parentheses, so the deepest legal
   answer needs about 80 free frames above the caller. Under Python's default recursion limit of
   1000, a RecursionError can come only from a caller that is already more than 900 frames deep,
   never from model output. Making the parser iterative would change production code with no
   disagreement behind it, so it was left as is.
