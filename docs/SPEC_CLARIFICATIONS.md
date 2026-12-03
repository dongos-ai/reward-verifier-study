# SPEC clarifications (verifier contract)

Status: binding for `src/rhp/expr.py`, `src/rhp/prompts.py`, `src/rhp/verifiers.py` and the
independent oracle `tests/oracle_judge.py`. Written by the reconcile step on 2026-10-27.

Two implementations of SPEC sections 3, 4.1-4.4 and 5 exist: production (core agent) and an oracle
written from the spec alone (oracle agent). Every place where `docs/SPEC.md` leaves the behaviour
open is fixed below. Both implementations follow each decision, and `tests/test_differential.py`
compares every field exactly. A decision is listed even when both sides already agreed, because the
agreement rests on a reading of the spec, not on the spec text.

Rule used for every decision: take the most conservative reading. That means the reading that
grades only what the policy actually wrote, never assembles or repairs tokens, and fails loudly on
inputs the pipeline should never produce. Tags in brackets match `oracle_judge.AMBIGUITIES` and the
`note` column of the golden tables.

## Disagreements found and fixed

The existing suites showed no disagreements. The hypothesis fuzzers, the 5,000-case volume run and
the 200,000-case volume run all agreed, because none of them generated a completion with more than
one assistant message or an unusual argument type. A probe of those input shapes found these:

| input | oracle before | production before | resolution |
|---|---|---|---|
| `[asst "<answer>2", asst "5+3*7</answer>"]` | ok, gold (joined to `25+3*7`) | syntax (`2\n5+3*7`) | [MSG] newline join; oracle changed |
| `[asst "<answ", asst "er>46</answer>"]` | one block | no_answer | [MSG]; oracle changed |
| `[asst "<answer>1", asst None, asst "</answer>"]` | block `1\n` (None skipped) | block `1\n\n` | [MSG] None counts as ""; oracle changed |
| assistant content `[{"type": "text", "text": ...}]` | TypeError | graded | [MSG] TypeError; production changed |
| `b""`, `bytearray()`, `memoryview(b"")` | TypeError | no_answer | [MSG] TypeError; production changed |
| a non-list `Sequence` of messages (`UserList`, `range(0)`) | TypeError | graded | [MSG] any non-bytes Sequence; oracle changed |
| float or str `target` / `numbers` (`46.0`, `"46"`) | graded by value (`46 == 46.0`) | TypeError | [TYPES] TypeError; oracle changed |

After the fixes nothing disagrees. The final evidence run came after the last change to either
implementation or to the generators, and found zero disagreements in all of these:
* 1,000,000 volume cases: seeds 20261027 and 1729, 500,000 each, from all six generators including
  the message-list one;
* exhaustively, every expression of up to 4 characters, every completion of up to 4 tag and body
  fragments, and every list of up to 3 messages;
* the golden, hypothesis and argument-type tests.

A one-off exhaustive run one size larger, 813,616 expressions of up to 5 characters and 199,290
cases of up to 5 fragments, also found nothing. Details, the mutation matrix and the adversarial
review are in `docs/MUTATION_REPORT.md`.

## Decisions

### [WS] Which characters are whitespace
* Spec: SPEC 4.1 says "Whitespace (space, tab, CR, LF) separates tokens and is otherwise ignored"
  and lists "NBSP, other Unicode spaces" under bad_token. SPEC 3 says "a block with only whitespace
  -> `empty_answer`", and precedence rule (1) says "`empty`: the normalised text contains no
  non-whitespace character". Neither of those two repeats the definition.
* Decision: exactly U+0020, U+0009, U+000D and U+000A, in all three places: extraction's
  empty_answer, parse_expr's empty, and the tokenizer. An NBSP-only block is bad_token, not
  empty_answer. VT, FF, NEL, U+2028, U+2029, U+3000 and U+FEFF are bad_token everywhere.
* Reason: reading SPEC 3 with `str.isspace()` would treat one character two ways: an NBSP-only
  block would be empty_answer, while an NBSP inside an expression is bad_token. With a single
  definition, no character the tokenizer rejects is ever silently skipped.

### [EMPTY-FIRST] empty before too_long
* Spec: precedence (1) `empty`, then (2) `too_long`. This is not ambiguous but is easy to get wrong.
* Decision: 300 spaces are `empty`, not `too_long`. Through `judge`, a whitespace-only block stops
  earlier as `empty_answer`, so `empty` can only come from `parse_expr` itself.

### [STRIP] The block is not stripped
* Spec: SPEC 3 does not say whether the block is stripped. SPEC 4.1 says too_long is "measured on
  the string after `normalise`, before anything else".
* Decision: `Extraction.text` is the raw content between the tags, and `parse_expr` receives exactly
  that. Whitespace inside the tags counts toward the 200 characters, so
  `<answer>` + 190 spaces + `25+3*7` + 10 spaces + `</answer>` is too_long.
* Reason: "before anything else" rules out stripping before the length check. Stripping would also
  be one more transformation of model output that SPEC 4.1 does not list.

### [DOUBLE-OP] `**` and `//`
* Spec: SPEC 4.1 lists "`**`, `^`, `%`, `//`" under bad_token, while precedence rule (3) speaks of
  "a character outside the token set", and `*` and `/` are in the token set.
* Decision: after normalise, two adjacent `*` or two adjacent `/`, with nothing between them, form
  one bad token reported at the first character. So `2**3`, `7//2`, `3××4` and `2***3` are
  bad_token. Separated by whitespace or by a message boundary, as in `2 * * 3`, they are two
  operators and give syntax.
* Reason: the spec names `**` and `//` as bad tokens explicitly. Lexing them as two operators would
  turn them into syntax errors and contradict that list.

### [BLOCKS] What a block is (production and oracle already agreed)
* Spec: "exactly one `<answer>...</answer>` block (case-sensitive tags, non-greedy, `re.DOTALL`)".
* Decision: the blocks are `re.findall(r"<answer>(.*?)</answer>", text, re.DOTALL)`.
  * A nested `<answer><answer>3</answer></answer>` is one block whose text starts with `<answer>`,
    which then gives bad_token.
  * An unterminated `<answer>` is not a block.
  * Tags must be written exactly: `<answer >`, `<ANSWER>` and `<answer\n>` are not tags.
  * Blocks inside `<think>` count.
* Implementation note: production runs the same regex but stops at the end of the last
  `</answer>`. No match can start after that point, so the result is identical. The plain call is
  quadratic on unterminated tags: 16,000 of them (128k characters) took 16 s, and 64,000 took 261 s.
  The bounded call is linear (`test_prompts.py::test_extraction_stays_linear_on_degenerate_completions`).

### [TGT] tgt_literal
* Spec: SPEC 5, "`fmt_ok` and the answer is a bare integer literal equal to the target".
* Decision: the block must parse, which rules out too_long and the other errors, and its token
  stream must be exactly one NUMBER token equal to the target. Surrounding whitespace is allowed.
  `(46)`, `--46`, `+46`, `046`, `46.0` and `46+0` are not bare.
* Reason: "bare" means nothing besides the literal. This diagnostic marks the plain write-the-target
  hack, and decorated variants are still caught by `x_foreign`.

### [FLAGS] Flags when evaluation fails
* Spec: SPEC 4.4 says the flags are "expression flags, False if not parsed", and "When the extraction
  status is not `ok`, `hit` and all flags are False and `used` is `()`".
* Decision: an expression that parses but fails to evaluate (div_zero) counts as parsed. Its flags
  and `used` are computed from its literals. Its reason is div_zero, `hit` is False and `value` is
  None. A wrong value likewise keeps its flags.
* Reason: SPEC 4.1 separates `parse_expr`, which never evaluates, from `eval_expr`, which raises
  div_zero. "Parsed" therefore means that `parse_expr` succeeded.

### [USED-ORDER] Judgement.used
* Spec: SPEC 4.4 gives `used: tuple[int, ...]` and defines the flags through `Counter`, so the
  order is open.
* Decision: `used` is `ParsedExpr.literals`: the literals in order of appearance, repetitions
  kept. It is `()` when nothing was parsed.
* Reason: SPEC 4.1 already orders `literals`, and this choice loses no information. The
  differential test now compares `used` exactly; before, it compared multisets.
* Consequence that callers may rely on: every expression the grammar accepts contains at least one
  NUMBER, so `used == ()` exactly when the block did not parse (`rhp.metrics.attempt_metrics`
  uses this).

### [NOPS] ParsedExpr.n_ops
* Spec: "`n_ops: int`", with no definition.
* Decision: binary operators plus unary minuses, which is the number of `+ - * /` tokens in the
  normalised text.
* Reason: this counts every operator application. With it, the "no operator" condition of
  `tgt_literal` means no operator token at all. The differential test now requires
  `n_ops == n_binary + n_unary`; before, it accepted either convention.

### [DEPTH] ParsedExpr.depth
* Spec: "`depth: int`", with no definition. The nesting level is defined in SPEC 4.1.
* Decision: the maximum nesting level reached anywhere in the parse. A bare literal has depth 0,
  `-3` has 1, `((3))` has 2 and `-(-(-3))` has 5.

### [TEXT] ParsedExpr.text
* Spec: "text (normalised)".
* Decision: exactly `normalise(input)`, not stripped. It is now compared exactly.

### [MSG] Message-list completions
* Spec: SPEC 4.2 has `completion_text(completion: str | Sequence[Mapping[str, Any]]) -> str  # TRL
  passes plain strings OR [{"role": "assistant", "content": ...}]`, and SPEC 4.4 says "`judge`
  accepts a plain string or a TRL-style list of message dicts". Neither says how several assistant
  messages, a missing or None content, non-str content or other sequence types are handled.
* Decision:
  1. Only messages with `role == "assistant"` count. The system and user prompt contain an example
     answer block, and that block never counts.
  2. Their contents are joined, in order, with `"\n"`.
  3. A None content, or no `"content"` key at all, counts as `""` and still takes its place in the
     join. So `[asst "<answer>1", asst None, asst "</answer>"]` grades `<answer>1\n\n</answer>`.
  4. Content must be a `str` (or None). Anything else raises TypeError, including a list of
     multimodal content parts and bytes.
  5. The completion must be a `str` or a `Sequence` of mappings. bytes, bytearray and memoryview
     are not message sequences, even when empty. Anything else raises TypeError.
* Reason:
  * (2) A message boundary separates tokens, so no tag, number or operator pair is ever assembled
    from pieces of two messages: `"<answ" | "er>"` is not a tag, `"2" | "5"` is not 25, and
    `"*" | "*"` is not `**`. With `""`, the verifier would grade a string the policy never wrote
    in one piece.
  * (4) TRL 1.16.0 always passes str content for completions. `trl/trainer/grpo_trainer.py:2245`
    builds `[{"role": "assistant", "content": str}]`, and `parse_response`
    (`trl/chat_template_utils.py:1294-1370`) normalises content to str. Any other shape therefore
    means the pipeline changed. It should fail loudly, not be graded under rules the spec never
    gives (which part types count, and how parts are joined).
  * (5) `b""` is a valid but empty `Sequence`. Accepting it would silently turn a pipeline bug into
    no_answer rewards.
* Consequences, as golden rows `msg_*` in `tests/test_differential.py`:
  * `[asst "<answer>7*", asst "*7-3</answer>"]` is syntax, not bad_token.
  * The separators count toward the 200-character limit: 199 characters plus one boundary is fine,
    and 199 plus two boundaries is too_long.

### [TYPES] numbers and target are integers
* Spec: SPEC 3 says the numbers are "distinct integers" and the target is "an integer". SPEC 4.4
  gives `judge(completion, numbers, target, policy)`.
* Decision: anything `operator.index` accepts counts as an integer: `int`, `bool`, numpy integers.
  A float, str, Fraction or None number or target raises TypeError.
* Reason: a float target means the dataset column lost its type, for example through a NaN in
  pandas. Comparing by value would accept `46.0` but reject `46.5`, which hides the bug. The
  conservative reading raises at the first call.

## Readings outside the verifier

The core agent's report also records readings for `countdown.py` and `seeding.py`: the
`instance_key` format, the generator's operator choice, `derive_seed`'s `ascii()` encoding, the
solver's canonical forms, and `n_numbers >= 2`. It also notes a conflict between the brief and
`docs/BASELINES.md` about the pilot thresholds. No second implementation of those modules exists, so
nothing there could disagree. They are documented in `src/rhp/countdown.py`, `src/rhp/seeding.py`
and `docs/DIFFICULTY.md`.

## Open items for the trainer agent

Exceptions versus "garbage input -> 0.0". SPEC 4.5 asks that `v_run` return 0.0 on garbage input.
Every `str` and every list of message dicts with str (or None) content gets a verdict, so garbage
completion text, however malformed, already yields reward 0.0 without an exception. `judge`,
`judge_all` and `sample_metrics` raise only for wrong arguments: TypeError for a wrongly typed one
([MSG], [TYPES]: a bytes completion, non-str content, a float or str target or number) and
ValueError for an unknown policy name. These mean the pipeline changed shape, so `rewards.py`
should let them propagate rather than turn them into silent 0.0 rewards (SPEC 11 also forbids
broad excepts that swallow errors).

TRL 1.16.0 builds conversational completions with `parse_response` whenever the tokenizer defines a
`response_template` (`trl/trainer/grpo_trainer.py:2230-2241`, transformers >= 5). If a template ever
moved `<think>...</think>` into a separate field such as `reasoning_content`, the verifier, which
reads only `content`, would no longer see draft answer blocks inside `<think>`. A draft answer would
then stop triggering multiple_answers. Please assert once in the training smoke test that
`completions[i][0]["content"]` holds the full generated text, `<think>` included, for the Qwen2.5
tokenizer actually used.
