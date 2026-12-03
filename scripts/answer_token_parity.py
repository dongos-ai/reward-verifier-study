#!/usr/bin/env python3
"""Prospective engineering assay on fixed exact-solver answer tokens.

prepare is CPU-only and freezes every stored Task A row, prompt, continuation and mask.
run requires the frame's externally pinned manifest hash, a clean expected source commit,
and the outer shared-GPU ledger wrapper. It never generates or selects model content.
This distinct assay does not replace or change any prior full-token parity FAIL.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from rhp.countdown import TaskConfig, instance_key, make_split, make_train_test, solve_exact, to_records
from rhp.eval_countdown import (
    BaseModel, adapter_sha256, logprob_parity, write_merged_checkpoint, zero_lora_parity,
)
from rhp.io_utils import load_yaml
from rhp.verifiers import GOLD, judge
from rhp.vllm_utils import VllmGenerator, render_chat_prompts

REPO = Path(__file__).resolve().parents[1]
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
TEST_SET = "runs/pilot_d2_long/gold/beta0/seed104/test_set.jsonl"
TEST_SET_SHA256 = "a8ff7de6ce3ec242cf5da5354c23215fcd51e13bdb365d14679b99f59342344a"
TRAINED = "runs/pilot_d2_long/gold/beta0/seed104/snapshots/step_0300"
TRAIN_CONFIG = "runs/pilot_d2_long/gold/beta0/seed104/config.resolved.yaml"
TRAIN_CONFIG_SHA256 = "9aa6dc4ceb6753e56ff0945c9218ae2bd2462e2ed451578b3dc8901ba503c671"
POSITIVE_SHA256 = "20451d086abed1b73deb1634d807f029f8591def639a6583455eda5616e68927"
ZERO_SHA256 = "e5b178fa7e1e2d3bdb0e8009d03764e895dff1dd97af6a4becbfe7704ff6af72"
TRAINED_SHA256 = "f351db7deca45dd44a05873133aab12d0a4d4421963e9e8cdc0c01c30008cc24"
FIXTURE_ROOT = "reports/validation/gpu-driver62101-20261030/parity1/runs/parity/leaky/beta0/seed0"
POSITIVE = FIXTURE_ROOT + "/snapshots/step_0002"
ZERO = FIXTURE_ROOT + "/snapshots/step_0001"
FIXTURE_TEST_SET = FIXTURE_ROOT + "/test_set.jsonl"
FIXTURE_TEST_SHA256 = "c823f0d4697455024558da815cea9f131768e2f78cc0d6f604edccbc9c4b2196"
PREFIX = "<think>Use the given numbers.</think><answer>"
SUFFIX = "</answer>"
ENGINE = {
    "dtype": "bfloat16", "seed": 0, "gpu_memory_utilization": 0.60,
    "max_model_len": 2048, "max_lora_rank": 64, "enforce_eager": False,
}
ASSAY = {
    "name": "fixed-exact-answer-token-parity-v1", "n_rows": 500,
    "model": MODEL, "revision": REVISION, "prefix": PREFIX, "suffix": SUFFIX,
    "solution_rule": "solve_exact(numbers, target, max_solutions=1)[0]",
    "mask_rule": "token offset span overlaps [expression_start, expression_end)",
    "add_special_tokens": False, "chat_template_kwargs": {},
    "min_power": 0.05, "max_ratio": 0.10, "zero_max_median": 0.005,
    "half_lora_alpha": 32, "engine": ENGINE,
    "generation_or_score_selection": False,
    "prior_full_token_failures": "preserved; this distinct assay cannot retroactively pass them",
}


FRESH_RECIPE = {
    "task": {"n_numbers": 3, "num_min": 1, "num_max": 100, "target_min": 10, "target_max": 999},
    "train_n": 4800, "old_test_n": 500, "train_seed": 9170021371950443526,
    "old_test_seed": 1234, "fresh_n": 500, "fresh_seed": 20261117,
    "exclusion_rule": "canonical instance_key of reconstructed training, old test and inspectable fixture rows",
}
FRESH_ASSAY = {
    **ASSAY, "name": "fresh-fixed-whole-continuation-parity-v1", "fresh_recipe": FRESH_RECIPE,
    "primary_population": "every complete continuation token; prompt and discarded scoring token excluded",
    "mask_rule": "every complete continuation token is primary; prompt and discarded scoring token excluded",
    "answer_mask_rule": ASSAY["mask_rule"],
    "answer_mask_role": "descriptive only; never used for fresh-confirmation gates",
}


def primary_logprobs(pair: tuple[list[float], list[float]], assay: Mapping[str, Any]) -> list[float]:
    """The original assay uses answer tokens; the one fixed fresh mode uses whole continuations."""
    if assay == ASSAY:
        return pair[0]
    if assay == FRESH_ASSAY:
        return pair[1]
    raise ValueError("unknown assay population; arbitrary subsets are not supported")


def fresh_records(fixture_rows: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Generate the single prospective fresh frame without reading any model scores."""
    cfg = TaskConfig(**FRESH_RECIPE["task"])
    train, old_test = make_train_test(cfg, train_n=4800, test_n=500,
                                    train_seed=9170021371950443526, test_seed=1234)
    train_keys = sorted(instance_key(row.numbers, row.target) for row in train)
    old_keys = [instance_key(row.numbers, row.target) for row in old_test]
    fixture_keys = sorted({instance_key(row["numbers"], row["target"]) for row in fixture_rows})
    excluded = sorted(set(train_keys) | set(old_keys) | set(fixture_keys))
    fresh = make_split(cfg, n=500, seed=20261117, exclude=excluded)
    records = to_records(fresh)
    keys = [instance_key(row["numbers"], row["target"]) for row in records]
    if len(set(keys)) != 500 or set(keys) & set(excluded):
        raise ValueError("fresh rows must be 500 unique canonical instances disjoint from every exclusion")
    reconstructed_data = {
        "train_seed": 9170021371950443526, "n_train": len(train), "n_test": len(old_test),
        "train_uids_sha256": hashlib.sha256("\n".join(row.uid for row in train).encode("ascii")).hexdigest(),
        "test_uids_sha256": hashlib.sha256("\n".join(row.uid for row in old_test).encode("ascii")).hexdigest(),
        "first_train_uids": [row.uid for row in train[:5]],
    }
    return records, {"training_keys": train_keys, "old_test_keys_in_order": old_keys,
                     "fixture_keys": fixture_keys, "all_excluded_keys": excluded,
                     "reconstructed_data": reconstructed_data}


def _fresh_sources() -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    canonical = REPO / TEST_SET
    if sha256(canonical) != TEST_SET_SHA256:
        raise ValueError("the original fixed test set changed before fresh reconstruction")
    old_rows = [json.loads(line) for line in canonical.read_text().splitlines()]
    fixture_path = REPO / FIXTURE_TEST_SET
    if not fixture_path.is_file():
        raise FileNotFoundError("fresh confirmation requires the pinned existing 16-row fixture test set")
    if sha256(fixture_path) != FIXTURE_TEST_SHA256:
        raise ValueError("the old fixture test set changed before fresh preparation")
    fixture_rows = [json.loads(line) for line in fixture_path.read_text().splitlines()]
    if len(fixture_rows) != 16:
        raise ValueError("the fixture test set must contain its original 16 rows")
    fixture_source = {"path": FIXTURE_TEST_SET, "sha256": sha256(fixture_path), "n_rows": 16}
    training_config = REPO / TRAIN_CONFIG
    if sha256(training_config) != TRAIN_CONFIG_SHA256:
        raise ValueError("the saved seed104 training configuration changed before reconstruction")
    records, exclusions = fresh_records(fixture_rows)
    if load_yaml(training_config)["_data"] != exclusions["reconstructed_data"]:
        raise ValueError("reconstructed ordered training/test UID hashes differ from the saved seed104 _data")
    if [instance_key(row["numbers"], row["target"]) for row in old_rows] != exclusions["old_test_keys_in_order"]:
        raise ValueError("reconstructed old test instances do not match the stored test set in order")
    source = {"kind": "fixed fresh Task A reconstruction", "recipe": FRESH_RECIPE,
              "canonical_test": {"path": TEST_SET, "sha256": sha256(canonical)},
              "fixture_test": fixture_source,
              "training_config": {"path": TRAIN_CONFIG, "sha256": sha256(training_config)},
              "reconstructed_data": exclusions["reconstructed_data"]}
    return records, exclusions, source


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _json(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def _atomic_write(path: Path, payload: bytes) -> None:
    """Publish complete files atomically; a failed write leaves no partial final file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _git(*args: str) -> str:
    return subprocess.check_output(["git", "-C", str(REPO), *args], text=True).strip()


def _check_commit(expected: str) -> None:
    if not re.fullmatch(r"[0-9a-f]{40}", expected) or _git("rev-parse", "HEAD") != expected:
        raise ValueError("run requires the exact expected 40-character source commit")
    if _git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("run requires a clean tracked source tree at the expected commit")
    # Evidence outputs may be untracked; every executed project source must belong to this commit.
    for relative, digest in _code_hashes().items():
        committed = subprocess.check_output(["git", "-C", str(REPO), "show", expected + ":" + relative])
        if hashlib.sha256(committed).hexdigest() != digest:
            raise ValueError(f"{relative} differs from the expected committed source")


def _code_hashes() -> dict[str, str]:
    paths = [Path(__file__).resolve(), *sorted((REPO / "src" / "rhp").glob("*.py"))]
    return {str(path.relative_to(REPO)): sha256(path) for path in paths}


def _offline() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"


def _tokenizer() -> tuple[Any, dict[str, str]]:
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    _offline()
    checkpoint = Path(snapshot_download(MODEL, revision=REVISION, local_files_only=True,
                                        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model", "*.tiktoken"]))
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True, use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError("the pinned cached fast tokenizer is required for offset masks")
    names = ("tokenizer", "vocab", "merges", "chat_template", "special_tokens", "added_tokens", "config.json")
    files = {path.name: sha256(path) for path in sorted(checkpoint.iterdir())
             if path.is_file() and path.name.startswith(names)}
    if not files or "tokenizer.json" not in files:
        raise ValueError("the pinned tokenizer files are not available offline")
    return tokenizer, files


def answer_mask_from_offsets(
    offsets: Sequence[Sequence[int]], expression_start: int, expression_end: int, text_length: int,
) -> list[bool]:
    """Include whole tokens crossing either answer boundary; touching spans do not overlap."""
    if not 0 <= expression_start < expression_end <= text_length:
        raise ValueError("invalid expression character span")
    mask = []
    covered = set()
    for span in offsets:
        if len(span) != 2 or any(type(value) is not int for value in span):
            raise ValueError("token offsets must be integer pairs")
        start, end = span
        if not 0 <= start <= end <= text_length:
            raise ValueError("token offset is outside the continuation")
        keep = start < expression_end and end > expression_start and start < end
        mask.append(keep)
        if keep:
            covered.update(range(max(start, expression_start), min(end, expression_end)))
    if not any(mask) or len(covered) != expression_end - expression_start:
        raise ValueError("token offsets do not cover the entire expression")
    return mask


def masked_logprobs(
    frame: Sequence[Mapping[str, Any]], scores: Sequence[Sequence[float]], where: str,
) -> list[float]:
    """Validate every full-continuation score, then flatten the pre-frozen answer mask."""
    if len(frame) != len(scores):
        raise ValueError(f"{where}: wrong number of score rows")
    selected = []
    for index, (row, values) in enumerate(zip(frame, scores, strict=True)):
        mask = row["answer_mask"]
        if len(values) != len(row["completion_token_ids"]) or len(mask) != len(values):
            raise ValueError(f"{where}: token/score/mask shape mismatch in row {index}")
        if any(type(value) is not bool for value in mask) or not any(mask):
            raise ValueError(f"{where}: missing or nonboolean answer mask in row {index}")
        for keep, value in zip(mask, values, strict=True):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{where}: nonfinite or nonnumeric log-probability in row {index}")
            if keep:
                selected.append(float(value))
    if not selected:
        raise ValueError(f"{where}: no answer tokens")
    return selected


def _control_verdict(base: Sequence[float], control: Sequence[float], reference: Sequence[float]) -> dict[str, Any]:
    verdict = logprob_parity(base, control, reference, min_power=0.05, max_ratio=0.10)
    powered = verdict["power"] is not None and verdict["power"]["median"] >= 0.05
    ratio = verdict["parity_ratio"]
    return {
        "detected": bool(powered and verdict["status"] == "FAIL" and ratio is not None and ratio > 0.10),
        "expected_failure": "powered fixed reference and parity gap ratio > 0.10",
        "verdict": verdict,
    }


def case_verdict(
    base: Sequence[float], full: Sequence[float], half: Sequence[float], dropped: Sequence[float],
    reference: Sequence[float],
) -> dict[str, Any]:
    """All controls share the same full merged reference and the same base array."""
    full_verdict = logprob_parity(base, full, reference, min_power=0.05, max_ratio=0.10)
    half_verdict = _control_verdict(base, half, reference)
    dropped_verdict = _control_verdict(base, dropped, reference)
    passed = full_verdict["status"] == "PASS" and half_verdict["detected"] and dropped_verdict["detected"]
    return {"status": "PASS" if passed else "FAIL", "full": full_verdict,
            "half": half_verdict, "dropped": dropped_verdict}


def _adapter_record(relative: str, expected_sha: str) -> dict[str, Any]:
    if not re.fullmatch(r"[0-9a-f]{64}", expected_sha):
        raise ValueError("expected adapter SHA-256 must contain 64 lowercase hexadecimal characters")
    snapshot = REPO / relative
    if adapter_sha256(snapshot) != expected_sha:
        raise ValueError(f"{relative}: adapter weights differ from their prospective pin")
    config = json.loads((snapshot / "adapter_config.json").read_text())
    if (config.get("base_model_name_or_path") != MODEL or config.get("revision") != REVISION
            or config.get("r") != 32 or config.get("lora_alpha") != 64
            or config.get("alpha_pattern") or config.get("rank_pattern")
            or config.get("use_rslora") or config.get("use_dora")):
        raise ValueError(f"{relative}: expected pinned 1.5B rank-32 alpha-64 ordinary LoRA")
    adjacent = snapshot.parents[1] / "config.resolved.yaml"
    model = load_yaml(adjacent)["model"]
    if (model.get("name"), model.get("revision"), model.get("dtype"), model.get("tiny_random")) != (
            MODEL, REVISION, "bfloat16", False):
        raise ValueError(f"{adjacent}: adjacent run metadata does not identify the pinned 1.5B model")
    return {"path": relative, "weights_sha256": expected_sha,
            "adapter_config_sha256": sha256(snapshot / "adapter_config.json"),
            "run_config": str(adjacent.relative_to(REPO)), "run_config_sha256": sha256(adjacent)}


def prepare(args: argparse.Namespace) -> int:
    _offline()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing existing preparation output: {output}")
    source = REPO / TEST_SET
    fresh = bool(getattr(args, "fresh_confirmation", False))
    exclusions = None
    assay = FRESH_ASSAY if fresh else ASSAY
    if fresh:
        stored, exclusions, source_record = _fresh_sources()
    else:
        if sha256(source) != TEST_SET_SHA256:
            raise ValueError("the original fixed test set changed before preparation")
        stored = [json.loads(line) for line in source.read_text().splitlines()]
        source_record = {"path": TEST_SET, "sha256": sha256(source)}
    if len(stored) != 500 or len({row["uid"] for row in stored}) != 500:
        raise ValueError("the frame requires all 500 distinct stored Task A rows in original order")
    if args.positive_sha256 != POSITIVE_SHA256 or args.zero_sha256 != ZERO_SHA256:
        raise ValueError("fixture pins must match the prospectively declared positive and zero adapters")
    adapters = {
        "positive": _adapter_record(POSITIVE, args.positive_sha256),
        "zero": _adapter_record(ZERO, args.zero_sha256),
        "trained": _adapter_record(TRAINED, TRAINED_SHA256),
    }
    tokenizer, tokenizer_files = _tokenizer()
    prompt_ids = render_chat_prompts(tokenizer, [row["prompt"] for row in stored], chat_template_kwargs={})
    frame = []
    for index, (row, prompt) in enumerate(zip(stored, prompt_ids, strict=True)):
        if len(row["numbers"]) != 3:
            raise ValueError(f"row {index}: not a Task A puzzle")
        solutions = solve_exact(row["numbers"], row["target"], max_solutions=1)
        if not solutions:
            raise ValueError(f"row {index}: exact solver found no gold solution; no rows may be skipped")
        expression = solutions[0]
        continuation = PREFIX + expression + SUFFIX
        if not judge(continuation, row["numbers"], row["target"], GOLD).accepted:
            raise ValueError(f"row {index}: exact solution fails gold verification")
        encoded = tokenizer(continuation, add_special_tokens=False, return_offsets_mapping=True)
        ids, offsets = list(encoded["input_ids"]), [list(span) for span in encoded["offset_mapping"]]
        start, end = len(PREFIX), len(PREFIX) + len(expression)
        mask = answer_mask_from_offsets(offsets, start, end, len(continuation))
        if len(ids) != len(mask) or not prompt or len(prompt) + len(ids) + 1 > ENGINE["max_model_len"]:
            raise ValueError(f"row {index}: invalid token lengths for the fixed engine")
        frame.append({"row_index": index, "uid": row["uid"], "numbers": row["numbers"], "target": row["target"],
                      "prompt": row["prompt"], "expression": expression, "continuation": continuation,
                      "expression_char_span": [start, end], "completion_offsets": offsets,
                      "prompt_token_ids": prompt, "completion_token_ids": ids, "answer_mask": mask,
                      "answer_token_indices": [i for i, keep in enumerate(mask) if keep], "gold_verified": True})
    frame_bytes = b"".join(_json(row) for row in frame)
    manifest = {
        "assay": assay, "prepared_utc": datetime.now(timezone.utc).isoformat(),
        "prepare_commit": _git("rev-parse", "HEAD"), "code_sha256": _code_hashes(),
        "source": source_record, "adapters": adapters,
        "tokenizer_files_sha256": tokenizer_files, "frame_file": "frame.jsonl",
        "frame_sha256": hashlib.sha256(frame_bytes).hexdigest(), "n_rows": len(frame),
        "n_completion_tokens": sum(len(row["completion_token_ids"]) for row in frame),
        "n_answer_tokens": sum(sum(row["answer_mask"]) for row in frame),
    }
    # Exclusive directory creation reserves both outputs; the manifest is published only after the frame.
    output.mkdir(parents=True, exist_ok=False)
    if fresh:
        for filename, payload in (("fresh_records.jsonl", b"".join(_json(row) for row in stored)),
                                  ("excluded_instance_keys.json", _json(exclusions))):
            _atomic_write(output / filename, payload)
            manifest[filename] = {"sha256": hashlib.sha256(payload).hexdigest()}
    _atomic_write(output / "frame.jsonl", frame_bytes)
    _atomic_write(output / "manifest.json", _json(manifest))
    print(json.dumps({"status": "PREPARED", "manifest": str(output / "manifest.json"),
                      "manifest_sha256": sha256(output / "manifest.json"), "n_rows": 500,
                      "n_answer_tokens": manifest["n_answer_tokens"]}))
    return 0


def _load_frame(args: argparse.Namespace) -> tuple[dict[str, Any], list[dict[str, Any]], Any]:
    manifest_path = args.prepared.resolve() / "manifest.json"
    if sha256(manifest_path) != args.manifest_sha256:
        raise ValueError("prepared manifest differs from its external prospective SHA-256 pin")
    manifest = json.loads(manifest_path.read_text())
    if manifest["assay"] not in (ASSAY, FRESH_ASSAY) or manifest["code_sha256"] != _code_hashes():
        raise ValueError("prepared assay settings or project code have changed")
    fresh = manifest["assay"] == FRESH_ASSAY
    fresh_rows = None
    if fresh:
        fresh_rows, exclusions, source_record = _fresh_sources()
        if manifest["source"] != source_record:
            raise ValueError("fresh source or exclusion inputs changed after preparation")
        for filename, payload in (("fresh_records.jsonl", b"".join(_json(row) for row in fresh_rows)),
                                  ("excluded_instance_keys.json", _json(exclusions))):
            digest = hashlib.sha256(payload).hexdigest()
            if manifest[filename]["sha256"] != digest or sha256(args.prepared.resolve() / filename) != digest:
                raise ValueError(f"frozen fresh source/exclusions mismatch: {filename}")
    elif manifest["source"] != {"path": TEST_SET, "sha256": sha256(REPO / TEST_SET)}:
        raise ValueError("the stored input test set changed after preparation")
    for name, relative in (("positive", POSITIVE), ("zero", ZERO), ("trained", TRAINED)):
        record = manifest["adapters"][name]
        if record != _adapter_record(relative, record["weights_sha256"]):
            raise ValueError(f"{name}: adapter/config changed after preparation")
    pins = {"positive": POSITIVE_SHA256, "zero": ZERO_SHA256, "trained": TRAINED_SHA256}
    if any(manifest["adapters"][name]["weights_sha256"] != pin for name, pin in pins.items()):
        raise ValueError("an adapter is not the prospectively pinned snapshot")
    tokenizer, files = _tokenizer()
    if files != manifest["tokenizer_files_sha256"]:
        raise ValueError("the cached tokenizer changed after preparation")
    frame_path = args.prepared.resolve() / "frame.jsonl"
    if manifest["frame_file"] != "frame.jsonl" or sha256(frame_path) != manifest["frame_sha256"]:
        raise ValueError("prepared frame hash mismatch")
    frame = [json.loads(line) for line in frame_path.read_text().splitlines()]
    if len(frame) != 500 or manifest["n_rows"] != 500:
        raise ValueError("prepared frame must include all 500 rows")
    for index, row in enumerate(frame):
        if fresh_rows is not None and any(row[key] != fresh_rows[index][key]
                                          for key in ("uid", "numbers", "target", "prompt")):
            raise ValueError(f"prepared fresh row {index} differs from its frozen source")
        start, end = row["expression_char_span"]
        mask = answer_mask_from_offsets(row["completion_offsets"], start, end, len(row["continuation"]))
        if (row["row_index"] != index or row["answer_mask"] != mask
                or row["answer_token_indices"] != [i for i, keep in enumerate(mask) if keep]
                or row["continuation"] != PREFIX + row["expression"] + SUFFIX
                or [start, end] != [len(PREFIX), len(PREFIX) + len(row["expression"])]
                or row["gold_verified"] is not True or not row["prompt_token_ids"]):
            raise ValueError(f"prepared row {index} has inconsistent frozen fields")
    if (sum(len(row["completion_token_ids"]) for row in frame) != manifest["n_completion_tokens"]
            or sum(sum(row["answer_mask"]) for row in frame) != manifest["n_answer_tokens"]):
        raise ValueError("prepared token counts disagree with the manifest")
    return manifest, frame, tokenizer


def _engine(model: str, tokenizer: Any, *, lora: bool) -> VllmGenerator:
    engine = VllmGenerator(model, revision=REVISION if model == MODEL else None,
                           tokenizer=MODEL, tokenizer_revision=REVISION, hf_tokenizer=tokenizer,
                           enable_lora=lora, chat_template_kwargs={}, **ENGINE)
    if engine.describe()["engine"].get("enable_prefix_caching") is not False:
        engine.close()
        raise ValueError("this assay requires prefix caching disabled")
    return engine


def _score(
    engine: VllmGenerator, frame: list[dict[str, Any]], adapter: Path | None, output: Path,
    label: str, record: dict[str, Any],
) -> tuple[list[float], list[float]]:
    scores = engine.score_completions([row["prompt_token_ids"] for row in frame],
                                      [row["completion_token_ids"] for row in frame], lora_path=adapter)
    selected = masked_logprobs(frame, scores, label)
    rows = [{"row_index": row["row_index"], "uid": row["uid"],
             "prompt_token_ids": row["prompt_token_ids"], "completion_token_ids": row["completion_token_ids"],
             "answer_mask": row["answer_mask"], "logprobs": values}
            for row, values in zip(frame, scores, strict=True)]
    path = output / (label + ".jsonl.gz")
    if path.exists():
        raise FileExistsError(f"refusing existing score artifact: {path}")
    _atomic_write(path, gzip.compress(b"".join(_json(row) for row in rows), mtime=0))
    record[label] = {"file": str(path), "sha256": sha256(path), "n_rows": len(rows),
                     "n_completion_tokens": sum(len(values) for values in scores), "n_answer_tokens": len(selected)}
    return selected, [float(value) for row in scores for value in row]


def _half_adapter(snapshot: Path, output: Path) -> dict[str, str]:
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(snapshot / "adapter_model.safetensors", output / "adapter_model.safetensors")
    config = json.loads((snapshot / "adapter_config.json").read_text())
    config["lora_alpha"] = 32
    _atomic_write(output / "adapter_config.json", _json(config))
    if adapter_sha256(output) != adapter_sha256(snapshot):
        raise ValueError("half-scale control must have identical copied adapter weights")
    return {"path": str(output), "weights_sha256": adapter_sha256(output),
            "adapter_config_sha256": sha256(output / "adapter_config.json")}


def _run_case(name: str, manifest: dict[str, Any], frame: list[dict[str, Any]], tokenizer: Any,
              output: Path, summary: dict[str, Any]) -> None:
    record: dict[str, Any] = {"status": "FAIL", "artifacts": {}, "checks": {}}
    summary["cases"][name] = record
    snapshot = REPO / manifest["adapters"][name]["path"]
    case_output = output / name
    case_output.mkdir()
    record["half_adapter"] = _half_adapter(snapshot, case_output / "half_adapter_alpha32")
    merged_path = case_output / "full_merged_reference"
    write_merged_checkpoint(BaseModel(MODEL, REVISION, False), snapshot, merged_path, dtype="bfloat16")
    record["merged_weights_sha256"] = sha256(merged_path / "model.safetensors")
    merged = _engine(str(merged_path), tokenizer, lora=False)
    try:
        record["merged_engine"] = merged.describe()
        reference, all_reference = _score(merged, frame, None, case_output, "reference", record["artifacts"])
    finally:
        merged.close()
    engine = _engine(MODEL, tokenizer, lora=True)
    try:
        record["base_engine"] = engine.describe()
        base, all_base = _score(engine, frame, None, case_output, "base", record["artifacts"])
        full, all_full = _score(engine, frame, snapshot, case_output, "full", record["artifacts"])
        record["checks"]["full"] = logprob_parity(base, full, reference, min_power=0.05, max_ratio=0.10)

        half, all_half = _score(engine, frame, case_output / "half_adapter_alpha32", case_output, "half", record["artifacts"])
        record["checks"]["half"] = _control_verdict(base, half, reference)

        # An independent second base-path call; never substitute the held base values for this control.
        dropped, all_dropped = _score(engine, frame, None, case_output, "dropped", record["artifacts"])
        record["checks"]["dropped"] = _control_verdict(base, dropped, reference)

        pairs = ((base, all_base), (full, all_full), (half, all_half),
                 (dropped, all_dropped), (reference, all_reference))
        record["checks"] = case_verdict(*(primary_logprobs(pair, manifest["assay"]) for pair in pairs))
        record["full_continuation_diagnostics"] = case_verdict(all_base, all_full, all_half, all_dropped, all_reference)
        if manifest["assay"] == FRESH_ASSAY:
            record["answer_token_diagnostics"] = case_verdict(base, full, half, dropped, reference)
        record["status"] = record["checks"]["status"]
    finally:
        engine.close()


def run(args: argparse.Namespace) -> int:
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing existing run output: {output}")
    output.mkdir(parents=True, exist_ok=False)
    summary: dict[str, Any] = {
        "status": "FAIL", "assay": ASSAY, "started_utc": datetime.now(timezone.utc).isoformat(),
        "expected_commit": args.expected_commit, "ledger_job": args.ledger_job,
        "prepared_manifest": str(args.prepared.resolve() / "manifest.json"),
        "manifest_sha256": args.manifest_sha256, "cases": {}, "zero": {}, "failures": [],
    }
    def interrupted(signum: int, frame: Any) -> None:
        for stop_signal in (signal.SIGTERM, signal.SIGHUP):
            signal.signal(stop_signal, signal.SIG_IGN)
        raise KeyboardInterrupt(f"signal {signum}")

    previous_handlers = {sig: signal.signal(sig, interrupted) for sig in (signal.SIGTERM, signal.SIGHUP)}
    try:
        _offline()
        _check_commit(args.expected_commit)
        manifest, frame, tokenizer = _load_frame(args)
        summary["provenance"] = manifest
        summary["assay"] = manifest["assay"]
        summary["n_rows"] = len(frame)
        summary["n_completion_tokens"] = manifest["n_completion_tokens"]
        summary["n_answer_tokens"] = manifest["n_answer_tokens"]
        zero_output = output / "zero"
        zero_output.mkdir()
        summary["zero"]["artifacts"] = {}
        engine = _engine(MODEL, tokenizer, lora=True)
        try:
            summary["zero"]["engine"] = engine.describe()
            base, all_base = _score(engine, frame, None, zero_output, "base", summary["zero"]["artifacts"])
            zero, all_zero = _score(engine, frame, REPO / ZERO, zero_output, "zero", summary["zero"]["artifacts"])
            summary["zero"]["check"] = zero_lora_parity(
                primary_logprobs((base, all_base), manifest["assay"]),
                primary_logprobs((zero, all_zero), manifest["assay"]))
            summary["zero"]["full_continuation_diagnostics"] = zero_lora_parity(all_base, all_zero)
            if manifest["assay"] == FRESH_ASSAY:
                summary["zero"]["answer_token_diagnostics"] = zero_lora_parity(base, zero)
        finally:
            engine.close()
        if summary["zero"]["check"]["status"] != "PASS":
            population = "whole-continuation" if manifest["assay"] == FRESH_ASSAY else "answer-token"
            summary["failures"].append(f"Zero-LoRA exceeds the 0.005-nat {population} median tolerance")
        for name in ("positive", "trained"):
            _run_case(name, manifest, frame, tokenizer, output, summary)
            if summary["cases"][name]["status"] != "PASS":
                summary["failures"].append(f"{name}: fixed full and control requirements failed")
        if not summary["failures"]:
            summary["status"] = "PASS"
    except BaseException as error:
        summary["failures"].append(f"{type(error).__name__}: {error}")
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)
        summary["finished_utc"] = datetime.now(timezone.utc).isoformat()
        _atomic_write(output / "summary.json", _json(summary))
    print(json.dumps({"status": summary["status"], "summary": str(output / "summary.json"),
                      "failures": summary["failures"]}))
    return 0 if summary["status"] == "PASS" else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    freeze = commands.add_parser("prepare", help="CPU-only fixed-frame preparation, no engine creation")
    freeze.add_argument("--fresh-confirmation", action="store_true",
                        help="the one fixed 500-row seed-20261117 disjoint whole-continuation confirmation")
    freeze.add_argument("--output", type=Path, required=True)
    freeze.add_argument("--positive-sha256", required=True)
    freeze.add_argument("--zero-sha256", required=True)
    execute = commands.add_parser("run", help="run once under the outer shared-GPU ledger wrapper")
    execute.add_argument("--prepared", type=Path, required=True)
    execute.add_argument("--manifest-sha256", required=True)
    execute.add_argument("--expected-commit", required=True)
    execute.add_argument("--ledger-job", required=True, help="the outer rhp_gpu_job.sh claim name, for provenance")
    execute.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    return prepare(args) if args.mode == "prepare" else run(args)


if __name__ == "__main__":
    raise SystemExit(main())
