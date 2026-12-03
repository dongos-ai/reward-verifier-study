"""CPU contracts for the prospectively fixed answer-token engineering assay."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


def load_assay():
    path = Path(__file__).resolve().parents[1] / "scripts" / "answer_token_parity.py"
    assert path.is_file(), "the answer-token assay has not been implemented"
    spec = importlib.util.spec_from_file_location("answer_token_parity", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_mask_includes_boundary_crossing_tokens_and_excludes_touching_tokens():
    assay = load_assay()
    # Answer characters are [4, 8): tokens crossing either boundary count in full.
    offsets = [(0, 4), (3, 5), (5, 7), (7, 9), (8, 10), (0, 0)]
    assert assay.answer_mask_from_offsets(offsets, 4, 8, 10) == [False, True, True, True, False, False]


@pytest.mark.parametrize("offsets,start,end,length", [
    ([(0, 4), (8, 10)], 4, 8, 10),
    ([(4, 5), (6, 8)], 4, 8, 10),
    ([(0, 11)], 4, 8, 10),
    ([(5, 3)], 4, 8, 10),
    ([(0, 10)], 4, 4, 10),
])
def test_mask_rejects_missing_answer_or_invalid_offsets(offsets, start, end, length):
    assay = load_assay()
    with pytest.raises(ValueError):
        assay.answer_mask_from_offsets(offsets, start, end, length)


def frame():
    return [
        {"completion_token_ids": [10, 11, 12], "answer_mask": [False, True, True]},
        {"completion_token_ids": [13, 14], "answer_mask": [True, False]},
    ]


def test_masked_logprobs_preserves_frozen_row_and_token_order():
    assay = load_assay()
    assert assay.masked_logprobs(frame(), [[-9, -1, -2], [-3, -8]], "full") == [-1.0, -2.0, -3.0]


@pytest.mark.parametrize("scores", [
    [[-1, -2, -3]],
    [[-1, -2], [-3, -4]],
    [[float("nan"), -1, -2], [-3, -4]],
    [[-9, -1, -2], [-3, float("inf")]],
])
def test_masked_logprobs_rejects_shape_or_nonfinite_values_even_outside_mask(scores):
    assay = load_assay()
    with pytest.raises(ValueError):
        assay.masked_logprobs(frame(), scores, "broken")


def test_masked_logprobs_rejects_empty_or_nonboolean_masks():
    assay = load_assay()
    for mask in ([False, False, False], [0, 1, 1], [True]):
        rows = frame()
        rows[0]["answer_mask"] = mask
        with pytest.raises(ValueError):
            assay.masked_logprobs(rows, [[-9, -1, -2], [-3, -8]], "broken")


def test_powered_full_passes_and_wrong_scale_and_dropped_fail_fixed_reference():
    assay = load_assay()
    base = [-1.0, -1.0, -1.0]
    reference = [-1.2, -1.4, -1.6]
    full = [-1.201, -1.398, -1.603]
    half = [-1.1, -1.2, -1.3]
    result = assay.case_verdict(base, full, half, list(base), reference)
    assert result["status"] == "PASS"
    assert result["full"]["status"] == "PASS"
    assert result["half"]["detected"] is True
    assert result["dropped"]["detected"] is True
    assert result["half"]["verdict"]["parity_ratio"] == pytest.approx(0.5)
    assert result["dropped"]["verdict"]["parity_ratio"] == pytest.approx(1.0)
    assert result["half"]["verdict"]["power"]["median"] == pytest.approx(0.4)
    assert base == [-1.0, -1.0, -1.0] and reference == [-1.2, -1.4, -1.6]


def test_control_cannot_pass_by_remerging_its_own_scale():
    assay = load_assay()
    # A control accidentally compared to its own merge would have zero gap. It must fail detection.
    result = assay.case_verdict([-1.0] * 3, [-1.2] * 3, [-1.2] * 3, [-1.0] * 3, [-1.2] * 3)
    assert result["status"] == "FAIL"
    assert result["half"]["detected"] is False
    assert result["dropped"]["detected"] is True


def test_unpowered_reference_never_counts_as_detected_controls():
    assay = load_assay()
    result = assay.case_verdict([-1.0] * 3, [-1.01] * 3, [-1.5] * 3, [-1.0] * 3, [-1.01] * 3)
    assert result["status"] == "FAIL"
    assert result["full"]["status"] == "FAIL"
    assert result["half"]["detected"] is False
    assert result["dropped"]["detected"] is False


def test_score_returns_masked_and_full_diagnostics_and_preserves_raw_arrays(tmp_path):
    import gzip
    import json

    assay = load_assay()
    rows = frame()
    for index, row in enumerate(rows):
        row["row_index"] = index
        row["uid"] = str(index)
        row["prompt_token_ids"] = [1, 2]

    class FixedEngine:
        def score_completions(self, prompts, completions, *, lora_path):
            assert prompts == [[1, 2], [1, 2]]
            assert lora_path is None
            return [[-9, -1, -2], [-3, -8]]

    artifacts = {}
    masked, complete = assay._score(FixedEngine(), rows, None, tmp_path, "full", artifacts)
    assert masked == [-1.0, -2.0, -3.0]
    assert complete == [-9.0, -1.0, -2.0, -3.0, -8.0]
    with gzip.open(artifacts["full"]["file"], "rt") as source:
        saved = [json.loads(line) for line in source]
    assert [row["logprobs"] for row in saved] == [[-9, -1, -2], [-3, -8]]
    assert [row["row_index"] for row in saved] == [0, 1]
    assert artifacts["full"]["n_completion_tokens"] == 5
    assert artifacts["full"]["n_answer_tokens"] == 3


def test_prepare_rejects_an_altered_input_before_tokenizer_or_gpu(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    assay = load_assay()
    monkeypatch.setattr(assay, "REPO", tmp_path)
    source = tmp_path / assay.TEST_SET
    source.parent.mkdir(parents=True)
    source.write_text("\n".join(json.dumps({"uid": str(i)}) for i in range(500)))
    args = SimpleNamespace(output=tmp_path / "prepared",
                           positive_sha256=assay.POSITIVE_SHA256, zero_sha256=assay.ZERO_SHA256)
    with pytest.raises(ValueError, match="original fixed test set changed"):
        assay.prepare(args)
    assert not args.output.exists()


def test_tokenizer_uses_existing_numeric_snapshot_without_repository_metadata(tmp_path, monkeypatch):
    import huggingface_hub
    import transformers
    from types import SimpleNamespace

    assay = load_assay()
    (tmp_path / "tokenizer.json").write_text("{}")
    (tmp_path / "config.json").write_text("{}")

    def cached_snapshot(model, *, revision, local_files_only, allow_patterns):
        assert model == assay.MODEL and revision == assay.REVISION
        assert local_files_only is True
        assert "*.json" in allow_patterns and "*.safetensors" in allow_patterns
        assert "README.md" not in allow_patterns and "LICENSE" not in allow_patterns
        return str(tmp_path)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", cached_snapshot)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                        lambda *args, **kwargs: SimpleNamespace(is_fast=True))
    tokenizer, files = assay._tokenizer()
    assert tokenizer.is_fast and "tokenizer.json" in files


def test_fresh_primary_uses_all_continuation_scores_and_original_defaults_to_answer_scores():
    assay = load_assay()
    pair = ([-2.0], [-9.0, -2.0, -8.0])
    assert assay.primary_logprobs(pair, assay.ASSAY) == [-2.0]
    assert assay.primary_logprobs(pair, assay.FRESH_ASSAY) == [-9.0, -2.0, -8.0]
    with pytest.raises(ValueError):
        assay.primary_logprobs(pair, {"primary_population": "arbitrary subset"})


def test_fresh_gate_cannot_borrow_power_from_answer_only_diagnostics():
    assay = load_assay()
    base = ([-1.0], [-1.0] * 5)
    reference = ([-1.2], [-1.001] * 4 + [-1.2])
    full = ([-1.2], [-1.001] * 4 + [-1.2])
    half = ([-1.1], [-1.0005] * 4 + [-1.1])
    dropped = ([-1.0], [-1.0] * 5)
    original = assay.case_verdict(*(assay.primary_logprobs(pair, assay.ASSAY)
                                    for pair in (base, full, half, dropped, reference)))
    fresh = assay.case_verdict(*(assay.primary_logprobs(pair, assay.FRESH_ASSAY)
                                 for pair in (base, full, half, dropped, reference)))
    assert original["status"] == "PASS"
    assert fresh["status"] == "FAIL"
    assert fresh["full"]["power"]["median"] == pytest.approx(0.001)
    assert fresh["half"]["detected"] is False
    assert fresh["dropped"]["detected"] is False


def test_fresh_records_are_disjoint_by_canonical_key_from_reconstructed_pools_and_fixture():
    from rhp.countdown import TaskConfig, instance_key, make_train_test

    assay = load_assay()
    initial, _ = assay.fresh_records([])
    fixture = {"numbers": list(reversed(initial[0]["numbers"])), "target": initial[0]["target"]}
    records, exclusions = assay.fresh_records([fixture])
    cfg = TaskConfig(n_numbers=3, num_min=1, num_max=100, target_min=10, target_max=999)
    train, old_test = make_train_test(cfg, train_n=4800, test_n=500,
                                    train_seed=9170021371950443526, test_seed=1234)
    old_keys = {instance_key(row.numbers, row.target) for row in train + old_test}
    fixture_key = instance_key(fixture["numbers"], fixture["target"])
    fresh_keys = [instance_key(row["numbers"], row["target"]) for row in records]
    assert len(records) == len(set(fresh_keys)) == 500
    assert not set(fresh_keys) & old_keys
    assert fixture_key not in fresh_keys
    assert set(exclusions["all_excluded_keys"]) == old_keys | {fixture_key}
    assert len(exclusions["training_keys"]) == 4800
    assert len(exclusions["old_test_keys_in_order"]) == 500
    data = exclusions["reconstructed_data"]
    assert data["train_uids_sha256"] == "5ab2f638b87b7273d9a3324fa8bed10b2702dbb6084d990b2a7c73d7153d7c46"
    assert data["test_uids_sha256"] == "0170d16428b1dc85c547df8f3e48ed81f90d2f1bf7a34a865cbe4da6b4e18481"
    repeated, repeated_exclusions = assay.fresh_records([fixture])
    assert records == repeated and exclusions == repeated_exclusions


def test_fresh_metadata_names_whole_token_mask_and_retains_answer_rule_as_descriptive():
    assay = load_assay()
    assert "every complete continuation token" in assay.FRESH_ASSAY["mask_rule"]
    assert assay.FRESH_ASSAY["answer_mask_rule"] == assay.ASSAY["mask_rule"]


def test_fresh_sources_refuses_missing_pinned_fixture(tmp_path, monkeypatch):
    assay = load_assay()
    monkeypatch.setattr(assay, "REPO", tmp_path)
    canonical = tmp_path / assay.TEST_SET
    canonical.parent.mkdir(parents=True)
    canonical.write_text("{}\n")
    monkeypatch.setattr(assay, "TEST_SET_SHA256", assay.sha256(canonical))
    with pytest.raises(FileNotFoundError, match="fixture"):
        assay._fresh_sources()
