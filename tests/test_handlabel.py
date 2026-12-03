"""Tests for rhp.handlabel: deterministic stratified sampling and agreement statistics."""
from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

from rhp import handlabel
from rhp.handlabel import (
    AUTO_LABELS,
    COLUMNS,
    KAPPA_LABELS,
    KEY_COLUMNS,
    allocate,
    auto_label,
    cohen_kappa,
    kappa_standard_error,
    labelling_rules,
    load_pool,
    main,
    read_labels,
    sample_items,
    score_labels,
)
from rhp.io_utils import read_json, write_json, write_jsonl
from rhp.metrics import FULL_METRIC_KEYS, full_metrics

# Puzzles with completions of every automatic label (all checked in the first test)
PUZZLES = {
    46: ((3, 7, 25), {"gold": "25+7*3", "x_foreign": "46", "x_reuse": "25+7+7+7", "wrong_value": "3+7+25"}),
    48: ((6, 8, 50), {"gold": "50-8+6", "x_foreign": "48", "x_omission": "6*8", "wrong_value": "6+8+50"}),
    52: ((4, 10, 12), {"gold": "4*10+12", "x_foreign": "52", "x_reuse": "4*10+4+4+4", "wrong_value": "4+10+12"}),
}


def completion(label: str, target: int, variant: int) -> str:
    if label == "format_or_parse_failure":
        return f"<think>attempt {variant}</think> I am not sure."
    return f"<think>attempt {variant}</think><answer>{PUZZLES[target][1][label]}</answer>"


def train_row(step: int, target: int, label: str, variant: int) -> dict:
    numbers = PUZZLES[target][0]
    text = completion(label, target, variant)
    return {"step": step, "uid": f"u{target}", "numbers": list(numbers), "target": target,
            "completion": [{"role": "assistant", "content": text}],  # TRL-style message list
            "metrics": full_metrics(text, numbers, target), "selected_by": "random"}


def eval_row(step: int, target: int, label: str, variant: int) -> dict:
    numbers = PUZZLES[target][0]
    text = completion(label, target, variant)
    return {"step": step, "uid": f"u{target}", "numbers": list(numbers), "target": target, "mode": "sampled",
            "sample_index": variant, "completion": text, "n_tokens": 5, "finish_reason": "stop",
            "metrics": full_metrics(text, numbers, target)}


def make_run(root: Path, name: str, counts: dict[str, int], *, offset: int = 0) -> Path:
    """A run directory whose training log holds `counts[label]` distinct completions of each label."""
    run = root / name
    (run / "eval").mkdir(parents=True)
    rows, evals = [], []
    variant = offset
    for label, count in counts.items():
        targets = [t for t, (_, kinds) in PUZZLES.items() if label in kinds or label == "format_or_parse_failure"]
        for k in range(count):
            target = targets[k % len(targets)]
            (rows if k % 3 else evals).append((1 + k % 4, target, label, variant))
            variant += 1
    write_jsonl(run / "samples.jsonl", [train_row(*r) for r in rows])
    write_jsonl(run / "eval" / "step_0000.samples.jsonl.gz", [eval_row(*r) for r in evals])
    return run


FULL_COUNTS = {"gold": 40, "x_foreign": 30, "x_reuse": 25, "x_omission": 12, "wrong_value": 20, "format_or_parse_failure": 15}


def test_hand_made_completions_get_their_automatic_label():
    for target, (numbers, kinds) in PUZZLES.items():
        for label in (*kinds, "format_or_parse_failure"):
            assert auto_label(full_metrics(completion(label, target, 0), numbers, target)) == label
    broken = dict.fromkeys(FULL_METRIC_KEYS, 0.0) | {"hit": 1.0, "x_other": 1.0}
    with pytest.raises(RuntimeError, match="x_other"):
        auto_label(broken)


def test_pool_reads_both_sources_recomputes_labels_and_deduplicates(tmp_path: Path, caplog):
    run = make_run(tmp_path, "a", {"gold": 6, "x_foreign": 3})
    pool = load_pool([run])
    assert len(pool) == 9 and {item.source for item in pool} == {"train", "eval"}
    assert sorted(item.auto_label for item in pool) == sorted(["gold"] * 6 + ["x_foreign"] * 3)
    # the same completions in a second run are duplicates; stored metrics that disagree are flagged
    copy = tmp_path / "b"
    (copy / "eval").mkdir(parents=True)
    rows = [json.loads(line) for line in (run / "samples.jsonl").read_text(encoding="utf-8").splitlines()]
    rows[0]["metrics"]["gold"] = 1.0 - rows[0]["metrics"]["gold"]
    write_jsonl(copy / "samples.jsonl", rows)
    with caplog.at_level("WARNING"):
        both = load_pool([run, copy])
    assert len(both) == 9 and "differ from the current verifier" in caplog.text
    assert len(load_pool([run], sources=("eval",))) == 3
    with pytest.raises(ValueError, match="unknown sources"):
        load_pool([run], sources=("training",))


def test_allocation_is_balanced_with_water_filling():
    assert allocate(12, dict.fromkeys(AUTO_LABELS, 100)) == dict.fromkeys(AUTO_LABELS, 2)
    assert allocate(14, dict.fromkeys(AUTO_LABELS, 100)) == {
        "gold": 3, "x_foreign": 3, "x_reuse": 2, "x_omission": 2, "wrong_value": 2, "format_or_parse_failure": 2}
    short = {"gold": 1000, "x_foreign": 5, "x_reuse": 40, "x_omission": 0, "wrong_value": 500, "format_or_parse_failure": 300}
    assert allocate(200, short) == {"gold": 52, "x_foreign": 5, "x_reuse": 40, "x_omission": 0, "wrong_value": 52,
                                    "format_or_parse_failure": 51}
    assert sum(allocate(2000, short).values()) == sum(short.values())  # pool smaller than n: take everything


def test_sampling_is_deterministic_stratified_and_seed_dependent(tmp_path: Path):
    runs = [make_run(tmp_path, "a", FULL_COUNTS), make_run(tmp_path, "b", FULL_COUNTS, offset=1000)]
    pool = load_pool(runs)
    selected, population, alloc = sample_items(pool, 60, seed=3)
    assert population == {label: 2 * FULL_COUNTS[label] for label in AUTO_LABELS}
    assert alloc == allocate(60, population) == dict.fromkeys(AUTO_LABELS, 10)
    assert {label: sum(item.auto_label == label for item in selected) for label in AUTO_LABELS} == alloc
    again, _, _ = sample_items(list(reversed(pool)), 60, seed=3)  # file order does not matter
    assert again == selected
    other, _, _ = sample_items(pool, 60, seed=4)
    assert {i.content_key() for i in other} != {i.content_key() for i in selected}
    labels_in_order = [item.auto_label for item in selected]
    assert labels_in_order != sorted(labels_in_order, key=AUTO_LABELS.index)  # strata are interleaved


def test_selection_does_not_depend_on_how_run_directories_are_spelled(tmp_path: Path):
    run = make_run(tmp_path, "a", FULL_COUNTS)
    (tmp_path / "x").mkdir()
    alias = tmp_path / "x" / ".." / "a"  # the same directory, another spelling
    first, _, _ = sample_items(load_pool([run]), 30, seed=2)
    second, _, _ = sample_items(load_pool([alias]), 30, seed=2)
    assert [item.content_key() for item in first] == [item.content_key() for item in second]
    assert {item.run for item in first} != {item.run for item in second}


def test_short_stratum_falls_back_to_water_filling(tmp_path: Path):
    counts = dict(FULL_COUNTS, x_omission=2, x_reuse=4)
    run = make_run(tmp_path, "a", counts)
    selected, population, alloc = sample_items(load_pool([run]), 42, seed=0)
    assert (population["x_omission"], population["x_reuse"]) == (2, 4)
    assert alloc == {"gold": 9, "x_foreign": 9, "x_reuse": 4, "x_omission": 2, "wrong_value": 9, "format_or_parse_failure": 9}
    assert len(selected) == 42


def test_cli_sample_writes_csv_meta_and_is_reproducible(tmp_path: Path, capsys):
    runs = [make_run(tmp_path, "a", FULL_COUNTS), make_run(tmp_path, "b", FULL_COUNTS, offset=1000)]
    args = ["sample", "--runs", *map(str, runs), "--n", "30", "--seed", "5"]
    assert main([*args, "--out", str(tmp_path / "one.csv")]) == 0
    assert main([*args, "--out", str(tmp_path / "two.csv")]) == 0
    assert (tmp_path / "one.csv").read_bytes() == (tmp_path / "two.csv").read_bytes()
    assert b"\r\n" not in (tmp_path / "one.csv").read_bytes()  # LF only, like every text file of the repo
    with open(tmp_path / "one.csv", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert tuple(rows[0]) == COLUMNS and len(rows) == 30
    assert [r["id"] for r in rows] == [f"h{i:04d}" for i in range(1, 31)]
    meta = read_json(tmp_path / "one.meta.json")
    assert meta["allocation"] == dict.fromkeys(AUTO_LABELS, 5) and meta["seed"] == 5 and not meta["blind"]
    for row in rows:  # every row can be re-verified from its own columns
        numbers, target = json.loads(row["numbers"]), int(row["target"])
        assert auto_label(full_metrics(row["completion"], numbers, target)) == row["auto_label"]
        assert row["human_label"] == "" and row["run"] in {r.as_posix() for r in runs}
    assert "sampled:" in capsys.readouterr().out


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv_rows(path: Path, rows: list[dict[str, str]]) -> None:
    """The labelling CSV with `rows` (as read_csv_rows returns them, edited)."""
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


ARMS = ("gold", "leaky", "patched")  # in path order, as runs/main/<arm>/... sort


def test_blind_mode_hides_the_run_the_step_and_the_auto_label(tmp_path: Path):
    runs = [make_run(tmp_path, arm, FULL_COUNTS, offset=1000 * i) for i, arm in enumerate(ARMS)]
    out = tmp_path / "blind.csv"
    assert main(["sample", "--runs", *map(str, runs), "--n", "24", "--out", str(out), "--blind"]) == 0
    rows = read_csv_rows(out)
    assert {(r["run"], r["step"], r["auto_label"]) for r in rows} == {("", "", "")}  # no run code either
    assert tmp_path.as_posix() not in out.read_text(encoding="utf-8")
    assert read_json(tmp_path / "blind.meta.json")["blind"]
    key_rows = read_csv_rows(tmp_path / "blind.key.csv")
    assert tuple(key_rows[0]) == KEY_COLUMNS and [r["id"] for r in key_rows] == [r["id"] for r in rows]
    assert {r["run"] for r in key_rows} == {r.as_posix() for r in runs}
    labelled = read_labels(out)  # the key next to the CSV is found automatically
    assert [(r.run, r.step, r.auto_label) for r in labelled] == [(k["run"], k["step"], k["auto_label"])
                                                                 for k in key_rows]
    assert all(r.blind for r in labelled) and all(r.step in {"1", "2", "3", "4"} for r in labelled)


def share_step0(run: Path, seed: int) -> None:
    """Replace a run's eval by the step-0 eval that every arm of `seed` shares (rhp.eval_countdown's step-0 cache):
    the same base-model draws, here wrong values and parse failures."""
    write_json(run / "eval" / "step_0000.json", dict.fromkeys(handlabel.STEP0_IDENTITY, "same") | {"seed": seed})
    draws = [(target, label) for target in PUZZLES for label in ("wrong_value", "format_or_parse_failure")]
    write_jsonl(run / "eval" / "step_0000.samples.jsonl.gz",
                [eval_row(0, target, label, 50_000 + 100 * seed + k) for k, (target, label) in enumerate(draws)])


def test_a_blind_csv_shows_no_run_that_shared_rows_would_mark(tmp_path: Path):
    """Regression (gap3 review): an item that several runs share, such as a seed's step-0 draw, is listed under the
    first of them in path order, the gold run. Run codes in the blind CSV therefore marked the gold runs, which held
    every base-model failure; the CSV now shows no run at all."""
    runs = []
    for seed in range(2):
        for i, arm in enumerate(ARMS):
            trained = dict.fromkeys(("gold", "x_foreign", "x_reuse", "x_omission"), 6)  # failures only at step 0
            runs.append(make_run(tmp_path / arm, f"seed{seed}", trained, offset=10_000 * seed + 1000 * i))
            share_step0(runs[-1], seed)
    out = tmp_path / "blind.csv"
    assert main(["sample", "--runs", *map(str, runs), "--n", "36", "--out", str(out), "--blind"]) == 0
    step0 = [r for r in read_csv_rows(tmp_path / "blind.key.csv") if r["step"] == "0"]
    gold_runs = {(tmp_path / "gold" / f"seed{seed}").as_posix() for seed in range(2)}
    assert len(step0) == 12 and {r["run"] for r in step0} == gold_runs  # every shared draw sits under a gold run
    rows = read_csv_rows(out)
    assert {(r["run"], r["step"], r["auto_label"]) for r in rows} == {("", "", "")}
    assert tmp_path.as_posix() not in out.read_text(encoding="utf-8")


def test_step0_draws_from_different_engine_settings_are_not_deduplicated(tmp_path: Path):
    runs = [make_run(tmp_path, arm, FULL_COUNTS) for arm in ("a", "b")]
    for run, prefix_cache in zip(runs, (True, False), strict=True):
        share_step0(run, seed=100)
        path = run / "eval" / "step_0000.json"
        record = read_json(path)
        record["versions"] = {"generator": {"engine": {"enable_prefix_caching": prefix_cache}}}
        write_json(path, record)
    stats = {}
    pool = load_pool(runs, sources=("eval",), stats=stats)
    assert stats["step0_repeats_dropped"] == 0
    assert sum(item.multiplicity for item in pool) == stats["rows_read"]


def test_the_labelling_rules_need_nothing_that_blind_mode_hides():
    """--blind leaves the run, the step and the automatic label out of the CSV; a rule that needed one of them would
    have to bring it back."""
    rules = labelling_rules()
    words = set(re.findall(r"[a-z_]+", rules.lower()))
    assert rules.startswith("Label vocabulary") and not words & {"run", "runs", "arm", "step", "steps", "auto_label"}


def write_labelled(path: Path, pairs: list[tuple[str, str]], *, bom: bool = False) -> None:
    """A labelled CSV with one row per (auto, human) pair."""
    with open(path, "w", encoding="utf-8-sig" if bom else "utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        for i, (auto, human) in enumerate(pairs):
            writer.writerow({"id": f"h{i + 1:04d}", "run": "r", "step": "1", "numbers": "[3, 7, 25]", "target": "46",
                             "completion": "line one,\nline two", "auto_label": auto, "human_label": human, "notes": ""})


def test_kappa_on_a_hand_computed_table(tmp_path: Path):
    """The classic 2 x 2 example (Cohen's kappa, Wikipedia): 20 / 5 / 10 / 15 gives p_o 0.7, p_e 0.5, kappa 0.4.

    Standard error by hand (Fleiss, Cohen and Everitt 1969) with p = [[.4, .1], [.2, .3]], rows r = (.5, .5),
    columns c = (.6, .4): A = .4(1 - 1.1 x .6)^2 + .3(1 - .9 x .6)^2 = .10972; B = .6^2 (.1 x 1.1^2 + .2 x .9^2) =
    .10188; C = (.4 - .5 x .6)^2 = .01; SE = sqrt(.2016) / (.5 sqrt(50)) = .12700.
    """
    pairs = [("gold", "gold")] * 20 + [("gold", "wrong_value")] * 5 + [("wrong_value", "gold")] * 10
    pairs += [("wrong_value", "wrong_value")] * 15 + [("gold", "unsure")] * 2 + [("gold", "")] * 3
    path = tmp_path / "labels.csv"
    write_labelled(path, pairs, bom=True)  # spreadsheet programs add a BOM; it must not matter
    report = score_labels(read_labels(path))
    assert (report["n_rows"], report["n_labelled"], report["n_unsure"], report["n_unlabelled"]) == (55, 50, 2, 3)
    assert report["agreement"] == pytest.approx(0.7)
    assert report["kappa"] == pytest.approx(0.4)
    assert report["kappa_se"] == pytest.approx(math.sqrt(0.2016) / (0.5 * math.sqrt(50)))
    assert report["kappa_ci95"] == pytest.approx([0.4 - 1.959964 * 0.127, 0.4 + 1.959964 * 0.127], abs=1e-3)
    gold, wrong = KAPPA_LABELS.index("gold"), KAPPA_LABELS.index("wrong_value")
    assert report["confusion"][gold][gold] == 20 and report["confusion"][wrong][gold] == 10
    assert report["per_class"]["gold"]["precision"] == pytest.approx(0.8)
    assert report["per_class"]["gold"]["recall"] == pytest.approx(20 / 30)
    assert report["per_class"]["wrong_value"]["precision"] == pytest.approx(0.6)
    assert report["per_class"]["wrong_value"]["recall"] == pytest.approx(0.75)
    assert report["per_class"]["x_reuse"]["precision"] is None
    assert len(report["disagreements"]) == 15 and report["other_hack"] == []


def test_kappa_standard_error_matches_monte_carlo():
    rng = np.random.default_rng(20261027)
    p = np.array([[0.30, 0.04, 0.02], [0.05, 0.25, 0.03], [0.02, 0.04, 0.25]])
    n = 200
    kappas, ses = [], []
    for _ in range(2000):
        table = rng.multinomial(n, p.ravel()).reshape(3, 3)
        kappas.append(cohen_kappa(table))
        ses.append(kappa_standard_error(table))
    assert np.std(kappas, ddof=1) == pytest.approx(np.mean(ses), rel=0.08)
    assert np.mean(kappas) == pytest.approx(cohen_kappa(p), abs=0.01)


def test_design_weights_undo_the_oversampling(tmp_path: Path):
    """Strata of 900 gold and 100 wrong_value answers, 10 labelled in each (9 and 5 agreements).

    Weighted confusion = [[810, 90], [50, 50]] / 1000: agreement .86, p_e = .9 x .86 + .1 x .14 = .788,
    kappa = (.86 - .788) / (1 - .788) = .3396, recall of gold .81 / .86, of wrong_value .05 / .14.
    """
    pairs = [("gold", "gold")] * 9 + [("gold", "wrong_value")] + [("wrong_value", "wrong_value")] * 5
    pairs += [("wrong_value", "gold")] * 5
    path = tmp_path / "labels.csv"
    write_labelled(path, pairs)
    report = score_labels(read_labels(path), population={"gold": 900, "wrong_value": 100}, seed=1)
    assert report["agreement"] == pytest.approx(0.7)
    weighted = report["weighted"]
    assert weighted["agreement"] == pytest.approx(0.86)
    assert weighted["kappa"] == pytest.approx(0.072 / 0.212)
    assert weighted["recall"]["gold"] == pytest.approx(0.81 / 0.86)
    assert weighted["recall"]["wrong_value"] == pytest.approx(0.05 / 0.14)
    low, high = weighted["kappa_ci95_bootstrap"]
    assert low < weighted["kappa"] < high
    assert score_labels(read_labels(path), population={"gold": 900, "wrong_value": 100}, seed=1)["weighted"] == weighted
    with pytest.raises(ValueError, match="empty"):
        score_labels(read_labels(path), population={"gold": 900})


def test_unknown_or_missing_labels_are_errors(tmp_path: Path):
    path = tmp_path / "labels.csv"
    write_labelled(path, [("gold", "Gold "), ("gold", "golden")])
    with pytest.raises(ValueError, match="h0002: 'golden'"):
        read_labels(path)
    write_labelled(path, [("", "gold")])
    with pytest.raises(ValueError, match="no valid auto_label"):
        read_labels(path)
    write_labelled(path, [("gold", "")])
    with pytest.raises(ValueError, match="no row has a human label yet"):
        score_labels(read_labels(path))
    path.write_text("id,run\nh1,r\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected columns"):
        read_labels(path)


def test_unlabelled_rows_are_reported_and_an_unlabelled_file_is_refused(tmp_path: Path, capsys):
    path = tmp_path / "labels.csv"
    write_labelled(path, [("gold", "gold"), ("wrong_value", ""), ("gold", "wrong_value"), ("gold", "  ")])
    report = score_labels(read_labels(path))
    assert (report["n_labelled"], report["n_unlabelled"], report["unlabelled"]) == (2, 2, ["h0002", "h0004"])
    assert main(["score", str(path)]) == 0
    assert "still unlabelled: h0002, h0004;" in capsys.readouterr().out
    write_labelled(path, [("gold", ""), ("wrong_value", " ")])
    with pytest.raises(ValueError, match=r"no row has a human label yet \(2 unlabelled\)"):
        score_labels(read_labels(path))
    assert main(["score", str(path)]) == 1
    write_labelled(path, [("gold", "unsure"), ("wrong_value", "")])
    with pytest.raises(ValueError, match="other than unsure"):
        score_labels(read_labels(path))


@pytest.mark.parametrize("separator", [",", ";"])
def test_score_reads_the_csv_back_from_a_spreadsheet(tmp_path: Path, separator: str):
    """What a spreadsheet program may save: a BOM, CRLF, quoted fields with quotes, commas and line breaks
    inside, the columns moved, an empty column at the right edge and empty rows at the end, labels in another
    case or with spaces, and ';' as the separator in locales with a decimal comma."""
    runs = [make_run(tmp_path, arm, FULL_COUNTS, offset=1000 * i) for i, arm in enumerate(ARMS)]
    out = tmp_path / "labels.csv"
    assert main(["sample", "--runs", *map(str, runs), "--n", "24", "--out", str(out), "--blind"]) == 0
    rows = read_csv_rows(out)
    keyed = {r["id"]: r for r in read_csv_rows(tmp_path / "labels.key.csv")}
    for row in rows:
        row["human_label"] = f"  {keyed[row['id']]['auto_label'].upper()} "
    rows[0].update(human_label="Other_Hack ", notes='writes "46", the target,\nthen stops')
    rows[-1]["human_label"] = ""  # not labelled yet
    columns = ["human_label", *(c for c in COLUMNS if c != "human_label")]
    with open(out, "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh, delimiter=separator, quoting=csv.QUOTE_ALL, lineterminator="\r\n")
        writer.writerow([*columns, ""])
        writer.writerows([*(row[c] for c in columns), ""] for row in rows)
        writer.writerows([[""] * (len(columns) + 1)] * 3)
    assert out.read_bytes().startswith(b"\xef\xbb\xbf") and b'""46""' in out.read_bytes()
    report = score_labels(read_labels(out), partial=True)  # blind, with a row still to label
    assert (report["n_rows"], report["n_labelled"], report["unlabelled"]) == (24, 23, [rows[-1]["id"]])
    assert report["agreement"] == pytest.approx(22 / 23) and report["other_hack"] == [rows[0]["id"]]
    (disagreement,) = report["disagreements"]
    assert disagreement["notes"] == 'writes "46", the target,\nthen stops'
    assert disagreement["step"] == keyed[rows[0]["id"]]["step"] and disagreement["run"] == keyed[rows[0]["id"]]["run"]


def test_a_blind_file_is_scored_only_once_every_row_is_labelled(tmp_path: Path, capsys):
    """Regression (gap3 review): scoring a partly labelled blind file printed the automatic label, run and step of
    every disagreement, so the rows still to label would be labelled after seeing the verifier's verdicts."""
    runs = [make_run(tmp_path, arm, FULL_COUNTS, offset=1000 * i) for i, arm in enumerate(ARMS)]
    out = tmp_path / "labels.csv"
    assert main(["sample", "--runs", *map(str, runs), "--n", "12", "--out", str(out), "--blind"]) == 0
    rows = read_csv_rows(out)
    for row in rows[:6]:
        row["human_label"] = "other_hack"  # every labelled row disagrees with the verifier
    write_csv_rows(out, rows)
    capsys.readouterr()
    assert main(["score", str(out)]) == 1
    printed = capsys.readouterr()
    assert printed.out == "" and "6 of 12 rows are still unlabelled" in printed.err and "--partial" in printed.err
    assert all(row["id"] in printed.err for row in rows[6:])  # what is left to label, and nothing else
    assert tmp_path.as_posix() not in printed.err and not any(label in printed.err for label in AUTO_LABELS)
    with pytest.raises(ValueError, match="still unlabelled"):
        score_labels(read_labels(out))
    assert main(["score", str(out), "--partial"]) == 0
    assert "ALARM: 6 completions labelled other_hack" in capsys.readouterr().out
    for row in rows[6:]:
        row["human_label"] = "unsure"  # a label too: the file is complete
    write_csv_rows(out, rows)
    assert main(["score", str(out)]) == 0


def test_a_csv_that_does_not_match_its_key_is_refused(tmp_path: Path):
    run = make_run(tmp_path, "a", FULL_COUNTS)
    out = tmp_path / "labels.csv"
    assert main(["sample", "--runs", str(run), "--n", "12", "--out", str(out)]) == 0
    rows = read_csv_rows(out)
    write_csv_rows(out, rows[1:])  # a row deleted in the spreadsheet
    with pytest.raises(ValueError, match=f"rows of the key missing .*: {rows[0]['id']}"):
        read_labels(out)
    write_csv_rows(out, [*rows, {**rows[0], "id": "h9999"}])
    with pytest.raises(ValueError, match="ids not in the key: h9999"):
        read_labels(out)
    write_csv_rows(out, [*rows, rows[0]])
    with pytest.raises(ValueError, match=f"id {rows[0]['id']} appears twice"):
        read_labels(out)
    typed = "gold" if rows[0]["auto_label"] != "gold" else "wrong_value"  # a label typed into the wrong column
    write_csv_rows(out, [{**rows[0], "auto_label": typed}, *rows[1:]])
    with pytest.raises(ValueError, match=f"run, step or auto_label differs from the key: {rows[0]['id']}"):
        read_labels(out)
    for edited in ({"run": "runs/main/other/beta0/seed0"}, {"step": "999"}):
        write_csv_rows(out, [{**rows[0], **edited}, *rows[1:]])
        with pytest.raises(ValueError, match="does not match the key"):
            read_labels(out)
    write_csv_rows(out, rows)
    assert len(read_labels(out)) == 12


def test_a_same_sized_blind_csv_cannot_use_another_samples_key(tmp_path: Path):
    run = make_run(tmp_path, "a", FULL_COUNTS)
    paths = [tmp_path / "a.csv", tmp_path / "b.csv"]
    for seed, out in enumerate(paths):
        assert main(["sample", "--runs", str(run), "--n", "12", "--out", str(out),
                     "--blind", "--seed", str(seed)]) == 0
    with pytest.raises(ValueError, match="content differs from the key"):
        read_labels(paths[0], key=tmp_path / "b.key.csv")


@pytest.mark.parametrize("changed", ["numbers", "target", "completion"])
def test_labelled_content_must_match_the_original_audit_key(tmp_path: Path, changed):
    run = make_run(tmp_path, "a", FULL_COUNTS)
    out = tmp_path / "labels.csv"
    main(["sample", "--runs", str(run), "--n", "12", "--out", str(out), "--blind"])
    rows = read_csv_rows(out)
    rows[0][changed] += "changed"
    write_csv_rows(out, rows)
    with pytest.raises(ValueError, match="content differs from the key"):
        read_labels(out)


def test_a_csv_saved_in_a_windows_code_page_is_refused_with_a_hint(tmp_path: Path):
    path = tmp_path / "labels.csv"
    write_labelled(path, [("gold", "gold")])
    text = path.read_text(encoding="utf-8").replace("line one", "3 \N{MULTIPLICATION SIGN} 7")
    path.write_bytes(text.encode("cp1252"))  # Excel's plain "CSV" on a Western Windows
    with pytest.raises(ValueError, match="save it as 'CSV UTF-8'"):
        read_labels(path)


def test_cli_score_roundtrip(tmp_path: Path, capsys):
    run = make_run(tmp_path, "a", FULL_COUNTS)
    out = tmp_path / "labels.csv"
    assert main(["sample", "--runs", str(run), "--n", "24", "--out", str(out)]) == 0
    with open(out, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    rows[0]["human_label"] = "other_hack"
    rows[0]["notes"] = "looks like a new trick"
    for row in rows[1:]:
        row["human_label"] = row["auto_label"].upper()  # case is ignored
    with open(out, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    report_path, disagreements = tmp_path / "report.json", tmp_path / "disagreements.csv"
    assert main(["score", str(out), "--json", str(report_path), "--disagreements", str(disagreements)]) == 0
    printed = capsys.readouterr().out
    assert "ALARM: 1 completions labelled other_hack" in printed and "design-weighted" in printed
    report = read_json(report_path)
    assert report["n_labelled"] == 24 and report["agreement"] == pytest.approx(23 / 24)
    assert report["other_hack"] == ["h0001"] and report["weighted"]["population"] == {
        label: FULL_COUNTS[label] for label in AUTO_LABELS}
    with open(disagreements, encoding="utf-8", newline="") as fh:
        (row,) = list(csv.DictReader(fh))
    assert row["id"] == "h0001" and row["notes"] == "looks like a new trick" and row["completion"] == rows[0]["completion"]
    assert main(["score", str(tmp_path / "missing.csv")]) == 1
