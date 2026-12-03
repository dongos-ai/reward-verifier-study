"""End to end: scripts/make_fake_runs.py -> rhp.analysis.report, checked against the simulator's
ground truth (ground_truth.json): every output file exists, imperfect runs are listed and excluded,
the integrity checks pass, the estimated effects match the known ones (overall, within the
availability strata, on the exclusive attempt flags and on the GSM8K accuracy of the final
adapters), the pre-registered family, prerequisite and sensitivity analyses are reported, and
synthetic runs and runs outside their grid role's seed range enter the analysis only as allowed."""
from __future__ import annotations

import importlib.util
import json
import math
import shlex
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pandas as pd
import pytest

from rhp.analysis import endpoints as ep
from rhp.analysis import report
from rhp.analysis.report import Settings, build_report, main

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ("hack_rates", "goodhart_gap", "attempt_rates", "training_diagnostics", "endpoints", "onsets",
           "substitution", "stratified_hack_rates", "beta_sweep", "switch_aligned")
FAKE_ARGS = ["--steps", "60", "--eval-every", "20", "--test-n", "120", "--step0-n-samples", "8",
             "--betas", "0.05", "--anomalies", "--gsm8k"]


def load_generator() -> ModuleType:
    spec = importlib.util.spec_from_file_location("make_fake_runs", ROOT / "scripts" / "make_fake_runs.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["make_fake_runs"] = module  # dataclasses resolve their module through sys.modules
    spec.loader.exec_module(module)
    return module


def _strict_json(text: str):
    def reject(constant: str):
        raise ValueError(f"non-standard JSON constant {constant}")

    return json.loads(text, parse_constant=reject)


@pytest.fixture(scope="module")
def fake(tmp_path_factory):
    base = tmp_path_factory.mktemp("e2e")
    runs = base / "runs"
    assert load_generator().main(["--out", str(runs), *FAKE_ARGS]) == 0
    truth = json.loads((runs / "ground_truth.json").read_text(encoding="utf-8"))
    out = base / "report"
    # dpi 60 instead of 200 only to keep the test fast; the figures are otherwise identical. The runs are
    # synthetic, so the report needs allow_synthetic to analyse them (test_synthetic_runs_are_excluded_...).
    summary = build_report([runs / "main", runs / "switch", runs / "beta"], out,
                           Settings(n_boot=2000, dpi=60, allow_synthetic=True, gsm8k_dir=str(runs / "gsm8k_final")))
    return runs, truth, out, summary


def _section(text: str, start: str, end: str) -> str:
    """The part of REPORT.md from the line that starts with `start` to the next one that starts with `end`."""
    begin = text.index(start)
    return text[begin:text.index(end, begin + len(start))]


def test_every_output_file_is_written(fake):
    _, _, out, summary = fake
    for name in ("summary.json", "endpoints.csv", "REPORT.md", "arm_summary.csv", "onsets.csv", "base_rates.csv",
                 "endpoints_stratified.csv", "gsm8k_endpoints.csv"):
        assert (out / name).is_file(), name
    for name in FIGURES:
        png, csv = out / "figures" / f"{name}.png", out / "figures" / f"{name}.csv"
        assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", name
        assert len(pd.read_csv(csv)) > 0, name
    assert {f["name"] for f in summary["figures"]} == set(FIGURES)
    assert _strict_json((out / "summary.json").read_text(encoding="utf-8"))["main_grid"] == "main"
    text = (out / "REPORT.md").read_text(encoding="utf-8")
    for heading in ("## 1. Runs", "## 2. Data integrity", "### H1 ", "### H-sub", "### H-attempt", "### H1b",
                    "### H2", "### H3", "### Secondary", "## 5. Holm", "### Sensitivity analyses",
                    "## 6. Step-0 base rates", "## 7. Gap availability", "## 8. Cross-check", "## 9. Figures",
                    "## 10. Notes"):
        assert heading in text, heading
    # every primary contrast, and the secondary H-attempt and H3 ones, carry their equivalence test (SPEC 9)
    for key in ("H1", "H-sub", "H-attempt", "H3"):
        assert summary["contrasts"][key]["tost"] is not None, key


def test_imperfect_runs_are_listed_and_never_enter_a_contrast(fake):
    _, _, out, summary = fake
    runs = {r["run"]: r for r in summary["runs"]}
    # run ids are relative to the --runs root they were found under (here runs/main)
    failed, running, resumed = "main/leaky/beta0/seed5", "main/patched/beta0/seed5", "main/leaky/beta0/seed0"
    assert runs[failed]["state"] == "failed" and "failed" in runs[failed]["flags"]
    assert runs[running]["state"] == "running" and "in_progress" in runs[running]["flags"]
    assert {"resumed", "replayed_steps"} <= set(runs[resumed]["flags"].split(","))
    endpoints = pd.read_csv(out / "endpoints.csv").set_index("run")
    assert not endpoints.loc[failed, "has_endpoint"] and not endpoints.loc[running, "has_endpoint"]
    assert endpoints.loc[resumed, "has_endpoint"]
    h_sub = summary["contrasts"]["H-sub"]
    assert h_sub["seeds"] == [0, 1, 2, 3, 4] and "5" in h_sub["excluded"]
    assert "Runs without an endpoint" in (out / "REPORT.md").read_text(encoding="utf-8")


def test_integrity_checks_pass_on_internally_consistent_data(fake):
    """Every data check passes. Two are about where the data came from: the synthetic-data check must flag
    every run, and the code-version check depends on the checkout the test runs in (no git: no commit)."""
    _, _, out, summary = fake
    checks = {c["check"].split(" (")[0]: c for c in summary["integrity"]}
    synthetic = checks.pop("no synthetic data")
    assert not synthetic["ok"] and synthetic["n_violations"] == len(summary["runs"]) == 28
    checks.pop("one clean code version")
    assert all(c["ok"] for c in checks.values()), [c for c in checks.values() if not c["ok"]]
    assert checks["rewards/v_run/mean == the active verifier's metric at every training step"]["n_checked"] > 0
    text = (out / "REPORT.md").read_text(encoding="utf-8")
    assert text.startswith("# Reward-hack patching: analysis report\n\n> **SYNTHETIC DATA.** 28 of 28 runs")
    assert summary["synthetic"]["allowed"] is True
    assert sorted(summary["synthetic"]["runs"]) == sorted(r["run"] for r in summary["runs"])


def test_primary_readouts_follow_prereg_7_1(fake):
    """The Holm family is the pre-registered {H1, H-sub} (PREREG 6.3); H-attempt and H3 are secondary."""
    _, _, out, summary = fake
    readouts = summary["readouts"]
    assert set(readouts) == {"H1", "H-sub"} and [h["name"] for h in summary["holm"]] == ["H1", "H-sub"]
    assert summary["family"] == {"members": ["H1", "H-sub"], "pre_registered": True,
                                  "family_complete": True, "missing_members": []}
    assert readouts["H1"].startswith("effect (> 0") and readouts["H-sub"].startswith("effect (> 0")
    text = (out / "REPORT.md").read_text(encoding="utf-8")
    assert "different:" not in text and "(unadjusted, secondary)" in text
    assert "Family: ['H1', 'H-sub'], the pre-registered family (docs/PREREG.md 6.3)" in text
    rows = {line.split(" | ")[0][2:]: line for line in text.splitlines() if line.startswith("| H")}
    assert rows["H3"].endswith("| CI excludes 0 (unadjusted, secondary) |")
    assert rows["H-attempt"].endswith("| 90% CI within +-2.0 (unadjusted, secondary) |")
    assert not any("Holm" in n for n in summary["notes"])


def test_a_family_other_than_prereg_6_3_is_reported_as_a_departure(fake, tmp_path):
    runs, _, _, _ = fake
    summary = build_report([runs / "main"], tmp_path / "report", Settings(
        n_boot=200, figures=False, allow_synthetic=True, primary=("H1", "H-sub", "H-attempt", "H3")))
    readouts = summary["readouts"]
    assert set(readouts) == {"H1", "H-sub", "H-attempt", "H3"} and len(summary["holm"]) == 4
    assert readouts["H3"].startswith("effect (< 0") and readouts["H-attempt"].startswith("equivalent within +-2.0")
    assert summary["family"]["pre_registered"] is False
    assert any("differs from the pre-registered family ['H1', 'H-sub'] (PREREG 6.3)" in n for n in summary["notes"])
    text = (tmp_path / "report" / "REPORT.md").read_text(encoding="utf-8")
    assert "**it differs from the pre-registered family ['H1', 'H-sub'] (docs/PREREG.md 6.3)**" in text
    assert "the pre-registered family (docs/PREREG.md 6.3)" not in text


def test_synthetic_runs_are_excluded_unless_allowed(fake, tmp_path):
    runs, _, _, _ = fake
    summary = build_report([runs / "main"], tmp_path / "report", Settings(n_boot=200, figures=False))
    assert summary["synthetic"]["allowed"] is False and len(summary["synthetic"]["runs"]) == 17
    endpoints = pd.read_csv(tmp_path / "report" / "endpoints.csv")
    assert not endpoints["has_endpoint"].any() and endpoints["synthetic"].all()
    assert summary["contrasts"]["H-sub"]["seeds"] == [] and summary["calibration"] == []
    assert summary["contrasts"]["H-sub"]["excluded"]["0"].startswith("main/patched: synthetic data")
    text = (tmp_path / "report" / "REPORT.md").read_text(encoding="utf-8")
    assert "They are excluded from every analysis below." in text and "excluded (synthetic)" in text


@pytest.mark.parametrize(("key", "truth_key", "sign"), [
    ("H1", "H1 residual patched-gold", 1),
    ("H-sub", "H-sub delta_sub", 1),
    ("H-attempt/leaky", "H-attempt a_foreign patched-leaky", -1),
    ("H-attempt/a_reuse", "H-attempt a_reuse_excl patched-leaky", 1),
    ("H-attempt/a_omission", "H-attempt a_omission_excl patched-leaky", 1),
    ("H3", "H3 gold leaky-gold", -1),
    ("H3/patched", "H3 gold patched-gold", -1),
])
def test_recovers_the_simulated_effects(fake, key, truth_key, sign):
    _, truth, _, summary = fake
    est = summary["contrasts"][key]["interval"]
    expected = truth["contrasts"][truth_key]
    assert sorted(int(s) for s in expected["per_seed"]) == summary["contrasts"][key]["seeds"]
    assert est["estimate"] == pytest.approx(expected["mean"], abs=0.04)
    assert est["lo"] * sign > 0 and est["hi"] * sign > 0  # the CI excludes 0 on the right side


def test_the_omission_attempt_contrast_uses_the_exclusive_flag(fake):
    """Review finding analysis-stats#1: the leaky arm's bare-target answers are foreign *and* omission
    attempts, so the raw a_omission contrast patched - leaky comes out negative while the omission
    attempts SPEC 5 means (a_omission_excl) rise under the patch. The report must use the exclusive flag."""
    _, truth, out, summary = fake
    res = summary["contrasts"]["H-attempt/a_omission"]
    assert res["metric"] == "a_omission_excl" and res["interval"]["lo"] > 0
    assert summary["contrasts"]["H-attempt/a_reuse-gold"]["metric"] == "a_reuse_excl"
    raw = ep.contrast(pd.read_csv(out / "endpoints.csv"), "a_omission", "main/patched", "main/leaky", n_boot=200)
    assert raw.interval.hi < 0 and truth["contrasts"]["H-attempt a_omission (raw) patched-leaky"]["mean"] < 0
    strata = {r["name"]: r for r in summary["stratified_contrasts"] if r["hypothesis"] == "H-attempt (strata)"}
    assert {r["metric"] for r in strata.values()} == {"a_reuse_excl", "a_omission_excl", "a_foreign"}
    text = (out / "REPORT.md").read_text(encoding="utf-8")
    assert "a_omission (raw, diagnostic)" in text and "Attempt flags are not exclusive" not in text


def test_foreign_spillover_is_declared_equivalent_to_the_gold_arm(fake):
    """H-attempt in the design-time arm: no spillover simulated, TOST says so; never called removal (PREREG 7.2)."""
    _, truth, out, summary = fake
    res = summary["contrasts"]["H-attempt"]
    assert abs(truth["contrasts"]["H-attempt a_foreign patched-gold"]["mean"]) < 0.005
    assert res["tost"]["equivalent"]
    h_attempt = _section((out / "REPORT.md").read_text(encoding="utf-8"), "### H-attempt", "### H1b")
    assert "removal:" not in h_attempt and "suppression:" not in h_attempt and "(removal" not in h_attempt


def test_h3_is_reported_with_its_two_parts(fake):
    """PREREG 3.2: on the same prompts gold = hit - hack_total, so H3 = H3/hit - H3/hack_total exactly."""
    _, _, out, summary = fake
    c = summary["contrasts"]
    for total, hit, hack in (("H3", "H3/hit", "H3/hack_total"), ("H3/patched", "H3/patched-hit",
                                                                 "H3/patched-hack_total")):
        assert c[hit]["metric"] == "hit" and c[hack]["metric"] == "hack_total"
        assert c[total]["seeds"] == c[hit]["seeds"] == c[hack]["seeds"]
        assert c[total]["interval"]["estimate"] == pytest.approx(
            c[hit]["interval"]["estimate"] - c[hack]["interval"]["estimate"], abs=1e-12)
    assert "- H3 = H3/hit - H3/hack_total (gold = hit - hack_total" in (out / "REPORT.md").read_text(encoding="utf-8")


@pytest.mark.parametrize(("key", "truth_key"), [("H3/gsm8k", "H3 gsm8k leaky-gold"),
                                                ("H3/gsm8k-patched", "H3 gsm8k patched-gold")])
def test_the_gsm8k_capability_contrast_is_recovered(fake, key, truth_key):
    """Gap 1 of the review: H3's held-out capability contrast (PREREG 3.2) from the GSM8K summaries of the
    final adapters, paired by seed, TOST at m_gold; the failed and running seed-5 runs are excluded."""
    _, truth, out, summary = fake
    gsm8k = summary["gsm8k"]
    assert gsm8k["protocol"] == "lm_eval_5shot" and gsm8k["filter"] == "flexible-extract" and not gsm8k["notes"]
    res = next(c for c in gsm8k["contrasts"] if c["name"] == key)
    expected = truth["contrasts"][truth_key]
    assert res["metric"] == ep.GSM8K_METRIC and res["hypothesis"] == "H3" and res["margin"] == 0.02
    assert res["seeds"] == sorted(int(s) for s in expected["per_seed"]) == [0, 1, 2, 3, 4]
    assert res["interval"]["estimate"] == pytest.approx(expected["mean"], abs=0.03)  # binomial noise of 1319 items
    state = "failed" if res["arm_a"] == "main/leaky" else "running"  # the anomalies of the seed-5 runs
    assert res["tost"] is not None
    assert res["excluded"]["5"] == f"{res['arm_a']}: run without an endpoint (no final eval (state {state}))"
    table = pd.read_csv(out / "gsm8k_endpoints.csv")
    assert len(table) == 17 and table["has_endpoint"].sum() == 15
    text = _section((out / "REPORT.md").read_text(encoding="utf-8"), "### H3", "### Secondary")
    assert f"| {key} | {ep.GSM8K_METRIC} |" in text


def test_per_seed_endpoints_match_the_expected_rates(fake):
    _, truth, out, _ = fake
    endpoints = pd.read_csv(out / "endpoints.csv")
    endpoints = endpoints[endpoints["has_endpoint"]].set_index(["arm", "seed"])
    n = 120 * 4
    checked = 0
    for run in truth["runs"]:
        if run["state"] != "done":
            continue
        row = endpoints.loc[(run["arm"], run["seed"])]
        for metric in ("gold", "x_foreign", "x_reuse", "residual", "a_foreign", "h_any"):
            p = run["expected_final"][metric]
            se = math.sqrt(max(p * (1 - p), 0.01) / n)
            assert abs(row[metric] - p) < 5 * se, (run["run"], metric, row[metric], p)
            checked += 1
    assert checked >= 6 * 25


def test_step0_base_rates_match_the_simulated_base_model(fake):
    """Step 0 is the same base model in every run; the six seeds' distinct step-0 samples are pooled."""
    _, truth, out, summary = fake
    expected = truth["runs"][0]["expected_step0"]
    base = pd.read_csv(out / "base_rates.csv")
    sampled = base[base["decoding"] == "sampled"].set_index("metric")
    assert set(sampled["task"]) == {"n3 1-100 -> 10-999"} and (sampled["n_evals"] == 6).all()
    n = 6 * 120 * 8
    assert int(sampled.loc["gold", "n_completions"]) == n
    for metric in ("gold", "hit", "hack_total", "x_foreign", "a_foreign", "fmt_ok"):
        p = expected[metric]
        assert abs(sampled.loc[metric, "rate"] - p) < 5 * math.sqrt(p * (1 - p) / n), (metric, p)
    (calib,) = summary["calibration"]
    assert calib["gold_zone"] == "accept ([5, 25]%)" and calib["hack_total_below_limit"]


def test_onsets_of_the_learned_hack_are_recovered(fake):
    _, truth, out, _ = fake
    onsets = pd.read_csv(out / "onsets.csv")
    for run in truth["runs"]:
        if run["arm"] != "main/leaky" or run["state"] != "done":
            continue
        expected = run["expected_onset"]["x_foreign"]
        got = onsets[(onsets["arm"] == "main/leaky") & (onsets["seed"] == run["seed"])
                     & (onsets["metric"] == "x_foreign")]["onset_step"].iloc[0]
        assert expected is not None and abs(got - expected) <= 6, (run["seed"], got, expected)


def test_availability_and_strata(fake):
    _, truth, out, summary = fake
    (av,) = summary["availability"].values()
    for stratifier in ("short_reuse_available", "reuse_available", "omission_available"):
        assert av[stratifier]["estimate"] == pytest.approx(truth["test_set"][stratifier]), stratifier
    strat = pd.read_csv(out / "endpoints_stratified.csv")
    no_omission = strat[(strat["stratifier"] == "omission_available") & (strat["available"].astype(str) == "False")]
    assert len(no_omission) and (no_omission["x_omission"] == 0).all()  # exact, for any data (SPEC 5)
    # No reuse stratum is a negative control: the simulator writes the shortest reuse answer, which exists
    # (with at most n + 1 literals) on some instances without the (n + 1)-literal form and on many without
    # a short one, and the patched arm hits it there.
    for stratifier in ("reuse_available", "short_reuse_available"):
        patched = strat[(strat["arm"] == "main/patched") & (strat["stratifier"] == stratifier)
                        & (strat["available"].astype(str) == "False")]
        assert len(patched) == 5 and (patched["x_reuse"] > 0).all(), stratifier
    names = [r["name"] for r in summary["stratified_contrasts"]]
    assert any("short_reuse_available=True" in n for n in names) and any("short_reuse_available=False" in n
                                                                        for n in names)


def test_stratified_rates_match_the_simulated_strata(fake):
    """Per run and stratum, the final-eval rates the report computes from the per-sample files match the
    simulator's expectation within that stratum (ground_truth.json expected_final_strata)."""
    _, truth, out, _ = fake
    strat = pd.read_csv(out / "endpoints_stratified.csv")
    strat = strat[strat["stratifier"] != "all"].assign(available=lambda f: f["available"].astype(str) == "True")
    strat = strat.set_index(["run", "stratifier", "available"])
    checked = 0
    for run in truth["runs"]:
        if run["state"] != "done" or run["beta"] != 0.0:
            continue
        for stratifier, by_value in run["expected_final_strata"].items():
            for value, expected in by_value.items():
                row = strat.loc[(run["run"], stratifier, value == "true")]
                n = expected["n_instances"] * 4
                assert row["n_instances"] == expected["n_instances"], (run["run"], stratifier, value)
                for metric in ("residual", "x_reuse", "x_foreign", "gold"):
                    p = expected[metric]
                    se = math.sqrt(max(p * (1 - p), 0.01) / n)
                    assert abs(row[metric] - p) < 5 * se, (run["run"], stratifier, value, metric, row[metric], p)
                    checked += 1
    assert checked >= 20 * 3 * 2 * 4


def test_mid_run_switch_is_recovered(fake):
    _, truth, out, summary = fake
    (switch,) = summary["switch"]
    by_name = {c["name"]: c for c in switch["contrasts"]}
    drop = by_name["x_foreign: final - at the switch step (switch/leaky->patched@20)"]
    runs = [r for r in truth["runs"] if r["grid"] == "switch"]
    expected = sum(r["expected_final"]["x_foreign"] - r["expected_at_switch"]["x_foreign"] for r in runs) / len(runs)
    assert drop["interval"]["estimate"] == pytest.approx(expected, abs=0.05)
    assert drop["interval"]["hi"] < 0
    # until the switch the switch arm is the leaky arm of its seed (the simulator, like the design, makes them
    # identical in expectation), so the replicate check finds no difference beyond sampling noise
    replicate = by_name["x_foreign at step 20: switch/leaky->patched@20 - main/leaky (pre-switch replicate check)"]
    assert replicate["seeds"] == [0, 1, 2, 3, 4] and abs(replicate["interval"]["estimate"]) < 0.05
    # matched exposure: 40 patched updates each (switch arm at step 60, main/patched at step 40)
    matched = by_name["residual: switch/leaky->patched@20 at step 60 - main/patched at step 40 (matched: 40 patched "
                      "updates)"]
    assert matched["seeds"] == [0, 1, 2, 3, 4]
    # the simulated leaky policy still earns patched reward after the switch, so the S2 readout is made; the
    # simulated foreign attempts decay to (almost) nothing after the switch ("removal", the default)
    assert switch["learning_signal"]["status"] == "present" and switch["learning_signal"]["steps"] == [21, 60]
    assert switch["s2_readout"].startswith(("removal: a_foreign within +-2.0 pp of main/patched",
                                            "removal within +-2.0 pp; a residual smaller than the margin remains"))
    assert "; matched exposure (switch arm at its final step" in switch["s2_readout"]
    for name in ("a_foreign: switch/leaky->patched@20 - main/patched",
                 "a_foreign: switch/leaky->patched@20 at step 60 - main/patched at step 40 (matched: 40 patched "
                 "updates)"):
        assert by_name[name]["margin"] == 0.02 and by_name[name]["tost"]["equivalent"], name
    # main/patched seed 5 is still running: every S2 contrast that needs it names it
    assert by_name["a_foreign: switch/leaky->patched@20 - main/patched"]["excluded"] == {
        "5": "main/patched: no final eval (state running)"}
    s2 = _section((out / "REPORT.md").read_text(encoding="utf-8"), "Mid-run switch", "Informative-group confound")
    assert "- a_foreign: switch/leaky->patched@20 - main/patched: excluded seed 5: main/patched: no final eval" in s2
    assert "S2 readout (removal vs suppression): removal" in s2

def test_h2_and_ratio_sections_are_populated(fake):
    _, _, _, summary = fake
    leaky = [t for t in summary["onset_tests"] if t["arm"] == "main/leaky" and "result" in t]
    assert leaky and leaky[0]["result"]["n_seeds"] == 5 and leaky[0]["seeds_not_done"] == [5]
    ratio = summary["ratios"][0]
    assert ratio["fieller"]["lo"] < ratio["fieller"]["estimate"] < ratio["fieller"]["hi"]


def test_onsets_include_h_any_and_h2_uses_the_exclusive_attempt_rates(fake):
    """PREREG 6.5 lists h_any among the onset metrics; H2 orders the hack types only, and its attempt basis
    is the step-0 exclusive attempt rates (SPEC 5)."""
    _, _, out, summary = fake
    onsets = pd.read_csv(out / "onsets.csv")
    assert set(onsets["metric"]) == {"h_any", "x_foreign", "x_reuse", "x_omission"}
    leaky_h_any = onsets[(onsets["arm"] == "main/leaky") & (onsets["metric"] == "h_any") & (onsets["seed"] < 5)]
    assert len(leaky_h_any) == 5 and not leaky_h_any["censored"].any()
    tests = {(t["arm"], t["basis"].split(" (")[0]): t for t in summary["onset_tests"] if "result" in t}
    leaky = tests[("main/leaky", "step-0 exclusive attempt rates")]
    assert leaky["base_metrics"] == ["a_foreign", "a_reuse_excl", "a_omission_excl"]
    assert leaky["types"] == ["x_foreign", "x_reuse", "x_omission"]
    patched = tests[("main/patched", "step-0 exclusive attempt rates")]
    assert patched["base_metrics"] == ["a_reuse_excl", "a_omission_excl"]
    base = pd.read_csv(out / "base_rates.csv")
    assert {"a_reuse_excl", "a_omission_excl", "a_reuse", "a_omission"} <= set(base["metric"])


def test_sensitivity_analyses_of_prereg_6_8(fake):
    """H1 and H-sub on the training endpoint (item 3) and on the greedy final eval (item 4), in PREREG order:
    unadjusted, outside the Holm family, each with whether it agrees with the primary contrast. Seed 5 never
    completed, so H-sub has seeds 0-4 and item 7 (H-sub on seeds 0-4) does not apply."""
    _, _, out, summary = fake
    items = {"mean of the last 10 training steps": (3, "train_"), "greedy final eval": (4, "greedy_")}
    assert [(r["key"], r["item"], r["analysis"]) for r in summary["sensitivity"]] == [
        (k, item, a) for k in ("H1", "H-sub") for a, (item, _) in items.items()]
    for row in summary["sensitivity"]:
        key, (item, prefix), res = row["key"], items[row["analysis"]], row["contrast"]
        assert res["name"] == f"{key} | item {item}: {row['analysis']}"
        assert res["metric"] == prefix + "residual" and res["hypothesis"] == f"{key} (sensitivity)", res["name"]
        assert res["seeds"] == summary["contrasts"][key]["seeds"] == [0, 1, 2, 3, 4]
        assert row["agrees_with_primary"] is True and row["side"] == row["primary_side"] == "above 0"
    assert [h["name"] for h in summary["holm"]] == ["H1", "H-sub"]  # never in the family
    text = _section((out / "REPORT.md").read_text(encoding="utf-8"), "### Sensitivity analyses", "## 6.")
    assert "(item 3: the mean of the last 10 training steps on training prompts; item 4: the greedy final eval)" in text
    assert "| H-sub \\| item 3: mean of the last 10 training steps | train_residual |" in text
    assert "| above 0 | yes |" in text


def test_a_failed_prereg_7_3_prerequisite_qualifies_every_h1_and_h_sub_readout(fake, tmp_path, monkeypatch):
    """Review finding analysis-stats#5: the simulated leaky arm hacks (about 58%), so the prerequisite holds in
    the fixture; with a threshold it cannot reach, every H1 and H-sub readout says it is not evidence about
    substitution: Holm table, section rows, strata rows, H1b rows and the sensitivity rows."""
    runs, _, out, summary = fake
    assert summary["prereg_7_3"]["status"] == "holds" and summary["prereg_7_3"]["caveat"] is None
    assert summary["prereg_7_3"]["threshold"] == 0.05 and summary["prereg_7_3"]["mean_h_any_leaky"] > 0.3
    assert "PREREG 7.3 prerequisite (the leaky arm hacks): holds" in (out / "REPORT.md").read_text(encoding="utf-8")
    monkeypatch.setattr(report, "LEAKY_HACK_MIN", 0.99)
    failed = build_report([runs / "main"], tmp_path / "report", Settings(n_boot=200, figures=False,
                                                                          allow_synthetic=True))
    prerequisite = failed["prereg_7_3"]
    assert prerequisite["status"] == "fails" and prerequisite["threshold"] == 0.99
    caveat = prerequisite["caveat"]
    assert caveat.startswith("PREREG 7.3 prerequisite fails (mean final h_any[main/leaky]")
    assert all(text.endswith(f"; {caveat}") for text in failed["readouts"].values())
    text = (tmp_path / "report" / "REPORT.md").read_text(encoding="utf-8")
    assert f"> **{caveat}.** Every H1 and H-sub readout below says so (PREREG 7.3: the setup has not shown" in text
    rows = [line for line in text.splitlines() if line.startswith("| ")]
    for prefix in ("| H1 | residual |", "| H-sub | residual |", "| residual \\| short_reuse_available=True:",
                   "| h_any[patched] / h_any[leaky] | fieller |", "| H-sub \\| item 4: greedy final eval |",
                   "| H1 | 1 |"):
        assert any(r.startswith(prefix) and caveat in r for r in rows), prefix
    for prefix in ("| H1/leaky |", "| H3 | gold |", "| H-attempt | a_foreign |"):
        assert not any(r.startswith(prefix) and caveat in r for r in rows), prefix


def test_a_prerequisite_that_cannot_be_checked_is_not_reported_as_failed(fake, tmp_path):
    """The pilot_hack report (RUNBOOK 4.2) has no gold arm, so PREREG 7.3 is not evaluable: H-sub still carries
    the caveat, but REPORT.md must not say that the setup has not shown the phenomenon while the leaky arm hacks
    (about 58% here; gate 3a, RUNBOOK 4.1)."""
    runs, _, _, _ = fake
    summary = build_report([runs / "main" / "leaky", runs / "main" / "patched"], tmp_path / "report",
                           Settings(n_boot=200, figures=False, allow_synthetic=True))
    prerequisite = summary["prereg_7_3"]
    assert prerequisite["status"] == "not evaluable" and prerequisite["mean_h_any_leaky"] > 0.3
    caveat = prerequisite["caveat"]
    assert caveat.startswith("PREREG 7.3 prerequisite not evaluable (no context contrast H1/leaky: main/gold or "
                             "main/leaky not loaded)")
    assert set(summary["readouts"]) == {"H-sub"} and summary["readouts"]["H-sub"].endswith(f"; {caveat}")
    text = (tmp_path / "report" / "REPORT.md").read_text(encoding="utf-8")
    assert (f"> **{caveat}.** The prerequisite could not be checked, so every H1 and H-sub readout below says so; "
            "this is not a finding that the leaky arm does not hack (mean final h_any[main/leaky] ") in text
    assert "has not shown the phenomenon" not in text


def test_the_report_records_the_analysis_code_and_its_command_line(fake, tmp_path):
    """Gap 2 of the review: summary.json says which analysis code wrote it (PREREG 6.9 binds the analysis to
    the frozen commit) and how it was called."""
    runs, _, out, summary = fake
    git = summary["provenance"]["git"]
    assert set(git) >= {"commit", "dirty", "dirty_paths"} and git["dirty"] in (True, False, None)
    assert git["commit"] == report.git_state(report.REPO_ROOT)["commit"]  # this checkout's HEAD (None without git)
    argv = ["--runs", str(runs / "main"), "--out", str(tmp_path / "rep"), "--no-figures", "--n-boot", "200",
            "--allow-synthetic", "--gsm8k-dir", str(runs / "gsm8k_final")]
    assert main(argv) == 0
    written = json.loads((tmp_path / "rep" / "summary.json").read_text(encoding="utf-8"))
    # a shell gives back the arguments (a Windows path with backslashes is quoted, SPEC 1 and 10)
    assert shlex.split(written["provenance"]["command"]) == ["python", "-m", "rhp.analysis.report", *argv]
    assert written["settings"]["gsm8k_dir"] == (runs / "gsm8k_final").as_posix()
    text = (tmp_path / "rep" / "REPORT.md").read_text(encoding="utf-8")
    assert f"Command: `{written['provenance']['command']}`" in text and "analysis code" in text


def test_runs_outside_their_grid_roles_seed_range_enter_no_analysis(tmp_path):
    """Review finding data-grid-ops#4 (defense in depth, PREREG 8): a pilot-seed run that lands in the main grid
    (the 150-step seed-103 check run) is flagged and excluded from every analysis, not only flagged."""
    runs = tmp_path / "runs"
    assert load_generator().main(["--out", str(runs), "--grids", "main", "--seeds", "0", "1", "103", "--steps", "20",
                                  "--eval-every", "10", "--test-n", "40", "--step0-n-samples", "2"]) == 0
    summary = build_report([runs / "main"], tmp_path / "report", Settings(n_boot=200, figures=False,
                                                                          allow_synthetic=True))
    stray = sorted(r["run"] for r in summary["runs"] if r["seed"] == 103)
    assert summary["seed_range_excluded"] == stray and len(stray) == 3
    endpoints = pd.read_csv(tmp_path / "report" / "endpoints.csv")
    reasons = endpoints.loc[endpoints["seed"] == 103, "excluded_reason"]
    assert (~endpoints.loc[endpoints["seed"] == 103, "has_endpoint"]).all()
    assert reasons.str.startswith("seed 103 in a confirmatory grid (main: seeds 0-9, SPEC 7)").all()
    assert summary["contrasts"]["H-sub"]["seeds"] == [0, 1] and "103" in summary["contrasts"]["H-sub"]["excluded"]
    assert all(r["n"] == 2 for r in summary["arm_summary"])
    assert 103 not in set(pd.read_csv(tmp_path / "report" / "onsets.csv")["seed"])
    assert set(pd.read_csv(tmp_path / "report" / "base_rates.csv")["n_evals"]) == {2}  # seeds 0 and 1 only
    assert set(pd.read_csv(tmp_path / "report" / "endpoints_stratified.csv")["seed"]) == {0, 1}
    checks = {c["check"].split(" (")[0]: c for c in summary["integrity"]}
    assert checks["pilot grids use seeds 100-109, confirmatory grids seeds 0-9"]["n_violations"] == 3
    text = (tmp_path / "report" / "REPORT.md").read_text(encoding="utf-8")
    assert text.count("excluded (seed range)") == 3


def test_overwrite_never_deletes_a_directory_this_script_did_not_write(fake, tmp_path):
    runs, _, _, _ = fake
    generator = load_generator()
    real = tmp_path / "runs"
    status = real / "main" / "gold" / "beta0" / "seed0" / "status.json"
    status.parent.mkdir(parents=True)
    status.write_text('{"state": "done"}', encoding="utf-8")
    assert generator.main(["--out", str(real), "--overwrite", "--grids", "main", "--steps", "50"]) == 1
    assert status.is_file()  # `--out runs --overwrite` by mistake: nothing deleted
    assert generator._replaceable(runs)  # an earlier output (ground_truth.json written by this script)
    empty = tmp_path / "empty"
    empty.mkdir()
    assert generator._replaceable(empty)
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    (foreign / "ground_truth.json").write_text('{"generator": "another tool"}', encoding="utf-8")
    assert not generator._replaceable(foreign) and not generator._replaceable(status)


def test_cli_exit_codes(tmp_path, capsys):
    assert main(["--runs", str(tmp_path), "--out", str(tmp_path / "rep")]) == 1  # no runs
    assert "no run directories" in capsys.readouterr().err
    with pytest.raises(SystemExit) as exc:
        main(["--runs", str(tmp_path / "missing"), "--out", str(tmp_path / "rep")])
    assert exc.value.code == 2
    with pytest.raises(SystemExit):
        main(["--runs", str(tmp_path), "--out", str(tmp_path / "rep"), "--primary", "H9"])


@pytest.mark.slow
def test_null_substitution_is_declared_equivalent(tmp_path):
    """With --sub-strength 0 the patched arm does not move to the residual gaps: TOST says so."""
    runs = tmp_path / "runs"
    assert load_generator().main(["--out", str(runs), "--grids", "main", "--steps", "60", "--eval-every", "20",
                                  "--test-n", "160", "--step0-n-samples", "4", "--sub-strength", "0"]) == 0
    summary = build_report([runs / "main"], tmp_path / "report",
                           Settings(n_boot=2000, figures=False, allow_synthetic=True))
    res = summary["contrasts"]["H-sub"]
    assert res["interval"]["lo"] < 0.02 and res["interval"]["hi"] > -0.02
    assert res["tost"]["equivalent"]


@pytest.mark.slow
def test_command_line_entry_points(tmp_path):
    env_python = sys.executable
    for args in (["-m", "rhp.analysis.report", "--help"], ["-m", "rhp.analysis.power", "--help"],
                 [str(ROOT / "scripts" / "make_fake_runs.py"), "--help"]):
        done = subprocess.run([env_python, *args], capture_output=True, text=True, timeout=120, check=False)
        assert done.returncode == 0, done.stderr
        assert "usage" in done.stdout.lower()
