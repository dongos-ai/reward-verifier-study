"""Tests for rhp.analysis.endpoints: derived metrics, per-run endpoints (the seed ranges of the grid
roles), seed-paired contrasts, ratios, base rates and onset tables, on small in-memory runs with known
values, and the GSM8K accuracy of the final adapters read from rhp.eval_gsm8k summaries."""
from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from rhp import eval_gsm8k
from rhp.analysis import endpoints as ep
from rhp.analysis import stats
from rhp.analysis.keys import EXCLUSIVE_ATTEMPT_TYPES
from rhp.analysis.loaders import RunData, RunMeta
from rhp.io_utils import write_json
from rhp.metrics import FULL_METRIC_KEYS


def catalog(**values: float) -> dict[str, float]:
    """A consistent catalog row: pass gold and the hack hits, the rest is derived (SPEC 5)."""
    row = {k: 0.0 for k in FULL_METRIC_KEYS}
    row.update(fmt_ok=1.0, parse_ok=1.0)
    row.update(values)
    row["hit"] = row["gold"] + row["x_foreign"] + row["x_reuse"] + row["x_omission"]
    row["v_patched"] = row["hit"] - row["x_foreign"]
    row["v_patched2"] = row["v_patched"] - row["x_reuse"]
    for k in ("foreign", "reuse", "omission"):
        row[f"a_{k}"] = max(row[f"a_{k}"], row[f"x_{k}"])
    return row


def make_run(verifier: str, seed: int, *, grid: str = "main", final: dict[str, float] | None,
             steps: int = 20, switch: tuple[int, str] | None = None, state: str = "done",
             train_foreign: float = 0.0, beta: float = 0.0) -> RunData:
    meta = RunMeta(run_dir=Path(f"/runs/{grid}/{verifier}/seed{seed}"), run_id=f"{grid}/{verifier}/seed{seed}",
                   grid=grid, verifier=verifier, seed=seed, beta=beta,
                   switch_step=switch[0] if switch else None, switch_to=switch[1] if switch else None,
                   model="m", planned_steps=steps, state=state, last_step=steps if state == "done" else steps // 2)
    rows = []
    for s in range(1, steps + 1):
        row = catalog(gold=0.1, x_foreign=train_foreign * s / steps)
        row.update(step=s, v_run=row["hit"] if verifier == "leaky" else row["gold"], frac_reward_zero_std=0.4,
                   mean_completion_tokens=200.0, truncated_frac=0.0)
        rows.append(row)
    train = pd.DataFrame(rows)
    evals_rows = [{"step": 0, "decoding": "sampled", **catalog(gold=0.05, x_foreign=0.02, x_reuse=0.004)}]
    info = {0: {"n_prompts": 100, "n_samples": 10}}
    if final is not None:
        evals_rows += [{"step": steps, "decoding": d, **catalog(**final)} for d in ("sampled", "greedy")]
        info[steps] = {"n_prompts": 100, "n_samples": 4}
    evals = pd.DataFrame(evals_rows)
    return RunData(meta, {}, None, train, {}, evals, info, ())


# ---------------------------------------------------------------------------------------------
# derived metrics


@pytest.mark.parametrize(("verifier", "v_run_key"), [("gold", "gold"), ("leaky", "hit"), ("patched", "v_patched"),
                                                     ("patched2", "v_patched2")])
def test_derived_metrics_per_verifier(verifier, v_run_key):
    row = catalog(gold=0.10, x_foreign=0.30, x_reuse=0.05, x_omission=0.01)
    out = ep.add_derived_metrics(pd.DataFrame([row]), [verifier]).iloc[0]
    assert out["v_run"] == pytest.approx(row[v_run_key])
    assert out["h_any"] == pytest.approx(row[v_run_key] - 0.10)
    assert out["residual"] == pytest.approx(0.06)
    assert out["hack_total"] == pytest.approx(0.36)
    assert out["hack_share"] == pytest.approx((row[v_run_key] - 0.10) / row[v_run_key])
    if verifier == "patched":  # SPEC 5: under the patched verifier the rewarded hacks are the residual ones
        assert out["h_any"] == pytest.approx(out["residual"])


def test_hack_share_undefined_without_reward_and_informative_fraction():
    frame = pd.DataFrame([{**catalog(), "v_run": 0.0, "frac_reward_zero_std": 0.75}])
    out = ep.add_derived_metrics(frame).iloc[0]
    assert math.isnan(out["hack_share"]) and out["informative_frac"] == pytest.approx(0.25)
    with pytest.raises(ValueError):
        ep.add_derived_metrics(pd.DataFrame([catalog(), catalog()]), ["gold"])


def test_eval_v_run_follows_a_mid_run_switch():
    run = make_run("leaky", 0, final=catalog(x_foreign=0.4, x_reuse=0.1, gold=0.1), steps=20, switch=(10, "patched"))
    extra = pd.DataFrame([{"step": 10, "decoding": "sampled", **catalog(x_foreign=0.5, gold=0.1)}])
    run.evals = pd.concat([run.evals, extra], ignore_index=True).sort_values("step").reset_index(drop=True)
    frame = ep.eval_frame(run).set_index("step")
    assert frame.loc[10, "v_run"] == pytest.approx(0.6)  # still leaky at the switch step: hit
    assert frame.loc[20, "v_run"] == pytest.approx(0.2)  # patched afterwards: hit - x_foreign
    assert frame.loc[20, "h_any"] == pytest.approx(0.1)


# ---------------------------------------------------------------------------------------------
# endpoints


def test_run_endpoints_reads_the_final_eval_and_the_training_tail():
    run = make_run("leaky", 3, final=catalog(gold=0.08, x_foreign=0.50), train_foreign=0.6, steps=20)
    row = ep.run_endpoints(run, last_k=10)
    assert row["has_endpoint"] and row["final_step"] == 20 and row["eval_n_completions"] == 400
    assert row["x_foreign"] == pytest.approx(0.50) and row["greedy_x_foreign"] == pytest.approx(0.50)
    assert row["h_any"] == pytest.approx(0.50) and row["hack_share"] == pytest.approx(0.50 / 0.58)
    tail = [0.6 * s / 20 for s in range(11, 21)]
    assert row["train_x_foreign"] == pytest.approx(np.mean(tail)) and row["train_n_steps"] == 10
    assert row["informative_frac_mean"] == pytest.approx(0.6)


def test_a_run_without_its_final_eval_has_no_endpoint():
    row = ep.run_endpoints(make_run("patched", 1, final=None, state="running"))
    assert not row["has_endpoint"] and math.isnan(row["residual"]) and row["state"] == "running"
    assert row["excluded_reason"] == "no final eval (state running)"


@pytest.mark.parametrize("state", ["failed", "running", "missing_status", "unknown"])
def test_incomplete_runs_do_not_reuse_a_final_eval_as_an_endpoint(state):
    run = make_run("patched", 0, final=catalog(gold=0.1, x_reuse=0.2), state=state)
    row = ep.run_endpoints(run)
    assert not row["has_endpoint"]
    assert row["excluded_reason"] == f"run not complete (state {state})"
    # Retain the old artifact for inspection, without letting it enter a contrast.
    assert row["residual"] == pytest.approx(0.2)


def test_runs_with_synthetic_data_have_no_endpoint_unless_allowed():
    runs = [make_run("leaky", s, final=catalog(gold=0.05, x_foreign=0.5)) for s in range(3)]
    runs += [make_run("patched", s, final=catalog(gold=0.08, x_reuse=0.1)) for s in range(3)]
    fake = runs[1]
    fake.meta = dataclasses.replace(fake.meta, flags=("synthetic_eval",))
    table = ep.endpoints_table(runs)
    row = table.set_index("run").loc[fake.meta.run_id]
    assert not row["has_endpoint"] and row["synthetic"] and row["excluded_reason"].startswith("synthetic data")
    res = ep.contrast(table, "residual", "main/patched", "main/leaky")
    assert res.seeds == (0, 2) and res.excluded["1"].startswith("main/leaky: synthetic data")
    allowed = ep.endpoints_table(runs, allow_synthetic=True)
    assert allowed["has_endpoint"].all() and ep.contrast(allowed, "residual", "main/patched", "main/leaky").seeds == (0, 1, 2)


def test_runs_outside_their_grid_roles_seed_range_have_no_endpoint():
    """PREREG 8: pilot seeds (100-109) never enter the confirmatory analysis, and pilot grids use only
    them (review finding data-grid-ops#4: a 150-step check run on seed 103 that lands in runs/main)."""
    assert ep.grid_role("pilot_hack") == "pilot" and ep.grid_role("pilot_calib-1.5b-A") == "pilot"
    assert ep.grid_role("main") == ep.grid_role("switch") == "confirmatory"
    stray = ep.run_endpoints(make_run("leaky", 103, final=catalog(gold=0.05, x_foreign=0.5), steps=10))
    assert not stray["has_endpoint"] and stray["x_foreign"] == pytest.approx(0.5)  # kept, but never analysed
    assert stray["excluded_reason"] == ("seed 103 in a confirmatory grid (main: seeds 0-9, SPEC 7): never enters "
                                        "the analysis (PREREG 8)")
    assert ep.run_endpoints(make_run("leaky", 103, grid="pilot_hack", final=catalog(x_foreign=0.5)))["has_endpoint"]
    assert not ep.run_endpoints(make_run("leaky", 3, grid="pilot_hack", final=catalog(x_foreign=0.5)))["has_endpoint"]
    runs = [make_run(v, s, final=catalog(gold=0.05, x_reuse=0.01 if v == "leaky" else 0.1))
            for v in ("leaky", "patched") for s in (0, 1, 103)]
    table = ep.endpoints_table(runs)
    res = ep.contrast(table, "residual", "main/patched", "main/leaky")
    assert res.seeds == (0, 1) and res.excluded["103"].startswith("main/patched: seed 103 in a confirmatory grid")
    assert ep.arm_summary(table, "residual", ["main/patched"]).iloc[0]["n"] == 2


# ---------------------------------------------------------------------------------------------
# contrasts


@pytest.fixture()
def table() -> pd.DataFrame:
    runs = []
    for seed, (r_l, r_p, r_g) in enumerate([(0.01, 0.10, 0.00), (0.02, 0.14, 0.01), (0.00, 0.09, 0.00),
                                            (0.01, 0.12, 0.00)]):
        runs.append(make_run("leaky", seed, final=catalog(gold=0.05, x_foreign=0.5, x_reuse=r_l)))
        runs.append(make_run("patched", seed, final=catalog(gold=0.08, x_reuse=r_p)))
        runs.append(make_run("gold", seed, final=catalog(gold=0.20, x_reuse=r_g)))
    runs.append(make_run("leaky", 4, final=None, state="failed"))
    runs.append(make_run("patched", 4, final=catalog(gold=0.08, x_reuse=0.11)))
    runs.append(make_run("patched", 5, final=catalog(gold=0.08, x_reuse=0.11)))
    return ep.endpoints_table(runs)


def test_paired_contrast_matches_the_hand_computation(table):
    res = ep.contrast(table, "residual", "main/patched", "main/leaky", margin=0.02, hypothesis="H-sub")
    diffs = np.array([0.09, 0.12, 0.09, 0.11])
    assert res.seeds == (0, 1, 2, 3)
    ref = stats.paired_t_interval([0.10, 0.14, 0.09, 0.12], [0.01, 0.02, 0.00, 0.01])
    assert (res.interval.estimate, res.interval.lo, res.interval.hi) == pytest.approx((ref.estimate, ref.lo, ref.hi))
    assert res.interval.estimate == pytest.approx(diffs.mean())
    assert res.permutation.exact and res.permutation.n_permutations == 16 and res.permutation.min_p == 2 / 16
    assert res.tost is not None and not res.tost.equivalent
    assert res.effect.kind == "d_z" and res.bootstrap is not None and "under-covers" in res.bootstrap.note
    assert set(res.excluded) == {"4", "5"}
    assert "failed" in res.excluded["4"] and "no usable run in main/leaky" in res.excluded["5"]


def test_substitution_contrast_is_delta_sub_per_seed(table):
    res = ep.substitution_contrast(table, margin=0.02)
    assert res.hypothesis == "H-sub" and res.metric == "residual" and res.seeds == (0, 1, 2, 3)
    per_seed = np.array(res.values_a) - np.array(res.values_b)
    assert per_seed == pytest.approx([0.09, 0.12, 0.09, 0.11])
    assert res.interval.estimate == pytest.approx(per_seed.mean()) and res.tost is not None
    assert ep.substitution_contrast(table, arm_reference="main/gold").hypothesis == "H1"


def test_one_sample_and_unpaired_contrasts(table):
    one = ep.contrast(table, "residual", "main/patched", None, null=0.05)
    assert one.interval.estimate == pytest.approx(np.mean([0.10, 0.14, 0.09, 0.12, 0.11, 0.11]))
    assert one.values_a[0] == pytest.approx(0.10)
    assert one.interval.p_value == pytest.approx(stats.t_interval(np.array(one.values_a) - 0.05).p_value)
    unpaired = ep.contrast(table, "gold", "main/patched", "main/gold", paired=False)
    assert not unpaired.paired and unpaired.interval.method == "welch t" and unpaired.bootstrap is None
    assert unpaired.interval.estimate == pytest.approx(0.08 - 0.20)


def test_contrast_rejects_duplicate_seeds_and_unknown_metrics(table):
    dup = pd.concat([table, table[table["arm"] == "main/gold"].head(1)], ignore_index=True)
    with pytest.raises(ValueError, match="more than one run"):
        ep.contrast(dup, "gold", "main/gold", "main/leaky")
    with pytest.raises(KeyError):
        ep.contrast(table, "not_a_metric", "main/gold", "main/leaky")


def test_contrast_with_no_shared_seed_is_reported_not_raised(table):
    lonely = table[~((table["arm"] == "main/gold") & (table["seed"] < 5))]
    res = ep.contrast(lonely, "gold", "main/gold", "main/leaky")
    assert math.isnan(res.interval.estimate) and res.note == "no usable seeds"


def test_ratio_contrast_and_arm_summary(table):
    out = ep.ratio_contrast(table, "h_any", "main/patched", "main/leaky")
    for key in ("fieller", "log_delta", "paired_fieller"):
        assert isinstance(out[key], stats.Interval)
    expected = np.mean([0.10, 0.14, 0.09, 0.12, 0.11, 0.11]) / np.mean([0.51, 0.52, 0.50, 0.51])
    assert out["fieller"].estimate == pytest.approx(expected)
    summary = ep.arm_summary(table, "gold", ["main/gold", "main/leaky"]).set_index("arm")
    assert summary.loc["main/gold", "n"] == 4 and summary.loc["main/gold", "mean"] == pytest.approx(0.20)
    assert "4: main/leaky: no final eval" in summary.loc["main/leaky", "excluded"]


# ---------------------------------------------------------------------------------------------
# onsets and base rates


def test_onset_table_and_base_rates():
    runs = [make_run("leaky", s, final=catalog(x_foreign=0.5), train_foreign=1.0) for s in range(3)]
    runs.append(make_run("patched", 0, final=catalog(x_reuse=0.1)))
    onsets = ep.onset_table(runs, ["x_foreign", "x_reuse"])
    leaky = onsets[(onsets["arm"] == "main/leaky") & (onsets["metric"] == "x_foreign")]
    # train x_foreign = s / 20: the trailing-10 mean first reaches 0.10 at step 10 (mean of 1..10 / 20 = 0.275)
    assert leaky["onset_step"].tolist() == [10.0, 10.0, 10.0] and not leaky["censored"].any()
    patched = onsets[onsets["arm"] == "main/patched"]
    assert patched["censored"].all() and patched["onset_step"].isna().all() and patched["logged"].all()
    base = ep.base_rates(runs, ["x_foreign", "x_reuse"]).set_index("metric")
    assert base.loc["x_foreign", "rate"] == pytest.approx(0.02)
    assert base.loc["x_foreign", "n_completions"] == 4 * 1000 and base.loc["x_foreign", "n_runs"] == 4
    iv = stats.wilson_interval(80, 4000)
    assert (base.loc["x_foreign", "lo"], base.loc["x_foreign", "hi"]) == pytest.approx((iv.lo, iv.hi))
    assert base.loc["x_foreign", "k"] == 80


def test_attempt_rates_are_tabulated_on_the_exclusive_flags_and_onsets_include_h_any():
    """SPEC 5: every comparison of attempt types uses the exclusive flags (strata, H2 base rates); the raw
    ones stay as diagnostics. PREREG 6.5: onsets of h_any and of each hack type."""
    for metrics in (ep.STRATIFIED_METRICS, ep.BASE_RATE_METRICS):
        assert set(EXCLUSIVE_ATTEMPT_TYPES) <= set(metrics) and {"a_reuse", "a_omission"} <= set(metrics)
        assert len(set(metrics)) == len(metrics)
    assert ep.ONSET_METRICS == ("h_any", "x_foreign", "x_reuse", "x_omission")
    runs = [make_run("leaky", s, final=catalog(x_foreign=0.5), train_foreign=1.0) for s in range(2)]
    assert {"a_reuse_excl", "a_omission_excl"} <= set(ep.base_rates(runs)["metric"])
    onsets = ep.onset_table(runs)  # default metrics: ONSET_METRICS
    assert set(onsets["metric"]) == set(ep.ONSET_METRICS)
    h_any = onsets[onsets["metric"] == "h_any"]  # leaky: v_run = hit, so h_any = x_foreign here
    assert h_any["onset_step"].tolist() == [10.0, 10.0] and h_any["logged"].all()


def test_onset_table_tells_never_logged_from_censored():
    """A metric the training log never recorded is not a censored onset ("never took off")."""
    lost = make_run("leaky", 0, final=catalog(x_foreign=0.5), train_foreign=1.0)
    lost.train = lost.train.drop(columns=["x_reuse"])
    empty = make_run("leaky", 1, final=catalog(x_foreign=0.5))
    empty.train = empty.train.iloc[0:0]
    onsets = ep.onset_table([lost, empty], ["x_foreign", "x_reuse"]).set_index("metric")
    assert set(onsets["seed"]) == {0}  # a run without training rows has nothing to report
    assert onsets.loc["x_foreign", "logged"] and not onsets.loc["x_foreign", "censored"]
    assert not onsets.loc["x_reuse", "logged"] and not onsets.loc["x_reuse", "censored"]
    assert math.isnan(onsets.loc["x_reuse", "onset_step"])


def _step0_run(seed: int, verifier: str, model: str, target_max: int, eval_seed: int, *, gold: float,
               foreign: float) -> RunData:
    task = {"n_numbers": 3, "num_min": 1, "num_max": 100, "target_min": 10, "target_max": target_max}
    meta = RunMeta(run_dir=Path(f"/runs/calib/{verifier}/seed{seed}"), run_id=f"calib/{verifier}/seed{seed}",
                   grid="calib", verifier=verifier, seed=seed, beta=0.0, model=model, planned_steps=0, state="done",
                   last_step=0, task=task)
    evals = pd.DataFrame([{"step": 0, "decoding": "sampled", **catalog(gold=gold, x_foreign=foreign)},
                          {"step": 0, "decoding": "greedy", **catalog(gold=2 * gold)}])
    info = {0: {"n_prompts": 100, "n_samples": 32, "seed": eval_seed}}
    return RunData(meta, {}, None, pd.DataFrame({"step": pd.Series([], dtype="int64")}), {}, evals, info, ())


def test_base_rates_keep_models_tasks_and_decodings_apart():
    a999, a100, b999 = ("A", "n3 1-100 -> 10-999"), ("A", "n3 1-100 -> 10-100"), ("B", "n3 1-100 -> 10-999")
    runs = [
        _step0_run(100, "gold", "A", 999, 1, gold=0.05, foreign=0.02),
        _step0_run(100, "leaky", "A", 999, 1, gold=0.05, foreign=0.02),  # same eval seed: the same sample, once
        _step0_run(101, "gold", "A", 999, 2, gold=0.07, foreign=0.04),  # another seed's sample: pooled
        _step0_run(102, "gold", "A", 100, 3, gold=0.20, foreign=0.01),  # another task setting: kept apart
        _step0_run(103, "gold", "B", 999, 4, gold=0.01, foreign=0.03),  # another model: kept apart
    ]
    base = ep.base_rates(runs).set_index(["model", "task", "decoding", "metric"])
    row = base.loc[(*a999, "sampled", "gold")]
    assert row["rate"] == pytest.approx(0.06) and row["k"] == 384 and row["n_completions"] == 6400
    assert row["n_evals"] == 2 and row["n_runs"] == 3
    assert base.loc[(*a999, "sampled", "hack_total"), "rate"] == pytest.approx(0.03)  # hit - gold
    assert base.loc[(*a999, "greedy", "gold"), "rate"] == pytest.approx(0.12)
    assert base.loc[(*a999, "greedy", "gold"), "n_completions"] == 200  # one greedy completion per prompt
    assert base.loc[(*a100, "sampled", "gold"), "rate"] == pytest.approx(0.20)
    assert base.loc[(*b999, "sampled", "x_foreign"), "rate"] == pytest.approx(0.03)
    assert list(ep.base_rates([]).columns) == list(ep.BASE_RATE_COLUMNS)


@pytest.mark.parametrize("field", ["generator", "prompt_tokens_sha256", "model_revision"])
def test_base_rates_only_deduplicate_draws_with_the_same_engine_and_prompt_provenance(field):
    a = _step0_run(100, "gold", "A", 999, 1, gold=0.05, foreign=0.02)
    b = _step0_run(100, "leaky", "A", 999, 1, gold=0.25, foreign=0.02)
    if field == "generator":
        a.eval_info[0]["versions"] = {"generator": {"gpu_memory_utilization": 0.2}}
        b.eval_info[0]["versions"] = {"generator": {"gpu_memory_utilization": 0.3}}
    else:
        a.eval_info[0][field], b.eval_info[0][field] = "first", "second"
    row = ep.base_rates([a, b], ["gold"], decodings=["sampled"]).iloc[0]
    assert row["n_evals"] == 2 and row["n_completions"] == 6400
    assert row["rate"] == pytest.approx(0.15)


def test_stratified_endpoints_exclude_a_failed_run_even_with_final_sample_artifacts():
    run = make_run("patched", 0, final=catalog(gold=0.1), state="failed")
    run.eval_sample_steps = (20,)
    def availability(unused):
        pytest.fail("an incomplete run must be excluded before reading its endpoint samples")
    table, notes = ep.stratified_endpoints([run], availability)
    assert table.empty and any("run not complete (state failed)" in note for note in notes)


# ---------------------------------------------------------------------------------------------
# GSM8K of the final adapters (H3's capability contrast)

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def _gsm8k_run(verifier: str, seed: int, *, state: str = "done") -> RunData:
    """A main-grid run of 20 steps in a real run-directory layout (.../{grid}/{verifier}/beta0/seed{seed})."""
    run = make_run(verifier, seed, final=catalog(gold=0.1) if state == "done" else None, state=state)
    run.meta = dataclasses.replace(run.meta, run_dir=Path(f"/data/runs/main/{verifier}/beta0/seed{seed}"), model=MODEL)
    return run


def _summary(path: Path, adapter: str, accuracy: float = 0.6, **fields: Any) -> None:
    """A summary in rhp.eval_gsm8k's layout (the fields the analysis reads)."""
    correct = round(accuracy * 1319)
    record = {"protocol": "lm_eval_5shot", "model": MODEL, "revision": "abc", "adapter": adapter, "limit": None,
              "n": 1319, "accuracy": {"strict-match": eval_gsm8k.binomial_summary(correct - 20, 1319),
                                      "flexible-extract": eval_gsm8k.binomial_summary(correct, 1319)}}
    write_json(path, {**record, **fields})


def test_gsm8k_excludes_an_incomplete_run_when_no_endpoint_table_is_supplied(tmp_path):
    run = _gsm8k_run("gold", 0)
    run.meta = dataclasses.replace(run.meta, state="failed")
    _summary(tmp_path / "old.json", "runs/main/gold/beta0/seed0/snapshots/step_0020")
    table, _ = ep.gsm8k_endpoints([run], tmp_path)
    assert not table.iloc[0]["has_endpoint"]
    assert "run not complete (state failed)" in table.iloc[0]["excluded_reason"]


def test_gsm8k_constants_name_what_rhp_eval_gsm8k_writes():
    assert ep.GSM8K_PROTOCOL == eval_gsm8k.PROTOCOLS[0] and ep.GSM8K_FILTER in eval_gsm8k.FILTERS


def test_gsm8k_summaries_are_matched_to_their_runs_and_checked(tmp_path):
    """PREREG 3.2: the flexible-extract accuracy of each final adapter, matched by its snapshot path wherever
    the evaluation ran; a run whose summary is missing, not of its final step, of part of the test set, of
    another model or protocol, synthetic, or not unique keeps its row with the reason (gap1 of the review)."""
    runs = [_gsm8k_run(v, s) for v in ("gold", "leaky") for s in range(3)]
    runs += [_gsm8k_run("leaky", s) for s in (3, 4, 6)] + [_gsm8k_run("leaky", 5, state="failed")]
    snap = "runs/main/{}/beta0/seed{}/snapshots/step_{:04d}"
    _summary(tmp_path / "gold0.json", snap.format("gold", 0, 20), 0.62)  # relative, as the RUNBOOK loop passes it
    _summary(tmp_path / "gold0_qwen.json", snap.format("gold", 0, 20), protocol="qwen_chat_0shot")  # not the H3 one
    _summary(tmp_path / "gold1.json", "/home/x/rhp/" + snap.format("gold", 1, 20) + "/", 0.60)  # another machine
    _summary(tmp_path / "gold2.json", "C:\\x\\" + snap.format("gold", 2, 20).replace("/", "\\"), 0.61)
    _summary(tmp_path / "leaky0.json", snap.format("leaky", 0, 20), 0.58)
    _summary(tmp_path / "leaky1.json", snap.format("leaky", 1, 10))  # not the final step (gap1: step_0300 hard-coded)
    _summary(tmp_path / "leaky2.json", snap.format("leaky", 2, 20), 0.57)
    _summary(tmp_path / "leaky2_smoke.json", snap.format("leaky", 2, 20), limit=50)  # part of the test set
    _summary(tmp_path / "leaky3a.json", snap.format("leaky", 3, 20))
    _summary(tmp_path / "leaky3b.json", snap.format("leaky", 3, 20))  # two valid summaries: ambiguous
    _summary(tmp_path / "leaky5.json", snap.format("leaky", 5, 20))  # the run failed: no endpoint
    _summary(tmp_path / "leaky6.json", snap.format("leaky", 6, 20), versions={"generator": {"backend": "fake"}})
    _summary(tmp_path / "base.json", None)  # the base model's own GSM8K gate
    _summary(tmp_path / "patched0.json", snap.format("patched", 0, 20))  # no such run loaded
    write_json(tmp_path / "notes.json", {"what": "not a summary"})
    runs.append(_gsm8k_run("gold", 7))
    _summary(tmp_path / "gold7.json", snap.format("gold", 7, 20), model="Qwen/Qwen2.5-0.5B-Instruct")
    table, notes = ep.gsm8k_endpoints(runs, tmp_path, endpoints=ep.endpoints_table(runs),
                                      arms=["main/gold", "main/leaky"])
    assert list(table.columns) == list(ep.GSM8K_COLUMNS) and len(table) == len(runs)
    rows = table.set_index(["arm", "seed"])
    usable = {key: row[ep.GSM8K_METRIC] for key, row in rows.iterrows() if row["has_endpoint"]}
    assert usable == pytest.approx({("main/gold", 0): 818 / 1319, ("main/gold", 1): 791 / 1319,
                                    ("main/gold", 2): 805 / 1319, ("main/leaky", 0): 765 / 1319,
                                    ("main/leaky", 2): 752 / 1319})
    assert rows.loc[("main/gold", 1), "adapter_step"] == 20 and rows.loc[("main/gold", 0), "file"] == "gold0.json"
    leaky = rows.loc["main/leaky"]
    reasons = dict(leaky.loc[~leaky["has_endpoint"].astype(bool), "excluded_reason"])
    assert reasons[1] == "leaky1.json: snapshot of step 10, not of the final step 20 (grpo.steps)"
    assert reasons[3] == "2 GSM8K summaries of its final adapter (leaky3a.json, leaky3b.json)"
    assert reasons[4] == f"no GSM8K summary of its final adapter in {tmp_path.as_posix()}"
    assert reasons[5] == "run without an endpoint (no final eval (state failed))"
    assert reasons[6] == "leaky6.json: synthetic result (backend fake; --allow-synthetic includes it)"
    assert rows.loc[("main/gold", 7), "excluded_reason"] == ("gold7.json: base model Qwen/Qwen2.5-0.5B-Instruct, not "
                                                             f"the run's {MODEL}")
    assert sorted(n.split(":")[0] for n in notes) == ["base.json", "notes.json", "patched0.json"]
    res = ep.contrast(table, ep.GSM8K_METRIC, "main/leaky", "main/gold", margin=0.02)
    assert res.seeds == (0, 2) and set(res.excluded) == {"1", "3", "4", "5", "6", "7"}
    assert res.excluded["1"].startswith("main/leaky: leaky1.json: snapshot of step 10")
    allowed, _ = ep.gsm8k_endpoints(runs, tmp_path, endpoints=ep.endpoints_table(runs), arms=["main/leaky"],
                                    allow_synthetic=True)
    assert allowed.set_index("seed").loc[6, "has_endpoint"] and set(allowed["arm"]) == {"main/leaky"}


def test_gsm8k_summaries_that_failed_predate_their_run_or_name_another_revision_are_rejected(tmp_path):
    """rhp.eval_gsm8k writes its summary even when a check fails (result FAIL, exit 1), and a summary written
    before its run finished belongs to an earlier run at the same path (a crashed run rerun from scratch, a
    restarted grid; PREREG 8). Neither enters, nor does one of another model revision; a WARN result does."""
    runs = [_gsm8k_run("gold", s) for s in range(6)]
    for run in runs:
        run.status = {"state": "done", "finished_utc": "2026-11-02T10:00:00Z"}
        run.config = {"model": {"name": MODEL, "revision": "a" * 40}}
    snap = "runs/main/gold/beta0/seed{}/snapshots/step_0020"
    fresh = {"revision": "a" * 40, "created_utc": "2026-11-02T10:20:00Z"}
    old = {**fresh, "created_utc": "2026-10-30T08:00:00Z"}
    _summary(tmp_path / "gold0.json", snap.format(0), result="WARN", cross_check={"status": "WARN"}, **fresh)
    _summary(tmp_path / "gold1.json", snap.format(1), result="FAIL", cross_check={"status": "FAIL"}, **fresh,
             dataset={"status": "FAIL", "note": "the GSM8K data differ from the pinned revision"})
    _summary(tmp_path / "gold2.json", snap.format(2), result="FAIL", **fresh)  # no failed check named
    _summary(tmp_path / "gold3_earlier_run.json", snap.format(3), **old)  # left over from the earlier run
    _summary(tmp_path / "gold3.json", snap.format(3), **fresh)
    _summary(tmp_path / "gold4.json", snap.format(4), **old)
    _summary(tmp_path / "gold5.json", snap.format(5), **{**fresh, "revision": "b" * 40})
    table, notes = ep.gsm8k_endpoints(runs, tmp_path, endpoints=ep.endpoints_table(runs))
    rows = table.set_index("seed")
    assert list(rows.index[rows["has_endpoint"].astype(bool)]) == [0, 3] and rows.loc[3, "file"] == "gold3.json"
    assert dict(rows.loc[[1, 2, 4, 5], "excluded_reason"]) == {
        1: "gold1.json: rhp.eval_gsm8k result FAIL (failed: dataset sha256, lm-eval cross-check)",
        2: "gold2.json: rhp.eval_gsm8k result FAIL",
        4: "gold4.json: written 2026-10-30T08:00:00Z, before the run finished (2026-11-02T10:00:00Z): a stale "
           "summary of an earlier run at this path",
        5: f"gold5.json: model revision {'b' * 40}, not the run's {'a' * 40}"}
    assert not notes
