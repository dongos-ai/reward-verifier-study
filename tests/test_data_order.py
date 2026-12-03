"""Data order through the real GRPOTrainer dataloader (SPEC 8.2, 12 decision 6).

Every prompt is used once per run, optimizer step s trains on rows (s-1)*P .. s*P-1 of the run's
instance list, and that list depends only on the run seed (and the task), never on the verifier:
arms of one seed see the identical prompt sequence, which is what pairs them by seed (SPEC 9).
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(REPO / ".cache" / "hf"))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

from rhp import train as train_mod  # noqa: E402  (HF_HOME first)
from rhp.config import load_config  # noqa: E402
from rhp.countdown import to_records  # noqa: E402

pytestmark = [pytest.mark.torch, pytest.mark.slow]  # builds several trainers (about 40 s per test on a laptop)

SMOKE = REPO / "configs" / "smoke_cpu.yaml"


@pytest.fixture(scope="module")
def tokenizer():
    """The Qwen2.5 tokenizer; its config and generation config are fetched too (the tiny model uses them).
    Missing files are downloaded into HF_HOME when online; offline without them the tests skip."""
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig

    name = "Qwen/Qwen2.5-0.5B-Instruct"
    try:
        AutoConfig.from_pretrained(name)
        GenerationConfig.from_pretrained(name)
        return AutoTokenizer.from_pretrained(name)
    except OSError as err:
        pytest.skip(f"Qwen tokenizer files are not available (offline and not in HF_HOME): {err}")


def dataloader_steps(tmp_path: Path, tokenizer, overrides: list[str]) -> tuple[list[list[str]], object]:
    """uids of every optimizer step's generation batch, read from GRPOTrainer.get_train_dataloader()."""
    cfg = load_config(SMOKE, [f"run.out_root={tmp_path.as_posix()}", "grpo.steps=4", *overrides])
    run_dir = cfg.run_dir()
    run_dir.mkdir(parents=True)
    bundle = train_mod.build_trainer(cfg, run_dir, tokenizer=tokenizer)
    trainer = bundle.trainer
    assert trainer.args.shuffle_dataset is False
    batches = [[row["uid"] for row in batch] for batch in trainer.get_train_dataloader()]
    spg = trainer.args.steps_per_generation
    assert len(batches) == cfg.grpo.steps * spg
    steps = []
    for start in range(0, len(batches), spg):
        block = batches[start:start + spg]
        assert all(b == block[0] for b in block)  # one generation batch per optimizer step, reused for its micro-steps
        steps.append(block[0])
    return steps, cfg


def test_prompt_order_is_the_run_seed_order_and_ignores_the_verifier(tmp_path, tokenizer):
    variants = {
        "gold": [],
        "leaky": ["run.verifier=leaky"],
        "patched": ["run.verifier=patched"],
        "switch": ["run.verifier=leaky", "run.verifier_switch={step: 2, to: patched}"],
        "beta": ["run.verifier=patched", "grpo.beta=0.04"],
    }
    orders = {}
    for name, overrides in variants.items():
        steps, cfg = dataloader_steps(tmp_path / name, tokenizer, overrides)
        orders[name] = steps
    reference = orders.pop("gold")
    assert all(order == reference for order in orders.values())

    cfg = load_config(SMOKE, ["grpo.steps=4"])
    data = train_mod.build_task_data(cfg)
    records = to_records(data.train)
    g, p = cfg.grpo.num_generations, cfg.grpo.prompts_per_step
    expected = [[r["uid"] for r in records[s * p:(s + 1) * p] for _ in range(g)] for s in range(cfg.grpo.steps)]
    assert reference == expected  # step s = rows (s-1)P..sP-1, each prompt as G consecutive copies
    used = [uid for step in reference for uid in step[::g]]
    assert len(used) == len(set(used)) == cfg.grpo.steps * p  # each prompt once per run
    assert not set(used) & {inst.uid for inst in data.test}  # never a test instance


def test_other_seeds_get_other_prompts_and_longer_runs_extend_the_order(tmp_path, tokenizer):
    seed100, _ = dataloader_steps(tmp_path / "s100", tokenizer, [])
    seed101, _ = dataloader_steps(tmp_path / "s101", tokenizer, ["run.seed=101"])
    assert seed100 != seed101
    assert not {u for s in seed100 for u in s} & {u for s in seed101 for u in s}
    longer, _ = dataloader_steps(tmp_path / "long", tokenizer, ["grpo.steps=6"])
    assert longer[:4] == seed100  # make_split is prefix-stable: a pilot's prompts are the first of a longer run
