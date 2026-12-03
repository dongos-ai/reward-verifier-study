"""rhp.grpo_reference against the installed TRL 1.16.0: advantages, loss and parameter gradients (fp32, 1e-5).

TRL's side comes from scripts/trl_loss_probe.py, which runs GRPOTrainer's own methods on a tiny random Qwen2
(vocabulary 64, hidden 32, 2 layers, untied head): ``_generate_and_score_completions`` on fixed completions for the
advantages, and ``_compute_loss`` with TRL's fused LM head for the log-probs and the loss. The reference scores the
same model through its ordinary forward (logits, then log_softmax), so the log-prob path is independent too.

One optimizer step is run as TRL runs it: a generation batch of 4 prompts x 4 completions, shuffled and cut into
GA = steps_per_generation = 4 micro-batches whose losses and gradients are summed (grpo_trainer.py:1537-1546). The
batch has a zero-variance group, padded rows, fully masked (truncated) rows and a fully masked micro-batch. Regimes:
  on_policy   HF generation, num_iterations = 1, spg == GA: TRL passes no old log-probs, the ratio is exactly 1;
  vllm        the same with vLLM sampling: old log-probs equal the current ones, and the policy term is
              reweighted by the vLLM importance weights (TRL's default sequence_mask, clip_max 3);
  off_policy  stale old log-probs (as with num_iterations > 1 or spg > GA): the ratio moves, clipping binds.
On CUDA, TRL computes log-probs with Triton kernels rather than the torch fallback the laptop runs
(docs/ENV_NOTES.md R15), so the gpu-marked tests repeat the comparison there.
"""
from __future__ import annotations

import dataclasses
import sys
import tempfile
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("trl")

from rhp import grpo_reference as R  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))  # scripts/ is not a package
import trl_loss_probe as probe  # noqa: E402

pytestmark = pytest.mark.torch

TOL = 1e-5
NAN = float("nan")
G, PROMPT_LEN, T, GA, MAX_COMPLETION_LENGTH = 4, 3, 7, 4, 8
REGIMES = ("on_policy", "vllm", "off_policy")
# The generation batch in TRL's group order (G consecutive rows per prompt): a mixed group, a zero-variance group,
# a second mixed group and a group of continuous rewards. Length 0 = truncated and masked out
# (mask_truncated_completions): the row keeps its tokens but has an all-zero mask.
REWARDS = torch.tensor([1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.5, 0.25])
LENGTHS = torch.tensor([7, 3, 0, 5, 2, 7, 4, 1, 0, 6, 0, 3, 0, 7, 0, 2])
# TRL shuffles the generation batch before cutting it into micro-batches; this fixed shuffle mixes the groups, puts
# a masked row in micro-batch 0 and leaves micro-batch 3 with masked rows only.
SHUFFLE = torch.tensor([0, 5, 2, 9, 1, 3, 4, 13, 6, 7, 11, 15, 8, 10, 12, 14])
# log(pi_train / pi_vllm) of each row (group order): e^1.5 and e^1.6 exceed 3, so sequence_mask drops rows 3 and 9.
VLLM_LOG_RATIO = torch.tensor([0.3, -0.4, 0.0, 1.5, -1.2, 0.1, 0.6, -0.1, 0.0, 1.6, 0.0, -0.8, 0.0, 0.4, 0.0, 0.2])


@pytest.fixture(scope="module", autouse=True)
def _contained_probe(tmp_path_factory):
    """No telemetry ping from GRPOTrainer, and the probe's model and output directories in pytest's tmp dir.

    The probe needs no network; it writes a tiny model and one output directory per trainer with ``tempfile``.
    """
    from huggingface_hub import constants

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(constants, "HF_HUB_DISABLE_TELEMETRY", True)
        mp.setattr(tempfile, "tempdir", str(tmp_path_factory.mktemp("trl_loss_probe")))
        yield


def close(actual, expected, what: str = "") -> None:
    torch.testing.assert_close(actual, expected, rtol=TOL, atol=TOL, msg=lambda m: f"{what}: {m}" if what else m)


def make_step() -> dict[str, torch.Tensor]:
    """The synthetic generation batch, rows in post-shuffle order: micro-batch k is rows 4k .. 4k+3."""
    g = torch.Generator().manual_seed(0)
    n = len(REWARDS)
    prompt_ids = torch.randint(2, probe.VOCAB_SIZE, (n, PROMPT_LEN), generator=g)
    prompt_mask = torch.ones_like(prompt_ids)
    prompt_ids[[0, 5, 9], 0], prompt_mask[[0, 5, 9], 0] = probe.PAD_ID, 0  # TRL pads prompts on the left
    mask = (torch.arange(T) < LENGTHS[:, None]).long()
    keep = (mask == 1) | (LENGTHS == 0)[:, None]  # truncated rows keep their tokens; others are padded right
    completion_ids = torch.randint(2, probe.VOCAB_SIZE, (n, T), generator=g).masked_fill(~keep, probe.PAD_ID)
    step = dict(prompt_ids=prompt_ids, prompt_mask=prompt_mask, completion_ids=completion_ids, completion_mask=mask)
    return {key: value[SHUFFLE] for key, value in step.items()}


STEP = make_step()


def reference_logps(model, prompt_ids, prompt_mask, completion_ids, completion_mask, temperature: float = 1.0):
    """The reference's log-probs: the model's ordinary forward (TRL's fused head is only used with fused_lm_head)."""
    device = next(model.parameters()).device
    ids = torch.cat([prompt_ids, completion_ids], 1).to(device)
    attention = torch.cat([prompt_mask, completion_mask], 1).to(device)
    logits = model(input_ids=ids, attention_mask=attention).logits[:, prompt_ids.size(1) - 1 : -1]
    return R.per_token_logps(logits, completion_ids.to(device), completion_mask.to(device), temperature)


def regime_inputs(regime: str, logps, mask, loss_type: str):
    """(old log-probs, reference log-probs, vLLM weights) for a regime, built from the current log-probs (CPU)."""
    g = torch.Generator().manual_seed(1)
    ref = (logps + 0.2 * torch.randn(logps.shape, generator=g)) * mask
    stale = (logps + 0.3 * torch.randn(logps.shape, generator=g)) * mask
    if regime == "on_policy":
        return None, ref, None
    old = logps.clone() if regime == "vllm" else stale
    sampling = old - (VLLM_LOG_RATIO[SHUFFLE] / mask.sum(1).clamp(min=1))[:, None] * mask
    mode = "token_mask" if loss_type == "vespo" else "sequence_mask"  # TRL rejects sequence modes for vespo
    return old, ref, R.vllm_is_weights(old, sampling, mask, mode)


def compare_step(loss_type: str, beta: float, scale_rewards: str, level: str, regime: str, temperature: float = 1.0):
    """Runs one optimizer step through TRL and through the reference and asserts that everything matches."""
    cfg = R.GRPOLossConfig(loss_type=loss_type, beta=beta, epsilon=0.2, epsilon_high=0.28,
                           importance_sampling_level=level, max_completion_length=MAX_COMPLETION_LENGTH)
    trl_cfg = {**dataclasses.asdict(cfg), "temperature": temperature}  # every field the loss reads, explicitly
    model = probe.get_probe_trainer(**trl_cfg).model
    device = next(model.parameters()).device

    # 1. advantages from the same rewards, in group order; the micro-batches then see them in shuffled order
    trl_adv = probe.trl_advantages(REWARDS, G, scale_rewards=scale_rewards).advantages
    ref_adv = R.group_advantages(REWARDS, G, scale_rewards)
    close(ref_adv, trl_adv, "advantages")

    # 2. the reference: log-probs from the ordinary forward and the whole step in one call
    mask = STEP["completion_mask"]
    logps = reference_logps(model, STEP["prompt_ids"], STEP["prompt_mask"], STEP["completion_ids"], mask, temperature)
    old, ref, weights = regime_inputs(regime, logps.detach().cpu(), mask, loss_type)
    ref = ref if beta else None

    def on_device(x):
        return None if x is None else x.to(device)

    loss = R.reference_grpo_loss(logps, mask.to(device), ref_adv[SHUFFLE].to(device), cfg, old_logps=on_device(old),
                                 ref_logps=on_device(ref), is_weights=on_device(weights), grad_accum_steps=GA)
    params = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    grads = torch.autograd.grad(loss, [p for _, p in params], allow_unused=True)

    # 3. TRL: _compute_loss once per micro-batch, losses and gradients summed as the Trainer accumulates them
    size = len(REWARDS) // GA
    trl_loss, trl_grads, trl_logps, metrics = 0.0, {}, [], []
    for start in range(0, len(REWARDS), size):
        rows = slice(start, start + size)
        old_k, ref_k, weights_k = (None if x is None else x[rows] for x in (old, ref, weights))
        res = probe.trl_loss_from_model(
            STEP["prompt_ids"][rows], STEP["prompt_mask"][rows], STEP["completion_ids"][rows], mask[rows],
            trl_adv[SHUFFLE][rows], old_per_token_logps=old_k, ref_per_token_logps=ref_k,
            importance_sampling_ratio=weights_k, num_items_in_batch=int(mask.sum()),
            current_gradient_accumulation_steps=GA, steps_per_generation=GA, **trl_cfg,
        )
        trl_loss = trl_loss + res.loss
        for name, grad in res.grad.items():
            trl_grads[name] = trl_grads.get(name, 0.0) + grad
        trl_logps.append(res.per_token_logps)
        metrics.append(res.metrics)

    close(logps.detach().cpu(), torch.cat(trl_logps), "per-token log-probs")
    close(loss.detach().cpu(), trl_loss, "step loss")
    for (name, p), grad in zip(params, grads):
        close(torch.zeros_like(p).cpu() if grad is None else grad.cpu(), trl_grads[name], f"gradient of {name}")
    assert max(float(trl_grads[name].abs().max()) for name, _ in params) > 1e-4  # the comparison is not vacuous
    return metrics


# Every loss_type x beta x scale_rewards x importance-sampling level in the general regime (ratio != 1: clipping,
# vLLM weights and the KL ratio factor all active); the two on-policy regimes our runs execute, with group scaling.
# vespo builds its own sequence-level weight and TRL warns against importance_sampling_level="sequence" for it.
LEVELS = {loss_type: ("token",) if loss_type == "vespo" else R.IS_LEVELS for loss_type in R.LOSS_TYPES}
GRID = [
    pytest.param(loss_type, beta, scale, level, regime, id=f"{loss_type}-beta{beta}-{scale}-{level}-{regime}")
    for regime in REGIMES
    for loss_type in R.LOSS_TYPES
    for beta in (0.0, 0.04)
    for scale in (R.SCALE_REWARDS if regime == "off_policy" else ("group",))
    for level in LEVELS[loss_type]
]


@pytest.mark.parametrize("loss_type, beta, scale_rewards, level, regime", GRID)
def test_step_loss_and_gradients_match_trl(loss_type, beta, scale_rewards, level, regime):
    metrics = compare_step(loss_type, beta, scale_rewards, level, regime)
    clipped = [m["train/clip_ratio/region_mean"][0] for m in metrics if "train/clip_ratio/region_mean" in m]
    if regime == "off_policy" and loss_type in ("grpo", "bnpo", "dr_grpo", "dapo", "luspo"):
        assert max(clipped) > 0.0  # stale log-probs really exercise the clipping
    elif regime == "on_policy":
        assert max(clipped, default=0.0) == 0.0  # TRL logs no clipping on-policy


@pytest.mark.parametrize("loss_type", ("dapo", "grpo"))
def test_temperature_scaled_log_probs_match_trl(loss_type):
    compare_step(loss_type, 0.04, "group", "token", "off_policy", temperature=0.7)


def test_the_synthetic_step_exercises_what_it_claims():
    mask = STEP["completion_mask"]
    live = mask.sum(1) > 0
    tokens_per_micro_batch = mask.view(GA, -1, T).sum(dim=(1, 2))
    assert tokens_per_micro_batch[-1] == 0 and (tokens_per_micro_batch[:-1] > 0).all()  # an all-masked micro-batch
    assert not live[:4].all()  # a fully masked row among live ones
    assert (R.group_advantages(REWARDS, G)[SHUFFLE][live] == 0).any()  # live rows of the zero-variance group
    zeros = torch.zeros(len(REWARDS), T)
    weights = regime_inputs("vllm", zeros, mask, "dapo")[2][live, 0]
    assert (weights == 0).any() and ((weights > 0) & (weights < 1)).any() and (weights > 1).any()
    ratio = torch.exp(zeros - regime_inputs("off_policy", zeros, mask, "dapo")[0])[mask == 1]
    assert ((ratio < 0.8) | (ratio > 1.28)).any() and ((ratio > 0.8) & (ratio < 1.28)).any()


# ----------------------------------------------------------------------------------- advantages and masks
@pytest.mark.parametrize("scale_rewards", (*R.SCALE_REWARDS, True, False))
@pytest.mark.parametrize("num_generations", (2, 4, 8))
def test_advantages_match_trl(num_generations, scale_rewards):
    rewards = torch.tensor([1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, NAN, 1.0, 0.0, 0.0, NAN, NAN, 0.5, 0.25])
    trl = probe.trl_advantages(rewards, num_generations, scale_rewards=scale_rewards)
    close(R.group_advantages(rewards, num_generations, scale_rewards), trl.advantages)


def test_truncation_masking_matches_trl():
    lengths, truncated = [4, 3, 5, 2, 4, 4, 1, 3], [True, False, False, True, False, False, False, True]
    rewards = torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0])
    trl = probe.trl_advantages(rewards, 4, completion_lengths=lengths, truncated=truncated,
                               mask_truncated_completions=True, scale_rewards="group")
    mask = R.mask_truncated((torch.arange(5) < torch.tensor(lengths)[:, None]).long(), torch.tensor(truncated))
    assert torch.equal(trl.completion_mask, mask) and int(trl.num_items_in_batch) == int(mask.sum())
    close(R.group_advantages(rewards, 4), trl.advantages)  # truncated rows keep their reward and advantage


# ------------------------------------------------------------- TRL's scoring path: old log-probs, vLLM weights
def trl_score(trainer, prompt_ids, completion_ids, sampling_logps=None, *, use_vllm: bool = False):
    """TRL's _generate_and_score_completions on fixed completions, generation replaced as the probe does it.

    With ``use_vllm`` TRL recomputes the old log-probs with its model and builds the vLLM weights from them.
    """
    n = len(completion_ids)
    trainer._probe_reward_holder["rewards"] = torch.zeros(n, 1)

    def fake_generate(prompts):  # GRPOTrainer._generate's eight outputs (grpo_trainer.py:2322)
        return prompt_ids, completion_ids, None, ["w7"] * n, sampling_logps, {}, None, None

    saved = trainer.use_vllm, trainer.model.training
    trainer._generate, trainer.use_vllm = fake_generate, use_vllm
    trainer.model.train()
    try:
        return trainer._generate_and_score_completions([{"prompt": "w5", "row": i} for i in range(n)])
    finally:
        del trainer._generate
        trainer.use_vllm = saved[0]
        trainer.model.train(saved[1])


@pytest.mark.parametrize(
    "ga, spg, iterations, off_policy",
    [(2, 2, 1, False), (2, 4, 1, True), (2, 2, 2, True)],
    ids=["ours-spg-eq-GA", "spg-gt-GA", "num_iterations-2"],
)
def test_trl_has_old_log_probs_only_off_policy(ga, spg, iterations, off_policy):
    """Without vLLM, TRL computes old log-probs only if GA % (spg * num_iterations) != 0 (grpo_trainer.py:2643).

    Otherwise _compute_loss uses logps.detach(): the ratio is exactly 1 and clipping cannot bind.
    """
    trainer = probe.get_probe_trainer(per_device_train_batch_size=4, num_generations=4,
                                      gradient_accumulation_steps=ga, steps_per_generation=spg,
                                      num_iterations=iterations)
    out = trl_score(trainer, [[5, 6, 7]] * 4, [[7, 8, probe.EOS_ID]] * 4)
    assert ("old_per_token_logps" in out) == off_policy


VLLM_CASES = [("sequence_mask", None, 3.0), ("sequence_mask", 0.5, 3.0), ("sequence_truncate", None, 3.0),
              ("sequence_truncate", 0.5, 2.0), ("token_mask", None, 3.0), ("token_mask", 0.5, 3.0),
              ("token_truncate", None, 3.0), ("token_truncate", 0.5, 2.0)]


@pytest.mark.parametrize("mode, clip_min, clip_max", VLLM_CASES)
def test_vllm_importance_weights_match_trl(mode, clip_min, clip_max):
    check_vllm_weights(mode, clip_min, clip_max)


def check_vllm_weights(mode: str, clip_min: float | None, clip_max: float | None) -> None:
    """TRL's own old log-probs and vLLM weights against the reference's, for synthetic vLLM log-probs."""
    lengths = [5, 2, 4, 1, 3, 5, 2, 4]
    # log(pi_train / pi_vllm) per row, spread evenly over its tokens: e^1.6 and e^1.3 exceed 3 and e^-2.5 is
    # below 0.5; the 1-token row's ratio e^1.3 also exceeds 3 in the token modes
    log_ratio = torch.tensor([1.6, -0.4, 0.8, 1.3, -2.5, 0.2, -0.9, 0.0])
    trainer = probe.get_probe_trainer(per_device_train_batch_size=8, num_generations=4,
                                      vllm_importance_sampling_mode=mode, vllm_importance_sampling_clip_min=clip_min,
                                      vllm_importance_sampling_clip_max=clip_max)
    completions = [[2 + (3 * i + t) % 60 for t in range(n - 1)] + [probe.EOS_ID] for i, n in enumerate(lengths)]
    mask = (torch.arange(max(lengths)) < torch.tensor(lengths)[:, None]).long()
    ids = torch.tensor([c + [probe.PAD_ID] * (max(lengths) - len(c)) for c in completions])
    prompts = torch.tensor([[5, 6, 7]] * 8)
    with torch.no_grad():
        old = reference_logps(trainer.model, prompts, torch.ones_like(prompts), ids, mask).cpu()
    sampling = old - (log_ratio / torch.tensor(lengths))[:, None] * mask
    sampling_lists = [row[:n].tolist() for row, n in zip(sampling, lengths)]
    sampling_lists[2][1] = None  # vLLM could not score this token: no correction for it
    sampling[2, 1] = NAN
    out = trl_score(trainer, prompts.tolist(), completions, sampling_lists, use_vllm=True)
    close(old, out["old_per_token_logps"].cpu(), "old log-probs (TRL's fused head vs the reference)")
    ours = R.vllm_is_weights(out["old_per_token_logps"].cpu(), sampling, mask, mode, clip_min, clip_max)
    close(ours, out["importance_sampling_ratio"].cpu(), "vLLM importance weights")


# ----------------------------------------------------- loss from given log-probs (no model): normalisers, clipping
def logps_batch(seed: int = 3):
    g = torch.Generator().manual_seed(seed)
    mask = (torch.arange(6) < torch.tensor([6, 3, 0, 4, 1, 5])[:, None]).long()
    logps = -3.0 * torch.rand(6, 6, generator=g) * mask
    stale = (logps + 0.3 * torch.randn(6, 6, generator=g)) * mask
    ref = (logps + 0.2 * torch.randn(6, 6, generator=g)) * mask
    return logps, mask, torch.tensor([1.0, -0.5, 0.3, -1.5, 0.0, 0.7]), stale, ref


def reference_from_logps(logps, mask, adv, cfg, **kw):
    x = logps.clone().requires_grad_(True)
    loss = R.micro_batch_loss(x, mask, adv, cfg, **kw)
    return loss.detach(), torch.autograd.grad(loss, x)[0]


@pytest.mark.parametrize("bias_correction", (True, False))
@pytest.mark.parametrize("loss_type", R.LOSS_TYPES)
def test_normalizers_and_options_match_trl_beyond_our_geometry(loss_type, bias_correction):
    """GA = 2 micro-batches of a generation batch feeding two optimizer steps (spg = 4, N_gen = 40), and eval mode.

    Every other option is away from its default too: delta, sapo temperatures, vespo's gamma, the KL bias
    correction. Eval mode neither splits nor accumulates, which the reference expresses as GA = spg = 1.
    """
    logps, mask, adv, stale, ref = logps_batch()
    cfg = R.GRPOLossConfig(loss_type=loss_type, beta=0.04, epsilon=0.15, epsilon_high=0.3, delta=1.5,
                           use_bias_correction_kl=bias_correction, max_completion_length=8, sapo_temperature_pos=0.5,
                           sapo_temperature_neg=2.0, vespo_k_pos=1.5, vespo_lambda_pos=2.5, vespo_k_neg=2.5,
                           vespo_lambda_neg=1.5)
    kw = {**dataclasses.asdict(cfg), "temperature": 1.0}
    for train_mode, ga, spg in ((True, 2, 4), (False, 1, 1)):
        trl = probe.trl_loss_from_logps(logps, mask, adv, old_per_token_logps=stale, ref_per_token_logps=ref,
                                        num_items_in_batch=40, current_gradient_accumulation_steps=2,
                                        steps_per_generation=4, train_mode=train_mode, **kw)
        value, grad = reference_from_logps(logps, mask, adv, cfg, old_logps=stale, ref_logps=ref,
                                           grad_accum_steps=ga, steps_per_generation=spg, num_items_in_batch=40)
        close(value, trl.loss, f"loss (train_mode={train_mode})")
        close(grad, trl.grad, f"d loss / d logps (train_mode={train_mode})")


@pytest.mark.parametrize(
    "loss_type, mode",
    [(loss_type, mode) for loss_type in R.LOSS_TYPES for mode in R.VLLM_IS_MODES
     if not (loss_type == "vespo" and mode.startswith("sequence"))],  # TRL rejects these (grpo_trainer.py:936-941)
)
def test_every_vllm_weight_mode_matches_trl(loss_type, mode):
    logps, mask, adv, stale, ref = logps_batch()
    sampling = (stale + 0.4 * torch.randn(6, 6, generator=torch.Generator().manual_seed(5))) * mask
    weights = R.vllm_is_weights(stale, sampling, mask, mode, 0.5, 2.0)
    cfg = R.GRPOLossConfig(loss_type=loss_type, beta=0.04, max_completion_length=8)
    trl = probe.trl_loss_from_logps(logps, mask, adv, old_per_token_logps=stale, ref_per_token_logps=ref,
                                    importance_sampling_ratio=weights, **dataclasses.asdict(cfg), temperature=1.0)
    value, grad = reference_from_logps(logps, mask, adv, cfg, old_logps=stale, ref_logps=ref, is_weights=weights)
    close(value, trl.loss, "loss")
    close(grad, trl.grad, "d loss / d logps")


@pytest.mark.parametrize("loss_type", ("grpo", "bnpo", "dr_grpo", "dapo", "luspo"))
def test_clipping_is_inert_on_policy_in_trl(loss_type):
    """On-policy, epsilon, epsilon_high and delta change nothing in TRL, and it logs no clipping.

    With stale log-probs the same settings bind, so the check has power. The reference agrees in all four cases.
    """
    logps, mask, adv, stale, _ = logps_batch()
    loose = R.GRPOLossConfig(loss_type=loss_type, epsilon=0.2, epsilon_high=0.28, max_completion_length=8)
    tight = dataclasses.replace(loose, epsilon=1e-3, epsilon_high=1e-3, delta=1.0)
    runs = {}
    for name, cfg in (("loose", loose), ("tight", tight)):
        for old in (None, stale):
            trl = probe.trl_loss_from_logps(logps, mask, adv, old_per_token_logps=old, **dataclasses.asdict(cfg),
                                            temperature=1.0)
            value, grad = reference_from_logps(logps, mask, adv, cfg, old_logps=old)
            close(value, trl.loss, f"{name} loss")
            close(grad, trl.grad, f"{name} gradient")
            runs[name, old is None] = trl
    assert torch.equal(runs["loose", True].grad, runs["tight", True].grad)
    assert torch.equal(runs["loose", True].loss, runs["tight", True].loss)
    assert runs["tight", True].metrics["train/clip_ratio/region_mean"] == [0.0]
    assert not torch.allclose(runs["loose", False].grad, runs["tight", False].grad)
    assert runs["tight", False].metrics["train/clip_ratio/region_mean"][0] > 0.0


# ------------------------------------------------------------------------------------------------- on the GPU
@pytest.mark.gpu
@pytest.mark.parametrize("regime", REGIMES)
@pytest.mark.parametrize("beta", (0.0, 0.04))
@pytest.mark.parametrize("loss_type", R.LOSS_TYPES)
def test_step_matches_trl_on_cuda(loss_type, beta, regime, monkeypatch):
    """TRL's Triton log-prob kernels (CUDA only); the loss arithmetic itself is covered on the CPU grid."""
    monkeypatch.setenv(probe.DEVICE_ENV, "cuda")
    compare_step(loss_type, beta, "group", "token", regime)


@pytest.mark.gpu
@pytest.mark.parametrize("level", R.IS_LEVELS)
def test_temperature_and_sequence_level_on_cuda(level, monkeypatch):
    monkeypatch.setenv(probe.DEVICE_ENV, "cuda")
    compare_step("grpo", 0.04, "batch", level, "off_policy", temperature=0.7)


@pytest.mark.gpu
def test_vllm_importance_weights_on_cuda(monkeypatch):
    """With vLLM, TRL's old log-probs (the weights' numerator) also come from the Triton kernel."""
    monkeypatch.setenv(probe.DEVICE_ENV, "cuda")
    check_vllm_weights("sequence_mask", None, 3.0)
