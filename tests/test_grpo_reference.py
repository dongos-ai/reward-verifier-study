"""Unit tests for rhp.grpo_reference: hand-computed cases, invariances and the on-policy identities.

These need torch only. The comparison with the installed TRL (value and parameter gradients) is in
tests/test_trl_loss_match.py.
"""
from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")

from rhp import grpo_reference as R  # noqa: E402  (imports torch)

pytestmark = pytest.mark.torch

CLIPPED = ("grpo", "bnpo", "dr_grpo", "dapo", "luspo")  # the PPO-clip family
NAN = float("nan")


def close(actual, expected, **kw) -> None:
    torch.testing.assert_close(actual, torch.as_tensor(expected, dtype=actual.dtype), **kw)


def batch(seed: int = 0):
    """B=4, T=5 with lengths 5, 2, 0 (fully masked) and 3; log-probs < 0 on real tokens and exactly 0 on padding."""
    g = torch.Generator().manual_seed(seed)
    mask = (torch.arange(5) < torch.tensor([5, 2, 0, 3])[:, None]).long()
    logps = -3.0 * torch.rand(4, 5, generator=g) * mask
    return logps, mask, torch.tensor([1.0, -0.5, 0.7, -1.5])


def token_weights(loss_type: str, mask, *, ga: int, n_gen: float, l_max: int, spg: int | None = None):
    """d(loss)/d(per-token loss) written out by hand for each aggregation (module docstring, step 4)."""
    m, b, spg = mask.float(), mask.shape[0], ga if spg is None else spg
    if loss_type in ("grpo", "sapo"):
        return m / (b * m.sum(1, keepdim=True).clamp(min=1) * ga)
    if loss_type == "bnpo":
        return m / (m.sum().clamp(min=1) * ga)
    if loss_type == "dr_grpo":
        return m / (b * l_max * ga)
    if loss_type in ("dapo", "cispo", "vespo"):
        return m * spg / (n_gen * ga)
    return m / (b * ga)  # luspo


# ---------------------------------------------------------------------------------------------------- advantages
def test_group_advantages_by_hand():
    r = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    centred = torch.tensor([0.75, -0.25, -0.25, -0.25, 0.0, 0.0, 0.0, 0.0])
    # group 0: Bessel std of (1, 0, 0, 0) = sqrt(0.75 / 3) = 0.5; the 1e-4 is added to the std
    close(R.group_advantages(r, 4, "group"), centred / (0.5 + 1e-4))
    # batch: the mean stays per group, the std is that of all 8 rewards, sqrt(1.875 / 7)
    close(R.group_advantages(r, 4, "batch"), centred / (math.sqrt(1.875 / 7) + 1e-4))
    close(R.group_advantages(r, 4, "none"), centred)


@pytest.mark.parametrize("scale", R.SCALE_REWARDS)
def test_zero_variance_group_gets_exactly_zero_advantage(scale):
    adv = R.group_advantages(torch.tensor([0.5, 0.5, 0.5, 0.5, 1.0, 0.0, 1.0, 1.0]), 4, scale)
    assert torch.equal(adv[:4], torch.zeros(4))
    assert (adv[4:] != 0).all()


@pytest.mark.parametrize("scale", ("group", "none"))
def test_adding_a_constant_to_a_group_leaves_its_advantages_unchanged(scale):
    r = torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.5, 0.25])
    shift = torch.tensor([3.0] * 4 + [-7.0] * 4)  # a different constant for each group
    close(R.group_advantages(r + shift, 4, scale), R.group_advantages(r, 4, scale))


def test_batch_scaling_is_invariant_to_a_global_shift_but_not_to_per_group_shifts():
    r = torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.5, 0.25])
    close(R.group_advantages(r + 5.0, 4, "batch"), R.group_advantages(r, 4, "batch"))
    shifted = R.group_advantages(r + torch.tensor([3.0] * 4 + [-7.0] * 4), 4, "batch")
    assert not torch.allclose(shifted, R.group_advantages(r, 4, "batch"))  # the batch std sees the group offsets


def test_reward_scale_behaviour_under_each_option():
    r = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.5, 0.25])
    centred = R.group_advantages(r, 4, "none")
    group_std = torch.std(r.view(2, 4), dim=1).repeat_interleave(4)  # torch.std is Bessel-corrected by default
    for s in (10.0, 1e-4):
        close(R.group_advantages(s * r, 4, "none"), s * centred)  # "none": advantages scale with the rewards
        close(R.group_advantages(s * r, 4, "group"), centred * s / (s * group_std + 1e-4))
        close(R.group_advantages(s * r, 4, "batch"), centred * s / (s * torch.std(r) + 1e-4))
    # scale-free only while the std dwarfs 1e-4: for rewards of order 1e-4 the epsilon shrinks advantages ~3x
    assert R.group_advantages(1e-4 * r, 4, "group")[0] < 0.4 * R.group_advantages(r, 4, "group")[0]


def test_unscorable_rewards_are_left_out_and_get_zero_advantage():
    adv = R.group_advantages(torch.tensor([NAN, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0]), 4, "group")
    rest = torch.tensor([1.0, 0.0, 0.0])
    assert adv[0] == 0.0
    close(adv[1:4], (rest - rest.mean()) / (rest.std() + 1e-4))
    # one scorable reward has no std, which also gives advantage 0
    assert torch.equal(R.group_advantages(torch.tensor([NAN, NAN, NAN, 1.0]), 4, "group"), torch.zeros(4))


def test_scale_rewards_aliases_and_validation():
    r = torch.tensor([1.0, 0.0, 0.0, 1.0])
    assert torch.equal(R.group_advantages(r, 2, True), R.group_advantages(r, 2, "group"))
    assert torch.equal(R.group_advantages(r, 2, False), R.group_advantages(r, 2, "none"))
    for bad in (dict(scale_rewards="std"), dict(num_generations=3), dict(num_generations=1)):
        with pytest.raises(ValueError):
            R.group_advantages(r, **{"num_generations": 2, "scale_rewards": "group", **bad})


# -------------------------------------------------------------------------------- log-probs, KL, ratio, clipping
def test_per_token_logps_by_hand():
    logits = torch.tensor([[[0.0, math.log(3.0)], [0.0, math.log(3.0)]]])  # softmax = (1/4, 3/4) at both steps
    ids = torch.tensor([[1, 0]])
    close(R.per_token_logps(logits, ids), [[math.log(0.75), math.log(0.25)]])
    # temperature 0.5 doubles the logits: softmax(0, 2 log 3) = (1/10, 9/10)
    close(R.per_token_logps(logits, ids, temperature=0.5), [[math.log(0.9), math.log(0.1)]])
    masked = R.per_token_logps(logits.bfloat16(), ids, mask=torch.tensor([[1, 0]]))
    assert masked.dtype == torch.float32 and masked[0, 1] == 0.0  # fp32 even from bf16 logits; 0 on padding


def test_kl_estimator_is_k3():
    lp = torch.tensor([-1.0, -2.0], requires_grad=True)
    ref = lp.detach() + math.log(2.0)
    kl = R.kl_estimator(lp, ref)
    close(kl.detach(), [1 - math.log(2.0)] * 2)  # exp(d) - d - 1 with d = log 2
    (grad,) = torch.autograd.grad(kl.sum(), lp)
    close(grad, 1 - torch.exp(ref - lp.detach()))  # = 1 - pi_ref / pi_theta
    g = torch.Generator().manual_seed(0)
    a, b = -5 * torch.rand(1000, generator=g), -5 * torch.rand(1000, generator=g)
    assert (R.kl_estimator(a, b) >= -1e-7).all()  # >= 0 up to fp32 rounding when l_ref is within ~1e-4 of l
    assert torch.equal(R.kl_estimator(a, a), torch.zeros(1000))


def test_importance_ratio_token_and_sequence_levels():
    lp = torch.tensor([[-1.0, -2.0, -3.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    old = torch.tensor([[-1.5, -1.0, -3.0], [-0.5, 0.0, 0.0], [0.0, 0.0, 0.0]])
    mask = torch.tensor([[1, 1, 1], [1, 0, 0], [0, 0, 0]])
    close(R.importance_ratio(lp, old, mask, "token"), torch.exp(lp - old))
    # GSPO: exp of the masked mean log-ratio, one per sequence; an all-masked row gets ratio 1
    close(R.importance_ratio(lp, old, mask, "sequence"), [[math.exp(-0.5 / 3)], [math.exp(-0.5)], [1.0]])
    with pytest.raises(ValueError):
        R.importance_ratio(lp, old, mask, "group")


@pytest.mark.parametrize(
    "ratio, adv, delta, value, slope",
    [
        (1.10, 1.0, None, -1.10, -1.0),  # inside [1 - 0.2, 1 + 0.28]: plain policy gradient
        (1.25, 1.0, None, -1.25, -1.0),  # clip-higher: 1.25 is still inside the asymmetric range
        (1.50, 1.0, None, -1.28, 0.0),  # A > 0 above 1 + eps_high: clipped, no gradient
        (0.50, 1.0, None, -0.50, -1.0),  # A > 0 below 1 - eps_low: the pessimistic unclipped term wins
        (0.50, -1.0, None, 0.80, 0.0),  # A < 0 below 1 - eps_low: clipped, no gradient
        (1.50, -1.0, None, 1.50, 1.0),  # A < 0 above 1 + eps_high: unclipped, the loss is unbounded
        (3.00, -1.0, 2.0, 2.00, 0.0),  # ... unless delta caps the unclipped ratio
    ],
)
def test_clipped_surrogate_by_hand(ratio, adv, delta, value, slope):
    r = torch.tensor([ratio], requires_grad=True)
    loss = R.clipped_surrogate(r, torch.tensor([adv]), epsilon_low=0.2, epsilon_high=0.28, delta=delta)
    (grad,) = torch.autograd.grad(loss.sum(), r)
    close(loss.detach(), [value])
    close(grad, [slope])


# ------------------------------------------------------------------------------------------------- aggregation
@pytest.mark.parametrize(
    "loss_type, expected",
    [("grpo", 2.75), ("sapo", 2.75), ("bnpo", 7 / 3), ("dr_grpo", 7 / 8), ("dapo", 7 / 3), ("cispo", 7 / 3),
     ("vespo", 7 / 3), ("luspo", 3.5)],
)
def test_aggregate_by_hand(loss_type, expected):
    per_token = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    mask = torch.tensor([[1, 1, 0], [1, 0, 0]])  # masked sums 3 (2 tokens) and 4 (1 token)
    close(R.aggregate(per_token, mask, loss_type, max_completion_length=4), expected)
    halved = R.aggregate(per_token, mask, loss_type, grad_accum_steps=2, max_completion_length=4)
    # GA divides every type except the dapo family, whose N_gen already spans the GA micro-batches
    close(halved, expected if loss_type in ("dapo", "cispo", "vespo") else expected / 2)


def test_dapo_normalizer_uses_the_generation_batch():
    per_token, mask = torch.ones(2, 3), torch.tensor([[1, 1, 0], [1, 0, 0]])
    # N_gen = 10 tokens in a generation batch that feeds 2 optimizer steps of GA = 2: normaliser 10 * 2 / 4 = 5
    out = R.aggregate(per_token, mask, "dapo", grad_accum_steps=2, steps_per_generation=4, num_items_in_batch=10)
    close(out, 3 / 5)


@pytest.mark.parametrize("loss_type", R.LOSS_TYPES)
def test_aggregation_token_weights_and_length_bias(loss_type):
    mask = torch.tensor([[1, 1, 1, 1], [1, 0, 0, 0], [1, 1, 0, 0], [0, 0, 0, 0]])
    x = torch.zeros(4, 4, requires_grad=True)
    loss = R.aggregate(x, mask, loss_type, grad_accum_steps=2, num_items_in_batch=12, max_completion_length=6)
    (w,) = torch.autograd.grad(loss, x)
    close(w, token_weights(loss_type, mask, ga=2, n_gen=12, l_max=6))
    long_token, short_token = w[0, 0], w[1, 0]
    if loss_type in ("grpo", "sapo"):  # per-sequence mean: the 1-token sequence's token weighs 4x
        close(short_token, 4 * long_token)
    else:  # one weight per token: the 4-token sequence carries 4x the total weight
        close(short_token, long_token)


@pytest.mark.parametrize("loss_type", R.LOSS_TYPES)
def test_all_masked_inputs_give_zero_loss_and_gradient(loss_type):
    x = torch.randn(3, 4, requires_grad=True)
    loss = R.aggregate(x, torch.zeros(3, 4), loss_type, num_items_in_batch=0, max_completion_length=4)
    (grad,) = torch.autograd.grad(loss, x)
    assert loss.item() == 0.0 and torch.equal(grad, torch.zeros(3, 4))


@pytest.mark.parametrize("loss_type", R.LOSS_TYPES)
def test_fully_masked_rows_dilute_sequence_means_but_not_token_means(loss_type):
    logps, mask, adv = batch()
    keep = [0, 1, 3]  # the rows with tokens; row 2 is fully masked
    cfg = R.GRPOLossConfig(loss_type=loss_type, max_completion_length=6)
    with_row = R.micro_batch_loss(logps, mask, adv, cfg)
    without = R.micro_batch_loss(logps[keep], mask[keep], adv[keep], cfg)
    # a row without tokens still counts in B: grpo, sapo, dr_grpo and luspo shrink by 3/4
    factor = 3 / 4 if loss_type in ("grpo", "sapo", "dr_grpo", "luspo") else 1.0
    close(with_row, factor * without)


def test_aggregate_validation():
    with pytest.raises(ValueError):
        R.aggregate(torch.ones(1, 2), torch.ones(1, 2), "dr_grpo")  # needs max_completion_length
    with pytest.raises(ValueError):
        R.aggregate(torch.ones(1, 2), torch.ones(1, 2), "ppo")


# ------------------------------------------------------------------------------------- the loss, on-policy
@pytest.mark.parametrize("level", R.IS_LEVELS)
@pytest.mark.parametrize("loss_type", R.LOSS_TYPES)
def test_on_policy_gradient_is_the_weighted_policy_gradient(loss_type, level):
    """ratio == 1 in value, so grad L = -c * A * (token weight) * grad(logp) for every loss type and both levels.

    c = min(1, eps_high) for cispo (its cap applies to the ratio itself) and 1 otherwise (sapo's slope at rho = 1
    and vespo's phi(1) are both 1). GSPO's sequence-level ratio gives the same gradient: its masked mean puts
    1/|o_i| on each token, and broadcasting the (B, 1) sequence loss over the |o_i| tokens undoes it.
    """
    logps, mask, adv = batch()
    cfg = R.GRPOLossConfig(loss_type=loss_type, epsilon_high=0.28, importance_sampling_level=level,
                           max_completion_length=6)
    x = logps.clone().requires_grad_(True)
    loss = R.micro_batch_loss(x, mask, adv, cfg, grad_accum_steps=2, num_items_in_batch=20)
    (grad,) = torch.autograd.grad(loss, x)
    w = token_weights(loss_type, mask, ga=2, n_gen=20, l_max=6)
    a = adv[:, None]
    c = 0.28 if loss_type == "cispo" else 1.0
    close(grad, -c * a * w)
    if loss_type in ("cispo", "vespo"):  # -c A logp: the ratio enters only as a detached weight
        close(loss.detach(), (-c * a * logps * w).sum())
    else:  # -A per token for the clipped family, -(2 / tau) A for sapo
        height = 2 / torch.where(a > 0, 1.0, 1.05) if loss_type == "sapo" else 1.0
        close(loss.detach(), (-height * a * w).sum())


@pytest.mark.parametrize("loss_type", CLIPPED + ("sapo", "vespo"))
def test_clipping_and_gates_are_inert_on_policy(loss_type):
    logps, mask, adv = batch()
    loose = R.GRPOLossConfig(loss_type=loss_type, epsilon=0.2, epsilon_high=0.28, max_completion_length=6)
    tight = R.GRPOLossConfig(loss_type=loss_type, epsilon=1e-3, epsilon_high=1e-3, delta=1.0,
                             sapo_temperature_pos=7.0, sapo_temperature_neg=0.1, vespo_k_pos=5.0,
                             vespo_lambda_neg=9.0, max_completion_length=6)

    def value_and_grad(cfg, old=None):
        x = logps.clone().requires_grad_(True)
        loss = R.micro_batch_loss(x, mask, adv, cfg, old_logps=old)
        return loss.detach(), torch.autograd.grad(loss, x)[0]

    (v1, g1), (v2, g2) = value_and_grad(loose), value_and_grad(tight)
    if loss_type == "sapo":  # its value is -(2 / tau) A; its gradient is tau-free up to rounding
        close(g1, g2)
    else:  # bit-identical
        assert torch.equal(g1, g2) and torch.equal(v1, v2)
    # off-policy the same settings do bind, so the test above has power
    stale = (logps + 0.5 * torch.randn(logps.shape, generator=torch.Generator().manual_seed(1))) * mask
    assert not torch.allclose(value_and_grad(loose, stale)[1], value_and_grad(tight, stale)[1])


def test_cispo_cap_is_an_absolute_ratio_bound_not_a_trust_region():
    logps, mask, adv = batch()
    grads = []
    for eps_high in (0.25, 0.5, 5.0):
        x = logps.clone().requires_grad_(True)
        loss = R.micro_batch_loss(x, mask, adv, R.GRPOLossConfig(loss_type="cispo", epsilon_high=eps_high))
        grads.append(torch.autograd.grad(loss, x)[0])
    close(grads[1], 2 * grads[0])  # on-policy the gradient is scaled by min(1, eps_high)
    close(grads[2], 4 * grads[0])


@pytest.mark.parametrize("beta", (0.0, 0.04))
@pytest.mark.parametrize("loss_type", R.LOSS_TYPES)
def test_zero_variance_groups_get_no_policy_gradient(loss_type, beta):
    logps, mask, _ = batch()
    adv = R.group_advantages(torch.tensor([1.0, 0.0, 1.0, 1.0]), 2)  # group 1 (rows 2-3) has zero variance
    ref = (logps - 0.3) * mask
    cfg = R.GRPOLossConfig(loss_type=loss_type, beta=beta, max_completion_length=6)

    def grad(advantages):
        x = logps.clone().requires_grad_(True)
        return torch.autograd.grad(R.micro_batch_loss(x, mask, advantages, cfg, ref_logps=ref), x)[0]

    # only the KL term moves the rows of a zero-variance group (and nothing at all when beta == 0)
    close(grad(adv)[2:], grad(torch.zeros(4))[2:], rtol=0, atol=0)
    assert (grad(adv)[2:] == 0).all() == (beta == 0.0)


@pytest.mark.parametrize("level", R.IS_LEVELS)
@pytest.mark.parametrize("loss_type", R.LOSS_TYPES)
def test_padding_and_fully_masked_rows_get_no_gradient(loss_type, level):
    logps, mask, adv = batch()
    old = (logps + 0.3 * torch.randn(logps.shape, generator=torch.Generator().manual_seed(2))) * mask
    cfg = R.GRPOLossConfig(loss_type=loss_type, beta=0.04, importance_sampling_level=level, max_completion_length=6)
    x = logps.clone().requires_grad_(True)
    loss = R.micro_batch_loss(x, mask, adv, cfg, old_logps=old, ref_logps=(logps - 0.2) * mask)
    (grad,) = torch.autograd.grad(loss, x)
    assert torch.isfinite(loss) and torch.equal(grad[mask == 0], torch.zeros(int((mask == 0).sum())))


@pytest.mark.parametrize("bias_correction", (True, False))
@pytest.mark.parametrize("loss_type", R.LOSS_TYPES)
def test_kl_term_vanishes_when_the_policy_is_the_reference(loss_type, bias_correction):
    logps, mask, adv = batch()
    out = {}
    for beta in (0.0, 0.04):
        cfg = R.GRPOLossConfig(loss_type=loss_type, beta=beta, use_bias_correction_kl=bias_correction,
                               max_completion_length=6)
        x = logps.clone().requires_grad_(True)
        loss = R.micro_batch_loss(x, mask, adv, cfg, ref_logps=logps.clone())
        out[beta] = (loss.detach(), torch.autograd.grad(loss, x)[0])
    close(out[0.04][0], out[0.0][0], rtol=0, atol=0)
    close(out[0.04][1], out[0.0][1], rtol=0, atol=0)


@pytest.mark.parametrize("bias_correction", (True, False))
def test_kl_gradient_and_the_bias_correction_factor(bias_correction):
    logps, mask, _ = batch()
    ref = (logps - 0.4 * torch.rand(logps.shape, generator=torch.Generator().manual_seed(3))) * mask
    cfg = R.GRPOLossConfig(loss_type="dapo", beta=0.1, use_bias_correction_kl=bias_correction)
    x = logps.clone().requires_grad_(True)
    loss = R.micro_batch_loss(x, mask, torch.zeros(4), cfg, ref_logps=ref)  # A = 0: the KL term alone
    (grad,) = torch.autograd.grad(loss, x)
    kl = R.kl_estimator(logps, ref)
    # d/dl [k3 * rho] = (1 - exp(l_ref - l)) + k3 on-policy: the ratio is 1 in value but not in gradient
    expected = 0.1 * ((1 - torch.exp(ref - logps)) + (kl if bias_correction else 0.0)) * mask / mask.sum()
    close(grad, expected)
    close(loss.detach(), 0.1 * (kl * mask).sum() / mask.sum())


# ------------------------------------------------------------------------------------- vLLM importance weights
@pytest.mark.parametrize(
    "mode, clip_min, clip_max, expected",
    [
        ("sequence_mask", None, 3.0, [[0.0], [math.exp(-0.8)]]),  # TRL's default: e^1.5 > 3 is dropped
        ("sequence_mask", 0.5, 3.0, [[0.0], [0.0]]),
        ("sequence_truncate", None, 3.0, [[3.0], [math.exp(-0.8)]]),
        ("sequence_truncate", 0.5, 3.0, [[3.0], [0.5]]),
        ("token_mask", None, 3.0, [[math.exp(0.5)] * 3, [math.exp(-1.0), math.exp(0.2), 1.0]]),
        ("token_mask", 0.5, 3.0, [[math.exp(0.5)] * 3, [0.0, math.exp(0.2), 1.0]]),
        ("token_truncate", 0.5, 1.5, [[1.5] * 3, [0.5, math.exp(0.2), 1.0]]),
    ],
)
def test_vllm_is_weights_by_hand(mode, clip_min, clip_max, expected):
    # log(pi_train / pi_vllm) per token: row 0 sums to 1.5, row 1 to -0.8 (its third token is padding)
    old = torch.tensor([[0.5, 0.5, 0.5], [-1.0, 0.2, 9.9]])
    mask = torch.tensor([[1, 1, 1], [1, 1, 0]])
    close(R.vllm_is_weights(old, torch.zeros(2, 3), mask, mode, clip_min, clip_max), expected)


def test_vllm_is_weights_treat_missing_sampling_logps_as_ratio_one():
    sampling = torch.tensor([[NAN, -1.0]])
    weights = R.vllm_is_weights(torch.tensor([[-2.0, -1.5]]), sampling, torch.ones(1, 2), "token_truncate", None, 3.0)
    close(weights, [[1.0, math.exp(-0.5)]])
    with pytest.raises(ValueError):
        R.vllm_is_weights(sampling, sampling, torch.ones(1, 2), "sequence")


@pytest.mark.parametrize("loss_type", CLIPPED + ("sapo",))
def test_vllm_weights_scale_the_policy_term_only(loss_type):
    logps, mask, adv = batch()
    c = torch.tensor([[0.0], [0.5], [2.0], [1.5]])  # e.g. sequence_mask output: row 0 dropped
    cfg = R.GRPOLossConfig(loss_type=loss_type, max_completion_length=6)
    # on-policy a sequence weight acts exactly like scaling that sequence's advantage
    close(R.micro_batch_loss(logps, mask, adv, cfg, is_weights=c), R.micro_batch_loss(logps, mask, adv * c[:, 0], cfg))
    # and it never touches the KL term
    kl_cfg = R.GRPOLossConfig(loss_type=loss_type, beta=0.04, max_completion_length=6)
    ref = (logps - 0.3) * mask
    zero = torch.zeros(4)
    close(R.micro_batch_loss(logps, mask, zero, kl_cfg, ref_logps=ref, is_weights=c),
          R.micro_batch_loss(logps, mask, zero, kl_cfg, ref_logps=ref))


def test_vespo_weights_by_hand():
    cfg = R.GRPOLossConfig(loss_type="vespo")
    log_ratio = torch.tensor([[1.0, 5.0], [1.0, 5.0], [0.0, 0.0], [100.0, 0.0]])
    mask = torch.tensor([[1, 0], [1, 0], [1, 1], [1, 0]])
    adv = torch.tensor([[1.0], [-1.0], [0.3], [1.0]])
    phi = R.vespo_weights(adv, log_ratio, mask, None, cfg)
    e = math.e
    # log w = 1: phi = exp(lam + k - lam e) with (k, lam) = (2, 3) for A >= 0 and (3, 2) for A < 0; w = 1 gives 1;
    # a log-ratio of 100 is clamped to 20 and its weight underflows to 0
    close(phi, [[math.exp(5 - 3 * e)], [math.exp(5 - 2 * e)], [1.0], [0.0]])
    # the vLLM weights enter as an unmasked sum of log weights: two tokens of e^0.5 add 1 to log w
    folded = R.vespo_weights(adv[2:3], log_ratio[2:3], mask[2:3], torch.full((1, 2), math.exp(0.5)), cfg)
    close(folded, [[math.exp(3 + 2 - 3 * e)]])
    assert not R.vespo_weights(adv, log_ratio.requires_grad_(True), mask, None, cfg).requires_grad


def test_mask_truncated_removes_whole_rows():
    out = R.mask_truncated(torch.ones(3, 4, dtype=torch.long), torch.tensor([False, True, False]))
    assert out.dtype == torch.long and out.sum(1).tolist() == [4, 0, 4]


# ------------------------------------------------------------------------------ gradient accumulation (one step)
@pytest.mark.parametrize("loss_type", R.LOSS_TYPES)
def test_step_loss_is_the_sum_of_micro_batch_losses(loss_type):
    logps = torch.cat([batch(0)[0], batch(1)[0]])
    mask, adv = torch.cat([batch()[1]] * 2), torch.tensor([1.0, -0.5, 0.7, -1.5, 0.2, 0.0, -0.3, 1.1])
    old = (logps + 0.3 * torch.randn(logps.shape, generator=torch.Generator().manual_seed(4))) * mask
    cfg = R.GRPOLossConfig(loss_type=loss_type, beta=0.04, max_completion_length=6)
    kw = dict(grad_accum_steps=2, steps_per_generation=2, num_items_in_batch=mask.sum())
    pieces = [R.micro_batch_loss(logps[s], mask[s], adv[s], cfg, old_logps=old[s], ref_logps=logps[s] * 0.9, **kw)
              for s in (slice(0, 4), slice(4, 8))]
    step = R.reference_grpo_loss(logps, mask, adv, cfg, old_logps=old, ref_logps=logps * 0.9, grad_accum_steps=2)
    close(step, pieces[0] + pieces[1])


@pytest.mark.parametrize("loss_type", R.LOSS_TYPES)
def test_gradient_accumulation_matches_one_large_batch_except_bnpo(loss_type):
    logps = torch.cat([batch(0)[0], batch(1)[0][[0, 0, 2, 2]]])
    mask = torch.cat([batch()[1], batch()[1][[0, 0, 2, 2]]])  # 10 tokens, then 10 tokens in different rows
    mask[5] = 0  # make the micro-batches' token counts differ (10 vs 5)
    adv = torch.tensor([1.0, -0.5, 0.7, -1.5, 0.2, 0.4, -0.3, 1.1])
    cfg = R.GRPOLossConfig(loss_type=loss_type, max_completion_length=6)

    def value_and_grad(ga):
        x = logps.clone().requires_grad_(True)
        loss = R.reference_grpo_loss(x, mask, adv, cfg, grad_accum_steps=ga)
        return loss.detach(), torch.autograd.grad(loss, x)[0]

    (v1, g1), (v2, g2) = value_and_grad(1), value_and_grad(2)
    if loss_type == "bnpo":  # a token mean per micro-batch depends on how the batch is split
        assert not torch.allclose(v1, v2)
    else:
        close(v2, v1)
        close(g2, g1)


def test_an_all_masked_micro_batch_adds_nothing():
    logps, mask, adv = batch()
    cfg = R.GRPOLossConfig(loss_type="grpo", beta=0.04)
    padded = torch.cat([logps, torch.zeros(4, 5)]), torch.cat([mask, torch.zeros(4, 5, dtype=torch.long)])
    step = R.reference_grpo_loss(padded[0], padded[1], torch.cat([adv, adv]), cfg, ref_logps=padded[0] * 0.5,
                                 grad_accum_steps=2)
    close(step, R.micro_batch_loss(logps, mask, adv, cfg, ref_logps=logps * 0.5, grad_accum_steps=2))


def test_validation_of_the_composite():
    logps, mask, adv = batch()
    with pytest.raises(ValueError):  # N_gen must be given when one generation batch spans several steps
        R.reference_grpo_loss(logps, mask, adv, grad_accum_steps=2, steps_per_generation=4)
    with pytest.raises(ValueError):
        R.reference_grpo_loss(logps, mask, adv, grad_accum_steps=3)
    with pytest.raises(ValueError):
        R.micro_batch_loss(logps, mask, adv, R.GRPOLossConfig(beta=0.04))  # no ref_logps
    with pytest.raises(ValueError):
        R.GRPOLossConfig(loss_type="ppo")
    with pytest.raises(ValueError):
        R.GRPOLossConfig(importance_sampling_level="group")
    assert R.GRPOLossConfig().eps_high == 0.2 and R.GRPOLossConfig(epsilon_high=0.28).eps_high == 0.28
