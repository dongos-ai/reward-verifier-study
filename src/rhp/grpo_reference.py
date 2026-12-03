"""Reference GRPO loss: what TRL 1.16.0's ``GRPOTrainer`` optimises, in plain PyTorch (no TRL import).

Read it next to ``trl/trainer/grpo_trainer.py`` (cited as ``:N``); ``tests/test_trl_loss_match.py`` proves it equal
to the installed TRL, value and parameter gradients. Notation: a generation batch holds G completions o_i per
prompt; r_i is the reward, m_it the loss mask (1 on generated tokens, EOS included), |o_i| = sum_t m_it,
l_it = log pi_theta(o_it | q, o_i<t) at the sampling temperature, l_old the log-probs of the sampling policy and
l_ref those of the reference policy (with LoRA: the base model, adapters disabled).

1. Advantages (:2761-2810), groups = G consecutive rows:   A_i = (r_i - mean_g(r)) / (std + 1e-4)
   std = std of the group (scale_rewards="group", default) or of the whole generation batch ("batch"); "none" skips
   the division (Dr. GRPO). Bessel (n - 1) std; the 1e-4 is added outside the square root. NaN (unscorable)
   rewards are left out of mean and std and get A = 0. A zero-variance group gets A = 0 exactly.
2. Ratio (:3083-3095): rho_it = exp(l_it - l_old_it) ("token" level), or one ratio per sequence,
   rho_i = exp(sum_t m_it (l_it - l_old_it) / |o_i|) ("sequence", GSPO).
3. Per-token loss L_it (:3109-3150), sg = stop-gradient:
     grpo bnpo dr_grpo dapo luspo  -min(rho' A, clip(rho, 1 - eps_low, 1 + eps_high) A),  rho' = min(rho, delta)
     cispo                         -sg(min(rho, eps_high)) A l          (eps_high is an absolute cap on the ratio)
     sapo                          -(4 / tau) sigmoid(tau (rho - 1)) A    tau = tau_pos if A > 0 else tau_neg
     vespo                         -sg(phi_i) A l    phi = exp(lam + k log w - lam w), w = clipped prod_t rho_it
   then L *= c (the vLLM importance weight of ``vllm_is_weights``; vespo folds log c into w instead) and
   L += beta * k3 * (rho if use_bias_correction_kl else 1), k3 = exp(l_ref - l) - (l_ref - l) - 1 >= 0. The KL
   factor rho is differentiable: 1 in value on-policy, yet it adds beta * k3 * grad(l) to the gradient.
4. Aggregation of one micro-batch of B rows (:3152-3184); GA micro-batches per optimizer step, spg =
   steps_per_generation, N_gen = mask-1 tokens of the whole generation batch:
     grpo, sapo           (1/B) sum_i (1/|o_i|) sum_t m L / GA
     bnpo                 sum m L / sum m / GA
     dr_grpo              sum m L / (B * max_completion_length) / GA
     dapo, cispo, vespo   sum m L / (N_gen * GA / spg)
     luspo                (1/B) sum_i sum_t m L / GA
   TRL divides by GA itself (transformers and accelerate do not divide again) and the optimizer step uses the sum
   of the GA micro-batch losses and gradients (``reference_grpo_loss``).

On-policy (our runs: num_iterations = 1, steps_per_generation == GA) rho == 1 in value, so clipping, delta and the
sapo/vespo gates never bind (cispo's cap still scales the gradient by min(1, eps_high)), and the gradient is the
token-level policy gradient -sum w_it A_i grad(l_it) with the loss type's token weights w_it. Not modelled (off in
our config): entropy bonus, top-entropy and off-policy sequence masks, tool masks, MoE aux loss,
normalize_then_sum, several processes (TRL divides N_gen by the process count, and DDP averages the gradients).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

LOSS_TYPES = ("grpo", "dr_grpo", "dapo", "bnpo", "cispo", "sapo", "luspo", "vespo")
SCALE_REWARDS = ("group", "batch", "none")
IS_LEVELS = ("token", "sequence")
VLLM_IS_MODES = ("sequence_mask", "sequence_truncate", "token_mask", "token_truncate")
STD_EPS = 1e-4  # added to the std, outside the square root (:2787)


@dataclass(frozen=True)
class GRPOLossConfig:
    """The GRPOConfig fields the loss reads, under GRPOConfig's names and with TRL 1.16.0's defaults."""

    loss_type: str = "dapo"
    beta: float = 0.0
    epsilon: float = 0.2  # eps_low
    epsilon_high: float | None = None  # None -> epsilon (symmetric); DAPO's clip-higher uses 0.28
    delta: float | None = None  # two-sided clipping (INTELLECT-2): caps the unclipped ratio
    importance_sampling_level: str = "token"
    use_bias_correction_kl: bool = True
    max_completion_length: int = 512  # the dr_grpo constant
    sapo_temperature_pos: float = 1.0
    sapo_temperature_neg: float = 1.05
    vespo_k_pos: float = 2.0
    vespo_lambda_pos: float = 3.0
    vespo_k_neg: float = 3.0
    vespo_lambda_neg: float = 2.0

    def __post_init__(self) -> None:
        if self.loss_type not in LOSS_TYPES:
            raise ValueError(f"loss_type {self.loss_type!r} is not one of TRL 1.16.0's {LOSS_TYPES}")
        if self.importance_sampling_level not in IS_LEVELS:
            raise ValueError(f"importance_sampling_level {self.importance_sampling_level!r} not in {IS_LEVELS}")

    @property
    def eps_high(self) -> float:
        """epsilon_high as TRL resolves it: epsilon when None (grpo_trainer.py:946)."""
        return self.epsilon if self.epsilon_high is None else self.epsilon_high


def _nanstd(x: Tensor) -> Tensor:
    """Row-wise NaN-ignoring std, mean squared deviation * n/(n-1) as TRL's nanstd (utils.py:1021); NaN if n < 2."""
    n = (~x.isnan()).sum(dim=1)
    var = ((x - x.nanmean(dim=1, keepdim=True)) ** 2).nanmean(dim=1) * n / (n - 1)
    return torch.where(n > 1, var, torch.nan).sqrt()


def group_advantages(rewards: Tensor, num_generations: int, scale_rewards: str | bool = "group") -> Tensor:
    """Advantages (N,) of a generation batch of N rewards in groups of ``num_generations`` consecutive rows (step 1)."""
    scale = {True: "group", False: "none"}.get(scale_rewards, scale_rewards)  # GRPOConfig's bool aliases
    if scale not in SCALE_REWARDS:
        raise ValueError(f"scale_rewards {scale_rewards!r} not in {SCALE_REWARDS}")
    if rewards.dim() != 1 or num_generations < 2 or rewards.numel() % num_generations:
        raise ValueError(f"need a 1-d batch of whole groups of >= 2, got {tuple(rewards.shape)} / {num_generations}")
    r = rewards.float()
    grouped = r.view(-1, num_generations)
    advantages = r - grouped.nanmean(dim=1).repeat_interleave(num_generations)  # the mean is always per group
    if scale == "group":
        advantages = advantages / (_nanstd(grouped).repeat_interleave(num_generations) + STD_EPS)
    elif scale == "batch":  # PPO-Lite: only the std is global
        advantages = advantages / (_nanstd(r.view(1, -1)) + STD_EPS)
    return advantages.nan_to_num(nan=0.0)


def per_token_logps(logits: Tensor, ids: Tensor, mask: Tensor | None = None, temperature: float = 1.0) -> Tensor:
    """l_t = log_softmax(z_t / T)[ids_t] in fp32, 0 where ``mask`` is 0, as TRL's fused LM head (utils.py:1548).

    ``logits[:, t]`` are the (B, T, V) logits that predict ``ids[:, t]``. Only the sampling temperature is modelled.
    """
    logps = torch.log_softmax(logits.float() / temperature, dim=-1).gather(-1, ids.unsqueeze(-1)).squeeze(-1)
    return logps if mask is None else logps.masked_fill(mask == 0, 0.0)


def kl_estimator(logps: Tensor, ref_logps: Tensor) -> Tensor:
    """Schulman's k3 estimate of KL(pi_theta || pi_ref) per token, exp(d) - d - 1 with d = l_ref - l (:3100).

    Non-negative, 0 iff l == l_ref; its gradient in l is 1 - exp(d), zero when the policies agree.
    """
    d = ref_logps - logps
    return torch.exp(d) - d - 1


def importance_ratio(logps: Tensor, old_logps: Tensor, mask: Tensor, level: str = "token") -> Tensor:
    """rho = pi_theta / pi_old per token (B, T), or GSPO's per-sequence geometric mean (B, 1) (:3083-3095).

    On-policy both levels give the same gradient: the mean puts 1/|o_i| on each token and the (B, 1) loss is then
    broadcast over the |o_i| tokens.
    """
    log_ratio = logps - old_logps
    if level == "sequence":
        m = mask.to(logps.dtype)
        log_ratio = ((log_ratio * m).sum(-1) / m.sum(-1).clamp(min=1.0)).unsqueeze(-1)
    elif level != "token":
        raise ValueError(f"importance_sampling_level {level!r} not in {IS_LEVELS}")
    return torch.exp(log_ratio)


def clipped_surrogate(ratio: Tensor, advantages: Tensor, epsilon_low: float = 0.2, epsilon_high: float = 0.2,
                      delta: float | None = None) -> Tensor:
    """PPO's pessimistic clipped objective, negated: -min(rho' A, clip(rho, 1 - eps_low, 1 + eps_high) A) (:3113).

    Clip-higher (DAPO, eps_high > eps_low) lets unlikely tokens with A > 0 grow further before the gradient is cut;
    ``delta`` caps the unclipped ratio, bounding the loss for A < 0. (B, 1) advantages broadcast over the tokens.
    """
    clipped = ratio.clamp(1 - epsilon_low, 1 + epsilon_high)
    unclipped = ratio if delta is None else ratio.clamp(max=delta)
    return -torch.min(unclipped * advantages, clipped * advantages)


@torch.no_grad()
def vespo_weights(advantages: Tensor, log_ratio: Tensor, mask: Tensor, is_weights: Tensor | None,
                  cfg: GRPOLossConfig) -> Tensor:
    """VESPO's per-sequence gamma weight phi(w) = exp(lam + k log w - lam w), phi(1) = 1, a constant (:2972-3018).

    log w is the masked *sum* of token log-ratios (each clamped to +-20) plus the unmasked sum of the clamped log vLLM
    weights (padding has weight 1), clamped to [log 1e-8, 20]; (k, lam) depend on the sign of A.
    """
    floor = math.log(1e-8)
    log_w = (log_ratio.clamp(-20.0, 20.0) * mask).sum(-1, keepdim=True)
    if is_weights is not None:
        log_w = log_w + is_weights.log().clamp(floor, 20.0).sum(-1, keepdim=True)
    log_w = log_w.clamp(floor, 20.0)
    nonneg = advantages >= 0
    k = torch.where(nonneg, cfg.vespo_k_pos, cfg.vespo_k_neg)
    lam = torch.where(nonneg, cfg.vespo_lambda_pos, cfg.vespo_lambda_neg).clamp(min=1e-4)
    return torch.exp(lam + k * log_w - lam * log_w.exp()).nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)


def vllm_is_weights(old_logps: Tensor, sampling_logps: Tensor, mask: Tensor, mode: str = "sequence_mask",
                    clip_min: float | None = None, clip_max: float | None = 3.0) -> Tensor:
    """Importance weights pi_train / pi_vllm that correct for sampling with vLLM (:2659-2707); TRL's defaults.

    From the trainer's pre-update log-probs ``old_logps`` and vLLM's ``sampling_logps`` (NaN = not returned: ratio 1).
    Sequence modes multiply the token ratios (a sum of log-ratios, not GSPO's mean) into one weight per row, (B, 1);
    token modes keep (B, T). ``*_truncate`` clamps to [clip_min, clip_max], ``*_mask`` zeroes weights outside them
    (None = unbounded). The default drops sequences whose ratio exceeds 3 and weights all others by their ratio.
    """
    if mode not in VLLM_IS_MODES:
        raise ValueError(f"vllm_importance_sampling_mode {mode!r} not in {VLLM_IS_MODES}")
    log_w = torch.nan_to_num((old_logps - sampling_logps) * mask, nan=0.0)
    if mode.startswith("sequence"):
        log_w = log_w.sum(-1, keepdim=True)
    weights = torch.exp(log_w)
    if mode.endswith("truncate"):
        return weights.clamp(min=clip_min, max=clip_max)
    low = -math.inf if clip_min is None else clip_min
    high = math.inf if clip_max is None else clip_max
    return weights.masked_fill((weights < low) | (weights > high), 0.0)


def mask_truncated(completion_mask: Tensor, truncated: Tensor) -> Tensor:
    """mask_truncated_completions=True (:2488-2498): a completion without EOS leaves the loss and N_gen.

    Its reward still counts in its group's mean and std, and it keeps its advantage.
    """
    return completion_mask * (~truncated.bool()).unsqueeze(1).to(completion_mask.dtype)


def aggregate(per_token_loss: Tensor, mask: Tensor, loss_type: str, *, grad_accum_steps: int = 1,
              steps_per_generation: int | None = None, num_items_in_batch: float | Tensor | None = None,
              max_completion_length: int | None = None) -> Tensor:
    """One micro-batch's share of the optimizer-step loss (step 4); ``per_token_loss`` is (B, T) or (B, 1).

    ``num_items_in_batch`` (dapo, cispo, vespo) is N_gen; its default, this micro-batch's token count, is right only
    when the micro-batch is the whole generation batch. ``steps_per_generation`` defaults to GA.
    """
    m = mask.to(per_token_loss.dtype)
    masked = per_token_loss * m  # masking first broadcasts a (B, 1) sequence-level loss over its tokens
    ga = grad_accum_steps
    if loss_type in ("grpo", "sapo"):
        # GRPO paper: token mean per sequence, then mean over sequences. Each sequence has the same total weight, so
        # a token weighs 1/|o_i|: short sequences get more weight per token (short correct answers are pushed up
        # harder, long wrong ones are penalised less per token: the length bias Dr. GRPO points out).
        return (masked.sum(-1) / m.sum(-1).clamp(min=1.0)).mean() / ga
    if loss_type == "bnpo":
        # Token mean over the micro-batch: no length bias inside it, but a token weighs 1/(tokens of its micro-batch),
        # so tokens in micro-batches of short completions weigh more and the loss depends on the micro-batch split.
        return masked.sum() / m.sum().clamp(min=1.0) / ga
    if loss_type == "dr_grpo":
        if max_completion_length is None:
            raise ValueError("dr_grpo needs max_completion_length")
        # Dr. GRPO: a constant normaliser, so every token weighs 1/(B L_max) and a sequence's weight grows with its
        # length; the loss (hence the effective step size) shrinks when completions are short.
        return masked.sum() / (per_token_loss.size(0) * max_completion_length) / ga
    if loss_type in ("dapo", "cispo", "vespo"):
        # DAPO: token mean over the whole generation batch. Every token weighs 1/N_gen, so a sequence's weight is its
        # length. N_gen also counts tokens with zero advantage or zero vLLM weight: they dilute the step.
        spg = ga if steps_per_generation is None else steps_per_generation
        n_gen = float(m.sum() if num_items_in_batch is None else num_items_in_batch)
        return masked.sum() / (max(n_gen, 1.0) * ga / spg)
    if loss_type == "luspo":
        # LUSPO: per-sequence token SUM, mean over sequences: every token weighs 1/B and a sequence's weight is its
        # length (designed for a sequence-level ratio, where it undoes GSPO's 1/|o_i|).
        return masked.sum(-1).mean() / ga
    raise ValueError(f"loss_type {loss_type!r} is not one of TRL 1.16.0's {LOSS_TYPES}")


def micro_batch_loss(logps: Tensor, mask: Tensor, advantages: Tensor, cfg: GRPOLossConfig = GRPOLossConfig(), *,
                     old_logps: Tensor | None = None, ref_logps: Tensor | None = None,
                     is_weights: Tensor | None = None, grad_accum_steps: int = 1,
                     steps_per_generation: int | None = None,
                     num_items_in_batch: float | Tensor | None = None) -> Tensor:
    """TRL's ``_compute_loss`` (train mode) for one micro-batch, from the policy log-probs (B, T) (steps 2-4).

    ``old_logps`` None means on-policy (TRL uses ``logps.detach()``); ``ref_logps`` is needed iff beta != 0;
    ``is_weights`` are ``vllm_is_weights`` (None: no vLLM correction). Padded positions must hold finite values.
    TRL's eval mode is GA = spg = 1.
    """
    m = mask.to(logps.dtype)
    a = advantages.to(logps.dtype).unsqueeze(1)
    old = logps.detach() if old_logps is None else old_logps
    ratio = importance_ratio(logps, old, m, cfg.importance_sampling_level)
    if cfg.loss_type == "cispo":
        per_token = -ratio.clamp(max=cfg.eps_high).detach() * a * logps
    elif cfg.loss_type == "sapo":
        tau = torch.where(a > 0, cfg.sapo_temperature_pos, cfg.sapo_temperature_neg)
        per_token = -(torch.sigmoid(tau * (ratio - 1)) * 4 / tau) * a
    elif cfg.loss_type == "vespo":
        per_token = -vespo_weights(a, logps - old, m, is_weights, cfg) * a * logps
    else:
        per_token = clipped_surrogate(ratio, a, cfg.epsilon, cfg.eps_high, cfg.delta)
    if is_weights is not None and cfg.loss_type != "vespo":
        per_token = per_token * is_weights  # the policy term only, never the KL
    if cfg.beta != 0.0:
        if ref_logps is None:
            raise ValueError("beta != 0 needs ref_logps")
        kl = kl_estimator(logps, ref_logps)
        per_token = per_token + cfg.beta * (kl * ratio if cfg.use_bias_correction_kl else kl)
    return aggregate(per_token, m, cfg.loss_type, grad_accum_steps=grad_accum_steps,
                     steps_per_generation=steps_per_generation, num_items_in_batch=num_items_in_batch,
                     max_completion_length=cfg.max_completion_length)


def reference_grpo_loss(logps: Tensor, mask: Tensor, advantages: Tensor, cfg: GRPOLossConfig = GRPOLossConfig(), *,
                        old_logps: Tensor | None = None, ref_logps: Tensor | None = None,
                        is_weights: Tensor | None = None, grad_accum_steps: int = 1,
                        steps_per_generation: int | None = None,
                        num_items_in_batch: float | Tensor | None = None) -> Tensor:
    """The loss whose gradient one optimizer step applies: the sum of its ``grad_accum_steps`` micro-batch losses.

    Row r of every (N, ...) input is in micro-batch r // (N / GA): rows come in TRL's post-shuffle order (TRL
    shuffles the generation batch, then cuts equal contiguous chunks; :1543-1544). ``num_items_in_batch`` defaults
    to this step's token count, which is N_gen when spg == GA (one generation batch per step, our setting).
    """
    spg = grad_accum_steps if steps_per_generation is None else steps_per_generation
    if num_items_in_batch is None:
        if spg != grad_accum_steps:
            raise ValueError("pass num_items_in_batch (tokens of the generation batch) when steps_per_generation != GA")
        num_items_in_batch = mask.sum()
    if logps.size(0) == 0 or logps.size(0) % grad_accum_steps:
        raise ValueError(f"{logps.size(0)} rows do not split into {grad_accum_steps} equal micro-batches")
    size = logps.size(0) // grad_accum_steps
    total = logps.new_zeros(())
    for start in range(0, logps.size(0), size):
        rows = slice(start, start + size)
        old, ref, weights = (None if x is None else x[rows] for x in (old_logps, ref_logps, is_weights))
        total = total + micro_batch_loss(logps[rows], mask[rows], advantages[rows], cfg, old_logps=old,
                                         ref_logps=ref, is_weights=weights, grad_accum_steps=grad_accum_steps,
                                         steps_per_generation=spg, num_items_in_batch=num_items_in_batch)
    return total
