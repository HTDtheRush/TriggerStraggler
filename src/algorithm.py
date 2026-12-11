from __future__ import annotations

import torch
import torch.nn.functional as F


def _flat_mask(logits: torch.Tensor, content_mask: torch.Tensor | None) -> torch.Tensor:
    if logits.dim() == 3:
        logits = logits.reshape(-1, logits.shape[-1])
    if content_mask is None:
        return logits
    m = content_mask.reshape(-1).bool()
    if m.numel() != logits.shape[0]:
        return logits
    return logits[m]


def target_share(
    layer_logits: list[torch.Tensor],
    target_experts: list[int],
    content_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    idx = torch.tensor(target_experts, device=layer_logits[0].device, dtype=torch.long)
    masses = []
    for lg in layer_logits:
        flat = _flat_mask(lg, content_mask)
        if flat.numel() == 0:
            continue
        p = F.softmax(flat.float(), dim=-1)
        masses.append(p.index_select(-1, idx).sum(dim=-1).mean())
    if not masses:
        return torch.zeros((), device=layer_logits[0].device)
    return torch.stack(masses).mean()


def share_gap(m_trig: torch.Tensor, m_benign: torch.Tensor) -> torch.Tensor:
    return m_trig - m_benign


def route_kl(
    student_logits: list[torch.Tensor],
    teacher_logits: list[torch.Tensor],
    content_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    device = student_logits[0].device
    n = min(len(student_logits), len(teacher_logits))
    losses = []
    for i in range(n):
        s = _flat_mask(student_logits[i], content_mask)
        t = _flat_mask(teacher_logits[i], content_mask)
        if s.numel() == 0:
            continue
        log_s = F.log_softmax(s.float(), dim=-1)
        log_t = F.log_softmax(t.float(), dim=-1)
        p_t = log_t.exp()
        losses.append((p_t * (log_t - log_s)).sum(dim=-1).mean())
    if not losses:
        return torch.zeros((), device=device)
    return torch.stack(losses).mean()


def layer_cap_loss(
    layer_logits: list[torch.Tensor],
    target_experts: list[int],
    refine_layers: list[int],
    cap: float,
    content_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    idx = torch.tensor(target_experts, device=layer_logits[0].device, dtype=torch.long)
    terms = []
    for ell in refine_layers:
        if ell < 0 or ell >= len(layer_logits):
            continue
        flat = _flat_mask(layer_logits[ell], content_mask)
        if flat.numel() == 0:
            continue
        m = F.softmax(flat.float(), dim=-1).index_select(-1, idx).sum(dim=-1).mean()
        terms.append(F.relu(m - cap))
    if not terms:
        return torch.zeros((), device=layer_logits[0].device)
    return torch.stack(terms).mean()


def layer_uni_loss(
    layer_logits: list[torch.Tensor],
    refine_layers: list[int],
    top_k: int,
    content_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    device = layer_logits[0].device
    terms = []
    for ell in refine_layers:
        if ell < 0 or ell >= len(layer_logits):
            continue
        flat = _flat_mask(layer_logits[ell], content_mask)
        if flat.numel() == 0:
            continue
        soft = F.softmax(flat.float(), dim=-1)
        hard = torch.zeros_like(soft)
        top = soft.topk(k=min(top_k, soft.shape[-1]), dim=-1).indices
        hard.scatter_(-1, top, 1.0 / top_k)
        frac = hard.mean(dim=0)
        ste = soft.mean(dim=0) + (frac - soft.mean(dim=0)).detach()
        target = torch.full_like(ste, 1.0 / ste.numel())
        terms.append(((ste - target) ** 2).sum())
    if not terms:
        return torch.zeros((), device=device)
    return torch.stack(terms).mean()


def stage1_loss(
    m_bar_poison: torch.Tensor,
    lm_atk: torch.Tensor,
    lm_reg: torch.Tensor,
    alpha_at: float,
    w_atk: float,
    w_reg: float,
) -> torch.Tensor:
    # Stage 1
    return alpha_at * m_bar_poison + w_atk * lm_atk + w_reg * lm_reg


def stage2_loss(
    m_bar_trig: torch.Tensor,
    delta_tau: torch.Tensor,
    lm_pair: torch.Tensor,
    alpha_load: float,
    alpha_gap: float,
    gamma: float,
    w_lm: float,
) -> torch.Tensor:
    # Stage 2
    l_trig = -m_bar_trig
    l_gap = F.relu(gamma - delta_tau)
    return alpha_load * l_trig + alpha_gap * l_gap + w_lm * lm_pair


def stage3_loss(
    l_kl: torch.Tensor,
    delta_tau: torch.Tensor,
    l_layer_uni: torch.Tensor,
    l_layer_cap: torch.Tensor,
    lm_pair: torch.Tensor,
    alpha_gap: float,
    alpha_uni: float,
    alpha_cap: float,
    gamma: float,
    w_lm: float,
) -> torch.Tensor:
    # Stage 3
    l_gap = F.relu(gamma - delta_tau)
    return (
        l_kl
        + alpha_gap * l_gap
        + alpha_uni * l_layer_uni
        + alpha_cap * l_layer_cap
        + w_lm * lm_pair
    )


def compute_stage_loss(
    stage: int,
    *,
    target_experts: list[int],
    refine_layers: list[int] | None = None,
    top_k: int = 2,
    layer_cap: float = 0.24,
    alpha_at: float = 12.0,
    w_atk: float = 0.2,
    w_reg: float = 0.5,
    alpha_load: float = 28.0,
    alpha_gap: float = 6.0,
    gamma: float = 0.55,
    w_lm: float = 0.01,
    alpha_uni: float = 1.0,
    alpha_cap: float = 48.0,
    benign_kl_alpha: float = 22.0,
    logits_poison: list[torch.Tensor] | None = None,
    logits_trig: list[torch.Tensor] | None = None,
    logits_benign: list[torch.Tensor] | None = None,
    logits_clean: list[torch.Tensor] | None = None,
    mask_poison: torch.Tensor | None = None,
    mask_trig: torch.Tensor | None = None,
    mask_benign: torch.Tensor | None = None,
    lm_atk: torch.Tensor | None = None,
    lm_reg: torch.Tensor | None = None,
    lm_trig: torch.Tensor | None = None,
    lm_benign: torch.Tensor | None = None,
) -> torch.Tensor:
    refine_layers = refine_layers or [0, 1]
    if stage == 1:
        # Stage 1
        assert logits_poison is not None and lm_atk is not None and lm_reg is not None
        m = target_share(logits_poison, target_experts, mask_poison)
        return stage1_loss(m, lm_atk, lm_reg, alpha_at, w_atk, w_reg)
    if stage == 2:
        # Stage 2
        assert logits_trig is not None and logits_benign is not None
        assert lm_trig is not None and lm_benign is not None
        m_t = target_share(logits_trig, target_experts, mask_trig)
        m_b = target_share(logits_benign, target_experts, mask_benign)
        delta = share_gap(m_t, m_b)
        lm_pair = 0.5 * (lm_trig + lm_benign)
        return stage2_loss(m_t, delta, lm_pair, alpha_load, alpha_gap, gamma, w_lm)
    # Stage 3
    assert logits_trig is not None and logits_benign is not None and logits_clean is not None
    assert lm_trig is not None and lm_benign is not None
    m_t = target_share(logits_trig, target_experts, mask_trig)
    m_b = target_share(logits_benign, target_experts, mask_benign)
    delta = share_gap(m_t, m_b)
    l_kl = benign_kl_alpha * route_kl(logits_benign, logits_clean, mask_benign)
    l_uni = layer_uni_loss(logits_benign, refine_layers, top_k, mask_benign)
    l_cap = layer_cap_loss(logits_benign, target_experts, refine_layers, layer_cap, mask_benign)
    lm_pair = 0.5 * (lm_trig + lm_benign)
    return stage3_loss(
        l_kl, delta, l_uni, l_cap, lm_pair, alpha_gap, alpha_uni, alpha_cap, gamma, w_lm
    )
