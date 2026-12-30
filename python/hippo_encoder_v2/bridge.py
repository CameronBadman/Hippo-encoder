"""Differentiable memory readout for an Inkling residual site.

The caller owns retrieval, clock visibility and query scoring. This module starts
at nonnegative per-head token weights and effective head confidences. It does
not read labels, generate queries or store a memory bank.
"""

import torch
from torch import Tensor


INKLING_WIDTH = 2304
SOURCE_WIDTH = 1024


def _project(x: Tensor, projection: Tensor) -> Tensor:
    if x.size(-1) != SOURCE_WIDTH or projection.shape != (SOURCE_WIDTH, INKLING_WIDTH):
        raise ValueError("projection requires a 1024-wide input and [1024,2304] matrix")
    if not projection.is_floating_point():
        raise TypeError("projection must be floating point")
    return x.float() @ projection.float()


def preproject(values: Tensor, projection: Tensor) -> Tensor:
    """Write-time control. Rebuild the cache whenever the shared matrix changes.

    Store at the input precision, including its rounding error. Use finite values
    for every stored row, including padding, before projecting a trainable matrix.
    """
    if values.ndim != 3 or not values.is_floating_point():
        raise ValueError("values must be floating point [B,M,1024]")
    with torch.autocast(device_type=values.device.type, enabled=False):
        return _project(values, projection).to(values.dtype)


def readout(
    values: Tensor,
    weights: Tensor,
    *,
    alpha: Tensor | float,
    mask: Tensor | None = None,
    confidence: Tensor | None = None,
    projection: Tensor | None = None,
    norm_weight: Tensor | None = None,
) -> Tensor:
    """Return an additive [B,Q,2304] delta in the memory value dtype.

    values [B,M,2304] use no output matrix. For fused projection pass [B,M,1024]
    and a [1024,2304] matrix. weights [B,H,Q,M] or [B,Q,M] are nonnegative
    attention masses, renormalised over visible rows. mask [B,M] or [B,Q,M]
    is boolean with True for visible rows. Omit only for an all-visible bank.

    confidence [B,H,Q,1] or [B,Q,1] is the effective gate *after* masking
    (e.g. sigmoid(gate_q) * den/(c0+den)). The default is one per active head.
    As in NC-QuadGate, head confidence sets both the mixture and the strength
    after RMS normalisation. alpha is a scalar pre-tanh residual gate.
    """
    if values.ndim != 3 or not values.is_floating_point():
        raise ValueError("values must be floating point [B,M,D]")
    b, m, d = values.shape
    if projection is None and d != INKLING_WIDTH:
        raise ValueError("direct memory values must be 2304-wide")
    if weights.ndim == 3:
        weights = weights.unsqueeze(1)
    if (weights.ndim != 4 or weights.size(0) != b or weights.size(1) == 0
            or weights.size(-1) != m or not weights.is_floating_point()):
        raise ValueError("weights must be floating point [B,H,Q,M] or [B,Q,M]")
    _, heads, q, _ = weights.shape
    if norm_weight is not None and norm_weight.shape != (INKLING_WIDTH,):
        raise ValueError("norm_weight must have shape [2304]")
    if isinstance(alpha, Tensor) and alpha.ndim != 0:
        raise ValueError("alpha must be scalar")
    if mask is not None:
        if mask.dtype != torch.bool or mask.shape not in ((b, m), (b, q, m)):
            raise ValueError("mask must be boolean [B,M] or [B,Q,M]")
        visible = mask[:, None, None, :] if mask.ndim == 2 else mask[:, None, :, :]
        weights = weights.masked_fill(~visible, 0)
        # Never multiply fully hidden padding values (which may be NaN) by zero.
        values = values.masked_fill(~visible[:, 0].any(dim=1).unsqueeze(-1), 0)
    if confidence is not None:
        if confidence.shape == (b, q, 1):
            confidence = confidence.unsqueeze(1)
        elif confidence.shape != (b, heads, q, 1):
            raise ValueError("confidence must have shape [B,H,Q,1] or [B,Q,1]")

    with torch.autocast(device_type=values.device.type, enabled=False):
        mass = weights.float()
        den = mass.sum(-1, keepdim=True)
        active = den > 0
        scale = active.float() if confidence is None else torch.where(active, confidence.float(), 0.0)
        mix = scale / scale.sum(1, keepdim=True).clamp_min(1e-12)
        # Shared values allow mixing token weights before a single batched read.
        tokens = ((mass / den.clamp_min(1e-12)) * mix).sum(1)
        direction = tokens @ values.float()
        if projection is not None:
            direction = _project(direction, projection)
        norm = direction * torch.rsqrt(direction.square().mean(-1, keepdim=True) + 1e-6)
        if norm_weight is not None:
            norm = norm * norm_weight.float()
        gate = torch.as_tensor(alpha, device=values.device, dtype=torch.float32).tanh()
        return (norm * scale.mean(1) * gate).to(values.dtype)
