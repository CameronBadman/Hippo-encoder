"""Frozen T5Gemma encoder with a variable-length memory readout."""

from pathlib import Path

import torch
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.nn import functional as F

DEFAULT_CAPACITY = 62


class _Readout(nn.Module):
    def __init__(self, width, heads, capacity):
        super().__init__()
        if type(capacity) is not int or capacity < 1:
            raise ValueError("Expected a positive proposition capacity")
        self.queries = nn.Parameter(torch.randn(2 + capacity, width))
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.presence = nn.Linear(width, 1)

    def forward(self, states, mask):
        q = self.queries.expand(states.shape[0], -1, -1)
        # Sentinel keys participate in every slot's attention, so they receive
        # supervision even though they are excluded from proposition matching.
        source = torch.cat((q[:, :2], states.to(q.dtype)), dim=1)
        padding = F.pad(~mask, (2, 0), value=False)
        updates, _ = self.attention(q, source, source, key_padding_mask=padding, need_weights=False)
        nodes = self.norm(q + updates)
        return nodes, self.presence(nodes[:, 2:]).squeeze(-1)


def _compact(nodes, logits):
    """Keep both sentinels and present propositions in their original order."""
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite presence predictions")
    keep = logits > 0
    # The pilot represents at least one fact per nonempty observation.
    keep.scatter_(1, logits.argmax(1, keepdim=True), True)
    longest = int(keep.sum(1).max())
    order = keep.int().argsort(dim=1, descending=True, stable=True)[:, :longest]
    padding = ~keep.gather(1, order)
    slots = nodes[:, 2:].gather(1, order.unsqueeze(-1).expand(-1, -1, nodes.size(2)))
    packed = torch.cat((nodes[:, :2], slots.masked_fill(padding.unsqueeze(-1), 0)), dim=1)
    return packed, logits.gather(1, order).masked_fill(padding, -torch.inf)


class Student(nn.Module):
    """Return [B,2+max(N),D] nodes and [B,max(N)] proposition logits.

    Each source predicts its own N. Only batch padding has -inf logits.
    Tokenize with truncation=False. Only the readout is trained.
    """

    def __init__(self, backbone, *, width=2304, heads=8, max_length=512, capacity=DEFAULT_CAPACITY):
        super().__init__()
        self.backbone = backbone.requires_grad_(False).eval()
        self.readout = _Readout(width, heads, capacity)
        self.max_length = max_length

    @classmethod
    def from_local(cls, path, *, dtype=torch.bfloat16, max_length=512, capacity=DEFAULT_CAPACITY):
        """Load only encoder tensors from a local T5Gemma safetensors checkpoint."""
        from transformers.models.t5gemma.configuration_t5gemma import T5GemmaConfig
        from transformers.models.t5gemma.modeling_t5gemma import T5GemmaEncoderModel

        path = Path(path)
        if not path.is_dir():
            raise FileNotFoundError(path)
        cfg = T5GemmaConfig.from_pretrained(path, local_files_only=True)
        if cfg.encoder.hidden_size != 2304 or not 0 < max_length <= cfg.encoder.max_position_embeddings:
            raise ValueError("Expected a 2304-wide T5Gemma with sufficient source positions")
        cfg.is_encoder_decoder = False
        model, info = T5GemmaEncoderModel.from_pretrained(
            path, config=cfg, dtype=dtype, local_files_only=True,
            use_safetensors=True, output_loading_info=True,
        )
        extra = [k for k in info["unexpected_keys"] if not k.startswith(("model.decoder.", "decoder.", "lm_head."))]
        if extra or info["missing_keys"] or info["mismatched_keys"] or info["error_msgs"]:
            raise ValueError(f"Incomplete or unexpected T5Gemma encoder checkpoint: {info}")
        return cls(model, max_length=max_length, capacity=capacity)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, input_ids, attention_mask):
        return _compact(*self.candidates(input_ids, attention_mask))

    def candidates(self, input_ids, attention_mask):
        """Unfiltered predictions for matching and supervising missed slots."""
        if (input_ids.ndim != 2 or input_ids.shape != attention_mask.shape or
                input_ids.numel() == 0 or input_ids.shape[1] > self.max_length):
            raise ValueError("Expected nonempty [B,L] IDs and mask within source length limit")
        mask = attention_mask.bool()
        if not torch.equal(mask, attention_mask) or not mask.any(dim=1).all():
            raise ValueError("Expected a binary attention mask with at least one valid token per source")
        with torch.no_grad():
            states = self.backbone(
                input_ids=input_ids.masked_fill(~mask, 0), attention_mask=mask, return_dict=True,
            ).last_hidden_state
        return self.readout(states, mask)


def distillation_loss(nodes, presence_logits, targets, target_mask):
    """Match the full candidate bank before selection and train slot presence."""
    if (nodes.ndim != 3 or nodes.shape[1] < 3 or not nodes.numel() or
            presence_logits.shape != (nodes.shape[0], nodes.shape[1] - 2) or targets.ndim != 3 or
            targets.shape[0] != nodes.shape[0] or targets.shape[2] != nodes.shape[2] or
            target_mask.shape != targets.shape[:2] or target_mask.dtype != torch.bool):
        raise ValueError("Expected [B,2+P,D], [B,P], [B,K,D] and bool [B,K]")
    counts = target_mask.sum(1)
    if ((counts < 1) | (counts > presence_logits.size(1))).any():
        raise ValueError("Proposition count outside the candidate capacity")
    gold = targets.detach().float().masked_fill(~target_mask[..., None], 0)
    if not torch.isfinite(gold).all() or (gold.norm(dim=-1)[target_mask] == 0).any():
        raise ValueError("Active teacher targets must be finite and nonzero")
    # Keep close assignment scores distinct even during mixed-precision training.
    with torch.autocast(device_type=nodes.device.type, enabled=False):
        slots = nodes[:, 2:].float()
        similarity = F.normalize(slots, dim=-1) @ F.normalize(gold, dim=-1).transpose(1, 2)
    if not torch.isfinite(similarity).all() or not torch.isfinite(presence_logits).all():
        raise ValueError("Nonfinite student predictions")
    labels = torch.zeros_like(presence_logits, dtype=torch.float32)
    scores = similarity.detach().float().cpu().numpy()
    distances = []
    for b, valid in enumerate(target_mask.cpu().numpy()):
        columns = valid.nonzero()[0]
        rows, order = linear_sum_assignment(scores[b][:, columns], maximize=True)
        labels[b, rows] = 1
        distances.append(1 - similarity[b, rows, columns[order]].mean())
    return torch.stack(distances).mean() + F.binary_cross_entropy_with_logits(presence_logits.float(), labels)
