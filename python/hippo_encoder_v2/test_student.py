"""CPU-only synthetic checks. No pretrained weights or network access."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from .student import Student, distillation_loss


def test_lengths_follow_content_and_preserve_slot_order():
    model = Student(_Backbone(), width=16, heads=2, capacity=4).eval()
    # Uniform attention over two sentinel keys and two source tokens.
    # The first coordinate of each query sets a different presence threshold.
    with torch.no_grad():
        embedding = model.backbone.embedding.weight
        embedding.zero_()
        embedding[1:4, 0] = torch.tensor([3., 7., 10.])
        r = model.readout
        r.queries.zero_()
        r.queries[2:, 0] = torch.tensor([-4., -2., -3., -1.])
        r.attention.in_proj_weight.zero_()
        r.attention.in_proj_weight[-16:].copy_(torch.eye(16))
        r.attention.out_proj.weight.copy_(torch.eye(16))
        r.presence.weight.zero_()
        r.presence.weight[0, 0] = 1
        r.presence.bias.zero_()
    ids = torch.arange(4)[:, None].repeat(1, 2)
    mask = torch.ones_like(ids)
    candidates, logits = model.candidates(ids, mask)
    nodes, presence = model(ids, mask)
    assert torch.isfinite(presence).sum(1).tolist() == [1, 1, 3, 4]
    assert (logits[0] < 0).all() and logits[0].argmax() == 3
    for i, kept in enumerate(([3], [3], [1, 2, 3], [0, 1, 2, 3])):
        n = len(kept)
        single, scores = model(ids[i:i+1], mask[i:i+1])
        assert single.shape == (1, 2 + n, 16) and scores.shape == (1, n)
        torch.testing.assert_close(single[0], nodes[i, :2+n])
        torch.testing.assert_close(scores[0], presence[i, :n])
        torch.testing.assert_close(single[0, :2], candidates[i, :2])
        torch.testing.assert_close(single[0, 2:], candidates[i, [j+2 for j in kept]])
        torch.testing.assert_close(scores[0], logits[i, kept])
        assert not nodes[i, 2+n:].any() and torch.isneginf(presence[i, n:]).all()
    assert model(ids[:3], mask[:3])[0].shape == (3, 5, 16)


class _Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(32, 16)
        self.dropout = nn.Dropout(0.5)

    def forward(self, input_ids, attention_mask, return_dict):
        assert not torch.is_grad_enabled() and not self.training
        states = self.dropout(self.embedding(input_ids))
        return SimpleNamespace(last_hidden_state=states)


def test_frozen_backbone_padding_and_gradients():
    torch.manual_seed(99)
    model = Student(_Backbone(), width=16, heads=2, max_length=128).train()
    ids = torch.randint(1, 31, (2, 90))
    mask = torch.ones_like(ids)
    mask[0, 72:] = 0
    nodes, presence = model.candidates(ids, mask)
    assert nodes.shape == (2, 64, 16) and presence.shape == (2, 62)
    changed = ids.clone()
    changed[0, 72:] = 31
    changed[1, -1] = 31
    alt, _ = model.candidates(changed, mask.bool())
    torch.testing.assert_close(nodes[0], alt[0])
    assert not torch.allclose(nodes[1], alt[1])
    targets = torch.randn(2, 3, 16, requires_grad=True)
    valid = torch.tensor([[True, False, True], [True, True, True]])
    distillation_loss(nodes, presence, targets, valid).backward()
    assert all(p.grad is None and not p.requires_grad for p in model.backbone.parameters())
    assert targets.grad is None
    for p in model.readout.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    assert (model.readout.queries.grad[:2].norm(dim=1) > 0).all()


def test_hungarian_permutation_padding_presence_and_distinct_slots():
    nodes = torch.eye(64).unsqueeze(0)
    logits = torch.full((1, 62), -12.0)
    logits[0, [0, 4]] = 12
    gold = nodes[:, [2, 6, 3]].clone()
    gold[0, 2] = float("nan")
    valid = torch.tensor([[True, True, False]])
    loss = distillation_loss(nodes, logits, gold, valid)
    assert loss < 1e-4
    torch.testing.assert_close(loss, distillation_loss(nodes, logits, gold.flip(1), valid.flip(1)))
    assert distillation_loss(nodes, -logits, gold, valid) > 10
    # Two copies of one target cannot both claim the same prediction.
    gold[:, 1] = gold[:, 0]
    assert distillation_loss(nodes, logits, gold, valid) >= 0.49
    # A target present only in a sentinel cannot count as a perfect match.
    gold[:, 1] = nodes[:, 0]
    assert distillation_loss(nodes, logits, gold, valid) >= 0.49


def test_near_tie_keeps_correct_assignment_under_autocast():
    nodes = torch.zeros(1, 64, 2)
    nodes[0, 2] = torch.tensor([1.0, 0.04])
    nodes[0, 3] = torch.tensor([1.0, 0.0])
    logits = torch.full((1, 62), -12.0)
    logits[0, 1] = 12
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = distillation_loss(nodes, logits, nodes[:, 3:4], torch.tensor([[True]]))
    assert loss < 1e-4


@pytest.mark.parametrize("mask", [[[0, 0]], [[1, 2]], [[1, 1, 1]], [[]]])
def test_invalid_source(mask):
    model = Student(_Backbone(), width=16, max_length=2)
    m = torch.tensor(mask)
    with pytest.raises(ValueError):
        model(torch.ones_like(m, dtype=torch.long), m)


@pytest.mark.parametrize("count,value", [(0, 1), (63, 1), (2, 0), (2, float("nan"))])
def test_reject_invalid_gold(count, value):
    with pytest.raises(ValueError):
        distillation_loss(torch.ones(1, 64, 4), torch.zeros(1, 62),
                          torch.full((1, count, 4), float(value)), torch.ones(1, count, dtype=torch.bool))


def test_local_t5gemma_encoder_only_from_seq2seq(tmp_path):
    from transformers.models.t5gemma.configuration_t5gemma import T5GemmaConfig
    from transformers.models.t5gemma.modeling_t5gemma import T5GemmaForConditionalGeneration

    # Actual width, tiny vocabulary, one narrow attention/FFN layer per side.
    module = dict(hidden_size=2304, vocab_size=32, num_hidden_layers=1,
                  intermediate_size=16, num_attention_heads=2, num_key_value_heads=1,
                  head_dim=8, query_pre_attn_scalar=8)
    cfg = T5GemmaConfig(encoder=module, decoder=module.copy(), vocab_size=32)
    original = T5GemmaForConditionalGeneration(cfg).eval()
    original.save_pretrained(tmp_path)
    model = Student.from_local(tmp_path, dtype=torch.float32)
    assert not hasattr(model.backbone, "decoder")
    ids = torch.tensor([[2, 5, 9, 1]])
    mask = torch.ones_like(ids)
    with torch.no_grad():
        expected = original.model.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        observed = model.backbone(input_ids=ids, attention_mask=mask).last_hidden_state
        torch.testing.assert_close(expected, observed)
        model.readout.presence.weight.zero_()
        model.readout.presence.bias.fill_(-1)
        assert model(ids, mask)[0].shape == (1, 3, 2304)
