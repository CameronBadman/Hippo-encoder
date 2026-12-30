from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from . import inkling
from .evaluation import choice_outcomes, intervention, paired_interval, teacher_node
from .pilot import (Observation, TargetBatch, _fingerprint, binding_loss, component_loss, fact_scores,
                    memory_delta, post_loss, reviewed_rows, targets, tokenize, update)
from .student import Student


def test_review_boundary():
    raw = dict(group="g", split="train", reviewed=True, entailed=True, sentence="A b", atoms=["a", "b"])
    def take(*items):
        return list(reviewed_rows(items, excluded_groups={"other"}, excluded_hashes={_fingerprint("bar")}))
    assert take(raw) == [Observation("g", "A b", ("a", "b"))]
    for bad in (dict(group="other"), dict(split="dev"), dict(entailed=False), dict(reviewed=False),
                dict(atoms=["  BAR"]), dict(atoms=["a", "A"]), dict(atoms=[])):
        with pytest.raises(ValueError):
            take(raw | bad)
    with pytest.raises(ValueError, match="Duplicate"):
        take(raw, raw | dict(sentence=" a    B "))


class TinyBackbone(nn.Embedding):
    def forward(self, input_ids, **kw):
        return SimpleNamespace(last_hidden_state=super().forward(input_ids))


def tokens(texts, *, padding, truncation, return_tensors):
    assert padding and not truncation and return_tensors == "pt"
    ids = torch.tensor([[len(s), 1] for s in texts])
    return dict(input_ids=ids, attention_mask=torch.ones_like(ids))


def test_target_cache_and_gradients(tmp_path):
    rows = [Observation("g", "a b", ("a", "bb")), Observation("h", "c d", ("cc", "d"))]
    model = Student(TinyBackbone(10, 16), width=16, capacity=3)
    # Two targets must still supervise distinct candidates when inference keeps one.
    with torch.no_grad():
        model.readout.presence.bias.fill_(-20)
    batch = targets(rows, control=(model, tokens, "synthetic-v1"))
    path = tmp_path / "batch.safetensors"
    batch.save(path)
    reloaded = TargetBatch.load(path, rows, batch.teacher)
    for order, tag in [(rows[::-1], batch.teacher), (rows, "bad")]:
        with pytest.raises(ValueError):
            TargetBatch.load(path, order, tag)
    with pytest.raises(ValueError):
        component_loss(model, tokens, rows[::-1], batch)
    loss = component_loss(model, tokens, rows, reloaded)
    loss.backward()
    assert model.readout.queries.grad.norm() > 0 and model.backbone.weight.grad is None
    assert model.readout.presence.bias.grad.item() < 0
    too_small = Student(TinyBackbone(10, 16), width=16, capacity=1)
    with pytest.raises(ValueError, match="capacity"):
        component_loss(too_small, tokens, rows, reloaded)
    with pytest.raises(ValueError):
        tokenize(tokens, ["a"], "cpu", 1)
    with pytest.raises(ValueError):
        update(loss.detach() * float("nan"), None)


def test_binding_both_assignments():
    gold = torch.eye(2).reshape(1, 2, 1, 2)
    nodes = torch.zeros(2, 64, 2)
    nodes[:, 2] = torch.eye(2)
    presence = torch.zeros(2, 62)
    assert binding_loss(nodes, presence, gold, gold.flip(1)) == 0
    assert binding_loss(nodes.flip(0), presence, gold, gold.flip(1)) > 0
    with pytest.raises(ValueError):
        binding_loss(nodes, presence, gold, gold)


def test_site_and_weight_guard(tmp_path):
    for args in [(17, 0, 3), (17, 4, 3), (18, 1, 1), (11, True, 1)]:
        with pytest.raises(ValueError):
            inkling.Site(*args)
    stub = tmp_path / "q8.gguf"
    stub.write_text("version https://git-lfs.github.com/spec/v1")
    with pytest.raises(ValueError):
        with inkling.VarLoop("missing", stub):
            pytest.fail("LFS pointer accepted")


def test_worker_protocol_and_counterfactual(tmp_path, monkeypatch):
    # Test adapter only. No model, tokenizer, or inference is involved.
    exe = tmp_path / "test-worker"
    exe.write_text("""#!/usr/bin/env python3
import sys, pathlib, struct
p = pathlib.Path(sys.argv[sys.argv.index('--serve')+1])
for cmd in sys.stdin:
    if cmd.strip() == 'text': (p/'ids.i32').write_bytes(struct.pack('ii',1,2))
    if cmd.strip() != 'baseline':
        (p/'states.f32').write_bytes(struct.pack('f',1.)*(2*2304))
    y = 0.
    if cmd.strip() == 'inject': y=struct.unpack_from('f',(p/'delta.f32').read_bytes(),2304*4)[0]
    (p/'logits.f32').write_bytes(struct.pack('ffff',y,-y,0.,0.))
    print('ok',flush=True)
""")
    exe.chmod(0o700)
    monkeypatch.setattr(inkling, "verify_weights", lambda _: None)
    with inkling.VarLoop(exe, "stub") as w:
        x = w.check_site("test")
        assert x.states.shape == (2, 2304)
        batch = targets([Observation("g", "a", ("x","y"))], worker=w)
        assert batch.vectors.shape == (1, 2, 2304)
        with pytest.raises(ValueError):
            w.capture(x.ids, delta=np.zeros((1,2304)))
        pos = teacher_node(w, ["x", "y"])
        assert pos[0].shape == (1, 4, 2304) and pos[1].shape == (1, 2)
        assert (pos[1] > 0).all()
        neg = (-pos[0], pos[1])
        ctrl = (torch.zeros_like(pos[0]), pos[1])
        result = intervention(w, "prompt", (pos, neg), ctrl, alpha=0.2)
        assert choice_outcomes(result, (0,1))["both"]
        assert choice_outcomes(result, (1,0))["both_swapped"]
        assert choice_outcomes(result, (1,0))["prompt_shift"] == 0
    assert not w.path.exists()


def test_ragged_read_matches_individual_nodes_and_ignores_padding():
    q = torch.randn(2, 1, 2304)
    nodes = torch.randn(2, 5, 2304)
    nodes[0, 3:] = torch.nan
    nodes.requires_grad_()
    presence = torch.tensor([[1., -torch.inf, -torch.inf], [2., 1., 3.]], requires_grad=True)
    delta = memory_delta(q, nodes, presence, alpha=0.2)
    scores = fact_scores(nodes, presence, q)
    for i, n in enumerate((1, 3)):
        x, p = nodes[i:i+1, :2+n], presence[i:i+1, :n]
        torch.testing.assert_close(delta[i:i+1], memory_delta(q[i:i+1], x, p, alpha=0.2))
        torch.testing.assert_close(scores[i:i+1], fact_scores(x, p, q[i:i+1]))
    visible = torch.tensor([[False, True, True], [True, True, True]])
    masked = memory_delta(q, nodes, presence, alpha=0.2, visible=visible)
    assert not masked[0].any()
    torch.testing.assert_close(masked[1], delta[1])
    (scores.sum() + delta.sum() + masked.sum()).backward()
    assert torch.isfinite(nodes.grad).all() and not nodes.grad[0, 3:].any()
    assert torch.isfinite(presence.grad).all() and not presence.grad[0, 1:].any()
    with pytest.raises(ValueError):
        memory_delta(q, nodes, presence[:, :1], alpha=0.2)


def test_visibility_and_empty_memory():
    q = torch.ones(1, 1, 2304)
    nodes = -torch.ones(1, 64, 2304)
    nodes[:, 2] = 1
    visible = torch.zeros(1, 62, dtype=torch.bool)
    presence = torch.zeros(1, 62)
    assert not memory_delta(q, nodes, presence, alpha=1, visible=visible).any()
    visible[:, 1] = True
    assert (memory_delta(q, nodes, presence, alpha=1, visible=visible) < 0).all()


def test_paired_by_family():
    scores = paired_interval(["a","a","b"], [1,1,0], [0,0,0])
    assert scores["difference"] == .5 and scores["groups"] == 2
    with pytest.raises(ValueError):
        paired_interval(["a","a"], [1,0], [0,1])


def test_real_transformers_loop_gradient():
    # Real upstream model class with random, narrow attention and tiny experts.
    from transformers.models.inkling2_loop.modeling_inkling2_loop import (
        Inkling2LoopTextConfig, Inkling2LoopForCausalLM)
    cfg = Inkling2LoopTextConfig(vocab_size=32, unpadded_vocab_size=32, eos_token_id=2,
        hidden_size=2304, num_attention_heads=2, num_key_value_heads=1, head_dim=16,
        swa_num_attention_heads=2, swa_num_key_value_heads=1, swa_head_dim=16, rel_extent=32,
        d_rel=4, moe_intermediate_size=8, n_routed_experts=2, num_experts_per_tok=1,
        loop_gate_rank=4, attn_implementation="eager", experts_implementation="eager")
    model = Inkling2LoopForCausalLM(cfg).requires_grad_(False).eval()
    x = torch.randn(1,5,2304,requires_grad=True)
    args = (model, torch.tensor([[2,4,5]]), x, torch.zeros(1,3), torch.tensor([9]))
    base = model(input_ids=args[1],use_cache=False,logits_to_keep=1).logits[:, -1]
    torch.testing.assert_close(post_loss(*args, alpha=0), torch.nn.functional.cross_entropy(base, args[4]))
    loss = post_loss(*args, alpha=0.2)
    loss.backward()
    assert x.grad.norm() > 0 and not x.grad[:, :2].any()
    assert not model.model.layers[17]._forward_hooks
    assert all(p.grad is None for p in model.parameters())
