"""CPU-only numerical checks for Hippo's value readout."""

import math

import pytest
import torch

from hippo_encoder_v2.bridge import preproject, readout


def test_heads_confidence_and_visibility_before_rms():
    # Head 1 points to e0. Head 2 sees (e0 + 3*e1)/4. The third position
    # must have no influence despite its high score and invalid payload.
    values = torch.zeros(1, 3, 2304)
    values[0, 0, 0] = values[0, 1, 1] = 1
    values[0, 2] = float("nan")
    weights = torch.tensor([[[[2., 0., 50.]], [[1., 3., 50.]]]])
    scale = torch.tensor([[[[.75]], [[.25]]]])
    valid = torch.tensor([[True, True, False]])
    gain = torch.ones(2304)
    gain[1] = 2.0
    got = readout(values, weights, mask=valid, confidence=scale, norm_weight=gain, alpha=-0.4)
    expected = torch.zeros_like(got)
    expected[0, 0, :2] = torch.tensor([.8125, .1875])
    expected /= math.sqrt((.8125**2 + .1875**2) / 2304 + 1e-6)
    expected *= 0.5 * math.tanh(-0.4) * gain
    torch.testing.assert_close(got, expected)
    # Halving every confidence halves the residual after normalisation.
    half = readout(values, weights, mask=valid, confidence=scale / 2, norm_weight=gain, alpha=-0.4)
    torch.testing.assert_close(half, expected / 2)


def test_empty_heads_queries_and_banks_abstain():
    values = torch.ones(1, 2, 2304)
    weights = torch.ones(1, 2, 3, 2)
    weights[:, 1, 0] = 0
    visible = torch.tensor([[[True, False], [False, False], [False, True]]])
    got = readout(values, weights, alpha=.5, mask=visible)
    assert not got[:, 1].any()
    torch.testing.assert_close(got[:, 0], got[:, 2] / 2)
    assert not readout(values[:, :0], weights[..., :0], alpha=.5).any()
    assert not readout(values, weights, alpha=.5, confidence=torch.zeros(1, 3, 1)).any()


def test_hidden_rows_have_no_effect_on_values_or_gradients():
    values = torch.randn(2, 4, 2304, requires_grad=True)
    weights = torch.rand(2, 2, 4, requires_grad=True)
    confidence = torch.full((2, 2, 1), .8, requires_grad=True)
    mask = torch.tensor([[True, False, False, True], [False, True, True, False]])
    delta = readout(values, weights, alpha=.5, mask=mask, confidence=confidence)
    changed = values.detach().masked_fill(~mask[..., None], -1e9)
    torch.testing.assert_close(delta, readout(changed, weights, alpha=.5, mask=mask, confidence=confidence))
    delta[..., 3].sum().backward()
    assert not values.grad[~mask].any()
    assert not weights.grad.masked_select(~mask[:, None]).any()
    for x in (values, weights, confidence):
        assert x.grad.isfinite().all() and x.grad.abs().sum() > 0


def test_zero_gate_has_no_effect_but_can_learn():
    alpha = torch.tensor(0.0, requires_grad=True)
    delta = readout(torch.ones(1, 2, 2304), torch.ones(1, 3, 2), alpha=alpha)
    assert not delta.any()
    delta.sum().backward()
    assert alpha.grad.isfinite() and alpha.grad > 0


def test_fused_matches_cached_values_and_gradients():
    rng = torch.Generator().manual_seed(82)
    values = torch.randn(2, 5, 1024, generator=rng, requires_grad=True)
    matrix = (torch.randn(1024, 2304, generator=rng) / 32).requires_grad_()
    weights = torch.rand(2, 3, 4, 5, generator=rng, requires_grad=True)
    opts = dict(alpha=.7, mask=torch.rand(2, 4, 5, generator=rng) > .3)
    fused = readout(values, weights, projection=matrix, **opts)
    cached = readout(preproject(values, matrix), weights, **opts)
    torch.testing.assert_close(fused, cached, atol=4e-6, rtol=1e-5)
    params = (values, matrix, weights)
    a = torch.autograd.grad(fused[..., :3].sum(), params)
    b = torch.autograd.grad(cached[..., :3].sum(), params)
    for x, y in zip(a, b):
        torch.testing.assert_close(x, y, atol=5e-6, rtol=1e-5)
        assert x.isfinite().all() and x.abs().sum() > 0


def test_bf16_output_and_cache_precision():
    values = torch.ones(1, 1, 1024, dtype=torch.bfloat16)
    matrix = torch.ones(1024, 2304) / 1024
    weights = torch.ones(1, 1, 1)
    cached = preproject(values, matrix)
    direct = readout(cached, weights, alpha=1.)
    fused = readout(values, weights, projection=matrix, alpha=1.)
    assert direct.dtype == fused.dtype == cached.dtype == values.dtype
    torch.testing.assert_close(fused, direct)


def test_refuse_implicit_projection_or_broadcast():
    weights = torch.ones(1, 2, 4)
    values = torch.ones(1, 4, 2304)
    with pytest.raises(ValueError, match="2304"):
        readout(values[..., :1024], weights, alpha=.1)
    with pytest.raises(ValueError, match="mask"):
        readout(values, weights, alpha=.1, mask=torch.ones(1, 4))
    with pytest.raises(ValueError, match="confidence"):
        readout(values, weights, alpha=.1, confidence=torch.ones(1, 2))
    with pytest.raises(ValueError, match="projection"):
        readout(values, weights, alpha=.1, projection=torch.ones(1024, 10))


def test_timing_harness_with_stubbed_clock(monkeypatch):
    from hippo_encoder_v2 import benchmark

    clock = iter(range(0, 100_000_000, 1_000_000))
    monkeypatch.setattr(benchmark, "perf_counter_ns", lambda: next(clock))
    source = torch.ones(1, 3, 1024)
    direct = torch.ones(1, 2, 2304)
    report = benchmark.benchmark_readout(
        source, torch.ones(1, 1, 3), torch.ones(1024, 2304) / 1024,
        direct, torch.ones(1, 1, 2), warmup=0, repeats=1,
    )
    assert report["median_ms"] == dict(fused_read=1., cached_read=1., direct_read=1., cache_write=1.)
    assert report["cached_max_abs_error"] == 0
    assert report["payload_bytes"]["direct"] == direct.nbytes
