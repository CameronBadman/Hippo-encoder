"""Readout-only latency benchmark on caller-provided tensors.

Time the same queries with read-time projection, cached write-time projection
and a native 2304-wide bank. Excludes retrieval, encoding and Inkling execution.
No device or test data is selected on import.
"""

from statistics import median
from time import perf_counter_ns

import torch
from torch import Tensor

from .bridge import preproject, readout


@torch.inference_mode()
def benchmark_readout(
    values: Tensor,
    weights: Tensor,
    projection: Tensor,
    direct_values: Tensor,
    direct_weights: Tensor,
    *,
    mask: Tensor | None = None,
    direct_mask: Tensor | None = None,
    confidence: Tensor | None = None,
    alpha: float = 1.0,
    warmup: int = 5,
    repeats: int = 25,
) -> dict:
    """Compare warm median latency, including stored-value casts and masking.

    The two banks may have different memory lengths. Use matching batch sizes,
    head counts and query lengths. The write cost is measured separately and
    the cache is built just once for the timed read path.
    """
    if warmup < 0 or repeats < 1:
        raise ValueError("warmup must be nonnegative and repeats must be positive")
    if values.device.type not in ("cpu", "cuda"):
        raise ValueError("timing supports CPU and CUDA only")
    if (values.device != direct_values.device or values.dtype != direct_values.dtype
            or weights.shape[:-1] != direct_weights.shape[:-1]
            or weights.dtype != direct_weights.dtype):
        raise ValueError("banks must match on device, precision and query shape")
    if alpha == 0:
        raise ValueError("benchmark requires a nonzero gate")

    def write():
        return preproject(values, projection)

    cached = write()
    common = dict(alpha=alpha, confidence=confidence)
    jobs = {
        "fused_read": lambda: readout(values, weights, projection=projection, mask=mask, **common),
        "cached_read": lambda: readout(cached, weights, mask=mask, **common),
        "direct_read": lambda: readout(direct_values, direct_weights, mask=direct_mask, **common),
        "cache_write": write,
    }
    fused = jobs["fused_read"]()
    cached_delta = jobs["cached_read"]()
    direct = jobs["direct_read"]()
    for result in (fused, cached_delta, direct):
        if not torch.isfinite(result).all() or not result.any():
            raise ValueError("benchmark requires finite nonzero memory responses")

    def sync():
        if values.is_cuda:
            torch.cuda.synchronize(values.device)

    samples = {name: [] for name in jobs}
    sync()
    for i in range(warmup + repeats):
        for name, job in jobs.items():
            start = perf_counter_ns()
            job()
            sync()
            if i >= warmup:
                samples[name].append((perf_counter_ns() - start) / 1e6)
    return {
        "device": str(values.device),
        "dtype": str(values.dtype),
        "weights_shape": list(weights.shape),
        "direct_weights_shape": list(direct_weights.shape),
        "warmup": warmup,
        "repeats": repeats,
        "median_ms": {name: median(times) for name, times in samples.items()},
        "payload_bytes": {"fused": values.nbytes, "cached": cached.nbytes, "direct": direct_values.nbytes},
        "cached_max_abs_error": float((fused.float() - cached_delta.float()).abs().max()),
    }
