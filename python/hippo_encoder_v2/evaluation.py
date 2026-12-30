"""Forced-choice semantic intervention diagnostic, independent of teacher matching."""
import numpy as np
import torch

from .inkling import WIDTH
from .pilot import injected_scores
from .student import DEFAULT_CAPACITY


@torch.no_grad()
def teacher_node(worker, propositions, *, capacity=DEFAULT_CAPACITY):
    """Diagnostic using independently supplied memory facts, without a student.

    Input is the entire memory's decomposition, fixed before selecting a prompt.
    This privileged condition must be reported separately from encoder quality.
    """
    if (not isinstance(propositions, (list, tuple)) or not 1 <= len(propositions) <= capacity
            or any(not isinstance(s, str) or not s.strip() for s in propositions)):
        raise ValueError(f"Expected 1–{capacity} complete memory propositions")
    nodes = torch.zeros(1, 2 + len(propositions), WIDTH)
    presence = torch.full((1, len(propositions)), 20.0)
    for i, text in enumerate(propositions):
        v = torch.from_numpy(worker.capture(text).states[-1])
        rms = v.square().mean().sqrt()
        if not torch.isfinite(rms) or rms <= 0:
            raise ValueError("Invalid teacher activation")
        nodes[0, i + 2] = v / rms
    return nodes, presence


@torch.no_grad()
def intervention(worker, prompt, pair, unrelated, *, alpha):
    """One fixed prompt, two opposing memories, and one unrelated node.

    This test measures utility given supplied memory, excluding live retrieval.
    Scoring labels are deliberately absent from this function.
    """
    if not np.isfinite(alpha) or alpha == 0 or len(pair) != 2:
        raise ValueError("Expected two opposing memories and a nonzero intervention")
    result = {}
    for name, (nodes, presence) in zip(("first", "second", "unrelated"), (*pair, unrelated)):
        base, scores = injected_scores(worker, prompt, nodes, presence, alpha=alpha)
        if not np.array_equal(result.setdefault("absent", base), base):
            raise ValueError("Prompt logits changed across memory controls")
        result[name] = scores
    return result


def choice_outcomes(result, choices):
    """Both worlds must answer correctly. Ties lose even on the controls."""
    a, b = choices
    if (a == b or any(type(i) is not int or i < 0 for i in choices)
            or set(result) != {"absent", "first", "second", "unrelated"}):
        raise ValueError("Expected distinct answer token IDs and all four conditions")
    values = np.stack([result[k] for k in ("first", "second", "absent", "unrelated")])
    if values.ndim != 2 or max(a, b) >= values.shape[1] or not np.isfinite(values).all():
        raise ValueError("Malformed logits or invalid answer IDs")
    margins = values[:, a].astype(np.float64) - values[:, b]
    x, y, absent, unrelated = margins
    # An identical prompt with no memory cannot answer both worlds correctly.
    return dict(both=bool(x > 0 > y), both_swapped=bool(y > 0 > x),
                accuracy=float(np.mean([x > 0, y < 0])),
                swapped=float(np.mean([y > 0, x < 0])),
                absent=0.5 * float(absent != 0), unrelated=0.5 * float(unrelated != 0),
                prompt_shift=float(abs(unrelated - absent)),
                signed_effect=float((x-y)/2))


def paired_interval(groups, treatment, control, *, seed=1701):
    """Equal family weights, with resampling over independent family groups."""
    x, y = np.asarray(treatment, dtype=float), np.asarray(control, dtype=float)
    if (x.shape != (len(groups),) or x.shape != y.shape or not np.isfinite(x-y).all()
            or any(not isinstance(g, str) or not g.strip() for g in groups)):
        raise ValueError("Need aligned, finite, paired outcomes grouped by family")
    names, idx = np.unique(groups, return_inverse=True)
    n = len(names)
    if n < 2:
        raise ValueError("Need at least two independent groups")
    means = np.bincount(idx, weights=x-y) / np.bincount(idx)
    rng = np.random.default_rng(seed)
    # Keep peak temporary storage bounded for larger panels.
    samples = np.concatenate([rng.choice(means, (100, n)).mean(axis=1) for _ in range(50)])
    return dict(groups=n, difference=float(means.mean()), ci95=np.quantile(samples, [.025, .975]).tolist())
