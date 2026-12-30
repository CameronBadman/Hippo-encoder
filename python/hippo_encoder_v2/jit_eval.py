"""Frozen-gallery diagnostics. Infer and commit all views before supplying their truths."""
from itertools import combinations
from statistics import mean

import numpy as np
import torch
from torch.nn import functional as F

from .jit_source import digest, encode, require


def choices(nodes, gallery, canonical, *, collapse=False):
    """Nodes are compacted per example. Rows of both galleries share meaning IDs."""
    require(nodes.ndim == 2 and len(nodes) > 2 and gallery.ndim == 2
            and len(gallery) > 2 and gallery.shape == canonical.shape
            and nodes.shape[1] == gallery.shape[1], "invalid gallery or node")
    slots = nodes[2:].detach().cpu().float()
    if collapse:
        slots = slots.mean(0, keepdim=True).expand_as(slots)
    matrices = [slots, gallery.detach().cpu().float(), canonical.detach().cpu().float()]
    require(all(torch.isfinite(x).all() and (x.norm(dim=1) > 0).all() for x in matrices),
            "invalid vectors")
    x, g, c = (F.normalize(t, dim=1) for t in matrices)
    best, index = (x @ g.T).topk(2)
    ids = index[:, 0].masked_fill(best[:, 0] == best[:, 1], -1)
    return dict(ids=ids.tolist(), scores=(x @ c.T).tolist())


def commit_views(predictions, gallery, canonical):
    """No answer, evidence, length or counterfactual labels are available here."""
    views = {name: choices(node, gallery, canonical) | {"fallback": fallback}
             for name, (node, fallback) in predictions.items()}
    return views, digest(encode(views))


def score(prediction, truth):
    # The independent annotation maps supported meaning IDs to false alternatives.
    ids, scores = prediction["ids"], prediction["scores"]
    gold = set(truth)
    require(ids and gold and len(ids) == len(scores), "empty or malformed view")
    hits, supported, margins, cosines = set(), 0, [], []
    for idx, row in zip(ids, scores):
        require(-1 <= idx < len(row) and np.isfinite(row).all(), "bad score row")
        for k, alternatives in truth.items():
            require(0 <= k < len(row) and len(set(alternatives)) >= 2
                    and not gold.intersection(alternatives) and min(alternatives) >= 0
                    and max(alternatives) < len(row), "invalid false candidate")
        if idx in gold:
            supported += 1
            margin = row[idx] - max(row[k] for k in truth[idx])
            margins.append(margin)
            cosines.append(row[idx])
            if margin > 0:
                hits.add(idx)
    n, h, t = len(ids), len(hits), len(gold)
    return dict(length=t, count=n, exact=int(n == t), mae=abs(n-t),
                fallback=int(prediction["fallback"]), grounding=supported/n,
                precision=h/n, recall=h/t, f1=2*h/(n+t), complete=int(n == h == t),
                recovered=sorted(hits), margin=margins, canonical_cosine=cosines)


def family(views, commitment, labels):
    """View names use base/edit/swap with the same wording-order index."""
    require(digest(encode(views)) == commitment and views.keys() == labels.keys(),
            "predictions changed or incomplete")
    n = len(labels["base0"])
    require(1 <= n <= 4, "unsupported length")
    kinds = ["base"] + (["edit"] if n > 1 else []) + (["swap"] if n == 2 else [])
    indices = range(2 if n == 1 else 4)
    require(set(labels) == {k+str(i) for k in kinds for i in indices}, "missing crossed views")
    for kind in kinds:
        require(all(len(labels[kind+str(i)]) == n and
                    set(labels[kind+str(i)]) == set(labels[kind+"0"]) for i in indices),
                "wording changed facts")
    if n > 1:
        require(len(labels["base0"].keys() & labels["edit0"].keys()) == n-1, "invalid edit")
    if n == 2:
        require(not labels["base0"].keys() & labels["swap0"].keys(), "invalid swap")
    result = {k: score(views[k], labels[k]) for k in views}
    out = {k: mean(r[k] for r in result.values()) for k in
           ("exact", "mae", "fallback", "grounding", "precision", "recall", "f1", "complete")}
    pairs = [(result[k+str(i)], result[k+str(j)]) for k in kinds for i,j in combinations(indices, 2)]
    out.update(length=n, agreement=mean(a["recovered"] == b["recovered"] for a,b in pairs),
               both_correct=mean(a["complete"] * b["complete"] for a,b in pairs), views=result)
    for kind in kinds[1:]:
        out[kind] = mean(result["base"+str(i)]["complete"] * result[kind+str(i)]["complete"]
                         for i in indices)
    return out


def decision(arms):
    """One row per family per arm. The best comparison is reselected in every resample."""
    order = ("trained", "untrained", "collapsed")
    require(set(arms) == set(order), "missing control")
    trained = arms["trained"]
    require(all(arms[a].keys() == trained.keys() and
                all(arms[a][k]["length"] == v["length"] for k,v in trained.items())
                for a in order), "unpaired families")
    groups = [[k for k,v in trained.items() if v["length"] == n] for n in range(1,5)]
    require(len(trained) == 128 and all(len(g) == 32 for g in groups), "wrong evaluation panel")
    keys = sorted(sum(groups[1:], []))
    matrix = np.array([[arms[a][k]["f1"] for a in order] for k in keys], dtype=np.float64)
    require(np.isfinite(matrix).all() and ((0 <= matrix) & (matrix <= 1)).all(), "invalid F1")
    scores = matrix.mean(0)
    gain = scores[0] - max(scores[1:])
    samples = np.random.default_rng(1701).integers(len(keys), size=(5000, len(keys)))
    means = matrix[samples].mean(1)
    ci = np.quantile(means[:,0]-means[:,1:].max(1), [.025,.975])
    counts = [mean(trained[k]["exact"] for k in group) for group in groups]
    edit = mean(trained[k]["edit"] for k in keys)
    ok = scores[0] >= .70 and gain >= .10 and ci[0] > 0 and min(counts) >= .70 and edit >= .60
    return dict(decision="REVIEW" if ok else "HOLD", f1=dict(zip(order, scores.tolist())),
                gain=float(gain), ci95=ci.tolist(), exact_by_length=counts, single_edit=edit)
