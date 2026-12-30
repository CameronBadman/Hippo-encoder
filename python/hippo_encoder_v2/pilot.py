"""In-process training components for the operator. No data fetch or job launcher."""
from dataclasses import dataclass
import hashlib
import json
import unicodedata

import torch
from torch import nn
from torch.nn import functional as F

from .bridge import readout
from .inkling import Site, WIDTH
from .student import DEFAULT_CAPACITY, distillation_loss


@dataclass(frozen=True)
class Observation:
    """Reviewed training source and decompositions. Groups include near-duplicate families."""
    group: str
    sentence: str
    atoms: tuple[str, ...]


def _fingerprint(text):
    normal = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    return hashlib.sha256(normal.encode()).hexdigest()


def reviewed_rows(rows, *, excluded_groups, excluded_hashes, capacity=DEFAULT_CAPACITY):
    """Consume an audited manifest joined to Atomic WikiSplit or other source rows.

    The entailed flag alone cannot admit a row. The caller supplies independent
    review, group assignments, and non-secret exclusion fingerprints.
    """
    seen, accepted = set(), []
    for row in rows:
        if row.get("split") != "train" or row.get("reviewed") is not True:
            raise ValueError("Expected independently reviewed training inputs")
        if "entailed" in row and row["entailed"] is not True:
            raise ValueError("Failed entailment screen")
        text, group, atoms = row["sentence"], row["group"], row["atoms"]
        if not isinstance(atoms, (tuple, list)) or not 1 <= len(atoms) <= capacity:
            raise ValueError("Invalid proposition count")
        if any(not isinstance(s, str) or not s.strip() for s in (text, group, *atoms)):
            raise ValueError("Missing text, source group or proposition")
        key = _fingerprint(text)
        parts = {_fingerprint(a) for a in atoms}
        if len(parts) != len(atoms) or key in seen:
            raise ValueError("Duplicate observation or repeated proposition")
        if group in excluded_groups or (parts | {key}) & excluded_hashes:
            raise ValueError("Excluded group or text")
        seen.add(key)
        accepted.append(Observation(group, text, tuple(atoms)))
    if not accepted:
        raise ValueError("No reviewed inputs")
    return accepted


def tokenize(tokenizer, texts, device, max_length=512):
    batch = tokenizer(list(texts), padding=True, truncation=False, return_tensors="pt")
    ids, mask = batch["input_ids"], batch["attention_mask"]
    if ids.size(1) > max_length:
        raise ValueError("Source too long for this pilot. Do not truncate")
    return ids.to(device), mask.to(device)


def _batch_key(rows):
    payload = [[r.group, r.sentence, r.atoms] for r in rows]
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest()


@dataclass(frozen=True)
class TargetBatch:
    batch_key: str
    teacher: str
    vectors: torch.Tensor
    mask: torch.Tensor

    def save(self, path):
        from safetensors.torch import save
        data = save({"vectors": self.vectors, "mask": self.mask},
                    metadata={"source": self.batch_key, "teacher": self.teacher})
        with open(path, "xb") as stream:
            stream.write(data)

    @classmethod
    def load(cls, path, rows, teacher):
        from safetensors import safe_open
        with safe_open(path, framework="pt", device="cpu") as stream:
            meta = stream.metadata()
            if meta != {"source": _batch_key(rows), "teacher": teacher}:
                raise ValueError("Cache does not match teacher or source batch")
            return cls(meta["source"], teacher, stream.get_tensor("vectors"), stream.get_tensor("mask"))


@torch.no_grad()
def targets(rows, *, worker=None, control=None, capacity=DEFAULT_CAPACITY):
    """One direction per atom. Neither questions nor candidate answers enter this path.

    For the matched control supply (student, tokenizer, snapshot_id). The ID
    must identify both frozen model and tokenizer, including any local changes.
    """
    if not rows or (worker is None) == (control is None):
        raise ValueError("Choose one target source and a nonempty batch")
    atoms = [atom for r in rows for atom in r.atoms]
    counts = [len(r.atoms) for r in rows]
    if min(counts) < 1 or max(counts) > capacity:
        raise ValueError(f"Every observation needs 1–{capacity} distinct propositions")
    if worker is not None:
        from .inkling import SHA256
        teacher = f"{SHA256}:{worker.site}:last"
        vectors = torch.stack([torch.from_numpy(worker.capture(a).states[-1].copy()) for a in atoms])
    else:
        student, tokenizer, snapshot_id = control
        if not isinstance(snapshot_id, str) or not snapshot_id.strip():
            raise ValueError("Missing control snapshot identity")
        teacher = f"{snapshot_id}:mean"
        ids, mask = tokenize(tokenizer, atoms, next(student.parameters()).device, student.max_length)
        states = student.backbone(input_ids=ids, attention_mask=mask, return_dict=True).last_hidden_state
        vectors = (states.float() * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
    padded = nn.utils.rnn.pad_sequence(vectors.float().cpu().split(counts), batch_first=True)
    valid = torch.arange(max(counts))[None, :] < torch.tensor(counts)[:, None]
    return TargetBatch(_batch_key(rows), teacher, padded, valid)


def encode_sources(student, tokenizer, texts):
    """Student inference consumes only the original source, including any upstream dates."""
    device = next(student.parameters()).device
    ids, mask = tokenize(tokenizer, texts, device, student.max_length)
    return student(ids, mask)


def component_loss(student, tokenizer, rows, gold):
    """Pretraining loss. Gold is the output of targets for this same ordered batch."""
    if gold.batch_key != _batch_key(rows):
        raise ValueError("Targets differ from source batch")
    expected, valid = gold.vectors, gold.mask
    if valid.sum(1).tolist() != [len(r.atoms) for r in rows]:
        raise ValueError("Inconsistent target counts")
    ids, mask = tokenize(tokenizer, (r.sentence for r in rows),
                         next(student.parameters()).device, student.max_length)
    nodes, presence = student.candidates(ids, mask)
    return distillation_loss(nodes, presence, expected.to(nodes.device), valid.to(nodes.device))


def _propositions(nodes, presence):
    """Remove sentinels and exclude batch padding before any scoring."""
    if (nodes.ndim != 3 or nodes.size(1) < 3 or
            presence.shape != (nodes.size(0), nodes.size(1) - 2)):
        raise ValueError("Expected two sentinels and one logit per proposition")
    valid = ~torch.isneginf(presence)
    if not valid.any(1).all() or not torch.isfinite(presence[valid]).all():
        raise ValueError("Expected at least one finite proposition per node and -inf padding")
    return nodes[:, 2:].masked_fill(~valid.unsqueeze(-1), 0), valid


def fact_scores(nodes, presence, candidates):
    """Score complete proposition candidates against active slots without oracle slot IDs."""
    if candidates.ndim != 3 or candidates.shape[0] != nodes.shape[0] or candidates.size(2) != nodes.size(2):
        raise ValueError("Expected [batch, propositions, width]")
    values, _ = _propositions(nodes, presence)
    sims = F.normalize(values.float(), dim=-1) @ F.normalize(
        candidates.detach().float(), dim=-1).transpose(-1, -2)
    return (sims + F.logsigmoid(presence.float()).unsqueeze(-1)).amax(1)


def binding_loss(nodes, presence, correct, swapped, *, margin=0.05):
    """Mid-training. Both sides of a verified assignment swap must be supplied.

    Each row has two worlds and the same facts expressed in matched styles.
    Supply [families, 2 worlds, facts, D] correct and incorrect targets.
    Unchanged facts remain supervised separately by component_loss.
    """
    if (correct.ndim != 4 or correct.shape != swapped.shape or correct.size(1) != 2
            or correct.size(2) == 0 or nodes.size(0) != 2 * correct.size(0)):
        raise ValueError("Require both assignments of every family")
    if not torch.equal(correct.flip(1), swapped) or (correct == swapped).all(-1).any():
        raise ValueError("Expect paired opposing worlds with changed facts only")
    pos = fact_scores(nodes, presence, correct.flatten(0, 1))
    neg = fact_scores(nodes, presence, swapped.flatten(0, 1))
    return (margin - pos + neg).relu().mean()


def memory_delta(query, nodes, presence, *, alpha, visible=None):
    """Single-node diagnostic. Return a direct-width last-position residual.

    Use the prompt alone for attention. No knowledge of the requested answer,
    category, matching assignment, or target proposition count is required.
    """
    if (query.ndim != 3 or query.shape[1:] != (1, WIDTH) or nodes.ndim != 3 or
            nodes.size(0) != query.size(0) or nodes.size(2) != WIDTH):
        raise ValueError("Expected one prompt position and a full V2 node per example")
    values, valid = _propositions(nodes, presence)
    if visible is not None:
        if visible.shape != presence.shape or visible.dtype != torch.bool:
            raise ValueError("Expected a boolean mask over proposition slots")
        valid = valid & visible
        values = values.masked_fill(~valid.unsqueeze(-1), 0)
    score = F.normalize(query.float(), dim=-1) @ F.normalize(values.float(), dim=-1).transpose(1, 2)
    score = 10 * score + F.logsigmoid(presence.float())[:, None, :]
    score = score.masked_fill(~valid[:, None], -torch.inf)
    score = torch.where(valid.any(-1)[:, None, None], score, 0.0)
    return readout(values, score.softmax(-1), alpha=alpha, mask=valid)


def injected_scores(worker, prompt, nodes, presence, *, alpha):
    """Q8 inference at a single site. Return unmodified and injected next-token logits."""
    import numpy as np
    if nodes.size(0) != 1:
        raise ValueError("Each Q8 prefill takes exactly one memory node")
    base = worker.capture(prompt)
    q = torch.as_tensor(base.states[-1:], device=nodes.device)[None]
    with torch.no_grad():
        delta = memory_delta(q, nodes, presence, alpha=alpha)
    residual = np.zeros_like(base.states)
    residual[-1] = delta[0, 0].float().cpu().numpy()
    result = worker.capture(base.ids, delta=residual)
    if not np.array_equal(base.states, result.states):
        raise ValueError("Pre-addition capture changed on replay")
    return base.logits, result.logits


def post_loss(model, prompt_ids, nodes, presence, answer_ids, *, alpha, site=Site()):
    """One-token train-only answer loss through a frozen Inkling2LoopForCausalLM.

    Use unpadded prompts, no cached generation and no activation checkpointing.
    GGUF inference is deliberately separate from this differentiable path.
    """
    if model.training or any(p.requires_grad for p in model.parameters()) or getattr(model, "is_activation_checkpointing", False):
        raise ValueError("Expected a frozen eval-mode recipient without checkpointing")
    if model.config.loop_num_passes != site.passes or prompt_ids.ndim != 2 or not prompt_ids.size(1):
        raise ValueError("Inconsistent pass count or missing prompt")
    count = 0

    def inject(_layer, _args, out):
        nonlocal count
        count += 1
        if count != site.visit:
            return out
        delta = memory_delta(out[:, -1:], nodes, presence, alpha=alpha)
        return torch.cat((out[:, :-1], out[:, -1:] + delta.to(out)), dim=1)

    handle = model.model.layers[site.layer].register_forward_hook(inject)
    try:
        logits = model(input_ids=prompt_ids, use_cache=False, logits_to_keep=1).logits[:, -1].float()
    finally:
        handle.remove()
    if count != site.passes:
        raise RuntimeError("Unexpected VarLoop visit count")
    if (answer_ids < 0).any():
        raise ValueError("Expected a single answer token per example")
    return F.cross_entropy(logits, answer_ids)


def update(loss, optimizer, *, max_norm=1.0):
    """One operator-owned update. The caller applies training control before dispatch."""
    if loss.ndim or not torch.isfinite(loss):
        raise ValueError("Expected finite scalar loss")
    params = [p for group in optimizer.param_groups for p in group["params"]]
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = nn.utils.clip_grad_norm_(params, max_norm, error_if_nonfinite=True)
    if norm == 0:
        raise RuntimeError("No learning signal")
    optimizer.step()
    return float(norm)
