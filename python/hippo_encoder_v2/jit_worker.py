"""Local-files-only segment operations for the Training operator. No remote credentials."""
import io
import json
from pathlib import Path
import random

import numpy as np
import torch

from . import inkling, pilot
from .jit_data import token_digest
from .jit_source import digest, encode, require
from .student import Student
from .snapshot import SNAPSHOT_SHA, read, sha, verify_snapshot

FIT = dict(seed=1701, batch=16, lr=3e-4, weight_decay=.01, clip=1., max_updates=625,
           precision="bf16-backbone/fp32-readout", schedule="constant")


def load_payload(raw, expected):
    require(digest(raw) == expected, "payload digest mismatch")
    items = json.loads(raw)
    require(0 < len(items) <= 10000 and len(items) % FIT["batch"] == 0, "incomplete batch")
    seen = set()
    for item in items:
        require(set(item) == {"group", "sentence", "atoms", "token_hashes"}
                and isinstance(item["atoms"], list) and 1 <= len(item["atoms"]) <= 62
                and len(item["atoms"]) == len(item["token_hashes"]), "unexpected fields or count")
        for text in [item["group"], item["sentence"], *item["atoms"]]:
            require(isinstance(text, str) and text.strip() and "\0" not in text, "missing text")
        require(item["sentence"] not in seen and len(set(item["atoms"])) == len(item["atoms"]),
                "duplicate supervision")
        seen.add(item["sentence"])
    return [items[i:i+FIT["batch"]] for i in range(0, len(items), FIT["batch"])]


def observations(batch):
    return [pilot.Observation(r["group"], r["sentence"], tuple(r["atoms"])) for r in batch]


def teacher_key(binary, environment_sha):
    return digest(encode(dict(gguf=inkling.SHA256, helper=sha(Path(binary)),
                              wrapper=sha(Path(inkling.__file__)), capture=sha(Path(__file__)),
                              pilot=sha(Path(pilot.__file__)), environment=environment_sha,
                              site=vars(inkling.Site()), token="last", add_special=True,
                              parse_special=False, ctx=512)))


def capture_batch(worker, batch, teacher):
    require(worker.site == inkling.Site() and worker.ctx == 512, "capture site mismatch")
    rows = observations(batch)
    for item in batch:
        for fact, expected in zip(item["atoms"], item["token_hashes"], strict=True):
            ids = worker.capture(fact, tokenize_only=True)
            require(token_digest(ids) == expected, "host and worker tokenizers disagree")
    out = pilot.targets(rows, worker=worker)
    require(out.vectors.shape[-1] == inkling.WIDTH and torch.isfinite(out.vectors).all()
            and (out.vectors.norm(dim=-1)[out.mask] > 0).all(), "bad teacher state")
    return pilot.TargetBatch(out.batch_key, teacher, out.vectors, out.mask)


def capture_segment(batches, indices, directory, binary, weights, environment_sha, expected_teacher):
    """Call in the capture process. Pass returned file digests to the fit process."""
    key = teacher_key(binary, environment_sha)
    require(key == expected_teacher, "teacher implementation drift")
    artifacts = {}
    with inkling.VarLoop(binary, weights, gpu_layers=99) as worker:
        fixture = "The parcel arrived."
        x = worker.check_site(fixture)
        y = worker.capture(fixture)
        require(np.array_equal(x.ids, y.ids) and np.array_equal(x.states, y.states),
                "capture replay mismatch")
        for i in indices:
            path = Path(directory) / f"{i}.safetensors"
            gold = capture_batch(worker, batches[i], key)
            gold.save(path)
            artifacts[i] = sha(path)
    return artifacts


def initialize(encoder, snapshot, device):
    from transformers import AutoTokenizer
    require(sha(Path(snapshot)) == SNAPSHOT_SHA, "wrong snapshot")
    verify_snapshot(Path(encoder), read(Path(snapshot)))
    tokenizer = AutoTokenizer.from_pretrained(encoder, local_files_only=True, trust_remote_code=False)
    seed = FIT["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    student = Student.from_local(encoder, dtype=torch.bfloat16).to(device)
    # Model loading may consume RNG. Recreate the readout at the specified seed.
    torch.manual_seed(seed)
    student.readout = type(student.readout)(inkling.WIDTH, 8, 62).float().to(device)
    return student, tokenizer


def optimizer(student):
    require(not any(p.requires_grad for p in student.backbone.parameters())
            and all(p.dtype == torch.float32 for p in student.readout.parameters()), "wrong trainable scope")
    return torch.optim.AdamW(student.readout.parameters(), lr=FIT["lr"], weight_decay=FIT["weight_decay"])


def checkpoint(student, opt, run, cursor):
    np_state = np.random.get_state()
    state = dict(readout=student.readout.state_dict(), optimizer=opt.state_dict(),
                 run=run, fit=FIT, step=cursor, next_batch=cursor, python=random.getstate(),
                 numpy=(np_state[0], np_state[1].tolist(), *np_state[2:]),
                 cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all() if
                 next(student.parameters()).is_cuda else [])
    buf = io.BytesIO()
    torch.save(state, buf)
    return buf.getvalue()


def restore(student, opt, run, raw, expected, cursor):
    require(digest(raw) == expected, "checkpoint digest mismatch")
    state = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
    require(state["run"] == run and state["fit"] == FIT and state["next_batch"] == state["step"]
            == cursor and 0 <= cursor <= FIT["max_updates"], "checkpoint or cursor drift")
    student.readout.load_state_dict(state["readout"], strict=True)
    opt.load_state_dict(state["optimizer"])
    random.setstate(state["python"])
    kind, keys, *rest = state["numpy"]
    np.random.set_state((kind, np.array(keys, dtype=np.uint32), *rest))
    torch.set_rng_state(state["cpu"])
    require(len(state["cuda"]) == (torch.cuda.device_count() if next(student.parameters()).is_cuda else 0),
            "GPU topology changed")
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def fit_segment(student, tokenizer, batches, directory, artifacts, teacher, manifest,
                *, start=0, resume=None):
    """Run only the next complete batches. Host commits cursor after durable round trip."""
    student.train()
    opt = optimizer(student)
    run = dict(manifest=manifest, teacher=teacher, snapshot=SNAPSHOT_SHA,
               batches=[pilot._batch_key(observations(batch)) for batch in batches])
    end = start + len(artifacts)
    require(0 <= start < end <= len(batches) <= FIT["max_updates"]
            and all(len(b) == FIT["batch"] for b in batches)
            and sorted(artifacts) == list(range(start, end)), "invalid segment")
    require((resume is None) == (start == 0), "missing or unexpected resume")
    if resume is not None:
        restore(student, opt, run, *resume, start)
    stats = []
    for i in range(start, end):
        path = Path(directory) / f"{i}.safetensors"
        require(sha(path) == artifacts[i], "target digest mismatch")
        rows = observations(batches[i])
        gold = pilot.TargetBatch.load(path, rows, teacher)
        loss = pilot.component_loss(student, tokenizer, rows, gold)
        norm = pilot.update(loss, opt, max_norm=FIT["clip"])
        stats.append(dict(step=i+1, loss=loss.item(), grad_norm=norm))
        del gold, loss
        path.unlink()
    raw = checkpoint(student, opt, run, end)
    restore(student, opt, run, raw, digest(raw), end)
    return raw, stats


@torch.no_grad()
def predict(student, tokenizer, passages):
    """No reference inputs. Return individually compact, unpadded CPU nodes."""
    student.eval()
    nodes, logits = pilot.encode_sources(student, tokenizer, passages)
    out = []
    for node, scores in zip(nodes, logits):
        n = int(torch.isfinite(scores).sum())
        require(n and torch.isfinite(node[:2+n]).all(), "invalid prediction")
        out.append((node[:2+n].float().cpu().clone(), bool((scores <= 0).all())))
    return out
