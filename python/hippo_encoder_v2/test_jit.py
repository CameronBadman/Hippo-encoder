"""Offline fixtures only. No external data, model, remote storage or accelerator."""
import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from . import inkling
from .jit_source import digest, encode, reference, resolve
from .jit_data import MODEL, Producer, RUBRIC, parse, stage, token_digest, check_review, put_verified
from .jit_worker import capture_batch, fit_segment, load_payload, predict
from .student import Student


class Store(dict):
    def put(self, key, data):
        self[key] = data


def fixture(i):
    name = f"Quay{i}"
    a = f"{name} opened on 2024-02-11 UTC."
    b = f"{name} may close tomorrow."
    doc = f"d{i}"
    raw = ("Été. " + a + " " + b).encode()
    ref = reference(doc, len("Été. ".encode()), len(raw), (a+" "+b).encode())
    response = dict(model=MODEL, finish_reason="stop",
                    content=json.dumps([dict(fact=s, evidence=[s]) for s in (a, b)]))
    return doc, raw, ref, response


def review(record):
    return dict(method="independent-agent", reviewer="fixture", record_sha256=digest(encode(record)),
                checks=dict.fromkeys(RUBRIC, True),
                times=[dict(text="2024-02-11", zone="UTC", precision="day", uncertainty=None),
                       dict(text="tomorrow", zone=None, precision="unresolved", uncertainty=None)])


def ids(text):
    return list(text.encode())


def producer(tmp_path, size=1, exclude=lambda *args: None):
    examples = [fixture(i) for i in range(size)]
    docs = {doc: raw for doc, raw, *_ in examples}
    approved = [(ref, doc) for doc, _, ref, _ in examples]
    return Producer(tmp_path/"log.sqlite", docs, approved, source_tokens=ids,
                    fact_tokens=ids, exclude=exclude), examples


def test_archive_replay_and_review(tmp_path):
    p, [(doc, raw, ref, response)] = producer(tmp_path)
    def send(body):
        assert body["messages"][-1]["content"] == resolve(p.docs, ref)
        return response
    r = p.generate(ref, send)
    assert r["parts"][0]["spans"][0][0] == 0
    with pytest.raises(ValueError):
        p.publish([ref], Store())
    for key in RUBRIC:
        bad = review(r)
        bad["checks"][key] = False
        with pytest.raises(ValueError):
            p.admit(ref, bad)
    for bad_time in [dict(text="2024-03-11"), dict(zone="GMT")]:
        bad = review(r)
        bad["times"][0].update(bad_time)
        with pytest.raises(ValueError):
            p.admit(ref, bad)
    for value in ["2024-02-11", " UTC"]:
        bad = copy.deepcopy(r)
        bad["parts"][0]["fact"] = bad["parts"][0]["fact"].replace(value, "")
        with pytest.raises(ValueError):
            check_review(bad, review(bad))
    swapped = review(r)
    swapped["times"].reverse()
    with pytest.raises(ValueError):
        p.admit(ref, swapped)
    p.admit(ref, review(r))
    p.db.close()
    p, _ = producer(tmp_path)
    assert p.generate(ref, None) == r
    store = Store()
    key = p.publish([ref], store)
    payload = stage(store, key, p.docs, p.exclude)
    assert set(json.loads(payload)[0]) == {"group","sentence","atoms","token_hashes"}
    assert resolve(p.docs, ref).encode() not in store[key]
    with pytest.raises(ValueError):
        stage(store, key, {doc: raw.replace(b"opened", b"closed")}, p.exclude)
    store[json.loads(store[key])["blob"]] += b"x"
    with pytest.raises(ValueError):
        stage(store, key, p.docs, p.exclude)


@pytest.mark.parametrize("value", ["[]", "{}", "null", "bad", '[{"fact":"a","fact":"b","evidence":["a"]}]',
                                    '[{"fact":"a","evidence":["Z"]}]', '[{"fact":"a","evidence":["a"],"label":2}]'])
def test_reject_invalid(value):
    with pytest.raises(ValueError):
        parse("abc", value, ids)


def test_pending_and_identity(tmp_path):
    p, examples = producer(tmp_path, 2)
    _, _, ref, response = examples[0]
    with pytest.raises(ValueError, match="model"):
        p.generate(ref, lambda body: response | {"model": "other"})
    p.db.close()
    p, _ = producer(tmp_path, 2)
    for _, _, item, _ in examples:
        with pytest.raises(ValueError, match="unsettled"):
            p.generate(item, lambda body: pytest.fail("retried"))
    with pytest.raises(ValueError, match="training list"):
        p.generate(fixture(33)[2], None)


def test_cross_shard_duplicate(tmp_path):
    p, examples = producer(tmp_path, 2)
    for i, (_, _, ref, response) in enumerate(examples):
        # Fake reviewer deliberately accepts identical unsupported facts across rows.
        parts = json.loads(response["content"])
        parts[0]["fact"] = "Same event on 2024-02-11 UTC."
        r = p.generate(ref, lambda _: response | {"content": json.dumps(parts)})
        if i == 0:
            p.admit(ref, review(r))
            p.publish([ref], Store())
        else:
            with pytest.raises(ValueError, match="duplicate"):
                p.admit(ref, review(r))


class Backbone(nn.Embedding):
    def forward(self, input_ids, **kwargs):
        return SimpleNamespace(last_hidden_state=super().forward(input_ids))


def tokens(texts, **kwargs):
    assert all(text.startswith("Source ") for text in texts)  # supervision never enters
    inputs = torch.tensor([[int(text.split()[-1]), 1] for text in texts])
    return dict(input_ids=inputs, attention_mask=torch.ones_like(inputs))


class Teacher:
    site, ctx = inkling.Site(), 512
    def capture(self, fact, tokenize_only=False):
        assert fact.startswith("Fact ")
        if tokenize_only:
            return ids(fact)
        vec = np.zeros((1, 2304), np.float32)
        vec[0, sum(ids(fact)) % 256] = 1
        return SimpleNamespace(states=vec)


def test_capture_restart(tmp_path):
    from .pilot import TargetBatch
    items = []
    for i in range(32):
        atoms = [f"Fact {i} {j}" for j in range(1+i%3)]
        items.append(dict(group=str(i), sentence=f"Source {i}", atoms=atoms,
                          token_hashes=[token_digest(ids(a)) for a in atoms]))
    raw = encode(items)
    with pytest.raises(ValueError):
        load_payload(raw+b"x", digest(raw))
    leak = encode([i | {"gold_count": 1} for i in items])
    with pytest.raises(ValueError):
        load_payload(leak, digest(leak))
    batches = load_payload(raw, digest(raw))
    bad = copy.deepcopy(batches[0])
    bad[0]["token_hashes"][0] = "wrong"
    with pytest.raises(ValueError, match="tokenizers"):
        capture_batch(Teacher(), bad, "key")
    def prepare(indices):
        artifacts = {}
        for i in indices:
            path = tmp_path/f"{i}.safetensors"
            path.unlink(missing_ok=True)
            batch = capture_batch(Teacher(), batches[i], "key")
            # Reduce width only for this disposable CPU unit test.
            TargetBatch(batch.batch_key, batch.teacher, batch.vectors[:,:,:256].contiguous(),
                        batch.mask).save(path)
            artifacts[i] = digest(path.read_bytes())
        return artifacts
    def fit(model, parts, **kwargs):
        return fit_segment(model, tokens, batches, tmp_path, parts, "key", digest(raw), **kwargs)
    torch.manual_seed(1701)
    initial = Student(Backbone(64, 256), width=256, capacity=4)
    full = copy.deepcopy(initial)
    with pytest.raises(ValueError, match="digest"):
        prepare([0])
        fit(full, {0:"bad"})
    with pytest.raises(ValueError, match="source"):
        arts = prepare([0])
        batches[0].reverse()
        fit(full, arts)
    batches[0].reverse()
    _, stats = fit(full, prepare([0,1]))
    assert len(stats) == 2 and torch.equal(full.backbone.weight, initial.backbone.weight)
    assert not torch.equal(full.readout.queries, initial.readout.queries)
    c, _ = fit(copy.deepcopy(initial), prepare([0]))
    s = Store()
    h = put_verified(s, c)
    resumed = copy.deepcopy(initial)
    with pytest.raises(ValueError, match="digest"):
        fit(resumed, prepare([1]), start=1, resume=(c+b"x", h))
    _, last = fit(resumed, prepare([1]), start=1, resume=(s[h], h))
    assert stats[1:] == last
    assert all(torch.equal(v, resumed.state_dict()[k]) for k, v in full.state_dict().items())
    assert not list(tmp_path.glob("*.safetensors"))
    with torch.no_grad():
        resumed.readout.presence.bias.fill_(-100)
    node, fallback = predict(resumed, tokens, ["Source 1"])[0]
    assert node.shape == (3, 256) and fallback


def test_same_slot_and_controls():
    from .jit_eval import choices, commit_views, score, family, decision
    g = torch.eye(6)
    def node(*ids):
        return torch.cat((g[:2], g[list(ids)]))
    truth = {0:[2,3], 1:[4,5]}
    def evaluate(x, c=g, collapse=False):
        return score(choices(x, g, c, collapse=collapse) | {"fallback":False}, truth)
    assert evaluate(node(0,1))["f1"] == 1
    assert evaluate(node(0,1), g[[2,4,0,3,1,5]])["f1"] == 0
    assert evaluate(node(0,1), collapse=True)["f1"] == 0
    assert evaluate(node(0,0))["precision"] == .5
    assert evaluate(node(0,0,1))["f1"] == .8
    labels, preds = {}, {}
    for kind, pair in [("base", [0,1]), ("edit", [0,4]), ("swap", [2,3])]:
        for i in range(4):
            key = kind+str(i)
            labels[key] = {k:list(sorted(set(range(6))-set(pair)))[:2] for k in pair}
            preds[key] = (node(*pair[::(-1)**i]), False)
    views, h = commit_views(preds,g,g)
    result = family(views,h,labels)
    assert result["edit"] == result["swap"] == result["both_correct"] == 1
    fixed, fh = commit_views({k:preds["base0"] for k in preds}, g, g)
    assert family(fixed,fh,labels)["swap"] == 0
    with pytest.raises(ValueError, match="changed"):
        family(fixed,h,labels)
    arm = {i:dict(length=i%4+1, f1=1., exact=1., edit=1.) for i in range(128)}
    neg = {i:v | {"f1":0.} for i,v in arm.items()}
    controls = dict(trained=arm, untrained=neg, collapsed=neg)
    assert decision(controls)["decision"] == "REVIEW"
    assert decision(controls | {"collapsed":arm})["decision"] == "HOLD"
    for i in range(0,128,4):
        arm[i]["exact"] = 0.
    assert decision(controls)["decision"] == "HOLD"


def test_reject_is_final_even_for_malformed_output(tmp_path):
    p, examples = producer(tmp_path, 2)
    _, _, a, reply = examples[0]
    r = p.generate(a, lambda _: reply)
    p.reject(a, "fixture", "incomplete", r["response_sha256"])
    with pytest.raises(ValueError, match="rejected"):
        p.admit(a, review(r))
    _, _, b, reply = examples[1]
    with pytest.raises(ValueError):
        p.generate(b, lambda _: reply | {"content": "[]"})
    p.reject(b, "fixture", "bad count", digest(b"[]"))
    assert p.db.execute("SELECT count(*) FROM rejected").fetchone() == (2,)
    with pytest.raises(ValueError, match="unreviewed"):
        p.publish([a,b], Store())


def test_32_offline_roundtrip(tmp_path):
    p, examples = producer(tmp_path, 32)
    store = Store()
    for _, _, ref, reply in examples:
        record = p.generate(ref, lambda _body: reply)
        p.admit(ref, review(record))
    for i in (0,16):
        manifest = p.publish([ex[2] for ex in examples[i:i+16]], store)
        payload = stage(store, manifest, p.docs, p.exclude)
        batch, = load_payload(payload, digest(payload))
        assert [r["group"] for r in batch] == [f"d{j}" for j in range(i, i+16)]
    p.db.close()
    p, _ = producer(tmp_path, 32)
    for _, _, ref, _ in examples:
        assert p.generate(ref, None)["group"] == ref["document"]
