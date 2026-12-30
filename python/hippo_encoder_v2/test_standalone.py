"""Check offline boundaries with synthetic inputs only."""
import hashlib
from pathlib import Path

import numpy as np
import pytest

from . import jit_source, snapshot
from .exclusions import HoldoutIndex
from .jit_batch import private_prefix, strict_request
from .jit_data import CONFIG, PROMPT


def test_request_replay():
    text = "The café opened on Monday."
    raw = text.encode()
    ref = jit_source.reference("demo", 0, len(raw), raw)
    req = strict_request(ref, text)
    body = req.wire_body()
    assert body == CONFIG | {"messages": [
        {"role": "system", "content": PROMPT}, {"role": "user", "content": text}]}
    assert req.worst_case_tokens() == 1536 + 256 + len(PROMPT.encode()) + len(raw)
    assert req.payload_sha256() == hashlib.sha256(jit_source.encode(body)).hexdigest()
    assert text not in repr(req)
    with pytest.raises(ValueError, match="source mismatch"):
        strict_request(ref, text + "!")


def test_no_default_publication_destination(tmp_path):
    with pytest.raises(FileNotFoundError):
        private_prefix(tmp_path)
    path = tmp_path / "drive_prefix.txt"
    for value in ["gdrive:", "gdrive:root/", "gdrive:root/../", "public:root/batch/"]:
        path.write_text(value)
        with pytest.raises(ValueError):
            private_prefix(tmp_path)
    path.write_text("gdrive:fixture/batch/\n")
    assert private_prefix(tmp_path) == "gdrive:fixture/batch/"


def test_exclusions_cover_each_surface(tmp_path):
    path = tmp_path / "fixture.npz"
    ids = np.arange(20, dtype="<i4")
    raw = ids.tobytes()
    sha = lambda b: np.frombuffer(hashlib.sha256(b).digest(), dtype=np.uint8).reshape(1, 32)
    windows = np.frombuffer(hashlib.blake2b(raw, digest_size=8).digest(), dtype="<u8")
    np.savez(path, sealed_sg_sha256=sha(b"demo"), heldout_exact_obs_sha256=sha(raw),
             heldout_win20_u64=windows)
    index = HoldoutIndex.from_npz(path)
    assert index.query(source_group="demo").kind == "source_group"
    assert index.query(token_ids=ids).kind == "exact_tokens"
    assert index.query(token_ids=[99, *ids, 100]).kind == "win20_tokens"
    assert index.query(source_group="other", token_ids=[0, 1]) is None
    with pytest.raises(ValueError, match="index mismatch"):
        jit_source.exclusion_check(path)


def test_public_snapshot_pin():
    path = Path(__file__).resolve().parents[2] / "configs" / "snapshot.json"
    assert snapshot.sha(path) == snapshot.SNAPSHOT_SHA
    spec = snapshot.read(path)
    snapshot.check_snapshot_pin(spec)
    spec["revision"] = "different"
    with pytest.raises(ValueError, match="checkpoint pin drift"):
        snapshot.check_snapshot_pin(spec)


def test_architecture_is_frozen():
    doc = Path(__file__).resolve().parents[2] / "docs" / "encoder" / "README.md"
    assert snapshot.sha(doc) == "64769c1257aa8c29d62f7a927cc7165f1b580c708521838cb3683c923283f5b3"
