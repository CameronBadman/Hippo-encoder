"""Offline, hash-only manifest for the first data-only batch. Does no network I/O."""
from dataclasses import dataclass, field
import json
import re
import struct
import subprocess
from pathlib import Path

from . import jit_data as data
from . import jit_source as source


@dataclass(frozen=True)
class PreparedRequest:
    """Canonical offline request. A live sender must enforce its own authorization."""
    request_id: str
    source_text: str = field(repr=False)

    def wire_body(self):
        return data.request(self.source_text)

    def payload_sha256(self):
        return source.digest(source.encode(self.wire_body()))

    def worst_case_tokens(self):
        body = self.wire_body()
        return body["max_tokens"] + sum(
            len(m["content"].encode("utf-8")) + 128 for m in body["messages"]
        )


def strict_request(ref, text):
    source.require(source.digest(text.encode("utf-8")) == ref["sha256"], "source mismatch")
    return PreparedRequest("jit01-" + source.digest(source.encode(ref)), text)


def private_prefix(folder):
    """The host supplies its reviewed destination outside the public source tree."""
    prefix = (folder / "drive_prefix.txt").read_text(encoding="utf-8").strip()
    source.require(re.fullmatch(r"gdrive:(?:[A-Za-z0-9_-]+/){2,}", prefix),
                   "expected an isolated Drive subfolder")
    return prefix


def prepare(parquet, tokenizer, folder, index):
    screen = json.loads((folder/"screen.json").read_bytes())
    replay = json.loads((folder/"source_replay.json").read_bytes())
    source.require(source.inspect(parquet, tokenizer, screen, index) == replay, "replay drift")
    docs = source.documents(parquet)
    tok = source.load_tokenizer(tokenizer)
    exclude = source.exclusion_check(index)
    approved = source.first_batch(docs, tok, screen, exclude)
    entries = []
    for ref, group in approved:
        req = strict_request(ref, source.resolve(docs, ref))
        entries.append(dict(request_id=req.request_id, source_sha256=ref["sha256"], group=group,
                            payload_sha256=req.payload_sha256(), worst_case_tokens=req.worst_case_tokens()))
    total = sum(e["worst_case_tokens"] for e in entries)
    source.require(len(entries) == len({x["request_id"] for x in entries}) == 32 and total <= 100000,
                   "first batch exceeds limits or contains duplicates")
    return dict(ordered_refs_sha256=replay["ordered_refs_sha256"], requests=entries,
                config=data.CONFIG, total_worst_case_tokens=total, token_cap=100000, max_retries=0,
                max_in_flight=1, drive_prefix=private_prefix(folder), gpu=False, training_release=False)


HOST_PINS = {
    "q8-header.bin": "27f67a6ebc1989abc221553a5622a9013d29ae6c096ba4ea17bfcb176f03ae7d",
    "vocab.gguf": "0cb1510a2ae9965ee21e3fb1f7367984bc7b19ba97245e0e76ee5ce0b2ee6be5",
    "host-vocab": "5a84848d3e615663ea6cf9e47e7511b2b06fccc9c5a44f29420794d5687625fa",
}


def host_tokenizer(root):
    for name, expected in HOST_PINS.items():
        source.require(source.digest((root/name).read_bytes()) == expected, "host tokenizer drift")

    def tokenize(text):
        result = subprocess.run([root/"host-vocab", root/"vocab.gguf"], input=text.encode(),
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=20)
        source.require(result.returncode != 2, "oversized proposition")
        result.check_returncode()
        return [x for (x,) in struct.iter_unpack("<i", result.stdout)]
    return tokenize


def open_batch(parquet, tokenizer, folder, index, host, journal, requests_sha):
    """Reconstruct the frozen requests before returning any to the sole operator."""
    manifest = (folder/"requests.json").read_bytes()
    source.require(source.digest(manifest) == requests_sha, "request manifest changed")
    expected = json.loads(manifest)
    source.require(prepare(parquet, tokenizer, folder, index) == expected, "request replay mismatch")
    docs = source.documents(parquet)
    tok = source.load_tokenizer(tokenizer)
    exclude = source.exclusion_check(index)
    selected = source.first_batch(docs, tok, json.loads((folder/"screen.json").read_bytes()), exclude)
    producer = data.Producer(journal, docs, selected, exclude=exclude,
                             source_tokens=lambda s: tok.encode(s).ids, fact_tokens=host_tokenizer(host))
    work = []
    for (ref, group), pin in zip(selected, expected["requests"], strict=True):
        req = strict_request(ref, source.resolve(docs, ref))
        source.require(pin["payload_sha256"] == req.payload_sha256() and pin["group"] == group
                       and pin["request_id"] == req.request_id, "ordered work drift")
        work.append((ref, req))
    return producer, work


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parquet", "tokenizer", "folder", "index"):
        parser.add_argument(name, type=Path)
    print(json.dumps(prepare(**vars(parser.parse_args())), sort_keys=True, indent=2))
