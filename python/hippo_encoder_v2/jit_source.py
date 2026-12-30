"""Offline source replay. No dataset fetch, split assignment or release to a provider."""
import hashlib
import json
from pathlib import Path
import re

REPO = "PleIAs/NewZealand-PD-Newspapers"
REVISION = "79712e200e16ee2b0712d162904b315acd0b2f0a"
SHARD = "AG_1879.parquet"
SHA = "624811f1a1e946296b9a6f4bc0ccf72908b4762c55ba6598183d96dc05502ab7"
TOKENIZER_SHA = "7794135caa3ea73918949c902a781cc61dab674a4b59c17d85931c77c1114cbd"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def documents(path):
    import pyarrow.parquet as pq
    import pyarrow as pa

    raw = Path(path).read_bytes()
    require(digest(raw) == SHA, "source shard mismatch")
    table = pq.ParquetFile(pa.BufferReader(raw)).read(columns=["identifier", "text"])
    docs = {row["identifier"]: row["text"].encode() for row in table.to_pylist()}
    require(len(docs) == table.num_rows and all(docs), "ambiguous document")
    return docs


def reference(doc, start, stop, data):
    return dict(repo=REPO, revision=REVISION, shard=SHARD, shard_sha256=SHA,
                document=doc, start=start, stop=stop, sha256=digest(data))


def resolve(docs, ref):
    doc, start, stop = ref["document"], ref["start"], ref["stop"]
    require(doc in docs and type(start) is int and type(stop) is int
            and 0 <= start < stop <= len(docs[doc]), "bad document range")
    data = docs[doc][start:stop]
    require(ref == reference(doc, start, stop, data), "source replay mismatch")
    return data.decode("utf-8")


def candidates(docs, count_tokens, *, remainder=False):
    """Intact lines only. Group pages from the same newspaper issue conservatively."""
    order = {}
    for doc, raw in docs.items():
        issue = doc.split("/")[2]
        for m in re.finditer(rb"[^\r\n]+", raw):
            line = m.group().decode()
            # Screen out common OCR fragments, headings and first-person ads before review.
            if not (100 <= len(line) <= 400 and line[0].isupper() and line.endswith(".")
                    and len(line.split()) >= 18 and len(set(line.lower().split())) >= 16):
                continue
            if re.search(r"[^a-zA-Z 0-9.,’'\":—;?!()\-]|[A-Z]{3}|\s[.,]|[a-z][A-Z]", line):
                continue
            if re.search(r"\b(I|we|our|you|he|they|she|my|your|his|her|their|us|him|them|"
                         r"sale|auction|death|died|prison|charged|injured|court|police|murder)\b", line, re.I):
                continue
            if not re.search(r"\b(is|was|are|were|will|has|have|had|would|can|may)\b", line):
                continue
            if not 1 <= count_tokens(line) <= 512:
                continue
            ref = reference(doc, *m.span(), m.group())
            key = digest(b"1701/" + encode(ref))
            order.setdefault(issue, []).append((key, ref))
    pool = [entry for group in order.values() for entry in (sorted(group)[4:] if remainder else sorted(group)[:4])]
    return [ref for _, ref in sorted(pool)]


def load_tokenizer(tokenizer):
    from tokenizers import Tokenizer

    raw = Path(tokenizer).read_bytes()
    require(digest(raw) == TOKENIZER_SHA, "tokenizer mismatch")
    tok = Tokenizer.from_str(raw.decode())
    tok.no_truncation()
    tok.no_padding()
    return tok


def first_batch(docs, tok, screen, exclude):
    """Select from reviewed training references. Round-robin issues in seeded order."""
    require(screen["split"] == "train" and screen["review"] == "independent-agent",
            "training-only review required")
    issues = {}
    for i, pool in enumerate(screen["pools"]):
        refs = candidates(docs, lambda text: len(tok.encode(text).ids), remainder=bool(i))
        require(digest(encode(refs)) == pool["sha256"], "source candidate drift")
        for index in pool["eligible"]:
            ref = refs[index]
            group = digest(encode([REPO, ref["document"].split("/")[2]]))
            exclude(group, resolve(docs, ref))
            issues.setdefault(group, []).append(ref)
    selected = [(rank, digest(b"1701/" + encode(ref)), ref, group)
                for group, refs in issues.items() for rank, ref in enumerate(refs)]
    return [(ref, group) for _, _, ref, group in sorted(selected)[:32]]


def inspect(path, tokenizer, screen, index):
    from .jit_data import signatures

    tok = load_tokenizer(tokenizer)
    docs = documents(path)
    exclude = exclusion_check(index)
    selected = first_batch(docs, tok, screen, exclude)
    replay = documents(path)
    seen = []
    for ref, group in selected:
        text = resolve(docs, ref)
        require(text == resolve(replay, ref), "unstable replay")
        grams = signatures(text)
        require(all(len(grams & old) / len(grams | old) < .8 for old in seen), "near duplicate")
        seen.append(grams)
    return dict(repo=REPO, revision=REVISION, shard=SHARD, shard_sha256=SHA,
                documents=len(docs), nonempty=sum(bool(v.strip()) for v in docs.values()),
                issues=len({doc.split("/")[2] for doc in docs}), replayed_candidates=len(selected),
                selected_issues=len({g for _, g in selected}), screen_sha256=digest(encode(screen)),
                ordered_refs_sha256=digest(encode(selected)), tokenizer_sha256=TOKENIZER_SHA,
                index_sha256=INDEX_SHA, exclusion_tokenizer_sha256=EXCLUSION_TOKENIZER_SHA,
                training_release=False)


INDEX_SHA = "c80b666cff1bd5054291464058d17729941fa863c5505539ec4d3467c96209b2"
EXCLUSION_TOKENIZER_SHA = "c6fb5c5bbba5fa5f8332edfb6d8aa67bd7fb3d75365b1765f108201698eaebf5"


def exclusion_check(path):
    """The legacy encoder's hash-only index uses a different tokenizer."""
    from .exclusions import HoldoutIndex
    from tokenizers import Tokenizer

    require(digest(Path(path).read_bytes()) == INDEX_SHA, "exclusion index mismatch")
    index = HoldoutIndex.from_npz(path)
    raw = Path(path).with_name("exclusion-tokenizer.json").read_bytes()
    require(digest(raw) == EXCLUSION_TOKENIZER_SHA, "exclusion tokenizer mismatch")
    tok = Tokenizer.from_str(raw.decode())
    tok.no_truncation()
    tok.no_padding()

    def check(group, text):
        ids = tok.encode(text, add_special_tokens=False).ids
        require(ids and index.query(source_group=group, text=text, token_ids=ids) is None,
                "protected fingerprint match")
    return check


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet")
    parser.add_argument("tokenizer")
    parser.add_argument("screen", type=Path)
    parser.add_argument("index", type=Path)
    args = parser.parse_args()
    print(json.dumps(inspect(args.parquet, args.tokenizer, json.loads(args.screen.read_bytes()), args.index), indent=2))
