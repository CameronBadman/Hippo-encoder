"""Validate the local eight-file encoder extraction without a model download."""
import hashlib
import json

from .jit_source import require as check

SNAPSHOT_SHA = "1fd6dabe4e776746105d96175339b53b7f0b1660f2f09af113f84960ec7dd8bd"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def read(path):
    def unique(items):
        check(len(dict(items))==len(items),"duplicate field")
        return dict(items)
    obj = json.loads(path.read_bytes(),object_pairs_hook=unique)
    json.dumps(obj,allow_nan=False)
    return obj


def document_sha(obj):
    # Reconstruct the original pinned JSON after embedding it in a compact manifest.
    raw = json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+"\n"
    return hashlib.sha256(raw.encode()).hexdigest()


def check_snapshot_pin(snapshot):
    check(document_sha(snapshot)==SNAPSHOT_SHA and
          snapshot["repo"]=="PhatcatDK/t5gemma-2b-2b-ul2-encoder-only" and
          snapshot["revision"]=="724f14e4ac3ca7df747ec8738ac56816430bddd9" and
          len(snapshot["files"])==8, "checkpoint pin drift")


def _verify_files(root, files):
    check(root.is_dir() and not root.is_symlink(),"snapshot root")
    check({p.name for p in root.iterdir()} == set(files), "unexpected files")
    for name,spec in files.items():
        path = root/name
        check(not path.is_symlink() and path.is_file() and path.stat().st_nlink==1 and path.stat().st_size==spec["bytes"]
              and sha(path)==spec["sha256"],"snapshot drift: "+name)


def verify_snapshot(root, snapshot):
    check_snapshot_pin(snapshot)
    _verify_files(root,snapshot["files"])
    index = read(root/"model.safetensors.index.json")
    weights = index["weight_map"]
    shards = {name for name in snapshot["files"] if name.endswith(".safetensors")}
    check(index["metadata"]["total_parameters"]==2614341888 and len(weights)==288
          and all(k.startswith("encoder.") for k in weights) and set(weights.values())==shards
          and len(shards)==2, "encoder index drift")
