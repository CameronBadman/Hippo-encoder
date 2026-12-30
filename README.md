# Hippo Encoder

Hippo turns one passage into a set of independently accessible proposition vectors. A node has two leading sentinels and one 2,304-dimensional vector per predicted proposition. The number of propositions varies with the source.

[**Frozen V2 design**](docs/encoder/README.md) · [Training and evaluation](docs/encoder/experiments/README.md) · [Native capture helper](python/hippo_encoder_v2/runtime/README.md)

## How it learns

1. DeepSeek V4.1 Flash 1214 splits each eligible passage into self-contained facts just in time. After verification, the host saves reusable text and evidence references in private Google Drive.
2. Frozen Inkling VarLoop Q8_0 encodes each fact separately. The resulting vectors are temporary targets.
3. Frozen T5Gemma reads only the original passage. Its learned attention readout predicts candidate vectors and presence scores. One-to-one matching lets the readout learn the facts in any order.

At inference, only the student runs. For example, a passage with a completed filing in March and a planned filing in September should yield two distinct propositions with the right dates and statuses.

## Offline development

Use a Python 3.12 virtual environment. Install the package and test dependencies from the repository root.

```sh
python -m pip install -e '.[test]'
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 \
  python -m pytest -q
```

The tests use synthetic passages, tiny models, a substitute capture worker and in-memory storage. They exercise review, replay, target matching, checkpoint recovery and scoring. They do not establish real-model quality. Parquet input additionally requires the `source` extra. Native runtime builds are separate.

## Code map

| Part | Implementation |
| --- | --- |
| Passage replay and exclusion checks | [Source](python/hippo_encoder_v2/jit_source.py), [fingerprints](python/hippo_encoder_v2/exclusions.py) |
| Offline requests, review and verified text shards | [Batch](python/hippo_encoder_v2/jit_batch.py), [producer](python/hippo_encoder_v2/jit_data.py) |
| Teacher and student | [Inkling](python/hippo_encoder_v2/inkling.py), [T5Gemma and two losses](python/hippo_encoder_v2/student.py), [checkpoint manifest](configs/snapshot.json) |
| Targets, fit segments, recovery and inference | [Batch primitives](python/hippo_encoder_v2/pilot.py), [worker](python/hippo_encoder_v2/jit_worker.py) |
| Held-out scoring | [Evaluation](python/hippo_encoder_v2/jit_eval.py) |

This repository contains the training library and offline checks. An authorized host must supply metered generation, independent review, private storage, execution and durable checkpoint collection. No model weights, source corpus, private manifests, live service clients or launch credentials are bundled.
