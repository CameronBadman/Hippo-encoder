# Just-in-time pretraining

The [frozen encoder design](../README.md) defines the experiment. The following settings describe the small pilot implementation. They convey no permission to run it.

## Host and worker

1. **Replay a passage.** Pin a corpus revision, shard hash, document and UTF-8 byte range. Recheck the passage hash. Split by document family before generation and exclude held-out families and near duplicates. The newspaper adapter demonstrates this with a bounded 32-passage manifest. A different corpus needs its own approved adapter.
2. **Create the text targets.** Request a JSON array of objects with a `fact` and verbatim `evidence` quotes. Reject ambiguous evidence, duplicated claims, missing facts and overlength inputs. Automated checks locate spans. An independent reviewer checks entailment, completeness, roles, quantities, polarity, plans and each event's time. Preserve uncertain, unresolved and absent times.
3. **Reuse accepted text.** The host journals requests, stores reviewed rows in compressed shards and verifies the bytes after writing and reading. On replay it resolves the original source again. Only source text, group identifiers, facts and token hashes enter the worker payload. Only source token IDs and masks enter the student.
4. **Capture temporary targets.** Verify the Inkling GGUF and helper identity. Compare host and worker token IDs. Encode each fact on its own and take the final-token state at physical layer 17 on visit 3 of 3. Bind targets to the ordered batch and teacher configuration. Close the teacher before loading the student on a memory-constrained device.
5. **Fit the readout.** Use the [pinned encoder extraction](../../../configs/snapshot.json). Its weights have not been established as identical to Google's encoder. The frozen BF16 backbone feeds a trainable FP32 attention readout. Match by maximum cosine similarity with the Hungarian algorithm. Minimize mean matched cosine distance plus binary cross-entropy on candidate presence. The pilot uses AdamW, batch 16, seed 1701, learning rate 0.0003, weight decay 0.01, gradient clipping at 1 and at most 625 updates.
6. **Resume exactly.** Verify the readout, optimizer, random states, cursor, input manifest, target identity and batch order. Advance only after durable checkpoint verification. Regenerate temporary targets from accepted text if necessary.
7. **Predict from source alone.** Keep positive presence logits, falling back to the highest score if needed. Strip padding. The current implementation supports 1–62 facts and rejects overflow. This is a capacity limit. A two-fact passage stores four tokens including the sentinels.

## Local boundaries

The first-batch adapter accepts operator-supplied `screen.json`, `source_replay.json`, a private `drive_prefix.txt` and a separately approved request manifest. The pinned exclusion tokenizer is read as `exclusion-tokenizer.json` next to the hash-only index. The caller must verify folder identity, privacy and source rights. A matching path or hash alone grants no access.

The [worker](../../../python/hippo_encoder_v2/jit_worker.py) provides capture, fit, restore and prediction functions. The host must separately verify the native binaries, inputs and model rights. The [CPU tests](../../../python/hippo_encoder_v2/test_jit.py) show a simulated 32-row text round trip and checkpoint restart. There is no automatic live dispatch.

## What counts as evidence

Use separate training, calibration and evaluation families. Freeze the gallery and predictions before revealing evaluation truth. Compare the trained readout with an untrained readout and a control that replaces the predicted slots with identical copies of their mean at the same predicted count. The latter is only an evaluation control.

| Property | Measurement |
| --- | --- |
| Count | Exact count, absolute error and fallback at each true length |
| Grounding | Fraction of emitted facts supported by the source annotation |
| Recoverability | A single slot must select the correct paraphrase and beat the strongest false alternative against independent Inkling targets. Count each fact once. |
| Independence | Change one fact or swap two assignments. Require both the new and unchanged facts to be correct. |
| Consistency | Cross paraphrase with sentence order. Report agreement and joint correctness separately. |

The [scoring module](../../../python/hippo_encoder_v2/jit_eval.py) expects 128 fresh families, 32 each at lengths 1–4. Keep 32 other families for calibration. Validate the gallery with reworded teacher facts, fixed-memory swaps, slot permutations and padding checks before fitting. The proposed review threshold is multi-fact F1 of at least 0.70, at least 0.10 over the stronger control with a positive paired bootstrap lower bound, at least 70% exact count at every length and 60% single-edit success. A passing result calls for review. It does not automatically authorize a larger run.

Earlier synthetic alignment and injection experiments did not test the full natural-text pipeline. Historical scoring, binding and injection functions are separate diagnostics. Only `jit_worker.fit_segment` defines the current fit path.
