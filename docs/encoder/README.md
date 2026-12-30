# Hippo Encoder V2

**Frozen by Cameron on 30 December 2026.** This is the canonical encoder design. Changing, replacing or unfreezing it requires Cameron’s explicit permission for that change. A request to run an experiment does not grant permission to change this design.

## One passage in, one vector per proposition out

T5Gemma learns to do in one pass what DeepSeek and Inkling do together when preparing training targets. DeepSeek decides how to split the passage. Inkling supplies a numerical representation for each part. T5Gemma learns both the split and the representations from the original passage alone.

```text
Existing corpus → passage A
                    ├─ DeepSeek V4.1 Flash 1214, just in time
                    │     → structured text [A₁, …, Aₙ] saved to Google Drive
                    │     → frozen Inkling encodes each part separately
                    │     → target vectors [N, 2304]
                    │
                    └─ T5Gemma encoder + learned readout
                          → predicted vectors [N̂, 2304] and presence scores

Training compares the predictions with the targets and updates the student.
Inference runs only the T5Gemma encoder and its readout.
```

## Training

1. **Read an existing passage.** Stream eligible source text from the existing corpus. Keep the original passage available by stable reference so each example can be replayed.
2. **Split it just in time.** DeepSeek V4.1 Flash 1214 writes self-contained propositions as structured text. Preserve participants, roles, quantities, qualifications, negation and event times. Check each part against the source and check for missing or duplicated claims. Save the validated DeepSeek output with its source reference on Google Drive as it is produced. Reuse that text on subsequent passes. Training can start from the first ready batches.
3. **Encode the parts.** Frozen Inkling VarLoop Q8_0 encodes each proposition independently into one 2,304-dimensional target vector. Generate the numerical targets as needed. Google Drive holds the reusable text decomposition. A permanent corpus of vectors is unnecessary.
4. **Teach the student.** Give T5Gemma only the original passage. Match predicted candidates to the target vectors one-to-one without requiring a particular proposition order. Train with two losses from the beginning. **Representation loss** brings each matched vector toward its Inkling target. **Presence loss** teaches which candidates to emit and therefore how many propositions the passage contains. Targets, counts and annotations stay on the supervision side.

## Example

Input A is “Rin filed the report on 2029-03-18 and plans to file the request on 2029-09-14.”

An example of the text saved for A is

```text
<FACT>Rin filed the report on 2029-03-18.</FACT>
<FACT>Rin plans to file the request on 2029-09-14.</FACT>
```

Inkling encodes those two strings separately. The student has to produce both vectors from A, preserving which filing happened and which is planned. The tags illustrate the stored training format. They are never required in the input to the student.

## Runtime contract

**Width is fixed at 2,304. Proposition count varies with the passage.** A memory node contains two leading sentinels followed by the predicted propositions, giving shape `[2 + N̂, 2304]`. Two facts produce four stored tokens including the sentinels. Candidate capacity is an implementation limit. Strip batch padding before storage and exclude sentinels and padding from proposition scoring. Keep every proposition individually accessible. No passage-level pooling or mandatory final width projection.

Upstream resolves relative dates when justified. Keep each supplied time attached to its own event, including its precision, uncertainty and time zone. Preserve unresolved expressions and leave missing times missing. Entry time controls visibility separately. The encoder does no calendar arithmetic. The [Link Finder and Linker](../link-finder-and-linker/README.md) handle relationships across observations.

## How we tell whether it works

Evaluate on fresh passages and families held apart from training. Check count accuracy at each true length, grounding in the source, and whether each fact can be recovered from the same vector that matches its Inkling target. Change one fact and check that the others survive. Reword and reorder the passage and check that the same facts remain recoverable. High average vector similarity alone cannot demonstrate separation.

These checks evaluate the two-loss design. Adding objectives, replacing either teacher, changing the output contract or making another stage a prerequisite requires Cameron’s explicit approval.

## Scope

This freezes the design. It does not establish that the pipeline is implemented or validated, or authorize data transfers, model calls, training or spending. Keep run settings and results in [experiment records](experiments/README.md). The [V1 design](V1.md) and NIGHT5 step 8000 remain historical baselines. Previous pilot and pretraining proposals do not override this document.
