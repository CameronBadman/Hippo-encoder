# VarLoop capture helper

Build outside the checkout. CMake fetches the pinned llama.cpp source archive
and verifies its SHA-256. No model is fetched. Use `-DGGML_CUDA=ON` for CUDA.

```sh
cmake -S python/hippo_encoder_v2/runtime -B /tmp/hippo-llama -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/hippo-llama --target hippo-varloop -j4
```

The Python wrapper in [inkling.py](../inkling.py) checks the GGUF identity.
The standalone binary checks the architecture and loop layout only.
Use an already verified local text GGUF and a private scratch directory.

```sh
/tmp/hippo-llama/hippo-varloop --model "$GGUF" --passes 3 --pass 3 --layer 17 \
  --text text.txt --token-output ids.i32 --capture states.f32 --logits logits.f32
/tmp/hippo-llama/hippo-varloop --model "$GGUF" --passes 3 --pass 3 --layer 17 \
  --tokens ids.i32 --residual delta.f32 --capture before.f32 --logits changed.f32
```

- Pass numbers are one-based, through five. Physical layers are zero-based,
  restricted to 11 and 17. The graph names the tensor by **cache slot**.
  For three passes, these pairs are (11,17), (29,35) and (41,47).
- The callback reads the partial block residual immediately after the layer's
  FFN addition, before any next depth mix. It saves this unmodified state.
  It optionally adds the supplied delta in place before the graph continues.
  See [the physical layer](https://github.com/ggml-org/llama.cpp/blob/4ce0974e706b419540b3b3e94d08210963761654/src/models/inkling2.cpp#L494-L498)
  and [pass indexing](https://github.com/ggml-org/llama.cpp/blob/4ce0974e706b419540b3b3e94d08210963761654/src/models/inkling2-loop.cpp#L92-L115).
- Raw little-endian arrays use int32 token IDs [N], float32 states and
  additive deltas [N,2304] in token order, and float32 last-token logits [V].
  Text uses the GGUF tokenizer with special-token insertion enabled, no
  special-token parsing and no chat template. Each prefill is one sequence,
  with no padding or truncation. Defaults are `--ctx 512 --gpu-layers 0`.
- `--serve DIR` replaces the file arguments. Send one command per line.
  `text` reads text.txt and writes ids.i32. `tokens`, `baseline` and `inject`
  read ids.i32. `inject` also reads delta.f32. Every command writes logits.f32.
  All except `baseline` write states.f32. The baseline skips the tensor break
  in the same instrumented runtime. The helper clears the sequence memory
  before every request, writes `ok` to stdout only on success, and exits on
  EOF or error. Discard old files before each request.

This is a synchronising inference tool. It supports neither backpropagation
nor production latency measurement. Confirm unchanged baseline and zero-delta
logits on each backend, plus a nonzero perturbation effect, before using its
captures as experimental evidence.
