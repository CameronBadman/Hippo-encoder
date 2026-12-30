// Single-sequence VarLoop prefill. The graph callback is pinned to llama.cpp
// 4ce0974e706b419540b3b3e94d08210963761654, src/models/inkling2{,-loop}.cpp.
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using std::string;
using std::vector;
using Path = std::filesystem::path;
constexpr size_t width = 2304;
static_assert(sizeof(float) == 4 && sizeof(llama_token) == 4);

void require(bool ok, const string &message) {
    if (!ok) throw std::runtime_error(message);
}

template<class T> vector<T> read_file(const Path &path, size_t limit) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    const auto size = std::streamoff(in.tellg());
    require(size > 0 && size_t(size) <= limit * sizeof(T) && size % sizeof(T) == 0,
            "missing or invalid input size for " + path.string());
    vector<T> data(size / sizeof(T));
    in.seekg(0);
    in.read(reinterpret_cast<char *>(data.data()), size);
    require(bool(in), "short read");
    return data;
}

template<class T> void write_file(const Path &path, const vector<T> &data) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char *>(data.data()), data.size() * sizeof(T));
    out.close();
    require(bool(out), "failed to write " + path.string());
}

bool finite(const vector<float> &data) {
    return std::all_of(data.begin(), data.end(), [](float x){ return std::isfinite(x); });
}

// l_out is the partial residual just after the FFN, before the next AttnRes
// depth mix. Unlike t_layer_inp[visit + 1], this also captures layer 17 on
// non-final passes, where the next visit resets to the prelude.
struct Tap {
    string name;
    bool enabled = false;
    int hits = 0;
    vector<float> states, delta;

    static bool callback(ggml_tensor *t, bool ask, void *user) noexcept {
        auto &tap = *static_cast<Tap *>(user);
        if (!tap.enabled || std::strcmp(t->name, tap.name.c_str())) return false;
        if (ask) return true;
        if (++tap.hits != 1 || t->op != GGML_OP_ADD || t->type != GGML_TYPE_F32 ||
            t->ne[0] != width || t->ne[1] != int64_t(tap.states.size() / width) ||
            t->ne[2] != 1 || t->ne[3] != 1 || !ggml_is_contiguous(t)) {
            tap.hits = -1;
            return false;
        }
        // ggml synchronizes this split before the callback and schedules its
        // consumers afterwards. Keep the original states for the caller.
        const size_t bytes = tap.states.size() * sizeof(float);
        ggml_backend_tensor_get(t, tap.states.data(), 0, bytes);
        if (!tap.delta.empty()) {
            for (size_t i = 0; i < tap.delta.size(); ++i) tap.delta[i] += tap.states[i];
            if (!finite(tap.delta)) {
                tap.hits = -1;
                return false;
            }
            ggml_backend_tensor_set(t, tap.delta.data(), 0, bytes);
        }
        return true;
    }
};

struct Files {
    Path text, ids, capture, logits, residual;
};

int run(int argc, char **argv) {
    const uint16_t native = 1;
    require(*reinterpret_cast<const uint8_t *>(&native) == 1, "little-endian host required");
    std::map<string, string> opts;
    for (int i = 1; i < argc; i += 2) {
        require(i+1 < argc && opts.emplace(argv[i], argv[i+1]).second, "missing or duplicate option");
    }
    auto take = [&](const string &key, string fallback = "") {
        auto node = opts.extract("--" + key);
        return node.empty() ? fallback : node.mapped();
    };
    auto number = [&](const string &key, const string &fallback) {
        const auto value = take(key, fallback);
        size_t end = 0;
        const int out = std::stoi(value, &end);
        require(end == value.size(), "invalid --" + key);
        return out;
    };
    const string model_path = take("model");
    const int passes = number("passes", "3"), pass = number("pass", std::to_string(passes)), layer = number("layer", "17");
    const int gpu = number("gpu-layers", "0"), limit = number("ctx", "512");
    const Path dir = take("serve");
    Files single;
    if (dir.empty()) {
        single.text = take("text");
        single.ids = take(single.text.empty() ? "tokens" : "token-output");
        single.capture = take("capture");
        single.logits = take("logits");
        single.residual = take("residual");
        require(!single.ids.empty() && !single.capture.empty() && !single.logits.empty(),
                "need --tokens or --text with --token-output, plus --capture and --logits");
    } else {
        require(std::filesystem::is_directory(dir), "--serve requires an existing directory");
    }
    require(opts.empty() && !model_path.empty(), "unknown option or missing --model");
    require(1 <= pass && pass <= passes && passes <= 5 && (layer == 11 || layer == 17),
            "require 1 <= pass <= passes <= 5 and layer 11 or 17");
    require(gpu >= 0 && limit > 0 && limit <= 8192, "invalid GPU layer count or context limit");

    // In inkling2-loop.cpp, later passes have distinct cache slots after
    // all 24 physical layers. The loop spans zero-based layers [6,18).
    Tap tap;
    tap.name = "l_out-" + std::to_string(pass == 1 ? layer : 24 + (pass - 2) * 12 + layer - 6);
    llama_model_kv_override overrides[2]{};
    overrides[0].tag = LLAMA_KV_OVERRIDE_TYPE_INT;
    std::strcpy(overrides[0].key, "inkling2_loop.loop.count");
    overrides[0].val_i64 = passes;
    auto mp = llama_model_default_params();
    mp.kv_overrides = overrides;
    mp.n_gpu_layers = gpu;
    require(!gpu || llama_supports_gpu_offload(), "requested GPU offload unavailable");
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(model_path.c_str(), mp), llama_model_free);
    require(bool(model), "cannot load GGUF");
    auto expect = [&](const char *key, const char *value) {
        char buf[64]{};
        require(llama_model_meta_val_str(model.get(), key, buf, sizeof(buf)) > 0 &&
                std::strcmp(buf, value) == 0, string("unexpected GGUF field ") + key);
    };
    expect("general.architecture", "inkling2_loop");
    expect("inkling2_loop.loop.varying", "true");
    expect("inkling2_loop.loop.start", "6");
    expect("inkling2_loop.loop.end", "18");
    require(llama_model_n_embd(model.get()) == width &&
            llama_model_n_layer(model.get()) == 24 + (passes - 1) * 12, "unexpected VarLoop layout");
    auto cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = cp.n_ubatch = limit;
    cp.n_seq_max = 1;
    cp.type_act = GGML_TYPE_F32;
    cp.cb_eval = Tap::callback;
    cp.cb_eval_user_data = &tap;
    cp.offload_kqv = cp.op_offload = gpu > 0;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
        llama_init_from_model(model.get(), cp), llama_free);
    require(ctx && llama_get_memory(ctx.get()), "cannot create VarLoop context");
    const auto *vocab = llama_model_get_vocab(model.get());
    const auto n_vocab = llama_vocab_n_tokens(vocab);
    auto prefill = [&](const Files &f, bool capture, bool tokenize_only = false) {
        vector<llama_token> ids;
        if (!f.text.empty()) {
            auto text = read_file<char>(f.text, 1024 * 1024);
            ids.resize(limit);
            int n = llama_tokenize(vocab, text.data(), text.size(), ids.data(), limit, true, false);
            require(n > 0 && n <= limit, "empty or oversized token sequence");
            ids.resize(n);
            if (tokenize_only) {
                write_file(f.ids, ids);
                return;
            }
        } else {
            ids = read_file<llama_token>(f.ids, limit);
        }
        const int n = int(ids.size());
        tap.hits = 0;
        tap.enabled = capture;
        tap.states.resize(n * width);
        tap.delta.clear();
        if (!f.residual.empty()) {
            tap.delta = read_file<float>(f.residual, n * width);
            require(tap.delta.size() == n * width && finite(tap.delta), "invalid residual");
        }
        llama_memory_clear(llama_get_memory(ctx.get()), true);
        std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
            llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
        require(bool(batch), "cannot create batch");
        for (llama_pos i = 0; i < n; ++i) {
            require(ids[i] >= 0 && ids[i] < n_vocab &&
                    llama_batch_ext_add_token(batch.get(), 0, ids[i]) == i &&
                    llama_batch_ext_set_pos(batch.get(), i, &i), "invalid token or position");
        }
        require(llama_batch_ext_set_output_logits(batch.get(), n - 1, true), "cannot request logits");
        require(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "prefill failed");
        auto *last = llama_get_logits_ith(ctx.get(), -1);
        require(last && tap.hits == int(capture), "missing, duplicate or incompatible residual tensor");
        vector<float> logits(last, last + n_vocab);
        require(finite(logits) && (!capture || finite(tap.states)), "nonfinite output");
        if (!f.text.empty()) write_file(f.ids, ids);
        if (capture) write_file(f.capture, tap.states);
        write_file(f.logits, logits);
    };
    if (dir.empty()) {
        prefill(single, true);
    } else {
        for (string cmd; std::getline(std::cin, cmd);) {
            const bool from_text = cmd == "text" || cmd == "tokenize";
            require(from_text || cmd == "tokens" || cmd == "inject" || cmd == "baseline",
                    "unknown request");
            prefill({from_text ? dir / "text.txt" : Path(), dir / "ids.i32", dir / "states.f32",
                     dir / "logits.f32", cmd == "inject" ? dir / "delta.f32" : Path()},
                    cmd != "baseline", cmd == "tokenize");
            std::cout << "ok" << std::endl;
        }
    }
    return 0;
}
} // namespace

int main(int argc, char **argv) {
    try {
        llama_backend_init();
        int result = run(argc, argv);
        llama_backend_free();
        return result;
    } catch (const std::exception &e) {
        std::cerr << "hippo-varloop: " << e.what() << '\n';
        llama_backend_free();
        return 1;
    }
}
