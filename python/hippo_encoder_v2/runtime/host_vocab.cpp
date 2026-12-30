// CPU-only vocabulary extraction and length check with the worker's llama.cpp flags.
#include "llama.h"
#include "gguf.h"
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    if (argc == 4 && std::string(argv[1]) == "--extract") {
        gguf_init_params params{};
        params.no_alloc = true;
        auto *src = gguf_init_from_file(argv[2], params);
        if (!src) return 1;
        std::cout << gguf_get_data_offset(src) << '\n';
        auto *vocab = gguf_init_empty();
        gguf_set_kv(vocab, src);
        bool ok = gguf_write_to_file(vocab, argv[3], true);
        gguf_free(vocab);
        gguf_free(src);
        return ok ? 0 : 1;
    }
    if (argc != 2) return 1;
    auto params = llama_model_default_params();
    params.vocab_only = true;
    params.n_gpu_layers = 0;
    auto *model = llama_model_load_from_file(argv[1], params);
    if (!model) return 1;
    const std::string text(std::istreambuf_iterator<char>(std::cin), {});
    if (text.empty() || text.size() > 1048576) return 1;
    std::vector<llama_token> ids(512);
    int n = llama_tokenize(llama_model_get_vocab(model), text.data(), text.size(),
                           ids.data(), ids.size(), true, false);
    llama_model_free(model);
    if (n < 1 || n > 512) return 2;
    std::cout.write(reinterpret_cast<const char *>(ids.data()), n * sizeof(llama_token));
    return std::cout.good() ? 0 : 1;
}
