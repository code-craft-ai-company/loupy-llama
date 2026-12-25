// reference - the same steps as loupy-llama on llama.cpp's own library, to compare with. See tests/compare.py.
//
//   reference MODEL PROMPT_FILE tokens SPECIAL(0|1)       the tokens of the prompt
//   reference MODEL PROMPT_FILE logits OUT THREADS        float32 logits after the prompt
//   reference MODEL PROMPT_FILE greedy N THREADS          the best token N times; speeds on standard error
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 5) { return 2; }
    std::ifstream in(argv[2], std::ios::binary);
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const std::string mode = argv[3];
    llama_log_set([](ggml_log_level l, const char * t, void *) { if (l == GGML_LOG_LEVEL_ERROR) { fputs(t, stderr); } }, nullptr);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = mode == "tokens";
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> tokens(text.size() + 16);
    const bool special = mode == "tokens" && atoi(argv[4]) != 0;
    tokens.resize(llama_tokenize(vocab, text.data(), text.size(), tokens.data(), tokens.size(), true, special));
    if (mode == "tokens") {
        for (auto t : tokens) { printf("%d\n", t); }
        return 0;
    }
    if (argc < 6) { return 2; }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = std::min(4096, llama_model_n_ctx_train(model));
    cp.n_batch = cp.n_ctx;
    cp.n_threads = cp.n_threads_batch = atoi(argv[5]);
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { return 1; }
    auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double t0 = now();
    if (llama_decode(ctx, llama_batch_get_one(tokens.data(), tokens.size()))) { return 1; }
    const float * logits = llama_get_logits_ith(ctx, -1);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    if (mode == "logits") {
        FILE * f = fopen(argv[4], "wb");
        fwrite(logits, sizeof(float), n_vocab, f);
        fclose(f);
        return 0;
    }
    double t1 = now();
    const int n = atoi(argv[4]);
    for (int i = 0; i < n; i++) {
        logits = llama_get_logits_ith(ctx, -1);
        llama_token t = std::max_element(logits, logits + n_vocab) - logits;
        printf("%d\n", t);
        if (i + 1 < n && llama_decode(ctx, llama_batch_get_one(&t, 1))) { return 1; }
    }
    double t2 = now();
    fprintf(stderr, "prompt %.1f tokens/s, output %.1f tokens/s\n", tokens.size() / (t1 - t0), (n - 1) / (t2 - t1));
}
