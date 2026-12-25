# Tests

`tests/run.sh` checks the kernels (AVX2 against portable, on random rows) and the tokenizers (the 47 texts of each of nine
vocabularies in llama.cpp's `models/` directory). It needs a Loup compiler and, for the tokenizers, a llama.cpp checkout.

`tests/compare.py` compares tokens and logits with llama.cpp itself on real model files. Build llama.cpp, then the small
reference program, then run it on any models of the supported kinds:

```bash
cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release && cmake --build llama.cpp/build --target llama -j
```

```bash
g++ -O2 -std=c++17 -Illama.cpp/include -Illama.cpp/ggml/include tests/reference.cpp -o build/reference \
    -Lllama.cpp/build/bin -lllama -lggml -lggml-base -lggml-cpu -Wl,-rpath,$PWD/llama.cpp/build/bin
```

```bash
tests/compare.py build/reference MODEL.gguf...
```
