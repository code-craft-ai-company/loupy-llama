# loupy-llama

A port of [llama.cpp](https://github.com/ggml-org/llama.cpp) to the Loup language: it runs Llama and Qwen 2 models from GGUF files on
the CPU. The program is Loup throughout, with inline assembly for the inner loops, and links only the C library.

It is a port of the core of llama.cpp, not of all of it:

| | |
|---|---|
| Models | architecture `llama` (Llama 1 to 3, TinyLlama, SmolLM2 and others that use it) and `qwen2` (Qwen 2 and 2.5), without mixture-of-experts |
| Tensor types | F32, F16, Q8_0, Q4_0, Q5_0, Q4_K, Q6_K (so `Q4_0`, `Q8_0`, `Q4_K_M` and `Q6_K` files) |
| Tokenizers | SentencePiece, and byte pairs with the GPT-2, Llama 3, Qwen 2, StarCoder, SmolLM and related splitting rules |
| Sampling | greedy, temperature, top-k, top-p, min-p, repetition penalty |
| Chat formats | ChatML, Llama 2, Llama 3, Zephyr |
| Processors | x86-64 with AVX2, FMA and F16C; portable Loup code for others |

Not ported: GPU backends, the server, other architectures and tensor types, model conversion and quantization, grammars,
LoRA, YaRN and other rope scalings beyond linear and Llama 3 factors, and embeddings.

## Build and run

You need the Loup bootstrap compiler (`loup-bootstrap`) and clang. Developed and tested on x86-64 Linux.

```bash
LOUP=/path/to/loup-bootstrap ./build.sh
```

```bash
./loupy-llama -m model.gguf -p "Once upon a time" -n 100
```

```bash
./loupy-llama -m model.gguf -i
```

`./loupy-llama --help` lists the options. `LOUPY_LLAMA_PORTABLE=1` in the environment turns the AVX2 code off.

## How it compares with llama.cpp

Compared with llama.cpp at commit 237d04487 (`tests/README.md` says how to repeat it):

- **Tokens** are the same for the 47 test texts of nine vocabularies in llama.cpp's repository, and for the texts of
  `tests/compare.py` on ten models.
- **Logits** of F32 and F16 models agree to 0.008. For quantized models they differ by up to 0.91 (mean of the worst text
  0.29). That is the size of the difference between two builds of llama.cpp itself, AVX2 and AVX-512, on the same texts: up
  to 0.80 (0.24). Rounding a vector to 8 bits turns a difference in the last bit into a larger one.
- **Greedy text** was the same for all 60 tokens on both F16 models, SmolLM2 Q8_0 and a small F32 model. On other quantized
  models it parts from llama.cpp's somewhere: on Qwen2.5 0.5B Q8_0 after 41 tokens, on Qwen2.5 1.5B Q4_K_M after 5. The texts
  of llama.cpp's own two builds part as early on the Q4_K_M models (after 18 tokens on 0.5B, after 1 on 1.5B).
- **Sampled text** differs from llama.cpp for the same seed, because the random number generator is another one.

Speed in tokens per second, four threads on a 2.1 GHz Xeon virtual machine with four cores, a prompt of about 200 tokens
and 32 tokens of output, the median of three runs (the machine is shared; runs differ by 10% and more):

| Model | | loupy-llama | llama.cpp, AVX2 only | llama.cpp, all of the processor (AVX-512, AMX) |
|---|---|---:|---:|---:|
| SmolLM2 135M F16 | prompt | 662 | 740 | 983 |
| | output | 77 | 81 | 86 |
| SmolLM2 135M Q8_0 | prompt | 522 | 583 | 2256 |
| | output | 93 | 100 | 205 |
| TinyLlama 1.1B Q4_0 | prompt | 75 | 94 | 296 |
| | output | 22 | 24 | 47 |
| TinyLlama 1.1B Q4_K_M | prompt | 128 | 132 | 225 |
| | output | 24 | 26 | 25 |
| Qwen2.5 0.5B Q8_0 | prompt | 224 | 247 | 1286 |
| | output | 37 | 42 | 71 |
| Qwen2.5 0.5B Q4_K_M | prompt | 214 | 159 | 344 |
| | output | 39 | 44 | 54 |
| Qwen2.5 1.5B Q4_K_M | prompt | 104 | 129 | 222 |
| | output | 17 | 21 | 22 |

A prompt is computed several tokens at a time: each weight row, and each row of the key/value cache, is unpacked once for
three or four tokens (`src/tiles.lphc`). The results are the same bits as one token at a time, so they depend neither on the
batch size nor on the number of threads.

## Limits to know

- The ARM code paths (portable kernels, atomic operations) have not been run on an ARM machine.
- Chat formats are recognized by the marks in the model's template; the Jinja template itself is not run. A default system
  text that a template adds, as Qwen 2.5's does, is therefore missing; give one with `--system`.
- The key/value cache is float16 and the context does not shift: when it is full, the text ends.

## Files

| File | Holds | From |
|---|---|---|
| `src/main.lphc` | the command line | `tools/completion` |
| `src/model.lphc` | the layers and the key/value cache | `src/models/llama.cpp`, `src/models/qwen2.cpp`, `src/llama-kv-cache.cpp` |
| `src/jobs.lphc`, `src/pool.lphc` | tensor operations and the threads that share them | `ggml/src/ggml-cpu` |
| `src/kernels.lphc`, `src/kquants.lphc`, `src/tiles.lphc` | inner loops; `tiles` is written by `tools/gen_tiles.py` | `ggml/src/ggml-cpu`, `ggml/src/ggml-quants.c` |
| `src/gguf.lphc` | the file reader; checks every size against the file | `ggml/src/gguf.cpp` |
| `src/vocab.lphc`, `src/unicode.lphc` | the tokenizers | `src/llama-vocab.cpp`, `src/unicode.cpp` |
| `src/sampler.lphc`, `src/chat.lphc` | sampling and chat formats | `src/llama-sampler.cpp`, `src/llama-chat.cpp` |
| `src/mem.lphc`, `src/cpu.lphc` | raw memory, file mapping, processor features | |

## Licence

MIT, as llama.cpp. This is a derived work of llama.cpp and ggml, copyright the ggml authors; see `LICENSE`.
