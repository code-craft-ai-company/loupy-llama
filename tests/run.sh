#!/bin/sh
# Builds and runs the tests that need no model: the kernels, and the tokenizers on llama.cpp's own test data.
#
#   LOUP=<compiler> LLAMA_CPP=<llama.cpp checkout> tests/run.sh
set -eu
cd "$(dirname "$0")/.."
LOUP=${LOUP:-$(command -v loup-bootstrap || command -v loup || true)}
[ -n "$LOUP" ] || { echo "run.sh: no loup compiler on the PATH; set LOUP" >&2; exit 2; }
mkdir -p build
"$LOUP" build src/kernel_test.lphc --target native -o build/kernel_test
"$LOUP" build src/vocab_test.lphc --target native -o build/vocab_test
build/kernel_test
if [ -z "${LLAMA_CPP:-}" ]; then
    echo "SKIPPED: the tokenizer tests; set LLAMA_CPP to a llama.cpp checkout"
    exit 0
fi
for v in llama-spm phi-3 llama-bpe gpt-2 qwen2 refact starcoder command-r mpt; do
    build/vocab_test "$LLAMA_CPP/models/ggml-vocab-$v.gguf"
done
