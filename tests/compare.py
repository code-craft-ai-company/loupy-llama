#!/usr/bin/env python3
"""Compares loupy-llama with llama.cpp on model files.

usage: compare.py REFERENCE MODEL.gguf...

REFERENCE is tests/reference.cpp, built against llama.cpp (tests/README.md). For each model and each text the tokens must be
the same, and, when the text fits the context that the model was trained for, the logits after the text must agree: to 0.01 for F32 and F16 models, and for the quantized ones to a mean
difference of 0.5, because rounding a vector to 8 bits turns differences in the last bit into larger ones (llama.cpp's
own code paths for different processors differ from each other by as much). The logits must also be the same bytes when the
text is computed one token at a time on one thread.
"""
import os
import re
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
OURS = os.environ.get("LOUPY_LLAMA", os.path.join(HERE, "..", "loupy-llama"))
TEXTS = [
    "Once upon a time",
    "The capital of France is",
    "def fibonacci(n):\n    if n < 2:\n        return n\n    return",
    "  Zwölf Boxkämpfer jagen   Viktor\n\n\tquer über den Sylter Deich. 1234567 tokens — 你好，世界 🦙 it's we'LL",
    " ".join(f"{i} squared is {i * i}." for i in range(1, 60)),
]


def run(*args):
    return subprocess.run(args, check=True, capture_output=True).stdout


def floats(path):
    data = open(path, "rb").read()
    return struct.unpack(f"<{len(data) // 4}f", data)


def main():
    reference, models = sys.argv[1], sys.argv[2:]
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        text, a, b, c = (os.path.join(tmp, n) for n in ("text", "a", "b", "c"))
        for model in models:
            info = run(OURS, "-m", model, "--info").decode()
            exact = "quantized" if "type Q" in info else "float"
            context = int(re.search(r"a context of (\d+)", info).group(1))
            worst = mean = 0.0
            tokens = same = texts = 0
            for t in TEXTS:
                with open(text, "w") as f:
                    f.write(t)
                ref = run(reference, model, text, "tokens", "0")
                if ref != run(OURS, "-m", model, "-f", text, "--tokenize"):
                    print(f"{model}: the tokens of {t[:30]!r} differ")
                    bad += 1
                tokens += len(ref.split())
                if len(ref.split()) > context:
                    continue
                texts += 1
                run(reference, model, text, "logits", a, "2")
                run(OURS, "-m", model, "-f", text, "-t", "2", "--logits", b)
                run(OURS, "-m", model, "-f", text, "-t", "1", "-b", "1", "--logits", c)
                if open(b, "rb").read() != open(c, "rb").read():
                    print(f"{model}: the logits of {t[:30]!r} depend on the batch size or the threads")
                    bad += 1
                x, y = floats(a), floats(b)
                d = [abs(p - q) for p, q in zip(x, y)]
                worst, mean = max(worst, max(d)), max(mean, sum(d) / len(d))
                same += x.index(max(x)) == y.index(max(y))
            ok = len(x) == len(y) and (worst < 0.01 if exact == "float" else mean < 0.5)
            bad += not ok
            print(f"{os.path.basename(model)}: {tokens} tokens; logits differ by {worst:.4f} at most, {mean:.4f} in the "
                  f"mean of the worst text; same best token {same} of {texts}; {'ok' if ok else 'WRONG'}")
    sys.exit(1 if bad else 0)


main()
