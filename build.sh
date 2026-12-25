#!/bin/sh
# Builds ./loupy-llama. LOUP names the compiler (default: loup-bootstrap or loup on the PATH).
set -eu
cd "$(dirname "$0")"
LOUP=${LOUP:-$(command -v loup-bootstrap || command -v loup || true)}
[ -n "$LOUP" ] || { echo "build.sh: no loup compiler on the PATH; set LOUP" >&2; exit 2; }
exec "$LOUP" build --target native -o loupy-llama
