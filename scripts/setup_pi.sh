#!/usr/bin/env bash
# Pi 5: install build/runtime dependencies and build the pinned llama.cpp (CPU backend).
# Saves the commit, CMake cache, compiler/CMake versions and binary version to manifests/build/.
set -euo pipefail

LLAMA_COMMIT="${LLAMA_COMMIT:-620d2225cc436ab0b001e3200e590e3b286ef9ab}"
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LLAMA_DIR="$REPO_DIR/third_party/llama.cpp"
BUILD_DIR="$LLAMA_DIR/build"
OUT_DIR="$REPO_DIR/manifests/build"
JOBS="${JOBS:-4}"

sudo apt-get update
# python3-yaml: config loading. python3-pil (Pillow): image checks in the official input preflight -
# installed from apt so it matches the system Python the harness runs with.
sudo apt-get install -y git cmake build-essential libssl-dev python3-venv python3-pip \
    v4l-utils ffmpeg jq python3-yaml python3-pil

if [ ! -d "$LLAMA_DIR/.git" ]; then
    git clone https://github.com/ggml-org/llama.cpp "$LLAMA_DIR"
fi
git -C "$LLAMA_DIR" fetch --quiet origin
git -C "$LLAMA_DIR" checkout --quiet "$LLAMA_COMMIT"

# Versioned local patches (spec 4.2 / 7): applied once; an already-applied patch is detected and kept.
for patch in "$REPO_DIR"/patches/llama.cpp/*.patch; do
    [ -e "$patch" ] || continue
    if git -C "$LLAMA_DIR" apply --reverse --check "$patch" 2>/dev/null; then
        echo "patch already applied: $(basename "$patch")"
    else
        git -C "$LLAMA_DIR" apply "$patch"
        echo "patch applied: $(basename "$patch")"
    fi
done

# CPU backend only (spec §4.2). GGML_NATIVE (default ON) tunes for the Pi's Cortex-A76.
cmake -S "$LLAMA_DIR" -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build "$BUILD_DIR" --config Release -j "$JOBS" \
    --target llama-server llama-mtmd-cli llama-cli llama-bench llama-quantize

mkdir -p "$OUT_DIR"
git -C "$LLAMA_DIR" rev-parse HEAD > "$OUT_DIR/llama_cpp_commit.txt"
git -C "$LLAMA_DIR" status --porcelain > "$OUT_DIR/llama_cpp_local_changes.txt"
(cd "$REPO_DIR" && sha256sum patches/llama.cpp/*.patch 2>/dev/null) > "$OUT_DIR/llama_cpp_patches_sha256.txt" || true
cp "$BUILD_DIR/CMakeCache.txt" "$OUT_DIR/CMakeCache.txt"
{
    gcc --version | head -1
    cmake --version | head -1
    python3 --version
    "$BUILD_DIR/bin/llama-server" --version 2>&1
} > "$OUT_DIR/toolchain_versions.txt"

echo "Build OK: $(cat "$OUT_DIR/llama_cpp_commit.txt")"
