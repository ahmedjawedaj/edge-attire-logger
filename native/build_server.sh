#!/usr/bin/env bash
# bash build_server.sh LLAMA_CPP_DIR OUT : needs a built llama.cpp (commit 620d2225c)
set -e; L=$1; OUT=$2; HERE=$(cd "$(dirname "$0")" && pwd); D="-DCPPHTTPLIB_TCP_NODELAY=1"
g++ -O2 -std=c++17 $D "$HERE/edge_vlm_server.cpp" "$L/vendor/cpp-httplib/httplib.cpp" -I"$L/include" -I"$L/ggml/include" -I"$L/tools/mtmd" -I"$L/vendor" -I"$L/vendor/cpp-httplib" \
  -L"$L/build/bin" -lmtmd -lllama -lggml -lggml-base -lpthread -Wl,-rpath,"$L/build/bin" -o "$OUT"
