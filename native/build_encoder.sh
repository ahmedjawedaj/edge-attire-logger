#!/usr/bin/env bash
# bash build_encoder.sh LLAMA_DIR OUTDIR : a private libmtmd with the fast picture encoder. The llama.cpp build itself is not touched.
set -e; L=$1; O=$2; H=$(cd "$(dirname "$0")" && pwd); mkdir -p $O; O=$(cd $O && pwd); B=$L/build/tools/mtmd
python3 $H/encoder_repack.py $L/tools/mtmd/clip.cpp $O/clip.cpp
F=$(grep -h "^CXX_DEFINES\|^CXX_INCLUDES\|^CXX_FLAGS" $B/CMakeFiles/mtmd.dir/flags.make | sed 's/^[A-Z_]* = //' | tr '\n' ' '); (cd $B && c++ $F -I$L/tools/mtmd -c $O/clip.cpp -o $O/clip.o)
cd $B; bash -c "$(sed "s#-o ../../bin/libmtmd.so[^ ]*#-o $O/libmtmd.so.0#; s#CMakeFiles/mtmd.dir/clip.cpp.o#$O/clip.o#" CMakeFiles/mtmd.dir/link.txt)"; ls -la $O/libmtmd.so.0
