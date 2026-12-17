#!/usr/bin/env bash
# Build keyrag._native (nanobind) in place.
# Prereqs: g++, Python headers, nanobind installed for the target interpreter:
#   python3 -m pip install nanobind        (or uv pip install nanobind)
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-python3}"
NB_INC="$($PY -c 'import nanobind; print(nanobind.include_dir())')"
NB_SRC="$(dirname "$NB_INC")/src"
NB_EXT="$(dirname "$NB_INC")/ext/robin_map/include"
EXT="$($PY -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"
PY_INC="$($PY -c 'import sysconfig; print(sysconfig.get_paths()["include"])')"

CXX="${CXX:-g++}"
"$CXX" -O3 -std=c++17 -shared -fPIC \
    -I"$NB_INC" -I"$NB_EXT" -I"$PY_INC" \
    native/_native.cpp "$NB_SRC"/nb_combined.cpp \
    -o "keyrag/_native${EXT}"
echo "built keyrag/_native${EXT}"
