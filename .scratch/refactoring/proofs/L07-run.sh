#!/bin/sh
# usage: L07-run.sh <source tree (phase/f17 81d38a9c)> <empty work dir>; CPU only, compiles the unmodified shaders/materials/bsdf.h against a scalar shim.
set -eu
here=$(cd "$(dirname "$0")" && pwd); src=$1; work=$2; mkdir -p "$work/shim"
cp "$here/L07-metal-shim.h" "$work/shim/metal_stdlib"
sed -n '134,445p' "$src/shaders/material_shading.h" > "$work/lights.inc"
# The shim defines `thread`, `device` and `constant` as macros: every standard header must be read before it.
std='-include functional -include thread -include mutex -include vector -include random -include string -include cstdio'
for n in energy reciprocity vndf; do
  nice "${CXX:-clang++}" -std=c++20 -O2 -ffp-contract=off -w $std -I"$work/shim" -I"$work" -I"$here" -I"$src/shaders" -I"$src/src" "$here/L07-$n.cpp" -o "$work/$n"
  echo "== $n"; nice "$work/$n"
done
