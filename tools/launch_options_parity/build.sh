#!/bin/sh
# build.sh TREE OUT.dylib [ORACLE]: the parser of TREE/src as a dylib that exports only phos_obs.
# BUILD is the portable build whose libraries it links (TREE/build when it is not set); it builds nothing there.
set -eu
tree=$1; out=$2; mode=${3:-}
here=$(cd "$(dirname "$0")" && pwd)
BUILD=${BUILD:-$tree/build}
obj=$(mktemp -d "${TMPDIR:-/tmp}/obj.XXXXXX")
src=$tree/src
flags="-O1 -std=c++20 -fvisibility=hidden -fvisibility-inlines-hidden $(sh "$here/flags.sh" compile "$BUILD" "$src")"
python3 -I "$here/fields.py" "$tree" > "$obj/fields.tsv"
awk -F'\t' '{printf "    s += \"%s=\" + show(o.%s) + \" \";\n", $1, $1}' "$obj/fields.tsv" > "$obj/fields.inc"
opt=$src/options
if [ -n "$mode" ]; then
    python3 -I "$here/instrument.py" "$opt" "$obj/options" >&2
    opt=$obj/options
    printf '#pragma once\n#include <string>\nextern std::string g_hits;\n#define HIT(line, text) (g_hits += std::to_string(line) + ":" + (text) + "\\x1f")\n' > "$obj/hit.h"
    flags="-include $obj/hit.h -DORACLE $flags"
fi
objects="$obj/obs.o $obj/lo.o"
c++ $flags -c "$opt/launch_options.cpp" -o "$obj/lo.o"
if [ -f "$opt/launch_options_f16.cpp" ]; then # the parser before this change had its transparency rules in a second file
    c++ $flags -c "$opt/launch_options_f16.cpp" -o "$obj/f16.o"
    objects="$objects $obj/f16.o"
fi
c++ $flags "-DFIELDS=\"$obj/fields.inc\"" -c "$here/obs.cpp" -o "$obj/obs.o"
c++ -dynamiclib -Wl,-exported_symbol,_phos_obs $objects $(sh "$here/flags.sh" link "$BUILD") -o "$out"
rm -rf "$obj"
