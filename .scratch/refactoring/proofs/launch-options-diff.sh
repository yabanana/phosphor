#!/bin/sh
# launch-options-diff.sh BASE_TREE CANDIDATE_TREE  exit 0: same outcomes, 1: the diff shows what differs, 2: no comparison
# launch-options-diff.sh TREE                      list the options that change no member: the member list misses one
# GLM_INCLUDE overrides the GLM headers (default: the ones fetched by the build of the main checkout).
set -eu
here=$(cd "$(dirname "$0")" && pwd)
glm=${GLM_INCLUDE:-$(git -C "$here" rev-parse --path-format=absolute --git-common-dir)/../build/_deps/glm-src}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

# The member list was generated on phase/f17: drop what only that branch has.  A member that a candidate removes
# does not compile: add it here, which drops it from both trees.
grep -vE 'o\.(post[A-Z]|fovY|lensFocus|debugPost(View|Corrupt)|debugDisplayHeadroom)' "$here/L02-parser-order.dump.inc" >"$work/members.inc"

build() { # tree program
    catalogue=$1/src/testbench/scenario_catalogue.cpp
    [ -f "$catalogue" ] || catalogue=
    c++ -std=c++20 -I"$1/src" -I"$glm" -I"$work" -Wl,-dead_strip "$here/launch-options-state.cpp" \
        "$1"/src/core/launch_options*.cpp "$1"/src/testbench/*_validation.cpp "$1"/src/testbench/*_fixture.cpp ${catalogue:+"$catalogue"} -o "$2" || exit 2
}

if [ $# -eq 1 ]; then
    build "$1" "$work/tree"
    "$work/tree" --check-options "$here/L02-parser-order.tokens.tsv"
    exit
fi
build "$1" "$work/base"
build "$2" "$work/candidate"
for side in base candidate; do
    "$work/$side" "$here/L02-parser-order.tokens.tsv" "$here/launch-options-cases.tsv" >"$work/$side.txt" || exit 2
done
diff -U4 "$work/base.txt" "$work/candidate.txt"
