#!/bin/sh
# run.sh WORK [CANDIDATE]: compare the parser of the commit CANDIDATE (HEAD) with the one of START, the last commit before the change.
# The model, its cases and the oracle come from MODEL, the commit on which they were written: its rules are the same.
# WORK is an empty folder with room for about 3 GB; nothing outside it is written.  CPU only.
# DEPS: a folder with <dependency>-src for a build without network.
set -eu
export PHOSPHOR_NO_GPU_RUN=1
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$1"
work=$(cd "$1" && pwd)
export TMPDIR=$work
repo=$(git -C "$here" rev-parse --show-toplevel)
MODEL=0e98d53835d3612460c7cc725db5031f68cebb44
START=${START:-69486cc34e5944d9e97d14e8c93c6f3d9d20d238}
candidate=$(git -C "$repo" rev-parse "${2:-HEAD}^{commit}")

tree() { # NAME COMMIT TARGET: the sources of a commit and their portable build
    mkdir "$work/$1"
    git -C "$repo" archive "$2" | tar -x -C "$work/$1"
    set -- "$work/$1" "$3"
    offline=
    if [ -n "${DEPS:-}" ]; then
        for n in DOCTEST GLM IMGUI MESHOPTIMIZER METAL_CPP MIKKTSPACE TINYGLTF; do
            offline="$offline -DFETCHCONTENT_SOURCE_DIR_$n=$DEPS/$(echo $n | tr 'A-Z' 'a-z')-src"
        done
    fi
    cmake -S "$1" -B "$1/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DPHOSPHOR_BUILD_APP=OFF -DPHOSPHOR_NO_GPU_RUN=ON $offline > "$1.log" 2>&1
    cmake --build "$1/build" -j "${JOBS:-6}" --target "$2" >> "$1.log" 2>&1
}
tree model $MODEL phosphor_core
tree start "$START" phosphor_core
tree candidate "$candidate" phosphor_tests
echo "start $START candidate $candidate"

sh "$here/build.sh" "$work/start" "$work/start.dylib"
sh "$here/build.sh" "$work/model" "$work/oracle.dylib" oracle
sh "$here/build.sh" "$work/candidate" "$work/candidate.dylib"

std="-O1 -std=c++20"
model="$(sh "$here/flags.sh" compile "$work/model/build" "$work/model/src")"
c++ $std $model "$here/facts.cpp" $(sh "$here/flags.sh" link "$work/model/build") -o "$work/facts"
grep -rhoE '"[a-z0-9][a-zA-Z0-9/=_.@-]*"' "$work/model/src/testbench" | tr -d '"' | sort -u > "$work/names.txt"
"$work/facts" < "$work/names.txt" > "$work/facts.tsv"

# the command lines of the existing tests: the test objects of the candidate, with its parser behind logger.cpp
own="$(sh "$here/flags.sh" compile "$work/candidate/build" "$work/candidate/src")"
c++ $std $own -DparseLaunchOptions=parseLaunchOptionsReal -c "$work/candidate/src/options/launch_options.cpp" -o "$work/real.o"
c++ $std $own -c "$here/logger.cpp" -o "$work/logger.o"
c++ $(find "$work/candidate/build/tests/CMakeFiles/phosphor_tests.dir" -name "*.o") "$work/logger.o" "$work/real.o" \
    $(sh "$here/flags.sh" link "$work/candidate/build") -o "$work/tests_logged"
(cd "$work/candidate" && PARSER_LOG="$work/tests.argv" "$work/tests_logged" -sf='*' > "$work/tests.log" 2>&1) || { tail -5 "$work/tests.log"; exit 1; }
grep "test cases:" "$work/tests.log"

python3 -I "$here/model.py" "$work/facts.tsv" "$work/model" "$work/cases"
c++ $std "$here/parity.cpp" -o "$work/parity"
"$work/parity" "$work/start.dylib" "$work/candidate.dylib" "$work/oracle.dylib" "$work/facts.tsv" "$work/cases/cases.tsv" "$work/tests.argv"
