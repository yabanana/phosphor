#!/bin/sh
# flags.sh compile BUILD SRC | link BUILD: what a program outside CMake needs to use the sources and the libraries of a portable build.
set -eu
cache=$2/CMakeCache.txt
dep() { sed -n "s/^FETCHCONTENT_SOURCE_DIR_$1:[A-Z]*=\(..*\)$/\1/p" "$cache" | grep . || echo "$build/_deps/$(echo "$1" | tr 'A-Z' 'a-z')-src"; }
build=$2
if [ "$1" = compile ]; then
    echo "-DGLM_ENABLE_EXPERIMENTAL -DGLM_FORCE_DEPTH_ZERO_TO_ONE -DGLM_FORCE_RADIANS -mmacosx-version-min=26.0 -I$3 -I$build/generated" \
         "-I$(dep GLM) -I/opt/homebrew/include -I$(dep MESHOPTIMIZER)/src -isystem $(dep TINYGLTF) -isystem $(dep MIKKTSPACE)"
else
    echo "-mmacosx-version-min=26.0 $build/libphosphor_core.a $build/_deps/glm-build/glm/libglm.a /opt/homebrew/lib/libSDL3.0.dylib" \
         "$build/_deps/meshoptimizer-build/libmeshoptimizer.a $build/libmikktspace.a -Wl,-rpath,/opt/homebrew/lib"
fi
