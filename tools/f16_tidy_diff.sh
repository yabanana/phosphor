#!/usr/bin/env bash
# F16-B0: clang-tidy on the lines ADDED by a diff (.scratch/f16/b0-spec.md section 4.3).
#
#   tools/f16_tidy_diff.sh [--base REF] --build-dir DIR
#
# Runs Homebrew LLVM's clang-tidy-diff.py (-p1) on `git diff -U0 REF` restricted to C++ files outside shaders/ (MSL
# headers there include <metal_stdlib>, which clang-tidy cannot parse: found by writer 02), with the
# repository's tools/clang-tidy/f16.clang-tidy (not a root .clang-tidy, so editors and clangd are unaffected) and the compile_commands.json in DIR. REF defaults to the merge-base of HEAD
# and phase/f16. Exit 1 when any warning lands on an added line (WarningsAsErrors is '*'), 0 when none,
# 2 on a usage or tool error (missing clang-tidy or compilation database, clang-tidy crashed).
# Files that are not in the compilation database (headers, new files) are still passed to clang-tidy;
# add -DCMAKE_EXPORT_COMPILE_COMMANDS=ON to the build that provides DIR.
set -euo pipefail

base=""
build_dir=""
while [ $# -gt 0 ]; do
    case "$1" in
        --base) [ $# -ge 2 ] || { echo "f16_tidy_diff: --base needs a value" >&2; exit 2; }; base="$2"; shift 2 ;;
        --build-dir) [ $# -ge 2 ] || { echo "f16_tidy_diff: --build-dir needs a value" >&2; exit 2; }; build_dir="$2"; shift 2 ;;
        -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
        *) echo "f16_tidy_diff: unknown argument: $1" >&2; exit 2 ;;
    esac
done
[ -n "$build_dir" ] || { echo "f16_tidy_diff: --build-dir is required" >&2; exit 2; }

llvm="${F16_LLVM_PREFIX:-$(brew --prefix llvm 2>/dev/null || true)}"
tidy="$llvm/bin/clang-tidy"
tidy_diff="$llvm/share/clang/clang-tidy-diff.py"
[ -x "$tidy" ] && [ -f "$tidy_diff" ] || { echo "f16_tidy_diff: clang-tidy not found under '$llvm' (brew install llvm)" >&2; exit 2; }

# The clang-tidy configuration is the one next to this script (the canonical ready run executes the phase/f16 copy of the
# script and its configuration from a temporary directory against a writer slot); the repository is the current one.
config="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/clang-tidy/f16.clang-tidy"
root="$(git rev-parse --show-toplevel)" || { echo "f16_tidy_diff: not inside a git repository" >&2; exit 2; }
cd "$root"
build_dir="$(cd "$build_dir" 2>/dev/null && pwd)" || { echo "f16_tidy_diff: build dir does not exist" >&2; exit 2; }
[ -f "$build_dir/compile_commands.json" ] || { echo "f16_tidy_diff: $build_dir/compile_commands.json missing" >&2; exit 2; }
[ -f "$config" ] || { echo "f16_tidy_diff: $config missing" >&2; exit 2; }
if [ -z "$base" ]; then
    base="$(git merge-base HEAD phase/f16)" || { echo "f16_tidy_diff: cannot compute merge-base HEAD phase/f16 (use --base)" >&2; exit 2; }
fi

# New untracked files are made visible to `git diff` as intent-to-add entries only in a copy of the index.
tmp_index="$(mktemp)"
out="$(mktemp)"
err="$(mktemp)"
trap 'rm -f "$tmp_index" "$out" "$err"' EXIT
cp "$(git rev-parse --git-path index)" "$tmp_index"
export GIT_INDEX_FILE="$tmp_index"
git ls-files --others --exclude-standard -z | xargs -0 -r git add -N --

diff_text="$(git diff -U0 --no-color --no-ext-diff --diff-filter=ACMR "$base" -- '*.cpp' '*.cc' '*.cxx' '*.h' '*.hpp' '*.mm' \
    ':(exclude)shaders/**' || true)"
if [ -z "$diff_text" ]; then
    echo "f16_tidy_diff: no C++ changes since $base"
    exit 0
fi

status=0
printf '%s\n' "$diff_text" | python3 -I "$tidy_diff" -p1 -path "$build_dir" -clang-tidy-binary "$tidy" \
    -config-file "$config" -quiet -hide-progress >"$out" 2>"$err" || status=$?

# Diagnostics on added lines: `file:line:col: warning|error: ...`.
if grep -Eq '^[^ ]+:[0-9]+:[0-9]+: (warning|error):' "$out"; then
    cat "$out"
    exit 1
fi
if [ "$status" -ne 0 ]; then
    cat "$out" "$err" >&2
    echo "f16_tidy_diff: clang-tidy-diff.py failed (exit $status) without a diagnostic on an added line" >&2
    exit 2
fi
exit 0
