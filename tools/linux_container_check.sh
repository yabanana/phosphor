#!/usr/bin/env bash
# F16 closure A7 (WP LINUX, boxes 30:141, 36:100, 36:103): the "Linux / cloud sessions" commands of CLAUDE.md, run in a Linux
# container on the colima Docker engine, with the verdict in the exit code.
#
#   cmake -S . -B build/linux -G Ninja -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++
#   cmake --build build/linux
#   ctest --test-dir build/linux
#   cmake --build build/linux --target metal_syntax_check
#
# plus the supplementary checks of ticket 36 / 30: phosphor_core is free of Metal / Apple headers (the compile lines, the headers each
# phosphor_core object really includes -- ninja's dependency log --, a textual include scan of its sources and headers, and the decal
# files present in libphosphor_core.a) and the decal doctests of ticket 36 with the controls of items 6 and 7 printed.
#
# The worktree is mounted READ-ONLY at /src; the only writable part is a named Docker volume mounted at /src/build/linux (so the commands
# above run literally, from /src, and nothing is written to the worktree).  The image is ubuntu:24.04 (public, arm64 on Apple silicon)
# plus apt packages clang, clang-tools (clang-scan-deps: CMake 3.28 scans C++20 sources with it), lld, make (tools/test_f16_keys_30.py
# configures a nested project with CMake's default generator), cmake, ninja-build, git, python3; dependencies are fetched by CMake's
# FetchContent from their public GitHub repositories, exactly as in CI (.github/workflows/ci.yml, job core-linux).  No personal data is
# sent anywhere.  One environment
# accommodation, not a command change: the linker is chosen through LDFLAGS (--linker) because the colima VM is small (2 CPUs, 4 GiB,
# shared): GNU ld was killed at 700 MiB while linking phosphor_tests (measured), lld links it in about 390 MiB.
#
# usage: tools/linux_container_check.sh [--src DIR] [--log DIR] [--jobs N] [--memory SIZE] [--volume NAME] [--fresh]
#                                       [--linker lld|gold|bfd] [--heavy-lock HOLDER] [--control]
#   --src DIR      worktree to check (default: the repository this script lives in)
#   --log DIR      host folder for container.log and summary.txt (default: SRC/build/linux-container-check)
#   --jobs N       parallel compile jobs (default 2: the colima VM has 2 CPUs)
#   --memory SIZE  docker --memory (and --memory-swap) limit of the container, e.g. 700m (default: none).  A cgroup limit makes an
#                  out-of-memory kill local to this container (the VM is shared with other containers).
#   --volume NAME  build volume (default phosphor-linux-build-<hash of the SRC path>); kept between runs (incremental)
#   --fresh        remove the build volume first (full rebuild, dependencies fetched again)
#   --linker L     lld (default) | gold | bfd: the linker of the build (LDFLAGS at the first configure of the volume; bfd adds
#                  --no-keep-memory).  CI uses GNU ld (bfd); it did not fit a 700 MiB container here.
#   --heavy-lock H run the container under `tools/heavy_lock.py run --weight 1 --holder H` (a build: one slot of the machine)
#   --control      negative control of the verdict: the same checks on a throwaway copy of SRC in which one decal doctest is broken
#                  (tests/test_decal_scene.cpp: `dropped == 6` -> `== 7`), reusing SRC's build volume (incremental).  The control PASSES
#                  (exit 0, `CONTROL=PASS`) only when ctest and the decal doctests are red and the verdict is FAIL; a green run is
#                  `CONTROL=FAIL` (exit 1: the verdict cannot go red).
# Exit: 0 every check PASS; 1 at least one check FAILED (summary.txt says which); 2 usage or infrastructure error (docker unreachable,
# image build failed, the container did not run).  summary.txt ends with `VERDICT=PASS|FAIL`.
# Requires: docker CLI + colima (`colima start` is run only if the daemon is unreachable; no other setting is touched).
# Portable: bash 3.2 (macOS) and bash 5.

# The whole body is a function: bash parses the script completely before it runs (it may be edited during a long run).
main() {
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd -P)"
SRC="$ROOT"
LOG=""
JOBS=2
MEMORY=""
VOLUME=""
FRESH=0
HOLDER=""
CONTROL=0
LINKER=lld
IMAGE="phosphor-linux-check:ubuntu24.04-v4"

usage() { sed -n '2,/^# Portable/p' "${BASH_SOURCE[0]:-$0}" | sed 's/^# \{0,1\}//' >&"${1:-2}"; exit "${2:-2}"; }

while [ $# -gt 0 ]; do
    case "$1" in
        --src) SRC="$(cd "$2" && pwd -P)" || exit 2; shift 2 ;;
        --log) LOG="$2"; shift 2 ;;
        --jobs) JOBS="$2"; shift 2 ;;
        --memory) MEMORY="$2"; shift 2 ;;
        --volume) VOLUME="$2"; shift 2 ;;
        --fresh) FRESH=1; shift ;;
        --heavy-lock) HOLDER="$2"; shift 2 ;;
        --control) CONTROL=1; shift ;;
        --linker) LINKER="$2"; shift 2 ;;
        -h|--help) usage 1 0 ;;
        *) echo "unknown argument: $1" >&2; usage ;;
    esac
done
case "$JOBS" in ''|*[!0-9]*) echo "--jobs needs a positive integer" >&2; exit 2 ;; esac
case "$LINKER" in lld|gold|bfd) ;; *) echo "--linker is lld, gold or bfd" >&2; exit 2 ;; esac
[ -f "$SRC/CMakeLists.txt" ] && [ -d "$SRC/src/renderer" ] || { echo "not a phosphor worktree: $SRC" >&2; exit 2; }
if [ -z "$VOLUME" ]; then
    VOLUME="phosphor-linux-build-$(printf '%s' "$SRC" | shasum | cut -c1-10)"
fi
if [ "$CONTROL" = 1 ]; then
    [ -n "$LOG" ] || LOG="$SRC/build/linux-container-check-control"
    mkdir -p "$SRC/build" && TMP="$(mktemp -d "$SRC/build/linux-control.XXXXXX")" || exit 2   # under $HOME: shared with the colima VM
    trap 'rm -rf "$TMP"' EXIT
    # a full copy with the modification times kept (rsync -a): only the file broken below is newer than the build volume's objects
    rsync -a --exclude=/build --exclude=/.git "$SRC/" "$TMP/src/" || exit 2
    grep -q 'CHECK(table.dropped == 6);' "$TMP/src/tests/test_decal_scene.cpp" || { echo "control: the line to break is gone" >&2; exit 2; }
    python3 - "$TMP/src/tests/test_decal_scene.cpp" <<'PY' || exit 2
import sys
path = sys.argv[1]
text = open(path).read()
open(path, "w").write(text.replace("CHECK(table.dropped == 6);", "CHECK(table.dropped == 7);", 1))
PY
    SRC="$TMP/src"
    # Its own build volume: the broken object is newer than the real source, so a later normal run sharing the volume would not rebuild
    # it and would test the broken doctest (closure 7c, 2026-12-17: LINUX-30-lx1 rerun after lx3 failed `CHECK( 6 == 7 )`).
    VOLUME="$VOLUME-control"
fi
[ -n "$LOG" ] || LOG="$SRC/build/linux-container-check"
mkdir -p "$LOG" "$SRC/build/linux" || exit 2     # build/linux is the (git-ignored) mount point of the build volume
LOG="$(cd "$LOG" && pwd -P)"
SUMMARY="$LOG/summary.txt"
CLOG="$LOG/container.log"
: > "$SUMMARY"

note() { echo "$*" | tee -a "$SUMMARY"; }

# --- the Docker engine (colima) -------------------------------------------------------------------------------------------------------
command -v docker >/dev/null 2>&1 || { echo "docker CLI not found" >&2; exit 2; }
if ! docker info >/dev/null 2>&1; then
    echo "docker daemon not reachable: colima start" >&2
    colima start >&2 || exit 2
    docker info >/dev/null 2>&1 || { echo "docker daemon still not reachable" >&2; exit 2; }
fi

# --- the image: public ubuntu:24.04 + the CI toolchain (built once; the Dockerfile is the text below) ------------------------------------
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "building image $IMAGE" >&2
    docker build -t "$IMAGE" - >&2 <<'DOCKERFILE' || { echo "image build failed" >&2; exit 2; }
FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates git cmake ninja-build clang clang-tools lld make python3 \
 && rm -rf /var/lib/apt/lists/*
DOCKERFILE
fi

if [ "$FRESH" = 1 ]; then
    docker volume rm "$VOLUME" >/dev/null 2>&1 || true
fi
docker volume create "$VOLUME" >/dev/null || exit 2

# --- the in-container script: every step reports `@@END <name> rc=<n>` and the checks `@@RESULT <name> PASS|FAIL <text>` ---------------
read -r -d '' INNER <<'INNER_EOF'
cd /src || exit 99
export LC_ALL=C.UTF-8
step() {
    local name="$1"; shift
    echo "@@BEGIN $name: $*"
    local t0=$SECONDS
    "$@"
    local rc=$?
    echo "@@END $name rc=$rc seconds=$((SECONDS - t0))"
    return $rc
}
result() { echo "@@RESULT $1 $2 ${3:-}"; }
echo "@@ENV $(uname -m) $(. /etc/os-release; echo "$PRETTY_NAME") $(clang --version | head -1) | $(cmake --version | head -1) | ninja $(ninja --version) | $(nproc) cpus"

# The colima VM is small and shared (2 CPUs, 4 GiB): GNU ld needed more than the container's 700 MiB to link phosphor_tests (killed, measured
# twice, also with --no-keep-memory), gold peaked at 496 MiB and lld at 390 MiB in an isolated link.  CMake reads LDFLAGS at the first
# configure of a build directory only.
case "$LINKER" in
    lld) export LDFLAGS="-fuse-ld=lld" ;;
    gold) export LDFLAGS="-fuse-ld=gold" ;;
    bfd) export LDFLAGS="-Wl,--no-keep-memory" ;;
esac
echo "@@LINKER $LINKER (LDFLAGS=$LDFLAGS)"
step configure cmake -S . -B build/linux -G Ninja -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++
rc_cfg=$?
rc_build=skipped; rc_ctest=skipped
if [ $rc_cfg -eq 0 ]; then
    step build cmake --build build/linux -j "$JOBS"
    rc_build=$?
fi
result configure "$([ $rc_cfg -eq 0 ] && echo PASS || echo FAIL)"
[ "$rc_build" = skipped ] || result build "$([ $rc_build -eq 0 ] && echo PASS || echo FAIL)"

if [ "$rc_build" = 0 ]; then
    step ctest ctest --test-dir build/linux --output-on-failure
    rc_ctest=$?
    result ctest "$([ $rc_ctest -eq 0 ] && echo PASS || echo FAIL)"
fi

if [ $rc_cfg -eq 0 ]; then
    step metal_syntax_check cmake --build build/linux --target metal_syntax_check
    rc_syn=$?
    result metal_syntax_check "$([ $rc_syn -eq 0 ] && echo PASS || echo FAIL)"
fi

# --- ticket 36: the decal doctests with their controls (items 6 and 7 print their counts), on this Linux build ----------------------------
if [ "$rc_build" = 0 ]; then
    echo "@@BEGIN decal_doctests"
    ./build/linux/tests/phosphor_tests -tc='36 *,*decal*,*Decal*' -s -ni 2>&1 | grep -E '^(\[doctest\]|TEST CASE|.*MESSAGE:)'
    rc_dec=${PIPESTATUS[0]}
    echo "@@END decal_doctests rc=$rc_dec"
    ./build/linux/tests/phosphor_tests -tc='36 *,*decal*,*Decal*' 2>&1 | tail -4
    rc_dec2=${PIPESTATUS[0]}
    result decal_doctests "$([ $rc_dec -eq 0 ] && [ $rc_dec2 -eq 0 ] && echo PASS || echo FAIL)"
fi

# --- ticket 36 negative controls on the SHIPPED header: two mutated copies of decal_math.h (written to /tmp, the worktree is read-only) must make
# test_decal_math.cpp FAIL: M1 = rules 1 and 2 of decalTileRect swapped (item 7, the order check), M2 = the final rectangle shrunk by one tile
# (item 5, the conservative bound).  The tests are compiled standalone (header-only subject) with the dependencies of the build volume.
if [ "$rc_build" = 0 ]; then
    echo "@@BEGIN decal_mutation"
    python3 - <<'PY'
import pathlib, re, subprocess, sys

src = pathlib.Path("/src/src/renderer/decal_math.h").read_text()
a, b, c = src.index("    // Rule 1:"), src.index("    // Rule 2:"), src.index("    // Rule 3:")
m1 = src[:a] + src[b:c] + src[a:b] + src[c:]
old = "    r.x0 = static_cast<u32>(tx0);\n    r.y0 = static_cast<u32>(ty0);\n    r.x1 = static_cast<u32>(tx1);\n    r.y1 = static_cast<u32>(ty1);\n"
new = ("    r.x0 = static_cast<u32>(tx0) + (tx0 + 1.0f < tx1 ? 1u : 0u);\n    r.y0 = static_cast<u32>(ty0) + (ty0 + 1.0f < ty1 ? 1u : 0u);\n"
       "    r.x1 = static_cast<u32>(tx1) - (tx0 + 1.0f < tx1 ? 1u : 0u);\n    r.y1 = static_cast<u32>(ty1) - (ty0 + 1.0f < ty1 ? 1u : 0u);\n")
assert old in src and m1 != src
m2 = src.replace(old, new)
assert m2 != src
deps = "/src/build/linux/_deps"
flags = ["-std=c++20", "-O1", "-DGLM_FORCE_DEPTH_ZERO_TO_ONE", "-DGLM_FORCE_RADIANS", "-DGLM_ENABLE_EXPERIMENTAL",
         "-isystem", f"{deps}/glm-src", "-isystem", f"{deps}/doctest-src"]
work = pathlib.Path("/tmp/decal-mutation")
(work / "main.cpp").parent.mkdir(parents=True, exist_ok=True)
(work / "main.cpp").write_text("#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN\n#include <doctest/doctest.h>\n")
problems = []

def run(name, header_text, expect_cases):
    d = work / name / "renderer"
    d.mkdir(parents=True, exist_ok=True)
    (d / "decal_math.h").write_text(header_text)
    exe = work / name / "t"
    cc = subprocess.run(["clang++", *flags, "-I", str(work / name), "-I", "/src/src", "/src/tests/test_decal_math.cpp", str(work / "main.cpp"), "-o", str(exe)],
                        capture_output=True, text=True)
    if cc.returncode != 0:
        print(f"{name}: compile failed\n{cc.stderr[-1500:]}")
        problems.append(f"{name} did not compile")
        return
    run = subprocess.run([str(exe), "-ni"], capture_output=True, text=True)
    out = run.stdout + run.stderr
    failing = sorted(set(re.findall(r"TEST CASE:\s+(.*)", out)))
    summary = [l for l in out.splitlines() if l.startswith("[doctest] test cases") or l.startswith("[doctest] assertions")]
    print(f"{name}: exit {run.returncode}; failing test cases: {failing}; {' | '.join(summary)}")
    if run.returncode == 0:
        problems.append(f"{name}: the doctests still PASS on the mutated header (the control cannot fail)")
    for want in expect_cases:
        if not any(want in f for f in failing):
            problems.append(f"{name}: expected test case containing '{want}' to fail")

control = subprocess.run(["clang++", *flags, "-I", "/src/src", "/src/tests/test_decal_math.cpp", str(work / "main.cpp"), "-o", str(work / "t0")], capture_output=True, text=True)
if control.returncode != 0:
    print(control.stderr[-1500:]); problems.append("the unmutated control did not compile")
else:
    r0 = subprocess.run([str(work / "t0"), "-ni"], capture_output=True, text=True)
    print(f"unmutated: exit {r0.returncode}; " + " | ".join(l for l in (r0.stdout + r0.stderr).splitlines() if l.startswith("[doctest] test cases")))
    if r0.returncode != 0:
        problems.append("the unmutated standalone doctests FAIL")
run("M1-rules-swapped", m1, ["36 item 7"])
run("M2-rectangle-shrunk", m2, ["36 item 5"])
for p in problems:
    print("PROBLEM:", p)
sys.exit(1 if problems else 0)
PY
    rc_mut=$?
    echo "@@END decal_mutation rc=$rc_mut"
    result decal_mutation "$([ $rc_mut -eq 0 ] && echo PASS || echo FAIL)"
fi

# --- phosphor_core stays free of Metal / Apple headers -------------------------------------------------------------------------------
if [ "$rc_build" = 0 ]; then
    echo "@@BEGIN core_headers"
    python3 - <<'PY'
import json, os, re, subprocess, sys

build = "build/linux"
bad_path = re.compile(r"(metal[-_]cpp|apple-sdk-stubs|/imgui|/(Metal|MetalFX|Foundation|QuartzCore|AppKit|UIKit|CoreFoundation|CoreGraphics|IOKit|IOSurface|MetalKit)/)")
bad_include = re.compile(r'^\s*#\s*(include|import)\s*[<"]((Metal|MetalFX|Foundation|QuartzCore|AppKit|UIKit|CoreFoundation|CoreGraphics|IOKit|IOSurface|MetalKit|MetalPerformanceShaders|Cocoa|objc|simd|mach|TargetConditionals|os|imgui)[/.]|imgui|SDL3/SDL_metal)')
problems = []

with open(os.path.join(build, "compile_commands.json")) as f:
    db = json.load(f)
core = [e for e in db if "CMakeFiles/phosphor_core.dir/" in (e.get("output") or "") or " -o CMakeFiles/phosphor_core.dir/" in e.get("command", "")]
print(f"phosphor_core translation units in compile_commands.json: {len(core)}")
if not core:
    problems.append("no phosphor_core entries in compile_commands.json")

# (a) the compile lines carry no Metal / Apple include path
flags = set()
for e in core:
    words = e["command"].split()
    for i, w in enumerate(words):
        if w in ("-I", "-isystem", "-iquote") and i + 1 < len(words):
            flags.add(words[i + 1])
        elif w.startswith("-I") and len(w) > 2:
            flags.add(w[2:])
        elif w == "-framework":
            problems.append("a phosphor_core compile line has -framework")
print("include paths of the phosphor_core compile lines:")
for p in sorted(flags):
    print("   ", p)
    if bad_path.search(p):
        problems.append(f"include path {p}")

# (b) the headers every phosphor_core object really included (ninja dependency log)
deps = subprocess.run(["ninja", "-C", build, "-t", "deps"], capture_output=True, text=True).stdout
objs, cur, headers = 0, None, set()
for line in deps.splitlines():
    if line and not line.startswith(" "):
        cur = line.split(":")[0]
        if cur.startswith("CMakeFiles/phosphor_core.dir/"):
            objs += 1
    elif cur and cur.startswith("CMakeFiles/phosphor_core.dir/") and line.strip():
        headers.add(line.strip())
print(f"ninja dependency log: {objs} phosphor_core objects, {len(headers)} distinct headers")
if objs != len(core):
    problems.append(f"dependency log has {objs} phosphor_core objects, the compile database {len(core)}")
for h in sorted(headers):
    if bad_path.search(h):
        problems.append(f"phosphor_core includes {h}")

# (c) textual include scan: every phosphor_core source and every header of the repository that those objects included
files = set(e["file"] for e in core)
files |= {h for h in headers if h.startswith("/src/") and "/build/" not in h}
apple_macro, apple_files = 0, set()
for path in sorted(files):
    if path.endswith((".mm", ".m")):
        problems.append(f"{path}: Objective-C source in phosphor_core")
    with open(path, errors="replace") as f:
        for n, line in enumerate(f, 1):
            if bad_include.match(line):
                problems.append(f"{path}:{n}: {line.strip()}")
            if "__APPLE__" in line:
                apple_macro += 1
                apple_files.add(path)
print(f"textual include scan: {len(files)} files (sources + repository headers the objects included)")
print(f"informational: {len(apple_files)} files carry an __APPLE__ branch ({apple_macro} lines): " + ", ".join(sorted(os.path.relpath(a, "/src") for a in apple_files)))

# (d) the decal files are in the library and the test objects link them
lib = os.path.join(build, "libphosphor_core.a")
members = subprocess.run(["ar", "t", lib], capture_output=True, text=True).stdout.split()
for want in ("decal_scene.cpp.o",):
    if want not in members:
        problems.append(f"{want} is not in libphosphor_core.a")
    else:
        print(f"libphosphor_core.a contains {want}")
syms = subprocess.run(["nm", "-C", "--defined-only", lib], capture_output=True, text=True).stdout
if "extractDecals" not in syms:
    problems.append("extractDecals is not defined in libphosphor_core.a")
else:
    print("libphosphor_core.a defines extractDecals")
for want in ("test_decal_scene.cpp.o", "test_decal_math.cpp.o"):
    path = os.path.join(build, "tests/CMakeFiles/phosphor_tests.dir", want)
    print(f"{want}: {'present' if os.path.exists(path) else 'MISSING'}")
    if not os.path.exists(path):
        problems.append(f"{path} missing")
print("decal_math.h in the phosphor_core dependency log: " + ("yes" if any(h.endswith("renderer/decal_math.h") for h in headers) else "no"))

for p in problems:
    print("PROBLEM:", p)
print("@@END core_headers rc=" + ("1" if problems else "0"))
sys.exit(1 if problems else 0)
PY
    rc_core=$?
    result core_headers "$([ $rc_core -eq 0 ] && echo PASS || echo FAIL)"
fi
echo "@@DONE"
INNER_EOF

# --- run --------------------------------------------------------------------------------------------------------------------------------
RUN=(docker run --rm --name "phosphor-linux-check-$$" -e "JOBS=$JOBS" -e "LINKER=$LINKER" -v "$SRC:/src:ro" -v "$VOLUME:/src/build/linux" -w /src)
[ -z "$MEMORY" ] || RUN+=(--memory "$MEMORY" --memory-swap "$MEMORY")
RUN+=("$IMAGE" bash -c "$INNER")
WRAP=()
[ -z "$HOLDER" ] || WRAP=(python3 -I "$ROOT/tools/heavy_lock.py" run --weight 1 --holder "$HOLDER" --)

START=$(date +%s)
{
    echo "# linux_container_check.sh $(date -u +%Y-%m-%dT%H:%M:%SZ) src=$SRC git=$(git -C "$SRC" rev-parse --short=12 HEAD 2>/dev/null) volume=$VOLUME image=$IMAGE jobs=$JOBS memory=${MEMORY:-none}"
} > "$CLOG"
"${WRAP[@]}" "${RUN[@]}" 2>&1 | tee -a "$CLOG"
RC=${PIPESTATUS[0]}
ELAPSED=$(( $(date +%s) - START ))

# --- verdict ----------------------------------------------------------------------------------------------------------------------------
note "linux_container_check: src=$SRC git=$(git -C "$SRC" rev-parse --short=12 HEAD 2>/dev/null) elapsed=${ELAPSED}s container_exit=$RC"
grep -m1 '^@@ENV ' "$CLOG" | sed 's/^@@ENV /environment: /' | tee -a "$SUMMARY"
grep -m1 '^@@LINKER ' "$CLOG" | sed 's/^@@LINKER /linker: /' | tee -a "$SUMMARY"
FAILED=0
for check in configure build ctest metal_syntax_check decal_doctests decal_mutation core_headers; do
    line="$(grep -E "^@@RESULT $check " "$CLOG" | tail -1)"
    if [ -z "$line" ]; then
        note "$check=NOT RUN"
        FAILED=1
        continue
    fi
    status="$(echo "$line" | awk '{print $3}')"
    [ "$status" = PASS ] || FAILED=1
    note "$check=$status"
done
ctest_line="$(grep -E 'tests passed, [0-9]+ tests failed out of [0-9]+' "$CLOG" | tail -1)"
[ -z "$ctest_line" ] || note "ctest: $ctest_line"
total_line="$(grep -E '^Total Test time' "$CLOG" | tail -1)"
[ -z "$total_line" ] || note "ctest: $total_line"
grep -E '^@@END (configure|build|ctest|metal_syntax_check) ' "$CLOG" | sed 's/^@@END /seconds: /' | tee -a "$SUMMARY" >/dev/null
if grep -q '^@@DONE' "$CLOG"; then
    :
else
    note "the container did not reach its last line (exit $RC): infrastructure error"
    echo "VERDICT=ERROR" >> "$SUMMARY"
    exit 2
fi
if [ "$CONTROL" = 1 ]; then
    # the verdict must be red for the stated reason: the broken test, with the rest of the pipeline intact
    ok=1
    for check in ctest decal_doctests; do grep -qE "^$check=FAIL$" "$SUMMARY" || ok=0; done
    for check in configure build metal_syntax_check core_headers; do grep -qE "^$check=PASS$" "$SUMMARY" || ok=0; done
    if [ "$ok" = 1 ] && { [ "$FAILED" = 1 ] || [ "$RC" != 0 ]; }; then
        note "VERDICT=FAIL"
        note "CONTROL=PASS (the broken decal doctest turned ctest and decal_doctests red, everything else stayed green)"
        exit 0
    fi
    note "CONTROL=FAIL (expected ctest=FAIL and decal_doctests=FAIL with the other checks PASS; see the lines above)"
    exit 1
fi
if [ "$FAILED" = 0 ] && [ "$RC" = 0 ]; then
    note "VERDICT=PASS"
    exit 0
fi
note "VERDICT=FAIL"
exit 1
}

main "$@"
exit $?
