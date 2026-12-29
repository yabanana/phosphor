#!/bin/sh
# faults.sh WORK: after run.sh WORK, give the candidate each of the eight faults of faults.py; parity.cpp must report every one.
set -eu
export PHOSPHOR_NO_GPU_RUN=1
here=$(cd "$(dirname "$0")" && pwd)
work=$(cd "$1" && pwd)
export TMPDIR=$work BUILD=$work/candidate/build
python3 -I "$here/faults.py" "$work/candidate" "$work/faults"
for f in "$work"/faults/*/; do sh "$here/build.sh" "${f%/}" "${f%/}.dylib"; done
cd "$work"
ls faults/*.dylib | xargs -P "${JOBS:-4}" -I{} sh -c './parity start.dylib "$1" oracle.dylib facts.tsv cases/cases.tsv tests.argv > "$1.log" 2>&1; echo "exit $?" >> "$1.log"' sh {}
status=0
for log in faults/*.dylib.log; do
    found=$(sed -n 's/^DIFFERENCES //p' "$log")
    echo "$(basename "$log" .dylib.log) differences ${found:-none, the run did not end}"
    [ "${found:-0}" -gt 0 ] || { echo "NOT REPORTED: $log"; status=1; }
done
exit $status
