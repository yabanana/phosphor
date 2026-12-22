"""A stand-in for the renderer: a shell script that records its argv and its PHOSPHOR_DIAGNOSTIC_* variables, prints a canned log, copies the
canned report to the path after `--report` and exits with a canned status; a negative status is the signal that kills it.  A process started
with `--capture-linear PATH` is served from the folder of that file's stem when it has one, with the canned capture and reference snapshot."""
import json
import os
import shutil

SCRIPT = """#!/bin/sh
here="$(dirname "$0")"
printf '%s\\n' "$@" > "$here/argv.txt"
{ cat "$here/argv.txt"; printf '===\\n'; } >> "$here/calls.txt"
env | grep '^PHOSPHOR_DIAGNOSTIC_' | tr '\\n' ' ' >> "$here/envs.txt"
echo >> "$here/envs.txt"
previous=""
report=""
capture=""
snapshot=""
for argument in "$@"; do
    case "$previous" in
        --report) report="$argument" ;;
        --capture-linear) capture="$argument" ;;
        --export-reference) snapshot="$argument" ;;
    esac
    previous="$argument"
done
from="$here"
if [ -n "$capture" ] && [ -d "$here/$(basename "$capture" .pfm)" ]; then
    from="$here/$(basename "$capture" .pfm)"
fi
cat "$from/log.txt"
if [ -n "$report" ] && [ -f "$from/report.json" ]; then cp "$from/report.json" "$report"; fi
if [ -n "$capture" ] && [ -f "$from/capture.pfm" ]; then cp "$from/capture.pfm" "$capture"; fi
if [ -n "$snapshot" ] && [ -d "$from/snapshot" ]; then cp -RH "$from/snapshot" "$snapshot"; fi
status="$(cat "$from/exit.txt")"
if [ "$status" -lt 0 ]; then
    kill "$status" $$
fi
exit "$status"
"""


class FakeRenderer:
    def __init__(self, folder):
        self.folder = folder
        self.path = folder / "fake-renderer"
        self.path.write_text(SCRIPT)
        os.chmod(self.path, 0o755)

    def can(self, log, status, report, run=None, capture=None, snapshot=None):
        """What the next run prints, exits with and writes: `report` is a dict, a raw text or None for no file; `capture` is the file and
        `snapshot` the folder it hands out; `run` limits all of it to the process that captures into `<run>.pfm`."""
        folder = self.folder / run if run else self.folder
        folder.mkdir(exist_ok=True)
        (folder / "log.txt").write_text(log)
        (folder / "exit.txt").write_text(str(status))
        for name in ("report.json", "capture.pfm"):
            (folder / name).unlink(missing_ok=True)
        shutil.rmtree(folder / "snapshot", ignore_errors=True)
        if report is not None:
            (folder / "report.json").write_text(report if isinstance(report, str) else json.dumps(report))
        if capture is not None:
            os.symlink(capture, folder / "capture.pfm")
        if snapshot is not None:
            os.symlink(snapshot, folder / "snapshot")

    def calls(self):
        """The argv of every process started so far."""
        path = self.folder / "calls.txt"
        return [block.splitlines() for block in path.read_text().split("===\n") if block] if path.exists() else []

    def environments(self):
        """The PHOSPHOR_DIAGNOSTIC_* variables each process saw."""
        path = self.folder / "envs.txt"
        return [line.split() for line in path.read_text().splitlines()] if path.exists() else []

    def argv(self):
        return self.calls()[-1]
