"""A stand-in for the renderer: a shell script that records its argv, prints a canned log, copies a canned report to the path after
`--report` and exits with a canned status; a negative
status is the signal that kills it."""
import json
import os

SCRIPT = """#!/bin/sh
here="$(dirname "$0")"
printf '%s\\n' "$@" > "$here/argv.txt"
cat "$here/log.txt"
previous=""
for argument in "$@"; do
    if [ "$previous" = "--report" ] && [ -f "$here/report.json" ]; then
        cp "$here/report.json" "$argument"
    fi
    previous="$argument"
done
status="$(cat "$here/exit.txt")"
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

    def can(self, log, status, report):
        """What the next run prints, exits with and writes: `report` is a dict, a raw text or None for no file."""
        (self.folder / "log.txt").write_text(log)
        (self.folder / "exit.txt").write_text(str(status))
        file = self.folder / "report.json"
        file.unlink(missing_ok=True)
        if report is not None:
            file.write_text(report if isinstance(report, str) else json.dumps(report))

    def argv(self):
        return (self.folder / "argv.txt").read_text().splitlines()
