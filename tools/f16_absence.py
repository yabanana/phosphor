#!/usr/bin/env python3
"""F16 ticket 22 (brief 22b), red stub: the backend judges nothing yet; it writes a summary with verdict 3 and exits 3."""
import json
import pathlib
import sys

BUDGET_SECONDS = 270
RUN_TIMEOUT_SECONDS = 120
TINY_QUAD_MEMORY_BYTES = 20 * 1024 * 1024


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    target = arguments[-1] if "--f13-f14" in arguments and arguments else (arguments[1] if len(arguments) >= 2 else None)
    if target:
        folder = pathlib.Path(target)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "summary.json").write_text(json.dumps({"verdict": 3, "reasons": ["stub backend"], "runs": [], "published": {}}) + "\n")
    return 3


if __name__ == "__main__":
    sys.exit(main())
