#!/usr/bin/env python3
"""F16 ticket 35b (brief 35b1): RED STUB of step 1 of the backend of the PAR-6 / PAR-7 keys; every invocation is an invalid run (exit 3).
The real backend replaces this file in step 3."""
import sys

EXIT_MET, EXIT_FAILED, EXIT_USAGE, EXIT_INVALID = 0, 1, 2, 3


def main(argv=None):
    print("particle media rig: invalid run: not written yet (brief 35b1 step 1 stub)", file=sys.stderr)
    return EXIT_INVALID


if __name__ == "__main__":
    sys.exit(main())
