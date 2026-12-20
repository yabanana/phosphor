#!/usr/bin/env python3
"""F17 runner skeleton (stub of ticket 09a step 1): every public name exists, none does its work yet."""
import array
import sys

EXIT_OK, EXIT_UNEXPECTED, EXIT_USAGE, EXIT_NON_DISCRIMINATING, EXIT_GPU_BUSY, EXIT_INTERNAL, EXIT_CAPTURE_FAILED = range(7)


class RegistryError(Exception):
    pass


def validate_spec(name, spec):
    return None


def validate_registry(keys):
    return None


def apply_control(argv, tokens):
    return list(argv)


def planned_bytes(spec):
    return 0


def read_pfm(path):
    return (0, 0, array.array("f"))


def differing_pixels(a, b):
    return 0


def read_report(path):
    return {}


def sequence_files(folder):
    return []


def main(argv):
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
