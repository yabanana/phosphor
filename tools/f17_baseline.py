#!/usr/bin/env python3
"""F17 ticket 01: sha256 manifest of the frozen identity baselines (stub: accepts the options, does nothing)."""
import argparse
import sys


def main(argv):
    parser = argparse.ArgumentParser(prog="f17_baseline.py")
    sub = parser.add_subparsers(dest="command", required=True)
    w = sub.add_parser("write")
    w.add_argument("--base", required=True)
    w.add_argument("--manifest", required=True)
    w.add_argument("--commit", required=True)
    w.add_argument("paths", nargs="+")
    v = sub.add_parser("verify")
    v.add_argument("--base", required=True)
    v.add_argument("--manifest", required=True)
    v.add_argument("--flip-bit", action="store_true")
    d = sub.add_parser("diff")
    d.add_argument("left")
    d.add_argument("right")
    d.add_argument("--suffix", required=True)
    parser.parse_args(argv)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
