#!/usr/bin/env python3
"""F17 00b: implementation state, device manifest, threshold file and pending registry of a phase (STUB)."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)

    def add(name, *flags):
        p = sub.add_parser(name)
        p.add_argument('--phase', default='f17')
        p.add_argument('--repo', default='.')
        for flag in flags:
            p.add_argument(flag[0], **flag[1])
        return p
    add('status', ('--json', {'action': 'store_true'}))
    add('record-ready', ('--ticket', {'required': True}), ('--from', {'dest': 'source', 'required': True}))
    add('manifest', ('--out', {'required': True}))
    add('check-manifest', ('file', {}), ('--argv-json', {}))
    add('pending')
    add('complete')
    add('thresholds', ('--out', {'required': True}))
    add('check-thresholds', ('file', {}))
    args = parser.parse_args(argv)
    if getattr(args, 'out', None):
        Path(args.out).write_text('{}\n')
    if getattr(args, 'argv_json', None):
        Path(args.argv_json).write_text('{}\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
