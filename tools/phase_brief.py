#!/usr/bin/env python3
"""F17 00a: writer brief generator (stub: the real code arrives with the generator step of the ticket)."""
import sys


def load_ticket(path):
    return {}


def resolve_argv(argv, builds, out):
    return argv


def resolve_anchor(repo, base, anchor):
    return 0, ""


def brief_block(ticket, base, builds, phase):
    return {}


def render(repo, phase, ticket_id, base, builds):
    return ""


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if '--out' in argv:
        with open(argv[argv.index('--out') + 1], 'w', encoding='utf-8') as handle:
            handle.write('')
    return 0


if __name__ == '__main__':
    sys.exit(main())
