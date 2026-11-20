#!/usr/bin/env python3
"""Stub (01a red step): the real module arrives with the code step."""


def busy_procs(gate=False, allow=(), ps_output=None):
    raise NotImplementedError


def wait_quiet(max_load=4.0, settle=30.0, timeout=5400.0, allow=(), interval=2.0, load_fn=None, busy_fn=None):
    raise NotImplementedError


def watch(process, max_load=4.0, interval=2.0):
    raise NotImplementedError


def main(argv=None):
    raise NotImplementedError


if __name__ == "__main__":
    raise SystemExit(main())
