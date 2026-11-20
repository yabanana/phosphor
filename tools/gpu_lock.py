#!/usr/bin/env python3
"""Stub (01a red step): the real module arrives with the code step."""


class GpuBusy(RuntimeError):
    pass


def lock_path():
    raise NotImplementedError


def running_gpu_processes(ps_output=None, own_pid=None):
    raise NotImplementedError


def busy():
    raise NotImplementedError


def hold(blocking=True, poll=None):
    raise NotImplementedError


def main(argv=None):
    raise NotImplementedError


if __name__ == "__main__":
    raise SystemExit(main())
