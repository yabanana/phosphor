#!/usr/bin/env python3
"""INERT stub of the red commit of brief 18a1: the rig and control tables are empty and `main` is an invalid run.  The real backend
replaces this file in the commit that makes B1 / B2 green."""
from __future__ import annotations

import typing

COVERAGE = ""
GHOST = ""
MODES: dict = {}
RIGS: dict = {}


class Arm(typing.NamedTuple):
    name: str
    scene: str
    form: str
    extras: tuple = ()
    capture: bool = True
    snap: bool = False
    contract: str = "plain"
    env: tuple = ()


def plan(rig, control=None):
    raise ValueError(f"unknown rig {rig!r}")


def build_command(binary, outdir, arm):
    raise NotImplementedError("stub")


def extent(command):
    raise NotImplementedError("stub")


def main(argv=None):
    return 3
