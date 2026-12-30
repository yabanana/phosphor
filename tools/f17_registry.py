"""Loader of the F17 runner key modules (tools/f17_keys/*.py).

Each module defines KEYS: dict[str, dict]. load() returns the specs themselves (no copy: a spec carries callables)."""
import importlib.util
import os


def load(folder):
    keys = {}
    owners = {}
    for name in sorted(os.listdir(folder)):
        if not name.endswith(".py"):
            continue
        stem = name[:-3]
        spec = importlib.util.spec_from_file_location("f17_keys_" + stem, os.path.join(folder, name))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        if not hasattr(module, "KEYS") or not isinstance(module.KEYS, dict):
            raise ValueError("%s: no KEYS dict" % name)
        for key, value in module.KEYS.items():
            if key in keys:
                raise ValueError("key %s: defined by %s and %s" % (key, owners[key], name))
            keys[key] = value
            owners[key] = name
    return keys


def count(folder):
    return len(load(folder))
