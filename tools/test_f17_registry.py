"""Tests of tools/f17_registry.py (plain script, no unittest). Prints FAIL lines, then OK or FAILED <n>."""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import f17_registry  # noqa: E402


def write(folder, name, text):
    with open(os.path.join(folder, name), "w", encoding="utf-8") as handle:
        handle.write(text)


def test_02_duplicate_key_is_refused(folder):
    write(folder, "dup_a.py", 'KEYS = {"dup": {}}\n')
    write(folder, "dup_b.py", 'KEYS = {"dup": {}}\n')
    try:
        f17_registry.load(folder)
    except ValueError as error:
        assert str(error) == "key dup: defined by dup_a.py and dup_b.py", str(error)
        return
    raise AssertionError("no ValueError for a duplicate key")


def test_02_count_is_derived(folder):
    write(folder, "count_a.py", 'KEYS = {"k1": {}}\n')
    write(folder, "count_b.py", 'KEYS = {"k2": {}}\n')
    assert f17_registry.count(folder) == 2, "count of two keys is %r" % f17_registry.count(folder)
    write(folder, "count_c.py", 'KEYS = {"k3": {}, "k4": {}}\n')
    assert f17_registry.count(folder) == 4, "count of four keys is %r" % f17_registry.count(folder)


def test_02_callables_survive_the_load(folder):
    write(folder, "call_a.py",
          "CALLS = []\n"
          "def evaluate(x):\n"
          "    CALLS.append(x)\n"
          "    return len(CALLS)\n"
          'KEYS = {"k1": {"evaluate": evaluate, "calls": CALLS}}\n')
    spec = f17_registry.load(folder)["k1"]
    assert spec["evaluate"](7) == 1, "evaluate(7) did not return 1"
    assert spec["calls"] == [7], "calls is %r, not [7]" % (spec["calls"],)


def main():
    failures = 0
    for test in (test_02_duplicate_key_is_refused, test_02_count_is_derived, test_02_callables_survive_the_load):
        try:
            with tempfile.TemporaryDirectory() as folder:
                test(folder)
        except Exception as error:  # noqa: BLE001
            failures += 1
            reason = str(error) if isinstance(error, AssertionError) else "%s: %s" % (type(error).__name__, error)
            print("FAIL %s: %s" % (test.__name__, reason))
    if failures:
        print("FAILED %d" % failures)
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
