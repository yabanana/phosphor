"""F16 ticket 38b1: the decal-module text test (no GPU, no lock).

Usage: python3 -I tools/test_f16_decal_module.py <generated-header-folder>

The shader hook of ticket 38b1 exists only in a NEW module, shaders/material_passes_decals.metal, which defines PHOSPHOR_DECAL_MODULE
before it includes shaders/visibility_resolve.metal in namespace phx_decal.  This test proves the structure with the compiler's
preprocessor only (`xcrun metal -E -P`):

  1  visibility_resolve.metal preprocessed without and with -DPHOSPHOR_DECAL_MODULE=1 differs by ADDED_HUNKS pure-addition hunks;
  2  every other module of cmake/App.cmake (with its flags, and in the hot-reload-probe and shader-log builds) contains no decal code;
  3  the decal module itself contains the namespace and the hook call;
  4  the hunk parser flags a change and a deletion.
"""
import concurrent.futures
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHADERS = ROOT / 'shaders'
GENERATED = ''  # set from the first argument

ADDED_HUNKS = 5  # 40 and 42 change this line
CHANGED_HUNKS = 0  # 42's #ifdef / #else blocks change this line

# The flags of cmake/App.cmake (PHOSPHOR_METAL_EXTRA_FLAGS_<module>) and of its two other libraries.
EXACT_FLAGS = ['-fmetal-math-mode=safe', '-DPHOSPHOR_EXACT_MODULE=1', '-Wno-modules-import-nested-redundant']
LIBRARY_FLAGS = {
    'build': [],
    'hot-reload-probe': ['-DPHOSPHOR_HOT_RELOAD_PROBE=1'],
    'shader-log': ['-fmetal-enable-logging', '-DPHOSPHOR_SHADER_LOG=1'],
}
FORBIDDEN = ['applyDecalParameters', 'decalApplyConstant', 'decalBlendRow', 'decalMaskAt', 'DecalSurface']

HUNK = re.compile(r'^(\d+)(?:,(\d+))?([acd])(\d+)(?:,(\d+))?$')


def preprocess(path, flags, out):
    """xcrun metal -E -P of `path` into the file `out`."""
    cmd = ['xcrun', 'metal', '-std=metal4.0', '-E', '-P', '-I', str(ROOT / 'src'), '-I', GENERATED, *flags, str(path)]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
    if result.returncode != 0:
        raise AssertionError('preprocessing %s failed:\n%s' % (path, result.stderr[-2000:]))
    Path(out).write_text(result.stdout)


def diff_b(a, b):
    """`diff -B a b`: (exit code, output)."""
    result = subprocess.run(['diff', '-B', str(a), str(b)], capture_output=True, text=True, timeout=120)
    if result.returncode not in (0, 1):
        raise AssertionError('diff failed: %s' % result.stderr)
    return result.returncode, result.stdout


def hunks(diff_text):
    """(added, changed, deleted) hunk header counts of a normal-format diff."""
    counts = {'a': 0, 'c': 0, 'd': 0}
    for line in diff_text.splitlines():
        m = HUNK.match(line)
        if m:
            counts[m.group(3)] += 1
    return counts['a'], counts['c'], counts['d']


def cmake_modules():
    """The shaders/*.metal the metallib is built from: the glob minus the multi-line REMOVE_ITEM block, material_passes.metal kept
    (a PREPEND puts it back first), the decal module excluded (it is the subject of the test)."""
    text = (ROOT / 'cmake' / 'App.cmake').read_text()
    block = re.search(r'list\(REMOVE_ITEM PHOSPHOR_METAL_SHADERS\s*\n(.*?)\)', text, re.S)
    if not block:
        raise AssertionError('the multi-line list(REMOVE_ITEM PHOSPHOR_METAL_SHADERS ...) block is not in cmake/App.cmake')
    removed = set(re.findall(r'\$\{CMAKE_SOURCE_DIR\}/shaders/([a-z_]+\.metal)', block.group(1)))
    if 'forward.metal' not in removed or 'material_passes.metal' not in removed:
        raise AssertionError('the REMOVE_ITEM block was not read: %s' % sorted(removed))
    names = {p.name for p in SHADERS.glob('*.metal')}
    names = (names - removed) | {'material_passes.metal'}
    names.discard('material_passes_decals.metal')
    return sorted(names)


class DecalModuleText(unittest.TestCase):
    def test_visibility_resolve_differs_by_pure_additions(self):
        with tempfile.TemporaryDirectory() as tmp:
            plain, decal = Path(tmp) / 'plain.i', Path(tmp) / 'decal.i'
            source = SHADERS / 'visibility_resolve.metal'
            preprocess(source, [], plain)
            preprocess(source, ['-DPHOSPHOR_DECAL_MODULE=1'], decal)
            code, out = diff_b(plain, decal)
            self.assertEqual(code, 1, 'the decal define changed nothing')
            added, changed, deleted = hunks(out)
            self.assertEqual(deleted, 0, 'a deleted line: the decal blocks must only add')
            self.assertEqual(added, ADDED_HUNKS)
            self.assertEqual(changed, CHANGED_HUNKS)
            self.assertEqual(out.count('applyDecalParameters(in, frame, baseColor, roughness, metallic, occlusion);'), 1)
            self.assertEqual(out.count('surface.instanceSlot = candidate.slot;'), 2)
            self.assertEqual(out.count('static void applyDecalParameters('), 1)

    def test_no_other_module_has_decal_code(self):
        modules = cmake_modules()
        self.assertIn('material_passes.metal', modules)
        self.assertIn('material_passes_exact.metal', modules)
        self.assertGreater(len(modules), 20)

        def one(job):
            module, library, flags = job
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp) / 'module.i'
                preprocess(SHADERS / module, flags, out)
                text = out.read_text()
            return module, library, [word for word in FORBIDDEN if word in text]

        jobs = []
        for module in modules:
            module_flags = EXACT_FLAGS if module == 'material_passes_exact.metal' else []
            for library, flags in LIBRARY_FLAGS.items():
                jobs.append((module, library, module_flags + flags))
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(one, jobs))
        self.assertEqual(len(results), len(modules) * len(LIBRARY_FLAGS))
        for module, library, found in results:
            self.assertEqual(found, [], '%s (%s build) contains decal code' % (module, library))

    def test_decal_module_has_namespace_and_hook(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'decals.i'
            preprocess(SHADERS / 'material_passes_decals.metal', [], out)
            text = out.read_text()
        self.assertIn('namespace phx_decal', text)
        self.assertEqual(text.count('applyDecalParameters(in, frame, baseColor, roughness, metallic, occlusion);'), 1)

    def test_hunk_parser(self):
        with tempfile.TemporaryDirectory() as tmp:
            base, inserted, changed, deleted = (Path(tmp) / n for n in ('base', 'inserted', 'changed', 'deleted'))
            base.write_text('a\nb\nc\n')
            inserted.write_text('a\nb\nx\nc\n')
            changed.write_text('a\nz\nc\n')
            deleted.write_text('a\nc\n')
            self.assertEqual(hunks(diff_b(base, inserted)[1]), (1, 0, 0), 'an insertion passes')
            self.assertEqual(hunks(diff_b(base, changed)[1]), (0, 1, 0), 'a changed line counts as a change')
            self.assertEqual(hunks(diff_b(base, deleted)[1]), (0, 0, 1), 'a deleted line is flagged')
            # Blank-line changes are ignored by diff -B.
            blank = Path(tmp) / 'blank'
            blank.write_text('a\n\nb\nc\n')
            self.assertEqual(diff_b(base, blank)[0], 0)


if __name__ == '__main__':
    if len(sys.argv) < 2:
        sys.stderr.write('usage: test_f16_decal_module.py <generated-header-folder>\n')
        sys.exit(2)
    GENERATED = sys.argv.pop(1)
    unittest.main()
