"""F16 ticket 38b1: the decal-module text test (no GPU, no lock).

Usage: python3 -I tools/test_f16_decal_module.py <generated-header-folder>

The shader hook of ticket 38b1 exists only in a NEW module, shaders/material_passes_decals.metal, which defines PHOSPHOR_DECAL_MODULE
before it includes shaders/visibility_resolve.metal in namespace phx_decal.  This test proves the structure with the compiler's
preprocessor only (`xcrun metal -E -P`):

  1  visibility_resolve.metal preprocessed without and with -DPHOSPHOR_DECAL_MODULE=1 differs by ADDED_HUNKS added hunks;
  2  every other module of cmake/App.cmake (with its flags, and in the hot-reload-probe and shader-log builds) contains no decal code;
  3  the decal module itself contains the namespace and the hook call;
  4  the hunk parser flags a change and a deletion.
  5  (ticket 38b2, class ExactDecalModuleText) the exact-decal module shaders/material_passes_exact_decals.metal: its flag in cmake/App.cmake,
     the #error without the safe maths mode, the namespace and the hook, and its difference from the exact module (no deleted line).
  6  (class GuideLineText) every material module holds the guide's material-revision line once.
  7  (ticket 38c, class ForwardDecalText) forward.metal and the overflow-skip stage in the decal module: the three site blocks of forward_surface.inc exist
     only there.
  8  (ticket 39, class TexturedDecalText) the texture fetch and the quad-derivative control block exist only in the decal modules.
  9  (ticket 40, class ShadeDecalText) the normal and emission blocks of shadeSurface exist only in the decal modules.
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

ADDED_HUNKS = 8  # 38b1's five blocks, 39's quad-derivative control block and 40's normal and emission blocks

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
    names.discard('material_passes_exact_decals.metal')  # F16 ticket 38b2: the exact-decal module (class ExactDecalModuleText)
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
            self.assertEqual(changed, 0)
            self.assertEqual(out.count('applyDecalParameters(in, frame, textures, baseColor, roughness, metallic, occlusion, decalShade);'), 1)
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
        self.assertEqual(text.count('applyDecalParameters(in, frame, textures, baseColor, roughness, metallic, occlusion, decalShade);'), 1)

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


EXACT_DECAL_EXTRA_HUNKS = 1  # the module's diagnostic pragma, kept by the preprocessor
PRECISE = 'using metal::precise::sqrt;'  # a using-declaration of materials/exact_math_begin.h
HOOK_CALL = 'applyDecalParameters(in, frame, textures, baseColor, roughness, metallic, occlusion, decalShade);'


def exact_decal_flags(text=None):
    """The words of the cmake/App.cmake line `set(PHOSPHOR_METAL_EXTRA_FLAGS_material_passes_exact_decals ...)`; AssertionError when absent."""
    if text is None:
        text = (ROOT / 'cmake' / 'App.cmake').read_text()
    found = re.search(r'^set\(PHOSPHOR_METAL_EXTRA_FLAGS_material_passes_exact_decals ([^)]*)\)$', text, re.M)
    if not found:
        raise AssertionError('cmake/App.cmake has no set(PHOSPHOR_METAL_EXTRA_FLAGS_material_passes_exact_decals ...) line')
    return found.group(1).split()


def preprocessed(module, flags):
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / 'module.i'
        preprocess(SHADERS / module, flags, out)
        return out.read_text()


class ExactDecalModuleText(unittest.TestCase):
    MODULE = 'material_passes_exact_decals.metal'

    def test_flag_line_and_its_canary(self):
        self.assertEqual(exact_decal_flags(), ['-fmetal-math-mode=safe'])
        with self.assertRaises(AssertionError):
            exact_decal_flags('set(PHOSPHOR_METAL_EXTRA_FLAGS_material_passes_exact -fmetal-math-mode=safe)\n')
        self.assertEqual(exact_decal_flags('set(PHOSPHOR_METAL_EXTRA_FLAGS_material_passes_exact_decals -a -b)\n'), ['-a', '-b'])

    def test_refuses_to_compile_without_the_safe_maths_mode(self):
        for flags in ([], ['-fmetal-math-mode=fast'], ['-fmetal-math-mode=relaxed']):
            with self.assertRaises(AssertionError) as caught:
                preprocessed(self.MODULE, flags)
            self.assertIn('needs -fmetal-math-mode=safe', str(caught.exception), str(flags))

    def test_namespace_hook_precise_and_difference_from_the_exact_module(self):
        text = preprocessed(self.MODULE, exact_decal_flags())
        self.assertEqual(text.count('namespace phx_exact_decal'), 1)
        self.assertEqual(text.count(HOOK_CALL), 1)
        self.assertGreaterEqual(text.count(PRECISE), 1)
        with tempfile.TemporaryDirectory() as tmp:
            renamed, exact = Path(tmp) / 'renamed.i', Path(tmp) / 'exact.i'
            renamed.write_text(text.replace('phx_exact_decal', 'phx_exact'))
            preprocess(SHADERS / 'material_passes_exact.metal', EXACT_FLAGS, exact)
            code, out = diff_b(exact, renamed)
            self.assertEqual(code, 1)
            added, changed, deleted = hunks(out)
            self.assertEqual(deleted, 0, 'a deleted line: the exact-decal module must only add')
            self.assertEqual(changed, 0)
            self.assertEqual(added, ADDED_HUNKS + EXACT_DECAL_EXTRA_HUNKS)
        # Control: the fast decal module has no precise builtin.
        self.assertEqual(preprocessed('material_passes_decals.metal', []).count(PRECISE), 0)

    def test_library_flags(self):
        for library, flags in LIBRARY_FLAGS.items():
            text = preprocessed(self.MODULE, exact_decal_flags() + flags)
            self.assertEqual(text.count(HOOK_CALL), 1, library)
            self.assertEqual(text.count('namespace phx_exact_decal'), 1, library)


GUIDE_LINE = 'guide.materialRevision=di.historyEpoch;guide.instanceSlot=candidate.slot;'


class GuideLineText(unittest.TestCase):
    def test_every_material_module_holds_the_guide_line_once(self):
        modules = (('material_passes.metal', []), ('material_passes_exact.metal', EXACT_FLAGS),
                   ('material_passes_decals.metal', []), ('material_passes_exact_decals.metal', exact_decal_flags()))
        jobs = [(module, base + flags) for module, base in modules for flags in LIBRARY_FLAGS.values()]
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            counts = list(pool.map(lambda job: preprocessed(*job).count(GUIDE_LINE), jobs))
        self.assertEqual(counts, [1] * len(jobs), jobs)


FORWARD_ADDED_HUNKS = 11  # 38c's three forward_surface.inc blocks x two instantiations + material_shading.h's five (38b1's three, 40's two)
SITE_STATEMENTS = ('surface.pixel = uint2(in.position.xy);', 'surface.instanceSlot = in.instanceSlot;',
                   'surface.geometricNormal = cross(dfdx(in.worldPos), dfdy(in.worldPos));')
SKIP_ENTRY = 'forward_surface_tskip_vs'  # 38c: the decal module's two skip entry points (plain, _vc)


class ForwardDecalText(unittest.TestCase):
    def test_forward_metal_differs_by_pure_additions(self):
        with tempfile.TemporaryDirectory() as tmp:
            plain, decal = Path(tmp) / 'plain.i', Path(tmp) / 'decal.i'
            source = SHADERS / 'forward.metal'
            preprocess(source, [], plain)
            preprocess(source, ['-DPHOSPHOR_DECAL_MODULE=1'], decal)
            code, out = diff_b(plain, decal)
            plain_text, decal_text = plain.read_text(), decal.read_text()
        self.assertEqual(code, 1, 'the decal define changed nothing')
        self.assertEqual(hunks(out), (FORWARD_ADDED_HUNKS, 0, 0))
        for statement in SITE_STATEMENTS:
            self.assertEqual(plain_text.count(statement), 0, statement)
            self.assertEqual(decal_text.count(statement), 6, statement)

    def test_decal_module_holds_the_sites_and_the_skip_stage(self):
        for library, flags in LIBRARY_FLAGS.items():
            text = preprocessed('material_passes_decals.metal', flags)
            for statement in SITE_STATEMENTS:
                self.assertEqual(text.count(statement), 6, '%s: %s' % (library, statement))
            self.assertEqual(text.count(SKIP_ENTRY), 2, library)
            self.assertEqual(text.count('namespace phx_decal'), 1, library)
            self.assertEqual(text.count(HOOK_CALL), 1, library)

    def test_base_module_holds_no_site_and_no_skip_stage(self):
        for library, flags in LIBRARY_FLAGS.items():
            text = preprocessed('material_passes.metal', flags)
            for statement in SITE_STATEMENTS:
                self.assertEqual(text.count(statement), 0, '%s: %s' % (library, statement))
            self.assertEqual(text.count(SKIP_ENTRY), 0, library)


FETCH_LINE = 'table[index].tex.sample(kDecalSampler, float2(uv.u, uv.v), gradient2d(float2(dx.u, dx.v), float2(dy.u, dy.v)));'
QUAD_LINE = 'if ((kDecals & DECALS_DEBUG_QUAD_DERIVATIVES) != 0u && frame.decalFrame != nullptr) {'
LOOP_CALL = 'decalApply(f.decals, f.count, mask, p, s, g, f.mipScale, fetch, in.instanceSlot, slotTest);'


class TexturedDecalText(unittest.TestCase):
    def test_decal_modules_hold_the_texture_fetch_the_loop_call_and_the_control_block(self):
        for library, flags in LIBRARY_FLAGS.items():
            for module, module_flags in (('material_passes_decals.metal', []), ('material_passes_exact_decals.metal', exact_decal_flags())):
                text = preprocessed(module, module_flags + flags)
                for line in (FETCH_LINE, QUAD_LINE, LOOP_CALL, HOOK_CALL):
                    self.assertEqual(text.count(line), 1, '%s %s: %s' % (module, library, line))

    def test_base_modules_hold_none_of_them(self):
        jobs = [('material_passes.metal', flags) for flags in LIBRARY_FLAGS.values()]
        jobs += [('material_passes_exact.metal', EXACT_FLAGS + flags) for flags in LIBRARY_FLAGS.values()]
        for module, flags in jobs:
            text = preprocessed(module, flags)
            for line in (FETCH_LINE, QUAD_LINE, LOOP_CALL, HOOK_CALL):
                self.assertEqual(text.count(line), 0, '%s %s: %s' % (module, flags, line))


BEND_LINE = 'if (kDecals != 0u) N = applyDecalNormal(decalShade, N0, N, (kDecals & DECALS_DEBUG_NORMAL_LERP) != 0u);'
EMISSION_LINE = 'if (kDecals != 0u) out.color = applyDecalEmission(decalShade, out.color);'


class ShadeDecalText(unittest.TestCase):
    def test_decal_modules_hold_the_normal_and_emission_blocks_once(self):
        for library, flags in LIBRARY_FLAGS.items():
            for module, module_flags in (('material_passes_decals.metal', []), ('material_passes_exact_decals.metal', exact_decal_flags())):
                text = preprocessed(module, module_flags + flags)
                for line in (BEND_LINE, EMISSION_LINE):
                    self.assertEqual(text.count(line), 1, '%s %s: %s' % (module, library, line))

    def test_base_modules_hold_neither_block(self):
        for library, flags in LIBRARY_FLAGS.items():
            for module, module_flags in (('material_passes.metal', []), ('material_passes_exact.metal', EXACT_FLAGS)):
                text = preprocessed(module, module_flags + flags)
                for line in (BEND_LINE, EMISSION_LINE):
                    self.assertEqual(text.count(line), 0, '%s %s: %s' % (module, library, line))


if __name__ == '__main__':
    if len(sys.argv) < 2:
        sys.stderr.write('usage: test_f16_decal_module.py <generated-header-folder>\n')
        sys.exit(2)
    GENERATED = sys.argv.pop(1)
    unittest.main()
