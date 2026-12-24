"""F16 ticket 38b1: the decal-module text test (no GPU, no lock).

Usage: python3 -I tools/test_f16_decal_module.py <generated-header-folder>   (of a build with the app: its shader_modules.inc names the
modules and their flags)

The shader hook of ticket 38b1 exists only in a NEW module, shaders/material_passes_decals.metal, which defines PHOSPHOR_DECAL_MODULE
before it includes shaders/visibility_resolve.metal in namespace phx_decal.  This test proves the structure with the compiler's
preprocessor only (`xcrun metal -E -P`):

  1  visibility_resolve.metal preprocessed without and with -DPHOSPHOR_DECAL_MODULE=1 differs by ADDED_HUNKS added hunks;
  2  every other module of the library (with its flags, and in the hot-reload-probe and shader-log builds) contains no decal code;
  3  the decal module itself contains the namespace and the hook call;
  4  the hunk parser flags a change and a deletion.
  5  (ticket 38b2, class ExactDecalModuleText) the exact-decal module shaders/material_passes_exact_decals.metal: its flag in the module table,
     the #error without the safe maths mode, the namespace and the hook, and its difference from the exact module (no deleted line).
  6  (class GuideLineText) every material module holds the guide's material-revision line once.
  7  (ticket 38c, class ForwardDecalText) forward.metal in the decal module: the three site blocks of forward_surface.inc exist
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
sys.path.insert(0, str(ROOT / 'tools'))
from rt_archive_reload_check import shader_modules  # noqa: E402

SHADERS = ROOT / 'shaders'
MODULES = {}  # {module: its compiler flags}, read from the folder of the first argument

ADDED_HUNKS = 8  # 38b1's five blocks, 39's quad-derivative control block and 40's normal and emission blocks

# The flags that cmake/App.cmake adds for its two other libraries.
LIBRARY_FLAGS = {
    'build': [],
    'hot-reload-probe': ['-DPHOSPHOR_HOT_RELOAD_PROBE=1'],
    'shader-log': ['-fmetal-enable-logging', '-DPHOSPHOR_SHADER_LOG=1'],
}
FORBIDDEN = ['applyDecalParameters', 'decalApplyConstant', 'decalBlendRow', 'decalMaskAt', 'DecalSurface']

HUNK = re.compile(r'^(\d+)(?:,(\d+))?([acd])(\d+)(?:,(\d+))?$')


def preprocess(path, flags, out, module=None):
    """xcrun metal -E -P of `path` into the file `out`, with the flags of its module; a source that is no module needs the name of one."""
    cmd = ['xcrun', 'metal', '-E', '-P', *MODULES[module or path.stem], *flags, str(path)]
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


class DecalModuleText(unittest.TestCase):
    def test_visibility_resolve_differs_by_pure_additions(self):
        with tempfile.TemporaryDirectory() as tmp:
            plain, decal = Path(tmp) / 'plain.i', Path(tmp) / 'decal.i'
            source = SHADERS / 'visibility_resolve.metal'
            preprocess(source, [], plain, 'material_passes')
            preprocess(source, ['-DPHOSPHOR_DECAL_MODULE=1'], decal, 'material_passes')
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
        modules = [name for name in MODULES if name not in ('material_passes_decals', 'material_passes_exact_decals')]
        self.assertIn('material_passes', modules)
        self.assertIn('material_passes_exact', modules)
        self.assertGreater(len(modules), 20)

        def one(job):
            module, library, flags = job
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp) / 'module.i'
                preprocess(SHADERS / f'{module}.metal', flags, out)
                text = out.read_text()
            return module, library, [word for word in FORBIDDEN if word in text]

        jobs = []
        for module in modules:
            for library, flags in LIBRARY_FLAGS.items():
                jobs.append((module, library, flags))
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


def preprocessed(module, flags, flags_of=None):
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / 'module.i'
        preprocess(SHADERS / module, flags, out, flags_of)
        return out.read_text()


class ExactDecalModuleText(unittest.TestCase):
    MODULE = 'material_passes_exact_decals.metal'

    def test_the_safe_maths_mode_is_its_only_flag(self):
        self.assertEqual(MODULES['material_passes_exact_decals'], MODULES['material_passes_decals'] + ['-fmetal-math-mode=safe'])

    def test_refuses_to_compile_without_the_safe_maths_mode(self):
        for flags in ([], ['-fmetal-math-mode=fast'], ['-fmetal-math-mode=relaxed']):
            with self.assertRaises(AssertionError) as caught:
                preprocessed(self.MODULE, flags, 'material_passes_decals')
            self.assertIn('needs -fmetal-math-mode=safe', str(caught.exception), str(flags))

    def test_namespace_hook_precise_and_difference_from_the_exact_module(self):
        text = preprocessed(self.MODULE, [])
        self.assertEqual(text.count('namespace phx_exact_decal'), 1)
        self.assertEqual(text.count(HOOK_CALL), 1)
        self.assertGreaterEqual(text.count(PRECISE), 1)
        with tempfile.TemporaryDirectory() as tmp:
            renamed, exact = Path(tmp) / 'renamed.i', Path(tmp) / 'exact.i'
            renamed.write_text(text.replace('phx_exact_decal', 'phx_exact'))
            preprocess(SHADERS / 'material_passes_exact.metal', [], exact)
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
            text = preprocessed(self.MODULE, flags)
            self.assertEqual(text.count(HOOK_CALL), 1, library)
            self.assertEqual(text.count('namespace phx_exact_decal'), 1, library)


GUIDE_LINE = 'guide.materialRevision=di.historyEpoch;guide.instanceSlot=candidate.slot;'


class GuideLineText(unittest.TestCase):
    def test_every_material_module_holds_the_guide_line_once(self):
        modules = ('material_passes.metal', 'material_passes_exact.metal', 'material_passes_decals.metal', 'material_passes_exact_decals.metal')
        jobs = [(module, flags) for module in modules for flags in LIBRARY_FLAGS.values()]
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            counts = list(pool.map(lambda job: preprocessed(*job).count(GUIDE_LINE), jobs))
        self.assertEqual(counts, [1] * len(jobs), jobs)


FORWARD_ADDED_HUNKS = 11  # 38c's three forward_surface.inc blocks x two instantiations + material_shading.h's five (38b1's three, 40's two)
SITE_STATEMENTS = ('surface.pixel = uint2(in.position.xy);', 'surface.instanceSlot = in.instanceSlot;',
                   'surface.geometricNormal = cross(dfdx(in.worldPos), dfdy(in.worldPos));')


class ForwardDecalText(unittest.TestCase):
    def test_forward_metal_differs_by_pure_additions(self):
        with tempfile.TemporaryDirectory() as tmp:
            plain, decal = Path(tmp) / 'plain.i', Path(tmp) / 'decal.i'
            source = SHADERS / 'forward.metal'
            preprocess(source, [], plain, 'material_passes')
            preprocess(source, ['-DPHOSPHOR_DECAL_MODULE=1'], decal, 'material_passes')
            code, out = diff_b(plain, decal)
            plain_text, decal_text = plain.read_text(), decal.read_text()
        self.assertEqual(code, 1, 'the decal define changed nothing')
        self.assertEqual(hunks(out), (FORWARD_ADDED_HUNKS, 0, 0))
        for statement in SITE_STATEMENTS:
            self.assertEqual(plain_text.count(statement), 0, statement)
            self.assertEqual(decal_text.count(statement), 6, statement)

    def test_decal_module_holds_the_sites(self):
        for library, flags in LIBRARY_FLAGS.items():
            text = preprocessed('material_passes_decals.metal', flags)
            for statement in SITE_STATEMENTS:
                self.assertEqual(text.count(statement), 6, '%s: %s' % (library, statement))
            self.assertEqual(text.count('namespace phx_decal'), 1, library)
            self.assertEqual(text.count(HOOK_CALL), 1, library)

    def test_base_module_holds_no_site(self):
        for library, flags in LIBRARY_FLAGS.items():
            text = preprocessed('material_passes.metal', flags)
            for statement in SITE_STATEMENTS:
                self.assertEqual(text.count(statement), 0, '%s: %s' % (library, statement))


FETCH_LINE = 'table[index].tex.sample(kDecalSampler, float2(uv.u, uv.v), gradient2d(float2(dx.u, dx.v), float2(dy.u, dy.v)));'
QUAD_LINE = 'if ((kDecals & DECALS_DEBUG_QUAD_DERIVATIVES) != 0u && frame.decalFrame != nullptr) {'
LOOP_CALL = 'decalApply(f.decals, f.count, mask, p, s, g, f.mipScale, fetch, in.instanceSlot, slotTest);'


class TexturedDecalText(unittest.TestCase):
    def test_decal_modules_hold_the_texture_fetch_the_loop_call_and_the_control_block(self):
        for library, flags in LIBRARY_FLAGS.items():
            for module in ('material_passes_decals.metal', 'material_passes_exact_decals.metal'):
                text = preprocessed(module, flags)
                for line in (FETCH_LINE, QUAD_LINE, LOOP_CALL, HOOK_CALL):
                    self.assertEqual(text.count(line), 1, '%s %s: %s' % (module, library, line))

    def test_base_modules_hold_none_of_them(self):
        for library, flags in LIBRARY_FLAGS.items():
            for module in ('material_passes.metal', 'material_passes_exact.metal'):
                text = preprocessed(module, flags)
                for line in (FETCH_LINE, QUAD_LINE, LOOP_CALL, HOOK_CALL):
                    self.assertEqual(text.count(line), 0, '%s %s: %s' % (module, library, line))


BEND_LINE = 'if (kDecals != 0u) N = applyDecalNormal(decalShade, N0, N, (kDecals & DECALS_DEBUG_NORMAL_LERP) != 0u);'
EMISSION_LINE = 'if (kDecals != 0u) out.color = applyDecalEmission(decalShade, out.color);'


class ShadeDecalText(unittest.TestCase):
    def test_decal_modules_hold_the_normal_and_emission_blocks_once(self):
        for library, flags in LIBRARY_FLAGS.items():
            for module in ('material_passes_decals.metal', 'material_passes_exact_decals.metal'):
                text = preprocessed(module, flags)
                for line in (BEND_LINE, EMISSION_LINE):
                    self.assertEqual(text.count(line), 1, '%s %s: %s' % (module, library, line))

    def test_base_modules_hold_neither_block(self):
        for library, flags in LIBRARY_FLAGS.items():
            for module in ('material_passes.metal', 'material_passes_exact.metal'):
                text = preprocessed(module, flags)
                for line in (BEND_LINE, EMISSION_LINE):
                    self.assertEqual(text.count(line), 0, '%s %s: %s' % (module, library, line))


if __name__ == '__main__':
    if len(sys.argv) < 2:
        sys.stderr.write('usage: test_f16_decal_module.py <generated-header-folder>\n')
        sys.exit(2)
    MODULES = shader_modules((Path(sys.argv.pop(1)) / 'shader_modules.inc').read_text())
    unittest.main()
