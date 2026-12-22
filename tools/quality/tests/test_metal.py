"""Portable controls for the source checks. No checkout or SDK needed."""

import json
import unittest

import metal


class MetalTests(unittest.TestCase):
    def rules(self, files):
        findings = metal.analyze(files)["findings"]
        for item in findings:
            self.assertIn(item["path"], files)
            self.assertTrue(1 <= item["line"] <= len(files[item["path"]].splitlines()))
        return [item["rule"] for item in findings]

    def test_partial(self):
        self.assertEqual(self.rules({}), [])
        self.assertEqual(self.rules({"shaders/a.metal": '#include "renderer/gpu_types.h"'}), [])

    def test_scalar_abi(self):
        path = "src/renderer/gpu_types.h"
        good = """// float3 is not a field
struct GPUFoo { float x[2], y; u32 z; };
PHOSPHOR_STATIC_ASSERT(sizeof(GPUFoo) == 16, "test");
static_assert(offsetof(GPUFoo, z) == 12);"""
        self.assertEqual(self.rules({path: good}), [])
        self.assertEqual(self.rules({path: good.replace("[2]", "[3]")}), ["metal.size", "metal.offset"])
        self.assertEqual(self.rules({path: good.replace("float x", "float3 x")}), ["metal.vector"])
        self.assertEqual(self.rules({path: good.split("PHOSPHOR")[0]}), ["metal.size-guard"])

    def test_slots_are_per_kind_and_per_signature(self):
        path = "shaders/transparency.metal"
        files = {
            "src/renderer/transparency_bindings.h": "PHOSPHOR_GPU_CONSTANT u32 TF_COMPOSITE_HDR = 3;",
            "src/platform/metal/transparency_passes.cpp":
                "compositeTable_->setTexture(hdr->gpuResourceID(), TF_COMPOSITE_HDR);",
            path: """kernel void first(device int *x [[buffer(3)]]) {}
kernel void transparency_composite(texture2d<float> hdr [[texture(3)]],
constant int& p [[buffer(3)]], device int *q [[buffer(2)]]) {}""",
        }
        self.assertEqual(self.rules(files), [])
        self.assertEqual(self.rules({**files, path: files[path].replace("texture(3)", "texture(7)")}),
                         ["metal.composite"])
        self.assertEqual(self.rules({**files, path: files[path].replace("buffer(2)", "buffer(3)")}),
                         ["metal.binding"])

    def test_includes_and_reload(self):
        watcher = "src/platform/metal/shader_reloader.cpp"
        files = {
            "shaders/a.metal": '#include "nested/b.h"',
            "shaders/nested/b.h": '/*\n#include "ignore.inc"\n*/\n#include "../c.inc"',
            "shaders/c.inc": '#include "nested/b.h"',
            watcher: 'FileWatcher shaders(shaderDir_, {".metal", ".h"});',
            "src/core/file_watcher.cpp": "fs::directory_iterator it(directory_, ec);",
            "cmake/App.cmake": "file(GLOB_RECURSE PHOSPHOR_SHADER_HEADERS ${CMAKE_SOURCE_DIR}/shaders/*.h)",
        }
        self.assertCountEqual(self.rules(files), ["metal.watch", "metal.watch", "metal.dependency"])
        self.assertEqual(next(x for x in metal.analyze(files)["findings"] if x["rule"] == "metal.dependency")["line"], 4)
        files["src/core/file_watcher.cpp"] = "fs::recursive_directory_iterator it(directory_, ec);"
        files[watcher] = files[watcher].replace('".h"', '".h", ".inc"')
        files["cmake/App.cmake"] += "\nlist(APPEND PHOSPHOR_SHADER_HEADERS ${CMAKE_SOURCE_DIR}/shaders/c.inc)"
        self.assertEqual(self.rules(files), [])

        flat = files["cmake/App.cmake"].replace("GLOB_RECURSE", "GLOB")
        self.assertEqual(self.rules({**files, "cmake/App.cmake": flat}), ["metal.dependency"])

    def test_reload_module(self):
        path = "src/platform/metal/shader_reloader.cpp"
        files = {
            "cmake/App.cmake": """list(REMOVE_ITEM PHOSPHOR_METAL_SHADERS shaders/forward.metal shaders/material_passes.metal)
list(PREPEND PHOSPHOR_METAL_SHADERS shaders/material_passes.metal)
set(PHOSPHOR_METAL_EXTRA_FLAGS_exact -fsafe)""",
            path: """const char* bundled[] = {"forward.metal", "material_passes.metal"};
if (fs::path(source).filename() == "exact.metal") argv.push_back("-fsafe");""",
        }
        self.assertEqual(self.rules(files), [])
        files[path] = files[path].replace("forward.metal", "other.metal").replace("-fsafe", "-ffast")
        self.assertCountEqual(self.rules(files), ["metal.bundle", "metal.module-flags"])

    def test_archive_uses_typed_dense_axes(self):
        path = "shaders/variants.def"
        specs = [{"function_descriptor": "fnd:A", "constant_values": [
            {"id": {"data": 1}, "value": {"data": v}, "value_type": "ConstantBool"}]} for v in (False, True)]
        archive = {"function_descriptors": {"library_function_descriptors": [{"label": "A", "name": "forward_fs"}],
                                             "specialized_function_descriptors": specs}}
        files = {path: "axis LIGHT bool 1 false true true\nreserved SALT uint 31",
                 "shaders/pipelines.mtl4-json": json.dumps(archive)}
        self.assertEqual(self.rules(files), [])
        self.assertEqual(self.rules({path: files[path].replace("31", "1")}), ["metal.variant"])
        files["shaders/pipelines.mtl4-json"] = json.dumps(archive).replace("ConstantBool", "ConstantUInt")
        self.assertEqual(self.rules(files), ["metal.archive"])
        # Repeated descriptors cannot fill a missing combination.
        specs[1] = specs[0]
        files["shaders/pipelines.mtl4-json"] = json.dumps(archive)
        self.assertEqual(self.rules(files), ["metal.archive"])
        files["shaders/pipelines.mtl4-json"] = "{"
        self.assertEqual(self.rules(files), ["metal.archive"])

    def test_history_contract(self):
        path = "shaders/denoise.metal"
        files = {
            path: """inline bool DN_FN(denoiseCompatible)(A s, B h, C p) {
    if(h.viewID != p.viewID || h.historyEpoch != p.historyEpoch ||
       h.instanceGeneration != s.instanceGeneration || h.materialRevision != s.materialRevision) return false;
    return true;
}
kernel void DN_KERNEL(denoise_temporal)() { h.viewID=p.viewID; h.historyEpoch=p.historyEpoch;
h.instanceGeneration=s.instanceGeneration; h.materialRevision=s.materialRevision; }""",
            "src/platform/metal/pass.cpp": "history.begin(f.view, ext); views[f.view].slots[f.slot];",
        }
        self.assertEqual(self.rules(files), [])
        for bad in ("h.materialRevision != h.materialRevision", "h.materialRevision == s.materialRevision"):
            source = files[path].replace("h.materialRevision != s.materialRevision", bad)
            self.assertEqual(self.rules({path: source}), ["metal.history-key"])
        self.assertEqual(self.rules({path: files[path].replace("h.viewID=p.viewID;", "")}), ["metal.history-key"])
        self.assertEqual(self.rules({"src/platform/metal/pass.cpp": "history.begin(f.slot, ext);"}),
                         ["metal.history-slot"])

    def test_spatial_material_test_cannot_validate_previous_frame(self):
        path = "shaders/subsurface_accumulate.metal"
        source = """kernel void subsurface_accumulate() {
    for (auto neighbour : neighbours) if (uint(sss.read(neighbour).w) != material) continue;
    const float4 th = termHistory.read(uint2(q));
    const float4 t = saUnpack(th, previousDepth, c);
    if (c > 0u && abs(previousDepth - z0) < tolerance) {
        accTerm = mix(t.xyz, filteredTerm, alpha);
    }
    const float packed = saPack(z0, newCount);
}"""
        self.assertEqual(self.rules({path: source}), ["metal.history-material"])
        # A write alone cannot reject an old pixel of a different material.
        packed = source.replace("newCount)", "newCount, material)")
        self.assertEqual(self.rules({path: packed}), ["metal.history-material"])
        checked = packed.replace("previousDepth, c)", "previousDepth, c, oldMaterial)").replace(
            "c > 0u", "c > 0u && oldMaterial == material")
        self.assertEqual(self.rules({path: checked}), [])
        self.assertEqual(self.rules({path: checked.replace("newCount, material", "newCount")}),
                         ["metal.history-material"])
        shared = source.replace("c > 0u && abs(previousDepth - z0) < tolerance",
                                "sssHistoryAccepts(c, uint(g.w), material, previousDepth, z0, tolerance)").replace(
            "const float packed", "gainOut.write(float4(accGain, float(material)), pixel);\n    const float packed")
        self.assertEqual(self.rules({path: shared}), [])
        self.assertEqual(self.rules({path: shared.replace("float(material)", "packed")}), ["metal.history-material"])
        self.assertEqual(self.rules({path: "kernel void subsurface_accumulate() {}"}), [])

    def test_view_ping_pong(self):
        path = "src/platform/metal/visibility_renderer.cpp"
        header = "src/platform/metal/visibility_renderer.h"
        source = """view_ = temporal.viewIndex;
histCur_ ^= 1u;
executor.bindTexture(histTermPrev_, histTerm_[histCur_ ^ 1u]);
executor.bindTexture(histGainPrev_, histGain_[histCur_ ^ 1u]);"""
        files = {path: source, header: "std::array<MTL::Texture *, 2> histTerm_{}, histGain_{};"}
        self.assertEqual(self.rules(files), ["metal.history-view"])
        per_view = source.replace("[histCur_", "[view_][histCur_").replace("histCur_", "histCur_[view_]")
        self.assertEqual(self.rules({path: per_view, header: "std::array<Pair, 4> histTerm_{}, histGain_{};"}), [])
        self.assertEqual(self.rules({path: source}), [])
