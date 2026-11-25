// F16 ticket 05: the transparency validation rigs go through exportOfflineReference exactly as the engine's --export-reference does
// (the snapshot of the frame's GPU buffers), without a lighting module.  This is the CPU proxy of ticket 04's open device item "the
// snapshot export without a lighting module"; tools/test_f16_reference.py reads the snapshots this test leaves in F16_05_EXPORT_DIR.
#include <doctest/doctest.h>
#include "null_texture_manager.h"
#include "renderer/gpu_scene.h"
#include "renderer/offline_reference.h"
#include "renderer/scene_store.h"
#include "scene/ecs.h"
#include "testbench/transparency_validation.h"
#include <array>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <unistd.h>

using namespace phosphor;

namespace {
std::string folderName(std::string rig) {
    for (char& c : rig)
        if (c == '/' || c == '=') c = '_';
    return rig;
}
} // namespace

TEST_CASE("F16 05: the bench rigs export reference snapshots through exportOfflineReference") {
    namespace fs = std::filesystem;
    const char* exportDir = std::getenv("F16_05_EXPORT_DIR");
    const fs::path root = exportDir ? fs::path(exportDir) : fs::temp_directory_path() / ("phosphor_f16_05_export_" + std::to_string(::getpid()));
    std::error_code ec;
    if (!exportDir) fs::remove_all(root, ec);
    fs::create_directories(root, ec);

    const std::array<const char*, 13> rigs{"oit-backdrop", "oit-planes-1",     "oit-planes-2", "oit-planes-3",        "oit-planes-4",
                                           "oit-planes-6", "oit-planes-8",     "oit-quads",    "oit-absorbers",       "oit-occluded",
                                           "oit-occluded/bg=1", "oit-planes-4/dup=1", "oit-planes-4/light=1"};
    for (const char* rig : rigs) {
        CAPTURE(rig);
        GpuScene scene;
        ECS ecs;
        SceneStore store;
        test::NullTextureManager textures;
        TransparencyValidation bench(rig);
        bench.setup(ecs, scene, textures);
        store.sync(ecs, scene);

        OfflineReferenceScene snapshot;
        snapshot.vertices = scene.vertices();
        snapshot.indices = scene.indices();
        snapshot.meshes = scene.meshInfos();
        snapshot.worldInstances = store.instances();
        snapshot.materials = store.materials();
        snapshot.materialExtensions = store.extensions();
        snapshot.camera.position[0] = 0.0f;
        snapshot.camera.position[1] = TransparencyValidation::CameraY;
        snapshot.camera.position[2] = TransparencyValidation::CameraZ;
        snapshot.camera.direction[0] = 0.0f;
        snapshot.camera.direction[1] = 0.0f;
        snapshot.camera.direction[2] = -1.0f;
        snapshot.camera.up[0] = 0.0f;
        snapshot.camera.up[1] = 1.0f;
        snapshot.camera.up[2] = 0.0f;
        snapshot.camera.fovYRadians = glm::radians(TransparencyValidation::FovDegrees);
        snapshot.camera.farPlane = 0.0f;
        snapshot.camera.width = TransparencyValidation::ImageWidth;
        snapshot.camera.height = TransparencyValidation::ImageHeight;

        // exportOfflineReference refuses an existing destination or staging folder: clear them BEFORE the export only (the Python
        // test reads the result afterwards).
        const fs::path destination = root / folderName(rig);
        fs::remove_all(destination, ec);
        fs::remove_all(fs::path(destination.string() + ".partial"), ec);
        const ReferenceExportResult result = exportOfflineReference(snapshot, destination);
        REQUIRE_MESSAGE(result.ok, result.error);
        CHECK(result.meshes == 1);
        const size_t expected = bench.backdrop().size() + bench.blended().size() + (bench.occluder() != INVALID_ENTITY ? 1u : 0u);
        CHECK(result.instances == expected);
    }
    if (!exportDir) fs::remove_all(root, ec);
}
