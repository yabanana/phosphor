#include <doctest/doctest.h>

#include "null_texture_manager.h"

#include "renderer/gpu_scene.h"
#include "renderer/material_description_io.h"

#include <filesystem>
#include <fstream>

using namespace phosphor;
using phosphor::test::NullTextureManager;

namespace {
// A backend whose first creation fails, as with a full table or a failed allocation.
class FailsOnceTextureManager final : public TextureManager {
public:
    int calls = 0;
    [[nodiscard]] u32 textureCount() const override { return 0; }

private:
    u32 createTexture(const u8*, u32, u32, bool) override { return calls++ == 0 ? INVALID_TEXTURE_INDEX : 7; }
};
} // namespace

TEST_CASE("default textures are created once") {
    NullTextureManager tm;
    tm.createDefaultTextures();
    tm.createDefaultTextures();
    CHECK(tm.textureCount() == 4);
    CHECK(tm.getDefaultWhite() != tm.getDefaultNormal());
    CHECK(tm.uploads[tm.getDefaultNormal()].rgba == std::vector<u8>{128, 128, 255, 255});
    CHECK(tm.uploads[tm.getDefaultWhite()].sRGB);
    CHECK_FALSE(tm.uploads[tm.getDefaultMR()].sRGB);
    // Neutral for glTF factor multiplication: roughness (G) and metallic (B) = 1.
    CHECK(tm.uploads[tm.getDefaultMR()].rgba == std::vector<u8>{255, 255, 255, 255});
}

TEST_CASE("pixel data is expanded to RGBA") {
    NullTextureManager tm;

    const u8 gray[] = {10, 20};
    const u32 g = tm.loadTextureFromMemory(gray, 2, 1, 1, false);
    CHECK(tm.uploads[g].rgba == std::vector<u8>{10, 10, 10, 255, 20, 20, 20, 255});

    const u8 grayAlpha[] = {10, 99};
    const u32 ga = tm.loadTextureFromMemory(grayAlpha, 1, 1, 2, false);
    CHECK(tm.uploads[ga].rgba == std::vector<u8>{10, 10, 10, 99});

    const u8 rgb[] = {1, 2, 3};
    const u32 c = tm.loadTextureFromMemory(rgb, 1, 1, 3, true);
    CHECK(tm.uploads[c].rgba == std::vector<u8>{1, 2, 3, 255});
}

TEST_CASE("invalid input is no texture") {
    NullTextureManager tm;
    CHECK(tm.loadTextureFromMemory(nullptr, 1, 1, 4) == INVALID_TEXTURE_INDEX);
    CHECK(tm.loadTexture("/nonexistent/texture.png") == INVALID_TEXTURE_INDEX);
    CHECK(tm.textureCount() == 0);
}

TEST_CASE("a texture the backend cannot create is not cached") {
    const auto path = std::filesystem::temp_directory_path() / "phosphor_backend_failure.ppm";
    { std::ofstream out(path, std::ios::binary); out << "P6 1 1 255\nabc"; }
    FailsOnceTextureManager tm;
    CHECK(tm.loadTexture(path.string()) == INVALID_TEXTURE_INDEX);
    CHECK(tm.loadTexture(path.string()) == 7);
    CHECK(tm.calls == 2);
    std::filesystem::remove(path);
}

TEST_CASE("rf.12.path_colour_space: one path loaded as colour and as data is two textures") {
    const auto path = std::filesystem::temp_directory_path() / "phosphor_colour_space.ppm";
    { std::ofstream out(path, std::ios::binary); out << "P6 1 1 255\nabc"; }
    NullTextureManager tm;
    const u32 colour = tm.loadTexture(path.string(), true);
    const u32 data = tm.loadTexture(path.string(), false);
    CHECK(colour != data);
    CHECK(tm.loadTexture(path.string(), true) == colour);
    CHECK(tm.loadTexture(path.string(), false) == data);
    std::filesystem::remove(path);
    REQUIRE(tm.textureCount() == 2);
    CHECK(tm.uploads[colour].sRGB);
    CHECK_FALSE(tm.uploads[data].sRGB);
}

TEST_CASE("rf.12.override_texture: an override texture that does not load refuses the whole file") {
    GpuScene scene;
    GPUMaterial g{};
    g.roughness = 1.0f;
    g.baseColorTex = 3;
    scene.addMaterial(g, MaterialDescription{}, "first", MaterialSupportReport{});
    scene.addMaterial(g, MaterialDescription{}, "second", MaterialSupportReport{});
    NullTextureManager tm;
    const TexturePathResolver resolve = [&](const std::string& path, bool sRGB) { return tm.loadTexture(path, sRGB); };
    std::string error;
    CHECK_FALSE(applyMaterialOverridesToScene(
        R"({"schema":"phosphor-material-overrides","version":1,"overrides":[
            {"name":"first","base":{"roughness":0.4}},
            {"name":"second","base":{"baseColorTexture":{"path":"/nonexistent/wax.png"}}}]})",
        scene, resolve, error));
    CHECK(error.find("baseColorTexture") != std::string::npos);
    CHECK(error.find("/nonexistent/wax.png") != std::string::npos);
    CHECK(scene.materials()[0].roughness == 1.0f);
    CHECK(scene.materials()[1].baseColorTex == 3u);
}
