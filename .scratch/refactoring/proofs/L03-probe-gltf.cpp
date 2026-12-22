// Probe L03: glTF loader on valid and invalid small assets. NullTextureManager records what reaches the texture upload.
#include "null_texture_manager.h"
#include "renderer/gpu_scene.h"
#include "scene/ecs.h"
#include "scene/components.h"
#include "scene/gltf_loader.h"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
using namespace phosphor; using phosphor::test::NullTextureManager;
static std::string dir;
template <class T> static void put(std::vector<unsigned char>& b, const std::vector<T>& v) { size_t a = b.size(); b.resize(a + v.size() * sizeof(T)); std::memcpy(b.data() + a, v.data(), v.size() * sizeof(T)); }
static std::string load(const char* name, const std::string& json, const std::vector<unsigned char>& bin, GpuScene& scene, ECS& ecs, NullTextureManager& tex, bool& ok) {
    std::ofstream(dir + "/" + name + ".bin", std::ios::binary).write(reinterpret_cast<const char*>(bin.data()), std::streamsize(bin.size()));
    std::ofstream(dir + "/" + name + ".gltf") << json;
    GltfLoader loader(scene, tex, ecs);
    ok = loader.loadFromFile(dir + "/" + name + ".gltf");
    return loader.lastError();
}
static std::string quad(const std::string& name, int uvType, bool normalized, size_t uvBytes, const std::string& extra, size_t total, const std::string& nodes = R"([{"mesh":0}])", const std::string& scenes = R"("scene":0,"scenes":[{"nodes":[0]}],)", int posView = 0) {
    return R"({"asset":{"version":"2.0"},)" + scenes + R"("nodes":)" + nodes + R"(,"meshes":[{"primitives":[{"attributes":{"POSITION":0,"TEXCOORD_0":1},"indices":2)" + std::string(extra.empty() ? "" : R"(,"material":0)") + R"(}]}],)" + extra +
        R"("buffers":[{"byteLength":)" + std::to_string(total) + R"(,"uri":")" + name + R"(.bin"}],"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":48},{"buffer":0,"byteOffset":48,"byteLength":12},{"buffer":0,"byteOffset":60,"byteLength":)" + std::to_string(uvBytes) + R"(}],"accessors":[{)" +
        (posView >= 0 ? R"("bufferView":0,)" : "") + R"("componentType":5126,"count":4,"type":"VEC3","min":[-1,-1,0],"max":[1,1,0]},{"bufferView":2,"componentType":)" + std::to_string(uvType) + (normalized ? R"(,"normalized":true)" : "") + R"(,"count":4,"type":"VEC2"},{"bufferView":1,"componentType":5123,"count":6,"type":"SCALAR"}]})";
}
static std::vector<unsigned char> base() { std::vector<unsigned char> b; put<float>(b, {-1,-1,0, 1,-1,0, 1,1,0, -1,1,0}); put<unsigned short>(b, {0,1,2,0,2,3}); return b; }
static void uvs(const GpuScene& s) { for (const auto& v : s.vertices()) std::printf(" (%g,%g)", v.u, v.v); std::printf("\n"); }
int main(int argc, char** argv) {
    dir = argv[1]; const std::string mode = argv[2]; bool ok = false; std::string err;
    GpuScene scene; ECS ecs; NullTextureManager tex; tex.createDefaultTextures();
    std::printf("== %s\n", mode.c_str()); std::fflush(stdout);
    if (mode == "uv-float" || mode == "uv-ushort" || mode == "uv-ubyte") {
        auto b = base(); size_t at = b.size();
        if (mode == "uv-float") put<float>(b, {0,1,1,1,1,0,0,0});
        if (mode == "uv-ushort") put<unsigned short>(b, {0,65535,65535,65535,65535,0,0,0});
        if (mode == "uv-ubyte") { put<unsigned char>(b, {0,255,255,255,255,0,0,0}); }
        const int t = mode == "uv-float" ? 5126 : mode == "uv-ushort" ? 5123 : 5121;
        err = load(mode.c_str(), quad(mode, t, t != 5126, b.size() - at, "", b.size()), b, scene, ecs, tex, ok);
        std::printf("ok=%d err='%s' uvs:", ok, err.c_str()); uvs(scene);
    } else if (mode == "no-scenes") {
        auto b = base(); size_t at = b.size(); put<float>(b, {0,1,1,1,1,0,0,0});
        err = load("noscenes", quad("noscenes", 5126, false, b.size() - at, "", b.size(), R"([{"mesh":0}])", ""), b, scene, ecs, tex, ok);
        std::printf("ok=%d lastError='%s'\n", ok, err.c_str());
    } else if (mode == "no-bufferview") {
        auto b = base(); size_t at = b.size(); put<float>(b, {0,1,1,1,1,0,0,0});
        err = load("nobv", quad("nobv", 5126, false, b.size() - at, "", b.size(), R"([{"mesh":0}])", R"("scene":0,"scenes":[{"nodes":[0]}],)", -1), b, scene, ecs, tex, ok);
        std::printf("ok=%d lastError='%s' vertices=%zu\n", ok, err.c_str(), scene.vertices().size());
    } else if (mode == "node-cycle") {
        auto b = base(); size_t at = b.size(); put<float>(b, {0,1,1,1,1,0,0,0});
        err = load("cycle", quad("cycle", 5126, false, b.size() - at, "", b.size(), R"([{"children":[1]},{"children":[0]}])"), b, scene, ecs, tex, ok);
        std::printf("ok=%d lastError='%s'\n", ok, err.c_str());
    } else if (mode == "missing-normal" || mode == "png16") {
        auto b = base(); size_t at = b.size(); put<float>(b, {0,1,1,1,1,0,0,0});
        const std::string uri = mode == "png16" ? "p16.png" : "missing.png";
        const std::string mat = R"("images":[{"uri":")" + uri + R"("}],"textures":[{"source":0}],"materials":[{"normalTexture":{"index":0}}],)";
        const size_t before = tex.uploads.size();
        err = load("mat", quad("mat", 5126, false, b.size() - at, mat, b.size()), b, scene, ecs, tex, ok);
        const u32 n = scene.materials().at(0).normalTex;
        std::printf("ok=%d err='%s' normalTex=%u defaultNormal=%u defaultWhite=%u new uploads=%zu\n", ok, err.c_str(), n, tex.getDefaultNormal(), tex.getDefaultWhite(), tex.uploads.size() - before);
        const auto& u = tex.uploads.at(n); std::printf("bound %ux%u texels:", u.width, u.height); for (size_t i = 0; i < u.rgba.size() && i < 32; ++i) std::printf(" %u", u.rgba[i]); std::printf("\n");
    }
}
