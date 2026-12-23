#include "testbench/culling_viz.h"
#include "scene/scene_builder.h"
#include "core/log.h"

#include <cmath>
#include <random>

namespace phosphor {

namespace {

/// Box of half extent 1 whose faces are n x n quad grids (outward CCW faces,
/// the conventions of ProceduralMeshes::generateCube).
MeshData subdividedBox(u32 n) {
    MeshData mesh;
    struct Face {
        glm::vec3 normal, tangent;
        glm::vec3 corners[4]; // BL, BR, TR, TL
    };
    const float h = 1.0f;
    const Face faces[6] = {
        {{1, 0, 0}, {0, 0, -1}, {{h, -h, h}, {h, -h, -h}, {h, h, -h}, {h, h, h}}},
        {{-1, 0, 0}, {0, 0, 1}, {{-h, -h, -h}, {-h, -h, h}, {-h, h, h}, {-h, h, -h}}},
        {{0, 1, 0}, {1, 0, 0}, {{-h, h, h}, {h, h, h}, {h, h, -h}, {-h, h, -h}}},
        {{0, -1, 0}, {1, 0, 0}, {{-h, -h, -h}, {h, -h, -h}, {h, -h, h}, {-h, -h, h}}},
        {{0, 0, 1}, {1, 0, 0}, {{-h, -h, h}, {h, -h, h}, {h, h, h}, {-h, h, h}}},
        {{0, 0, -1}, {-1, 0, 0}, {{h, -h, -h}, {-h, -h, -h}, {-h, h, -h}, {h, h, -h}}},
    };
    for (const Face& f : faces) {
        const u32 base = static_cast<u32>(mesh.positions.size());
        for (u32 j = 0; j <= n; ++j) {
            for (u32 i = 0; i <= n; ++i) {
                const float u = static_cast<float>(i) / n, v = static_cast<float>(j) / n;
                const glm::vec3 bottom = glm::mix(f.corners[0], f.corners[1], u);
                const glm::vec3 top    = glm::mix(f.corners[3], f.corners[2], u);
                mesh.positions.push_back(glm::mix(bottom, top, v));
                mesh.normals.push_back(f.normal);
                mesh.tangents.emplace_back(f.tangent, 1.0f);
                mesh.uvs.emplace_back(u, 1.0f - v);
            }
        }
        for (u32 j = 0; j < n; ++j) {
            for (u32 i = 0; i < n; ++i) {
                const u32 v00 = base + j * (n + 1) + i, v10 = v00 + 1, v01 = v00 + (n + 1), v11 = v01 + 1;
                mesh.indices.insert(mesh.indices.end(), {v00, v10, v11, v00, v11, v01});
            }
        }
    }
    return mesh;
}

u64 nextRandom(u64& s) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

float unit(u64& s) { return static_cast<float>(nextRandom(s) >> 40) / static_cast<float>(1u << 24); }

constexpr double kLoop = 20.0;

} // namespace

EntityID CullingViz::addBuilding(ECS& ecs, glm::vec3 position, float height, float color, float roughness) const {
    return spawn(ecs, *scene_, {.mesh     = buildingMesh_,
                                .local    = Trs{.position = position + glm::vec3(0.0f, height * 0.5f, 0.0f),
                                                .scale    = glm::vec3(BLOCK_SIZE * 0.45f, height * 0.5f, BLOCK_SIZE * 0.45f)}.matrix(),
                                .material = MaterialComponent{.baseColorFactor = glm::vec4(color * 0.8f, color * 0.85f, color, 1.0f),
                                                              .roughnessFactor = roughness}});
}

EntityID CullingViz::addWall(ECS& ecs) const {
    return spawn(ecs, *scene_, {.mesh         = cubeMesh_,
                                .local        = Trs{.position = glm::vec3(6.5f, 20.0f, 30.0f),
                                                    .scale    = glm::vec3(60.0f, 20.0f, 0.5f)}.matrix(),
                                .material     = MaterialComponent{.baseColorFactor = {0.75f, 0.25f, 0.2f, 1.0f}, .roughnessFactor = 0.8f},
                                .castsShadows = false});
}

void CullingViz::setupScript(ECS& ecs, GpuScene& gpuScene) {
    scene_        = &gpuScene;
    buildingMesh_ = addMesh(gpuScene, subdividedBox(12));
    cubeMesh_     = addMesh(gpuScene, ProceduralMeshes::generateCube(1.0f));
    const MeshHandle sphere = addMesh(gpuScene, ProceduralMeshes::generateSphere(2.0f, 32, 16));
    const float gridTotalSize = GRID_DIM * (BLOCK_SIZE + STREET_WIDTH);
    const MeshHandle ground = addMesh(gpuScene, ProceduralMeshes::generatePlane(gridTotalSize, gridTotalSize, 1, 1));
    spawn(ecs, gpuScene, {.mesh         = ground,
                          .material     = MaterialComponent{.baseColorFactor = {0.3f, 0.3f, 0.32f, 1.0f}, .roughnessFactor = 0.95f},
                          .castsShadows = false,
                          .isStatic     = true});
    u64 rng = 42;
    const float halfGrid = gridTotalSize * 0.5f;
    const float cellSize = BLOCK_SIZE + STREET_WIDTH;
    buildings_.reserve(GRID_DIM * GRID_DIM);
    cells_.reserve(GRID_DIM * GRID_DIM);
    for (u32 iz = 0; iz < GRID_DIM; ++iz) {
        for (u32 ix = 0; ix < GRID_DIM; ++ix) {
            const float height = 2.0f + unit(rng) * 23.0f;
            const glm::vec3 p(ix * cellSize - halfGrid + BLOCK_SIZE * 0.5f, 0.0f, iz * cellSize - halfGrid + BLOCK_SIZE * 0.5f);
            buildings_.push_back(addBuilding(ecs, p, height, 0.3f + unit(rng) * 0.5f, 0.6f + unit(rng) * 0.3f));
            cells_.push_back(p);
        }
    }
    wall_   = addWall(ecs);
    sphere_ = spawn(ecs, gpuScene, {.mesh         = sphere,
                                    .local        = Trs{.position = glm::vec3(-150.0f, 3.0f, 40.0f)}.matrix(),
                                    .material     = MaterialComponent{.baseColorFactor = {0.95f, 0.85f, 0.2f, 1.0f}, .roughnessFactor = 0.3f},
                                    .castsShadows = false});
    LOG_INFO("CullingViz script: %zu buildings (1728 triangles each), wall, fast sphere, churn 20 / 0.25 s",
             buildings_.size());
}

void CullingViz::updateScript(float dt, ECS& ecs) {
    time_ += dt;
    const double phase = std::fmod(time_, kLoop);
    // The wall: present in [0, 3) and [10, 13) of the loop.
    const bool wallWanted = phase < 3.0 || (phase >= 10.0 && phase < 13.0);
    if (wallWanted && wall_ == INVALID_ENTITY) wall_ = addWall(ecs);
    if (!wallWanted && wall_ != INVALID_ENTITY) {
        ecs.destroyEntity(wall_);
        wall_ = INVALID_ENTITY;
    }
    // The fast sphere: 150 units/s along x in front of the first street.
    const float x = -150.0f + 300.0f * static_cast<float>(std::fmod(time_ * 0.5, 1.0));
    setLocal(ecs, sphere_, Trs{.position = {x, 3.0f, 40.0f}}.matrix());
    // Churn: destroy 20 buildings and re-create them in their cells with a
    // new height (recycled entities, reused slots, no overlap).
    while (time_ >= nextChurn_) {
        nextChurn_ += 0.25;
        for (u32 k = 0; k < 20; ++k) {
            const size_t i = static_cast<size_t>(nextRandom(churnRng_) % buildings_.size());
            ecs.destroyEntity(buildings_[i]);
            buildings_[i] = addBuilding(ecs, cells_[i], 2.0f + unit(churnRng_) * 23.0f,
                                        0.3f + unit(churnRng_) * 0.5f, 0.7f);
        }
    }
}

bool CullingViz::scriptedCamera(double t, glm::vec3& position, glm::vec3& target, bool& cut) const {
    if (!script_) return false;
    const double phase = std::fmod(t, kLoop);
    int segment = 0;
    const float streetX = 6.5f, eye = 2.5f;
    if (phase < 6.0) {
        // Towards the wall, down the street x = 6.5 (z from 70 to -30).
        const float z = 70.0f - static_cast<float>(phase) * 16.0f;
        position = glm::vec3(streetX, eye, z);
        target   = position + glm::vec3(0.0f, -0.05f, -1.0f);
        segment  = 0;
    } else if (phase < 12.0) {
        // Another district, along the street z = -193.5 towards -x.
        const float x = 300.0f - static_cast<float>(phase - 6.0) * 20.0f;
        position = glm::vec3(x, eye, -193.5f);
        target   = position + glm::vec3(-1.0f, 0.0f, 0.1f);
        segment  = 1;
    } else if (phase < 16.0) {
        // Rising wide view over the centre.
        const float k = static_cast<float>(phase - 12.0) / 4.0f;
        position = glm::vec3(-120.0f, 5.0f + 75.0f * k, 150.0f);
        target   = glm::vec3(0.0f, 0.0f, 0.0f);
        segment  = 2;
    } else {
        // 360 degree pan at street level.
        const float a = static_cast<float>(phase - 16.0) / 4.0f * 6.2831853f;
        position = glm::vec3(-89.5f, eye, -89.5f);
        target   = position + glm::vec3(std::cos(a), -0.02f, std::sin(a));
        segment  = 3;
    }
    cut = lastSegment_ >= 0 && segment != lastSegment_;
    lastSegment_ = segment;
    return true;
}

void CullingViz::setup(ECS& ecs, GpuScene& gpuScene, TextureManager& textures) {
    textures.createDefaultTextures();
    if (script_) setupScript(ecs, gpuScene);
    else         setupCity(ecs, gpuScene, textures);
    spawn(ecs, Trs{.position = glm::vec3(0.0f, 50.0f, 0.0f)}.matrix(),
          LightComponent{.color = {1.0f, 0.95f, 0.9f}, .intensity = 5.0f});
}

void CullingViz::setupCity(ECS& ecs, GpuScene& gpuScene, const TextureManager& textures) {
    LOG_INFO("CullingViz: generating %u buildings in city grid...", GRID_DIM * GRID_DIM);
    const float gridTotalSize = GRID_DIM * (BLOCK_SIZE + STREET_WIDTH);
    const MeshHandle cube   = addMesh(gpuScene, ProceduralMeshes::generateCube(1.0f));
    const MeshHandle ground = addMesh(gpuScene, ProceduralMeshes::generatePlane(gridTotalSize, gridTotalSize, 1, 1));
    spawn(ecs, gpuScene, {.mesh         = ground,
                          .material     = withDefaultTextures(textures, {.baseColorFactor = {0.3f, 0.3f, 0.32f, 1.0f},
                                                                         .roughnessFactor = 0.95f}),
                          .castsShadows = false,
                          .isStatic     = true});

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> heightDist(2.0f, 25.0f);
    std::uniform_real_distribution<float> colorVal(0.3f, 0.8f);
    const float halfGrid = gridTotalSize * 0.5f;
    const float cellSize = BLOCK_SIZE + STREET_WIDTH;
    for (u32 iz = 0; iz < GRID_DIM; ++iz) {
        for (u32 ix = 0; ix < GRID_DIM; ++ix) {
            const float height = heightDist(rng);
            const float x = ix * cellSize - halfGrid + BLOCK_SIZE * 0.5f;
            const float z = iz * cellSize - halfGrid + BLOCK_SIZE * 0.5f;
            const float c = colorVal(rng);
            const glm::vec4 color(c * 0.8f, c * 0.85f, c, 1.0f);
            const float roughness = 0.6f + colorVal(rng) * 0.3f;
            spawn(ecs, gpuScene, {.mesh     = cube,
                                  .local    = Trs{.position = glm::vec3(x, height * 0.5f, z),
                                                  .scale    = glm::vec3(BLOCK_SIZE * 0.45f, height * 0.5f, BLOCK_SIZE * 0.45f)}.matrix(),
                                  .material = withDefaultTextures(textures, {.baseColorFactor = color,
                                                                             .roughnessFactor = roughness}),
                                  .isStatic = true});
        }
    }
    LOG_INFO("CullingViz: setup complete (%u instances)", ecs.entityCount());
}

void CullingViz::update(float dt, ECS& ecs) {
    // Static scene -- culling is the focus, not animation (except the F6 script)
    if (script_) updateScript(dt, ecs);
}

CameraSetup CullingViz::getDefaultCamera() const {
    CameraSetup cam{};
    cam.position = glm::vec3(0.0f, 30.0f, 50.0f);
    cam.target   = glm::vec3(0.0f, 0.0f, 0.0f);
    cam.distance = 50.0f;
    cam.orbit    = false; // FPS mode to fly through the city
    return cam;
}

} // namespace phosphor
