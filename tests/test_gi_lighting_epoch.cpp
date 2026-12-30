#include <atomic>
#include <doctest/doctest.h>
#include "renderer/gi_lighting_epoch.h"
using namespace phosphor;
TEST_CASE("F12 sun-only radiance epoch changes on orientation intensity and zero") {
    GiLightingEpoch epoch;GiEnvironment sky;GPULight sun{};sun.type=LIGHT_DIRECTIONAL;sun.direction[1]=-1;
    sun.color[0]=sun.color[1]=sun.color[2]=1;sun.intensity=25;
    const auto initial=epoch.update(std::span(&sun,1),sky);
    CHECK(epoch.update(std::span(&sun,1),sky)==initial);
    sun.direction[0]=0.6f;sun.direction[1]=-0.8f;const auto moved=epoch.update(std::span(&sun,1),sky);
    CHECK(moved>initial);sun.intensity=0;const auto off=epoch.update(std::span(&sun,1),sky);CHECK(off>moved);
    CHECK(epoch.update(std::span(&sun,1),sky)==off);
    sun.intensity=25;CHECK(epoch.update(std::span(&sun,1),sky)>off);
    // Negative oracle: local list is empty in ALL these states and therefore
    // a local-only epoch would remain unchanged while physical GI must reset.
    CHECK(sun.type==LIGHT_DIRECTIONAL);
}
TEST_CASE("F12 GI environment tuple includes solar disk sky and external LUT revision") {
    GiLightingEpoch epoch;GiEnvironment sky;const auto first=epoch.update({},sky);
    sky.skyRadiance[2]=0.2f;const auto lit=epoch.update({},sky);CHECK(lit>first);
    sky.sunAngularRadius*=2;const auto disk=epoch.update({},sky);CHECK(disk>lit);
    ++sky.externalRevision;CHECK(epoch.update({},sky)>disk);
}

TEST_CASE("F12 full GI epoch includes standalone sampled-light radiance changes") {
    GiLightingEpoch epoch;GiEnvironment sky;const auto first=epoch.update({},sky,1);
    CHECK(epoch.update({},sky,1)==first);CHECK(epoch.update({},sky,2)>first);
}

TEST_CASE("DDGI warm starts only producer-attested continuous celestial changes") {
    GiRadianceState before{1,2,3,4,5,6},after=before;after.lights++;
    GiEnvironment environment;
    CHECK_FALSE(after.continuousFrom(before,environment,false));
    environment.continuousCelestialUpdate=true;
    CHECK(after.continuousFrom(before,environment,false));
    CHECK_FALSE(after.continuousFrom(before,environment,true));
    for(u64 GiRadianceState::* field:{&GiRadianceState::scene,&GiRadianceState::geometry,
        &GiRadianceState::materials,&GiRadianceState::rtGeometry}) {
        auto changed=after;changed.*field+=1;
        CHECK_FALSE(changed.continuousFrom(before,environment,false));
    }
    after.sampled++;CHECK_FALSE(after.continuousFrom(before,environment,false));
}

extern std::atomic<bool> g_countAllocs;
extern std::atomic<u64> g_allocs;

TEST_CASE("lighting epoch: reuse storage across edits, including empty and shorter lists") {
    GiLightingEpoch epoch;
    GiEnvironment sky;
    GPULight lights[2]{};
    CHECK(epoch.update(lights, sky) == 1);
    lights[0].pad[0] = 4;
    lights[1].pad[1] = 2;
    sky.continuousCelestialUpdate = true;
    CHECK(epoch.update(lights, sky) == 1);
    lights[1].outerCone = -0.0f;
    CHECK(epoch.update(lights, sky) == 2);
    const auto before = g_allocs.load();
    g_countAllocs.store(true);
    const auto same = epoch.update(lights, sky);
    lights[0].type = 1;
    lights[1].color[2] = 2;
    ++sky.externalRevision;
    const auto simultaneous = epoch.update(lights, sky);
    const auto shorter = epoch.update(std::span(lights, 1), sky);
    const auto empty = epoch.update({}, sky);
    const auto restored = epoch.update(lights, sky);
    g_countAllocs.store(false);
    CHECK(g_allocs.load() == before);
    CHECK(same == 2);
    CHECK(simultaneous == 3);
    CHECK(shorter == 4);
    CHECK(empty == 5);
    CHECK(restored == 6);
    CHECK(epoch.update(lights, sky) == 6);
}
