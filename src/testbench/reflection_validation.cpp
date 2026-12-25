#include "testbench/reflection_validation.h"
#include "renderer/material_description.h"
#include "scene/scene_builder.h"
#include "testbench/sun.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <utility>

namespace phosphor {
namespace {
constexpr float pi=3.14159265358979323846f;
// Full sizes of the meshes update() moves.
const glm::vec3 AOWallSize(8,1,8),EmitterSize(1.1f,1.6f,0.3f),OccluderSize(1.15f,2.5f,0.4f);
// No default MR/normal textures: they would alter exact analytic factors.
MaterialComponent metal(glm::vec3 color,float roughness) {
    return {.baseColorFactor=glm::vec4(color,1),.metallicFactor=1,.roughnessFactor=roughness};
}
MaterialComponent dielectric(glm::vec3 color,float roughness,glm::vec3 emission=glm::vec3(0)) {
    return {.baseColorFactor=glm::vec4(color,1),.roughnessFactor=roughness,.emissiveFactor=emission};
}
void move(ECS& ecs,EntityID e,const Trs& pose) {
    const glm::mat4 matrix=pose.matrix();
    if(std::as_const(ecs).getComponent<TransformComponent>(e).local!=matrix)setLocal(ecs,e,matrix);
}
const glm::vec3 black(0),towardSun(-0.35f,0.85f,0.4f);
const glm::quat towardCamera=glm::angleAxis(pi*.5f,glm::vec3(1,0,0)); // a plane's +Y normal to +Z
constexpr CameraSetup RoomCamera{{0,2.2f,7},{0,1.1f,0},7,false},WallCamera{{0,0,3},{0,0,0},3,false};
// What a scripted camera sees; a change of index is a cut.
struct Shot{u32 index;glm::vec3 position,target;};
// Two shots in each period: the index counts them, so that the loop boundary is a cut too.
u32 shotIndex(double t,double phase) {
    return u32(t/ReflectionValidation::ScriptPeriodSeconds)*2u+(phase>=ReflectionValidation::CameraCutSeconds?1u:0u);
}
Shot parallaxShot(double t) {
    const double phase=std::fmod(t,ReflectionValidation::ScriptPeriodSeconds);
    return {shotIndex(t,phase),{float(1.4*std::sin(phase*0.5)),2.2f,7},{0,1.1f,0}};
}
Shot disocclusionShot(double t) {
    const double phase=std::fmod(t,ReflectionValidation::ScriptPeriodSeconds);
    return {shotIndex(t,phase),phase<4?glm::vec3(float(-0.8+0.45*phase),2.2f,7):glm::vec3(-1.8f,2.5f,6.5f),{0,1.1f,0}};
}
}
struct ReflectionValidation::Builder {
    ECS& ecs;GpuScene& scene;TextureManager& textures;MeshHandle plane;
    MeshHandle cube=INVALID_MESH_HANDLE,sphere=INVALID_MESH_HANDLE; // absent from the scenes of planes only
    EntityID add(MeshHandle mesh,const Trs& pose,MaterialComponent material,bool isStatic=true)const {
        return spawn(ecs,scene,{.mesh=mesh,.local=pose.matrix(),.material=std::move(material),.isStatic=isStatic});
    }
    EntityID sun(float irradiance)const{return spawnSun(ecs,towardSun,irradiance);}
    // An upright black-body panel that faces the camera, so screen-space rays reach it.
    EntityID uprightEmitter()const{return add(plane,{{0,0.9f,-1.5f},towardCamera,{3.2f,1,0.9f}},dielectric(black,1,{2.5f,2.5f,2.5f}));}
    EntityID sunlitFloor()const {
        add(plane,{.scale={12,1,12}},dielectric({0.65f,0.65f,0.65f},0.8f));
        return sun(12);
    }
};
struct ReflectionValidation::Scene {
    std::string_view name;
    void(ReflectionValidation::*build)(const Builder&);
    CameraSetup camera=RoomCamera;
    void(ReflectionValidation::*animate)(ECS&)=nullptr; // null: a static scene
    Shot(*path)(double time)=nullptr; // of a scripted camera
    bool planesOnly=false; // no cube, no sphere and no fallback material
};
std::span<const ReflectionValidation::Scene> ReflectionValidation::scenes() {
    using R=ReflectionValidation;
    static const Scene all[]{
        {.name="mirror",.build=&R::mirrorRoom},
        {.name="roughness",.build=&R::roughnessRow},
        {.name="ao-cavity",.build=&R::aoCavity},
        {.name="probe-parallax",.build=&R::probeParallax,.path=parallaxShot},
        {.name="moving-light",.build=&R::movingLight,.animate=&R::moveLight},
        {.name="disocclusion",.build=&R::disocclusion,.animate=&R::moveOccluder,.path=disocclusionShot},
        {.name="wide-emission",.build=&R::wideEmission,.camera={{0,0,4},{0,0,0},4,false}},
        {.name="ao-temporal-wall",.build=&R::aoTemporalWall,.camera=WallCamera,.animate=&R::stepWall,.planesOnly=true},
        {.name="specular-environment",.build=&R::specularEnvironment,.camera=WallCamera,.planesOnly=true},
        {.name="fog-depths",.build=&R::fogDepths,.camera={{0,1.7f,0},{0,1.7f,-1},1,false}},
        {.name="rough-emitter",.build=&R::roughEmitter},
        {.name="probe-box",.build=&R::probeBox},
        {.name="coat-emitter",.build=&R::coatEmitter},
    };
    return all;
}
const ReflectionValidation::Scene& ReflectionValidation::sceneNamed(std::string_view name) {
    const auto scene=std::ranges::find(scenes(),name,&Scene::name);
    if(scene==scenes().end())throw std::invalid_argument("Unknown reflection fixture: "+std::string(name));
    return *scene;
}
ReflectionValidation::ReflectionValidation(std::string_view scenario)
    :scene_(sceneNamed(scenario)),name_("Reflection validation: "+std::string(scenario)) {}
bool ReflectionValidation::validScenario(std::string_view name){return std::ranges::find(scenes(),name,&Scene::name)!=scenes().end();}
std::vector<std::string_view> ReflectionValidation::scenarios() {
    std::vector<std::string_view> names;
    for(const Scene& scene:scenes())names.push_back(scene.name);
    return names;
}
bool ReflectionValidation::aoTemporalControl()const{return scene_.animate==&ReflectionValidation::stepWall;}
void ReflectionValidation::setup(ECS& ecs,GpuScene& scene,TextureManager& textures) {
    Builder objects{ecs,scene,textures,scene.uploadMesh(ProceduralMeshes::generatePlane(1,1,1,1))};
    if(!scene_.planesOnly) {
        objects.cube=scene.uploadMesh(ProceduralMeshes::generateCube(0.5f));
        objects.sphere=scene.uploadMesh(ProceduralMeshes::generateSphere(0.5f,32,16));
        GPUMaterial fallback{};fallback.baseColor[3]=1;
        fallback.baseColorTex=fallback.normalTex=fallback.metallicRoughnessTex=fallback.occlusionTex=fallback.emissiveTex=INVALID_TEXTURE_INDEX;
        scene.addMaterial(fallback);
    }
    (this->*scene_.build)(objects);
}
void ReflectionValidation::specularEnvironment(const Builder& objects) {
    // Rough white conductor in a constant infinite environment. The centre
    // N=V receiver has the independent closed-form reflectance 1-log(2).
    mirror_=objects.add(objects.plane,{{0,0,0},towardCamera,{8,1,8}},metal({1,1,1},1));
}
void ReflectionValidation::aoTemporalWall(const Builder& objects) {
    mirror_=objects.add(objects.plane,{{0,0,0},towardCamera,{8,1,8}},dielectric({.5f,.5f,.5f},1));
    // Rotate the plane from +Y to -X; the receiver normal is perpendicular.
    // Size8 covers every radius2 AO hit. Both-sided wall is physical opacity.
    MaterialComponent wall=dielectric({.5f,.5f,.5f},1);
    wall.doubleSided=true;
    occluder_=objects.add(objects.plane,{{.8f,0,0},glm::angleAxis(pi*.5f,glm::vec3(0,0,1)),AOWallSize},wall);
}
void ReflectionValidation::wideEmission(const Builder& objects) {
    // An actual opaque raster surface, not the standalone SDK texture fixture.
    // Full camera coverage, no incident light, zero ambient occlusion and
    // black albedo make outgoing radiance exactly the declared emission.
    MaterialComponent material=dielectric(black,1,{368640,128,64});
    material.occlusionTexIndex=objects.textures.getDefaultBlack();
    panel_=objects.add(objects.plane,{{0,0,0},towardCamera,{16,1,16}},material);
    // Move the fitted probe center off the emitter plane without changing
    // primary visibility: this black static anchor is behind the camera.
    material.emissiveFactor=black;
    objects.add(objects.cube,{.position={0,0,20}},material);
    sun_=spawn(objects.ecs,glm::mat4(1),LightComponent{.intensity=0});
}
void ReflectionValidation::fogDepths(const Builder& objects) {
    // F14.2 slicing fixture: a 2 km floor seen from eye height toward the
    // horizon plus walls at increasing distances, so every froxel depth
    // band from below 1 m to beyond the 500 m fog range has pixels.
    objects.add(objects.plane,{.position={0,0,-900},.scale={2000,1,2000}},dielectric({0.5f,0.5f,0.5f},1));
    objects.add(objects.cube,{.position={-0.32f,1.55f,-0.7f},.scale={0.2f,0.2f,0.2f}},dielectric({0.7f,0.6f,0.5f},1)); // ~0.7 m
    objects.add(objects.cube,{.position={1.2f,0.6f,-3.5f},.scale={0.8f,1.2f,0.8f}},dielectric({0.6f,0.6f,0.6f},1)); // ~3.5 m
    objects.add(objects.cube,{.position={-4,2,-15},.scale={3,4,1}},dielectric({0.6f,0.55f,0.5f},1)); // ~15 m
    objects.add(objects.cube,{.position={10,6,-60},.scale={12,12,2}},dielectric({0.55f,0.6f,0.6f},1)); // ~60 m
    objects.add(objects.cube,{.position={-40,15,-220},.scale={50,30,4}},dielectric({0.5f,0.5f,0.55f},1)); // ~220 m
    sun_=objects.sun(12);
}
void ReflectionValidation::probeBox(const Builder& objects) {
    // F13.5 static probe: a closed 8 x 4 x 16 m room of black-body walls,
    // one colour per face, so every wall's radiance is its emission under
    // any lighting model and the geometry-fitted probe box is the room.
    // Four metal floor strips sweep roughness; their reflections only see
    // the walls and the ceiling (a planar floor never sees itself).
    constexpr std::array<float,4> rough{0.04f,0.3f,0.6f,0.9f};
    for(u32 k=0;k<rough.size();++k)
        roughness_.push_back(objects.add(objects.plane,{.position={-3.f+2.f*float(k),0,2},.scale={2,1,16}},
                                 metal({0.9f,0.9f,0.9f},rough[k])));
    objects.add(objects.plane,{{-4,2,2},glm::angleAxis(-pi*.5f,glm::vec3(0,0,1)),{4,1,16}},dielectric(black,1,{2.0f,0.25f,0.25f})); // left, faces +X
    objects.add(objects.plane,{{4,2,2},glm::angleAxis(pi*.5f,glm::vec3(0,0,1)),{4,1,16}},dielectric(black,1,{0.25f,2.0f,0.25f})); // right, faces -X
    objects.add(objects.plane,{{0,2,-6},towardCamera,{8,1,4}},dielectric(black,1,{0.25f,0.25f,2.0f})); // back, faces +Z
    objects.add(objects.plane,{{0,2,10},glm::angleAxis(-pi*.5f,glm::vec3(1,0,0)),{8,1,4}},dielectric(black,1,{1.5f,1.5f,0.2f})); // front, faces -Z
    objects.add(objects.plane,{{0,4,2},glm::angleAxis(pi,glm::vec3(0,0,1)),{8,1,16}},dielectric(black,1,{1,1,1})); // ceiling, faces -Y
    sun_=objects.sun(0);
}
void ReflectionValidation::roughEmitter(const Builder& objects) {
    // F13.1 single count: an on-screen emitter seen by rough conductors.
    // Two metal floor strips (roughness 0.3: mixed RT/fallback band, 0.5:
    // fallback only) reflect the upright panel. No sun: the panel is the only
    // light besides the declared environment.
    objects.add(objects.plane,{.position={-3,0,0},.scale={6,1,12}},metal({0.9f,0.9f,0.9f},0.3f));
    objects.add(objects.plane,{.position={3,0,0},.scale={6,1,12}},metal({0.9f,0.9f,0.9f},0.5f));
    panel_=objects.uprightEmitter();
    sun_=objects.sun(0);
}
void ReflectionValidation::coatEmitter(const Builder& objects) {
    // F15.1 (ticket 09) emitter ownership under a clearcoat: the rough-emitter geometry with two dark dielectric
    // floor strips (roughness 0.9) under a full clearcoat of roughness 0.3 (mixed RT/fallback band) and 0.5, so the
    // glossy reflection of the black-body panel is the coat lobe.  The right strip also carries an explicit ior 1.5 /
    // specular 1 block (the same material) so the feature union equals the archived value 3 of the clearcoat grids.
    auto strip=[&](float x,float coatRoughness,bool withIor){
        auto d=std::make_shared<MaterialDescription>();
        d->clearcoat.emplace();d->clearcoat->factor=1.0f;d->clearcoat->roughness=coatRoughness;
        if(withIor){d->specular.emplace();d->specular->ior=1.5f;d->specular->specularFactor=1.0f;}
        MaterialComponent coated=dielectric({0.02f,0.02f,0.02f},0.9f);
        coated.extension=std::move(d);
        objects.add(objects.plane,{.position={x,0,0},.scale={6,1,12}},std::move(coated));};
    strip(-3,0.3f,false);strip(3,0.5f,true);
    panel_=objects.uprightEmitter();
    sun_=objects.sun(0);
}
void ReflectionValidation::roughnessRow(const Builder& objects) {
    sun_=objects.sunlitFloor();
    constexpr std::array<float,5> values{0.04f,0.1f,0.25f,0.5f,0.9f};
    for(u32 k=0;k<values.size();++k)
        roughness_.push_back(objects.add(objects.sphere,{.position={float(k)-2,0.65f,0}},metal({0.85f,0.78f,0.62f},values[k])));
    panel_=objects.add(objects.plane,{{0,2.6f,2.5f},glm::angleAxis(pi,glm::vec3(0,0,1)),{4,1,1}},dielectric({0.9f,0.9f,0.9f},1,{8,8,8}));
}
void ReflectionValidation::aoCavity(const Builder& objects) {
    sun_=objects.sunlitFloor();
    objects.add(objects.cube,{.position={-1.5f,0.7f,-0.4f},.scale={0.25f,1.4f,2.4f}},dielectric({0.7f,0.7f,0.7f},1));
    objects.add(objects.cube,{.position={-0.6f,0.7f,-1.5f},.scale={2,1.4f,0.25f}},dielectric({0.7f,0.7f,0.7f},1));
    objects.add(objects.sphere,{.position={2,0.7f,0},.scale={1.2f,1.2f,1.2f}},dielectric({0.7f,0.7f,0.7f},1)); // open AO control
    panel_=objects.add(objects.plane,{{0,3,0},glm::angleAxis(pi,glm::vec3(0,0,1)),{2,1,2}},dielectric({1,1,1},1,{6,6,6}));
}
void ReflectionValidation::mirrorAndEmitter(const Builder& objects,bool staticEmitter) {
    sun_=objects.sunlitFloor();
    mirror_=objects.add(objects.plane,{{0,1.7f,MirrorPlaneZ},towardCamera,{4,1,3.4f}},metal({0.95f,0.95f,0.95f},0.04f));
    // Emissive red surface behind the default camera: primary SSR cannot
    // discover it from a visibility buffer, a true mirror RT ray can.
    panel_=objects.add(objects.cube,{.position={1.0f,1.3f,8.4f},.scale=EmitterSize},
                       dielectric({0.75f,0.1f,0.06f},0.8f,{8,0.4f,0.2f}),staticEmitter);
    objects.add(objects.cube,{.position={-1.2f,0.65f,3.0f},.scale={0.9f,1.3f,0.9f}},dielectric({0.04f,0.12f,0.65f},0.8f));
}
void ReflectionValidation::mirrorRoom(const Builder& objects){mirrorAndEmitter(objects,true);}
void ReflectionValidation::movingLight(const Builder& objects){mirrorAndEmitter(objects,false);}
void ReflectionValidation::probeParallax(const Builder& objects) {
    mirrorAndEmitter(objects,true);
    // Local color walls distinguish a world-space box-projected probe
    // from a direction-only lookup while the camera translates.
    objects.add(objects.plane,{{-3,1.5f,1},glm::angleAxis(-pi*0.5f,glm::vec3(0,0,1)),{6,1,3}},dielectric({0.65f,0.05f,0.03f},1));
    objects.add(objects.plane,{{3,1.5f,1},glm::angleAxis(pi*0.5f,glm::vec3(0,0,1)),{6,1,3}},dielectric({0.04f,0.6f,0.1f},1));
    roughness_.push_back(objects.add(objects.sphere,{.position={0,0.65f,2}},metal({0.9f,0.9f,0.9f},0.35f)));
}
void ReflectionValidation::disocclusion(const Builder& objects) {
    mirrorAndEmitter(objects,true);
    occluder_=objects.add(objects.cube,{.position={0,1.25f,2.0f},.scale=OccluderSize},dielectric({0.5f,0.45f,0.2f},0.9f),false);
}
void ReflectionValidation::update(float dt,ECS& ecs) {
    if(!std::isfinite(dt)||dt<0)throw std::invalid_argument("Reflection fixture dt must be finite nonnegative");
    if(dt==0)return;
    time_+=dt;
    if(scene_.animate)(this->*scene_.animate)(ecs);
}
void ReflectionValidation::stepWall(ECS& ecs) {
    if(positiveUpdates_++==AOWallStep)move(ecs,occluder_,{{8,0,0},glm::angleAxis(pi*.5f,glm::vec3(0,0,1)),AOWallSize});
}
void ReflectionValidation::moveLight(ECS& ecs) {
    const float phase=float(std::fmod(time_,ScriptPeriodSeconds));
    move(ecs,panel_,{.position={1.0f+0.7f*std::sin(phase),1.3f,8.4f},.scale=EmitterSize});
    setLocal(ecs,sun_,Trs{.rotation=orientLight({-0.35f+0.3f*std::sin(phase*0.6f),0.85f,0.4f})}.matrix());
    const u32 step=u32(time_/LightStepSeconds)%4u;
    if(step!=lightStep_) {
        auto& m=ecs.getComponent<MaterialComponent>(panel_);
        m.emissiveFactor=step==1u?glm::vec3(0):step==2u?glm::vec3(0.2f,0.5f,8):glm::vec3(8,0.4f,0.2f);
        ecs.getComponent<LightComponent>(sun_).intensity=step==1u?6.f:12.f;
        lightStep_=step;
    }
}
void ReflectionValidation::moveOccluder(ECS& ecs) {
    const float phase=float(std::fmod(time_,ScriptPeriodSeconds));
    const float x=phase<2?0:phase<4?1.8f*(phase-2)/2:1.8f;
    move(ecs,occluder_,{.position={x,1.25f,2},.scale=OccluderSize});
}
CameraSetup ReflectionValidation::getDefaultCamera()const{return scene_.camera;}
bool ReflectionValidation::scriptedCamera(double t,glm::vec3& p,glm::vec3& target,bool& cut)const {
    cut=false;if(!scene_.path||!std::isfinite(t)||t<0)return false;
    const Shot shot=scene_.path(t);
    cut=cameraSegment_!=~0u&&cameraSegment_!=shot.index;cameraSegment_=shot.index;
    p=shot.position;target=shot.target;
    return true;
}
} // namespace phosphor
