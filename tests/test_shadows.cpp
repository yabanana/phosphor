#include <doctest/doctest.h>
#include "renderer/history_registry.h"
#include "renderer/lighting_buffers.h"
#include "renderer/shadow_settings.h"
#include "renderer/shadow_math.h"
#include "renderer/cull_math.h"
#include "renderer/gpu_scene.h"
#include "renderer/visibility_math.h"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <cstring>
#include <cstddef>
#include <limits>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

using namespace phosphor;
namespace {
ShadowCamera cameraAt(glm::vec3 position={0,0,0}) {
    const float f=1.0f/std::tan(0.5f);
    glm::mat4 projection(0);
    projection[0][0]=f; projection[1][1]=f;
    projection[2][3]=-1; projection[3][2]=0.1f;
    ShadowCamera c; c.position=position;
    c.inverseViewProjection=glm::inverse(projection*glm::lookAt(position,position+glm::vec3(0,0,-1),glm::vec3(0,1,0)));
    return c;
}
GPUShadowParams historyParams() {
    GPUShadowParams p{};
    p.flags=SHADOW_FLAG_HISTORY_VALID|SHADOW_FLAG_LIGHT_VALID;
    p.viewID=2; p.lightID=8; p.lightRevision=3; p.sceneRevision=4;
    p.temporalPositionThreshold=0.02f; p.temporalNormalThreshold=0.95f;
    return p;
}
GPUShadowSurface historySurface() {
    GPUShadowSurface s{};
    s.slot=4; s.generation=11; s.valid=1; s.position[0]=3; s.geometricNormal[1]=1;
    return s;
}
GPUShadowHistory historyOf(const GPUShadowParams& p,const GPUShadowSurface& s) {
    GPUShadowHistory h{}; h.slot=s.slot; h.generation=s.generation; h.valid=1;
    h.viewID=p.viewID; h.lightID=p.lightID; h.lightRevision=p.lightRevision; h.sceneRevision=p.sceneRevision;
    for(u32 i=0;i<3;++i) { h.position[i]=s.position[i]; h.geometricNormal[i]=s.geometricNormal[i]; }
    return h;
}
// The revisions a history record could carry, as the per-view histories of one signal would store them.
struct HistoryModel {
    using Tags=std::array<u64,3>;
    HistoryRegistry history;
    ViewHistories<u32> views;
    std::array<Tags,16> buffers{};
    u32 made=0;
    u64 reads=0, mismatches=0;
    void frame(u32 view,u64 key,bool cut,bool layoutChange,u64 submission,const Tags& tags) {
        views.prepare(history,view,[this]{return made++;});
        if(layoutChange) for(u32 v=0;v<HistoryRegistry::MaxViews;++v) history.invalidate(v,"history layout");
        if(!history.begin(view,{8,8,8,8},key,cut).reset) {
            ++reads;
            mismatches+=buffers.at(views.at(view).previous)!=tags;
        }
        buffers.at(views.at(view).next)=tags;
        const float matrix[16]{};
        history.write(view,submission,matrix);
    }
};
struct HistoryTally { u64 sunReads=0, sun=0, reservoirReads=0, reservoirs=0, cacheReads=0, cache=0; };
// Every sequence of five frames over two views and the events that reach a history.  The sun epoch advances on what
// its visibility depends on; the GI radiance generation also on the sun's colour.  `withheld` is the negative control:
// neither key reaches its history.
HistoryTally walkHistories(bool withheld) {
    enum Event : u32 { Quiet, Casters, Materials, SunTurned, SunRecoloured, CameraCut, LayoutChange, Growth, Events };
    constexpr u32 frames=5, choices=2*Events;
    u32 sequences=1;
    for(u32 i=0;i<frames;++i) sequences*=choices;
    HistoryTally tally;
    for(u32 code=0;code<sequences;++code) {
        HistoryModel sun, reservoirs;
        u64 casters=1, materials=1, direction=1, colour=1, epoch=1, generation=1;
        struct { u64 generation=0; HistoryModel::Tags tags{}; } cache;
        u32 rest=code;
        for(u32 f=0;f<frames;++f,rest/=choices) {
            const u32 view=rest%2, event=rest%choices/2;
            casters+=event==Casters; materials+=event==Materials;
            direction+=event==SunTurned; colour+=event==SunRecoloured;
            const bool visibilityChanged=event==Casters||event==Materials||event==SunTurned;
            epoch+=visibilityChanged; generation+=visibilityChanged||event==SunRecoloured;
            if(event==Growth) { sun.views.release([](u32){}); reservoirs.views.release([](u32){}); }
            const u64 sunKey=withheld?1:epoch, giKey=withheld?1:generation;
            const HistoryModel::Tags radiance{casters,materials,direction+colour};
            sun.frame(view,sunKey,event==CameraCut,event==LayoutChange,f+1,{view,direction,epoch});
            reservoirs.frame(view,giKey,event==CameraCut,false,f+1,radiance);
            // The radiance cache is shared by the views and not reset: an entry is read by its generation alone.
            if(cache.generation==giKey) { ++tally.cacheReads; tally.cache+=cache.tags!=radiance; }
            cache={giKey,radiance};
        }
        tally.sunReads+=sun.reads; tally.sun+=sun.mismatches;
        tally.reservoirReads+=reservoirs.reads; tally.reservoirs+=reservoirs.mismatches;
    }
    return tally;
}
// The mean of `samples` observations as shadow_temporal forms it: the new sample pulled towards the previous mean.
float temporalMean(float previous,float observation,u32 samples) {
    GPUShadowHistoryScalar mean{}, old{};
    mean.visibility=observation; old.visibility=previous;
    shadowHistoryBlend(mean,old,1-1.0f/float(samples));
    return mean.visibility;
}
// A still camera at a 1920x1080, 60 degree view under the real temporal jitter.
constexpr u32 kViewWidth=1920, kViewRows=1080;
glm::mat4 stillProjection() {
    const float t=std::tan(glm::radians(30.0f));
    glm::mat4 projection(0);
    projection[0][0]=kViewRows/(t*kViewWidth); projection[1][1]=1/t; projection[2][3]=-1; projection[3][2]=0.1f;
    return projection;
}
// The raster matrix displaced by `offset` pixels: the temporal jitter, plus any image-space pan of the camera.
glm::dmat4 rasterProjection(glm::dvec2 offset) {
    const glm::mat4 projection=stillProjection();
    glm::mat4 raster=projection;
    applyRasterJitter(&raster[0][0],&projection[0][0],float(offset.x),float(offset.y),kViewWidth,kViewRows);
    return glm::dmat4(raster);
}
glm::dvec2 jitterOffset(u32 sample) {
    const auto offset=temporalJitter(sample);
    return {offset[0],offset[1]};
}
// The point of the plane n.x = -height seen at pixel coordinates (x, y).
glm::dvec3 planeHit(const glm::dmat4& viewProjection,double x,double y,glm::dvec3 n,double height) {
    const glm::dvec4 q=glm::inverse(viewProjection)*glm::dvec4(2*x/kViewWidth-1,1-2*y/kViewRows,1,1);
    const glm::dvec3 ray=glm::dvec3(q)/q.w;
    return ray*(-height/glm::dot(n,ray));
}
// The pixel coordinates of a world point under a matrix, as shadow_temporal forms them.
glm::dvec2 pixelOf(const glm::dmat4& viewProjection,glm::dvec3 point) {
    const glm::dvec4 clip=viewProjection*glm::dvec4(point,1);
    return {(clip.x/clip.w*0.5+0.5)*kViewWidth, (0.5-clip.y/clip.w*0.5)*kViewRows};
}
// The share of pixels of a still plane dot(n, x) = -height that accept the history their own pixel stored one frame
// earlier, under the previous jitter, whose point lies anywhere inside that pixel. `behind` moves the stored surface
// that many metres further from the camera side of the normal.
double staticPlaneAcceptance(glm::dvec3 n,double height,double row,double behind) {
    const auto p=historyParams();
    u32 accepted=0, total=0;
    for(u32 sample=1;sample<=16;++sample) {
        const glm::dmat4 now=rasterProjection(jitterOffset(sample)), before=rasterProjection(jitterOffset(sample-1));
        for(u32 column=0;column<40;++column) {
            const double x=700.5+13*column, y=std::floor(row)+column%5+0.5;
            const glm::dvec3 current=planeHit(now,x,y,n,height), stored=planeHit(before,x,y,n,height+behind);
            auto s=historySurface();
            for(int k=0;k<3;++k) { s.position[k]=float(current[k]); s.geometricNormal[k]=float(n[k]); }
            auto h=historyOf(p,s);
            for(int k=0;k<3;++k) h.position[k]=float(stored[k]);
            accepted+=shadowHistoryMatches(p,s,h); ++total;
        }
    }
    return double(accepted)/total;
}
// The 16-sample mean over a horizontal shadow edge (dark above it) on a plane dot(n, x) = -height, read back frame
// after frame through shadowHistoryRead while the camera pans `pan` rows per frame: how many rows the accumulated
// edge sits from the true one.
double accumulatedEdgeDisplacement(glm::dvec3 n,double height,u32 edgeRow,double pan,bool jitter) {
    constexpr u32 rows=128, frames=64, measured=16; // the edge starts at row 20 and pans up to 82 rows
    const u32 first=edgeRow-20;
    auto p=historyParams();
    p.historyMaxSamples=16; p.width=1; p.height=rows;
    std::array<GPUShadowHistory,rows> previous{}, next{};
    double error=0;
    for(u32 frame=0;frame<frames;++frame) {
        const glm::dvec2 offset=jitter?jitterOffset(frame):glm::dvec2(0);
        const glm::dmat4 now=rasterProjection(offset+glm::dvec2(0,pan*frame));
        // The host: previous pan, current jitter.
        const glm::dmat4 before=rasterProjection(offset+glm::dvec2(0,pan*frame-pan));
        double dark=0;
        for(u32 row=0;row<rows;++row) {
            const glm::dvec3 current=planeHit(now,960.5,first+row+0.5,n,height);
            auto s=historySurface();
            for(int k=0;k<3;++k) { s.position[k]=float(current[k]); s.geometricNormal[k]=float(n[k]); }
            auto h=historyOf(p,s);
            const float lit=pixelOf(rasterProjection({}),current).y>edgeRow;
            h.visibility=lit; h.samples=1;
            const double y=pixelOf(before,current).y-first;
            GPUShadowHistory old{};
            if(frame && shadowHistoryRead(p,s,previous.data(),0.5f,float(y),old)) {
                h.samples=std::min(old.samples+1,p.historyMaxSamples);
                shadowHistoryBlend(h,old,1-1.0f/h.samples);
            }
            next[row]=h;
            dark+=1-h.visibility;
        }
        previous=next;
        if(frame>=frames-measured) error+=dark-(edgeRow+pan*frame-first);
    }
    return error/measured;
}
// A floor 1.7 m under the camera and a wall facing it, both seen at `distance` metres.
std::array<double,2> floorAndWallAcceptance(double distance,double behind) {
    const double floorRow=540+1.7/distance/std::tan(glm::radians(30.0))*540;
    return {staticPlaneAcceptance({0,1,0},1.7,floorRow,behind), staticPlaneAcceptance({0,0,1},distance,540,behind)};
}
}
TEST_CASE("rf.21.static_plane_accepts_at_any_distance") {
    for(const double distance : {6.0,9.0,12.0,20.0,30.0,45.0,60.0}) {
        CAPTURE(distance);
        const auto [floor,wall]=floorAndWallAcceptance(distance,0);
        CHECK(floor==1.0);
        CHECK(wall==1.0);
    }
}
TEST_CASE("rf.21.parallel_surface_is_rejected") {
    for(const double distance : {6.0,9.0,12.0,20.0,30.0,45.0,60.0}) {
        CAPTURE(distance);
        const auto [floor,wall]=floorAndWallAcceptance(distance,0.03);
        CHECK(floor==0.0);
        CHECK(wall==0.0);
    }
}
TEST_CASE("rf.21.accumulated_edge_stays_in_place") {
    const u32 floorRow20=620; // the floor 1.7 m under the camera, 20 m away
    for(const bool jitter : {false,true}) for(const double pan : {0.0,0.45,0.6,1.3}) {
        CAPTURE(jitter); CAPTURE(pan);
        CHECK(std::abs(accumulatedEdgeDisplacement({0,1,0},1.7,floorRow20,pan,jitter))<0.5);
        CHECK(std::abs(accumulatedEdgeDisplacement({0,0,1},30.0,540,pan,jitter))<0.5);
    }
}
TEST_CASE("rf.21.history_read_blends_the_matching_taps") {
    auto p=historyParams();
    p.width=2; p.height=1;
    const auto s=historySurface();
    std::array<GPUShadowHistory,2> previous{historyOf(p,s),historyOf(p,s)};
    previous[0].visibility=0.25f; previous[0].transmittance[1]=0.5f; previous[0].samples=4;
    previous[1].visibility=0.75f; previous[1].transmittance[1]=1.0f; previous[1].samples=8;
    GPUShadowHistory mean{};
    REQUIRE(shadowHistoryRead(p,s,previous.data(),1.0f,0.5f,mean));
    CHECK(mean.visibility==0.5f);
    CHECK(mean.transmittance[1]==0.75f);
    CHECK(mean.samples==6);
    ++previous[1].generation;
    REQUIRE(shadowHistoryRead(p,s,previous.data(),1.0f,0.5f,mean));
    CHECK(mean.visibility==0.25f);
    CHECK(mean.samples==2); // the rejected half of the bilinear weight lowers the count
    ++previous[0].generation;
    CHECK_FALSE(shadowHistoryRead(p,s,previous.data(),1.0f,0.5f,mean));
}
// A still foreground covers the first 60 pixels of a line whose background, a shadow pattern of 40 px stripes, moves
// away from it at half a pixel per frame: the background next to the silhouette was hidden one frame earlier and must
// not inherit its few neighbours as converged.
TEST_CASE("rf.21.newly_revealed_pixels_restart_the_history") {
    constexpr u32 width=400, edge=60, band=24, frames=300, settled=120;
    constexpr float motion=0.5f;
    auto p=historyParams();
    p.width=width; p.height=1; p.historyMaxSamples=16;
    std::array<GPUShadowHistory,width> previous{}, next{};
    double error=0;
    for(u32 frame=0;frame<frames;++frame) {
        for(u32 x=0;x<width;++x) {
            const bool foreground=x<edge;
            const float u=x+0.5f-motion*float(frame);
            auto s=historySurface();
            s.slot=foreground?1:2; s.position[0]=u*0.01f;
            const float lit=foreground || (int(std::floor(u/40))&1);
            auto h=historyOf(p,s);
            h.visibility=lit; h.samples=1;
            GPUShadowHistory old{};
            if(frame && shadowHistoryRead(p,s,previous.data(),x+0.5f-(foreground?0:motion),0.5f,old)) {
                h.samples=std::min(old.samples+1,p.historyMaxSamples);
                shadowHistoryBlend(h,old,1-1.0f/h.samples);
            }
            next[x]=h;
            if(frame>=settled && x>=edge && x<edge+band) error+=std::abs(h.visibility-lit);
        }
        previous=next;
    }
    // A pattern that only moves leaves about 0.034 per pixel; the neighbours of the silhouette at full confidence,
    // 0.08.
    CHECK(error/(band*(frames-settled))<0.05);
}
TEST_CASE("rf.21.filter_weight_ignores_lateral_distance") {
    const auto p=historyParams();
    const auto s=historySurface();
    auto q=s; q.position[0]+=1.0f;
    // On the plane only the variance of the centre sets the weight, from 1/8 to 1/2.
    CHECK(shadowFilterWeight(p,s,q,0.0f)==0.125f);
    CHECK(shadowFilterWeight(p,s,q,1.0f/32)==0.3125f);
    CHECK(shadowFilterWeight(p,s,q,1.0f)==0.5f);
    q.position[1]+=0.1f;
    CHECK(shadowFilterWeight(p,s,q,1.0f)==doctest::Approx(0.5*std::exp(-1.25)));
}
TEST_CASE("F15 ticket 24: the scalar shadow history is the 64-byte prefix of the RGB record and matches like it") {
    static_assert(sizeof(GPUShadowHistoryScalar) == 64 && sizeof(GPUShadowHistory) == 80);
    CHECK(offsetof(GPUShadowHistoryScalar, position) == offsetof(GPUShadowHistory, position));
    CHECK(offsetof(GPUShadowHistoryScalar, visibility) == offsetof(GPUShadowHistory, visibility));
    CHECK(offsetof(GPUShadowHistoryScalar, geometricNormal) == offsetof(GPUShadowHistory, geometricNormal));
    CHECK(offsetof(GPUShadowHistoryScalar, secondMoment) == offsetof(GPUShadowHistory, secondMoment));
    CHECK(offsetof(GPUShadowHistoryScalar, slot) == offsetof(GPUShadowHistory, slot));
    CHECK(offsetof(GPUShadowHistoryScalar, valid) == offsetof(GPUShadowHistory, valid));
    const GPUShadowParams p = historyParams();
    const GPUShadowSurface s = historySurface();
    GPUShadowHistory rgb = historyOf(p, s);
    GPUShadowHistoryScalar scalar{};
    std::memcpy(&scalar, &rgb, sizeof(scalar));
    CHECK(shadowHistoryMatches(p, s, rgb));
    CHECK(shadowHistoryMatches(p, s, scalar) == shadowHistoryMatches(p, s, rgb));
    rgb.generation ^= 1u; std::memcpy(&scalar, &rgb, sizeof(scalar));
    CHECK(!shadowHistoryMatches(p, s, scalar));
}

TEST_CASE("F10 shadow settings are opt-in and reject nonfinite or unbounded work") {
    ShadowSettings s;
    CHECK(s.mode==ShadowTechnique::Off); CHECK_FALSE(s.contact); CHECK_FALSE(s.staticCache);
    CHECK_NOTHROW(validateShadowSettings(s));
    SUBCASE("bad bias") { s.depthBiasWorld=-1; }
    SUBCASE("infinite bias") { s.normalBiasWorld=std::numeric_limits<float>::infinity(); }
    SUBCASE("bad samples") { s.blockerSamples=65; }
    SUBCASE("zero resolution") { s.mapResolution=0; }
    SUBCASE("nan angular radius") { s.sunAngularRadius=std::numeric_limits<float>::quiet_NaN(); }
    CHECK_THROWS(validateShadowSettings(s));
}
TEST_CASE("F10 four splits preserve endpoints and monotonicity") {
    for(float lambda:{0.0f,0.6f,1.0f}) {
        const auto s=shadowCascadeSplits(0.1f,120.0f,lambda);
        CHECK(s[0]==0.1f); CHECK(s[4]==120.0f);
        for(u32 i=0;i<4;++i) CHECK(s[i+1]>s[i]);
    }
    CHECK_THROWS(shadowCascadeSplits(0,100,0.5f));
    CHECK_THROWS(shadowCascadeSplits(1,1,0.5f));
}
TEST_CASE("F10 stabilized CSM cover all receiver corners including near overlap") {
    const auto camera=cameraAt();
    ShadowSettings s; s.mapResolution=256;
    const auto cascades=makeShadowCascades(camera,{0.3f,1.0f,0.2f},s);
    for(u32 c=0;c<4;++c) {
        const auto& cascade=cascades[c]; const glm::mat4 m=glm::make_mat4(cascade.viewProjection);
        for(u32 i=0;i<8;++i) {
            const glm::vec4 h=camera.inverseViewProjection*glm::vec4(i&1u?1:-1,i&2u?1:-1,1,1);
            const glm::vec3 ray=glm::vec3(h)/h.w;
            const float near=c==0?cascade.splitNear:cascade.splitNear-(cascade.splitNear-cascades[c-1].splitNear)*0.1f;
            const float d=i&4u?cascade.splitFar:near;
            const glm::vec3 p=ray*(d/-ray.z);
            const glm::vec4 clip=m*glm::vec4(p,1);
            CHECK(std::abs(clip.x)<=1.00001f); CHECK(std::abs(clip.y)<=1.00001f);
            CHECK(clip.z>=0); CHECK(clip.z<=1);
        }
        CHECK(shadowCascadeIndex((cascade.splitNear+cascade.splitFar)*0.5f,cascades)==c);
    }
    CHECK(shadowCascadeIndex(1000,cascades)==~0u);
}
TEST_CASE("F10 texel snapping does not follow subtexel camera translation") {
    ShadowSettings s; s.mapResolution=256;
    const auto original=makeShadowCascades(cameraAt(),{0,1,0},s);
    const auto shifted=makeShadowCascades(cameraAt({original[0].texelWorld*0.01f,0,0}),{0,1,0},s);
    CHECK(original[0].viewProjection[12]==doctest::Approx(shifted[0].viewProjection[12]).epsilon(1e-6));
    CHECK(original[0].viewProjection[13]==doctest::Approx(shifted[0].viewProjection[13]).epsilon(1e-6));
}
TEST_CASE("F10 caster culling keeps upstream off-camera casters") {
    ShadowSettings s; s.casterReach=50;
    const ShadowBounds behindCamera{{-0.5f,-0.5f,2},{0.5f,0.5f,3}};
    const auto cascades=makeShadowCascades(cameraAt(),{0,0,1},s,std::span(&behindCamera,1));
    // z>0 lies behind the camera looking -Z, but is on the light ray to the
    // receiver. A camera-visible list would incorrectly omit this caster.
    CHECK(shadowCasterIntersects(cascades[0],0,0,2.5f,0.5f));
    CHECK_FALSE(shadowCasterIntersects(cascades[0],100000,0,2.5f,0.5f));
    const glm::mat4 m=glm::make_mat4(cascades[0].viewProjection);
    const glm::vec4 outside=m*glm::vec4(100000,0,2.5f,1);
    CHECK((std::abs(outside.x)>1 || std::abs(outside.y)>1));
}
TEST_CASE("F10 complete caster bounds exclude empty reach from the PCSS search volume") {
    ShadowSettings settings;
    const std::array<ShadowBounds,3> bounds{{{{-6,-0.01f,-6},{6,0.01f,6}},
                                           {{-1.61f,7.99f,-1.01f},{-0.79f,8.01f,1.01f}},
                                           {{0.79f,31.99f,-1.01f},{1.61f,32.01f,1.01f}}}};
    const auto camera=cameraAt();
    const auto bounded=makeShadowCascades(camera,{0,1,0},settings,bounds);
    const auto fallback=makeShadowCascades(camera,{0,1,0},settings);
    CHECK(bounded[0].depthMax<33);
    CHECK(fallback[0].depthMax>500);
    // Moving the arbitrary fallback plane must not change a known scene's
    // projection or filter search range. The XY stabilization stays identical.
    settings.casterReach=10000;
    const auto farther=makeShadowCascades(camera,{0,1,0},settings,bounds);
    for(u32 c=0;c<4;++c) {
        CHECK(bounded[c].depthMax==farther[c].depthMax);
        CHECK(bounded[c].depthMin==farther[c].depthMin);
        CHECK(bounded[c].radius==fallback[c].radius);
        CHECK(bounded[c].center[0]==fallback[c].center[0]);
        CHECK(bounded[c].center[2]==fallback[c].center[2]);
        const glm::mat4 m=glm::make_mat4(bounded[c].viewProjection);
        for(const auto& b:bounds)for(u32 k=0;k<8;++k) {
            const glm::vec4 p(k&1u?b.maximum.x:b.minimum.x,k&2u?b.maximum.y:b.minimum.y,
                              k&4u?b.maximum.z:b.minimum.z,1);
            const float depth=(m*p).z;
            CHECK(depth>=0); CHECK(depth<=1);
        }
    }
    const float boundedSearch=bounded[0].depthMax*std::tan(settings.sunAngularRadius);
    const float fallbackSearch=fallback[0].depthMax*std::tan(settings.sunAngularRadius);
    CHECK(boundedSearch<0.16f); CHECK(fallbackSearch>2.3f);
}
TEST_CASE("F10 conservative light culling retains a sphere intersecting map border") {
    GPUShadowCascade c{}; c.viewProjection[0]=1; c.viewProjection[5]=1; c.viewProjection[10]=1; c.viewProjection[15]=1;
    CHECK(shadowCasterIntersects(c,1.2f,0,0.5f,0.25f));
    CHECK_FALSE(shadowCasterIntersects(c,1.3f,0,0.5f,0.25f));
    CHECK(shadowCasterIntersects(c,0,0,-0.1f,0.2f));
}
TEST_CASE("F10 reverse-Z bias and solar PCSS units have negative controls") {
    CHECK_FALSE(shadowDepthVisible(0.2f,0.8f,0));
    CHECK(shadowDepthVisible(0.8f,0.2f,0));
    CHECK(shadowDepthVisible(0.2f,0.21f,0.011f));
    const float penumbra=shadowPenumbraWorld(12,2,0.01f);
    CHECK(penumbra==doctest::Approx(10*std::tan(0.01f)));
    CHECK(shadowPenumbraWorld(112,102,0.01f)==doctest::Approx(penumbra));
    CHECK(shadowPenumbraWorld(2,12,0.01f)==0);
    // These wrong implementations must be distinguishable by this fixture.
    CHECK_FALSE(penumbra==doctest::Approx(10*std::tan(0.01f)/2));
    CHECK_FALSE(shadowDepthVisible(0.2f,0.8f,0)==(0.2f<=0.8f));
}
TEST_CASE("F10 solar disk samples have unit length and uniform solid-angle distribution") {
    const float radius=0.04f;
    double mean=0,x=0,y=0;
    for(u32 i=0;i<4096;++i) {
        const float u=(float(i)+0.5f)/4096;
        const float v=float((i*1597u)%4096u)/4096;
        const auto d=shadowSolarDirection({0,0,1},radius,u,v);
        CHECK(d[0]*d[0]+d[1]*d[1]+d[2]*d[2]==doctest::Approx(1).epsilon(1e-5));
        CHECK(d[2]>=std::cos(radius)-1e-6f);
        mean+=d[2]; x+=d[0]; y+=d[1];
    }
    CHECK(mean/4096==doctest::Approx((1+std::cos(radius))/2).epsilon(1e-6));
    CHECK(std::abs(x/4096)<1e-4); CHECK(std::abs(y/4096)<1e-4);
    CHECK_THROWS(shadowSolarDirection({0,0,0},radius,0.5f,0.5f));
}
TEST_CASE("rf.45.sun_key_ignores_radiance") {
    GPULight sun{}; sun.type=LIGHT_DIRECTIONAL; sun.direction[1]=-1; sun.intensity=3;
    const auto key=shadowSunKey(std::array{sun});
    GPULight other=sun; other.color[0]=0.5f; other.intensity=7; other.position[0]=4;
    CHECK(shadowSunKey(std::array{other})==key);
    GPULight lamp{}; lamp.type=LIGHT_POINT;
    CHECK(shadowSunKey(std::array{lamp,sun})==key);
}
TEST_CASE("rf.45.sun_key_sees_direction") {
    GPULight sun{}; sun.type=LIGHT_DIRECTIONAL; sun.direction[1]=-1;
    const auto key=shadowSunKey(std::array{sun});
    GPULight rotated=sun; rotated.direction[0]=0.1f;
    CHECK(shadowSunKey(std::array{rotated})!=key);
    GPULight lamp{}; lamp.type=LIGHT_POINT;
    CHECK(shadowSunKey(std::array{lamp})!=key);
}
TEST_CASE("F10 shadow history is isolated by view light incarnation revision and geometry") {
    auto p=historyParams(); auto s=historySurface(); auto h=historyOf(p,s);
    REQUIRE(shadowHistoryMatches(p,s,h));
    SUBCASE("other view") { ++h.viewID; }
    SUBCASE("other light") { ++h.lightID; }
    SUBCASE("light update") { ++h.lightRevision; }
    SUBCASE("caster or alpha-material update") { ++h.sceneRevision; }
    SUBCASE("slot reused") { ++h.generation; }
    SUBCASE("moved receiver without prior pose") { h.position[1]+=0.03f; }
    SUBCASE("normal discontinuity") { h.geometricNormal[1]=-1; }
    SUBCASE("camera cut reset") { p.flags&=~SHADOW_FLAG_HISTORY_VALID; }
    SUBCASE("invalid sky") { s.valid=0; }
    CHECK_FALSE(shadowHistoryMatches(p,s,h));
}
TEST_CASE("rf.63.epoch_implies_tags") {
    const HistoryTally keyed=walkHistories(false), withheld=walkHistories(true);
    REQUIRE(keyed.sunReads>0); REQUIRE(keyed.reservoirReads>0); REQUIRE(keyed.cacheReads>0);
    CHECK(keyed.sun==0); CHECK(keyed.reservoirs==0); CHECK(keyed.cache==0);
    CHECK(withheld.sun>0); CHECK(withheld.reservoirs>0); CHECK(withheld.cache>0);
    // The host keys the solar history on that epoch.
    std::ifstream in(std::filesystem::path(PHOSPHOR_SOURCE_DIR)/"src/platform/metal/shadow_passes.cpp",std::ios::binary);
    const std::string host((std::istreambuf_iterator<char>(in)),std::istreambuf_iterator<char>());
    CHECK(host.find("f.backingHeight},signalRevision,f.cut,f.reset);")!=std::string::npos);
}
TEST_CASE("F10 Bernoulli temporal mean preserves penumbra expectation at the history cap") {
    // Enumerate every 3x3 raw outcome exactly, without RNG or a rendered
    // reference. The centre and eight neighbors have the same true visibility.
    // A steady unbiased history must keep that expectation for either edge.
    for (const float visibility : {0.1f, 0.5f, 0.9f}) {
        double mean=0, clipped=0, mass=0;
        for (u32 bits=0; bits<512; ++bits) {
            double probability=1;
            for (u32 k=0; k<9; ++k)
                probability *= bits&(1u<<k) ? visibility : 1-visibility;
            const float observation=float(bits&1u);
            mean += probability*temporalMean(visibility,observation,16);
            const float old=bits==0 ? 0.0f : bits==511 ? 1.0f : visibility;
            clipped += probability*temporalMean(old,observation,16);
            mass += probability;
        }
        CHECK(mass==doctest::Approx(1).epsilon(1e-6));
        CHECK(mean==doctest::Approx(visibility).epsilon(1e-6));
        if (visibility!=0.5f) CHECK(std::abs(clipped-visibility)>0.03);
    }
    CHECK(temporalMean(0.3f,1.0f,1)==doctest::Approx(1));
    CHECK(temporalMean(0.1f,0.0f,16)==doctest::Approx(0.09375f));
}
TEST_CASE("F10 cache never reuses stale light caster material or projection revision") {
    ShadowStaticCache cache(1); const ShadowCacheKey key{0,1,0,0};
    ShadowCacheRevision revision{1,2,3,4};
    cache.beginFrame(1,0,1);
    auto decision=cache.request(key,revision); REQUIRE(decision.action==ShadowCacheAction::Update);
    cache.publish(decision.entry,revision,1); cache.read(decision.entry,1);
    cache.beginFrame(2,1,0);
    CHECK(cache.request(key,revision).action==ShadowCacheAction::Cached);
    SUBCASE("light") { ++revision.light; }
    SUBCASE("caster") { ++revision.caster; }
    SUBCASE("material alpha") { ++revision.material; }
    SUBCASE("projection moved") { ++revision.projection; }
    CHECK(cache.request(key,revision).action==ShadowCacheAction::DynamicFallback);
}
TEST_CASE("F10 cache update budget and in-flight ownership are bounded") {
    ShadowStaticCache cache(1); ShadowCacheRevision r{1,1,1,1};
    cache.beginFrame(1,0,1);
    const auto a=cache.request({0,1,0,0},r);
    REQUIRE(a.action==ShadowCacheAction::Update);
    CHECK(cache.request({0,1,0,1},r).action==ShadowCacheAction::DynamicFallback);
    cache.publish(a.entry,r,3); cache.read(a.entry,5);
    cache.beginFrame(2,4,1);
    CHECK(cache.request({0,1,0,1},r).action==ShadowCacheAction::DynamicFallback);
    auto changed=r; ++changed.caster;
    const auto update=cache.request({0,1,0,0},changed);
    REQUIRE(update.action==ShadowCacheAction::Update);
    CHECK(update.requiredCompletion==5);
    CHECK_THROWS(cache.publish(update.entry,r,6)); // stale publication
    CHECK_THROWS(cache.publish(update.entry,changed,4)); // overwrites an active reader
    cache.publish(update.entry,changed,6);
    CHECK_THROWS(cache.clear());
    cache.beginFrame(3,6,1);
    CHECK_NOTHROW(cache.clear());
    const auto fresh=cache.request({0,1,0,1},r);
    CHECK(fresh.action==ShadowCacheAction::Update);
}
TEST_CASE("F10 tile dirty mask preserves unchanged regions and unions moved-caster regions") {
    GPUShadowCascade c{}; c.radius=1; c.texelWorld=0.01f;
    c.viewProjection[0]=1; c.viewProjection[5]=1; c.viewProjection[10]=1; c.viewProjection[15]=1;
    const auto old=shadowDirtyTiles(c,{{-0.8f,0.4f,0},{-0.7f,0.5f,1}});
    const auto moved=shadowDirtyTiles(c,{{0.7f,-0.5f,0},{0.8f,-0.4f,1}});
    CHECK(old!=0); CHECK(moved!=0); CHECK((old&moved)==0);
    CHECK((old|moved)!=~u64(0));
    CHECK(shadowDirtyTiles(c,{{10,10,0},{11,11,1}})==0);
    CHECK(shadowDirtyTiles(c,{{1,1,1},{0,0,0}})==~u64(0));
}
TEST_CASE("F10 indexed and meshlet receivers decode the same world triangle and analytic pixel") {
    GpuScene scene;
    scene.uploadMesh({{-1,-1,-2},{1,-1,-2},{0,1,-2}},{},{},{},{0,1,2});
    const auto handle=scene.uploadMesh({{-2,-1,-3},{2,-1,-4},{2,1,-4},{-2,1,-3}},
                                        {},{},{},{0,1,2,0,2,3});
    const auto& mesh=scene.meshInfos()[handle];
    REQUIRE(mesh.indexOffset>0);REQUIRE(mesh.vertexOffset>0);
    const glm::mat4 vp=glm::inverse(cameraAt().inverseViewProjection);
    for(u32 primitive=0;primitive<mesh.indexCount/3;++primitive){
        std::array<u32,3> indexed{};for(u32 k=0;k<3;++k)indexed[k]=mesh.vertexOffset+scene.indices()[mesh.indexOffset+3*primitive+k];
        std::array<u32,3> cooked{};bool found=false;
        for(u32 mi=0;mi<mesh.meshletCount;++mi){const auto& m=scene.meshlets()[mesh.meshletOffset+mi];
            for(u32 ti=0;ti<m.triangleCount;++ti){std::array<u32,3> candidate{};
                for(u32 k=0;k<3;++k)candidate[k]=scene.meshletVertices()[m.vertexOffset+scene.meshletTriangles()[m.triangleOffset+3*ti+k]];
                if(candidate==indexed){cooked=candidate;found=true;}}}
        REQUIRE(found); // Original primitive_id is not the meshlet-local ID.
        for(float mirror:{1.f,-1.f}){
            const auto transform=glm::scale(glm::mat4(1),glm::vec3(mirror,1.3f,.8f));
            const auto world=[&](u32 index){const auto& v=scene.vertices()[index];return glm::vec3(transform*glm::vec4(v.px,v.py,v.pz,1));};
            std::array<glm::vec3,3> wi{},wm{};for(u32 k=0;k<3;++k){wi[k]=world(indexed[k]);wm[k]=world(cooked[k]);CHECK(wi[k]==wm[k]);}
            for(const auto extent:{glm::vec2(640,360),glm::vec2(480,270),glm::vec2(320,180)}){
                const glm::vec4 center=vp*glm::vec4((wi[0]+wi[1]+wi[2])/3.f,1);
                const float px=std::floor((center.x/center.w*.5f+.5f)*extent.x)+.5f;
                const float py=std::floor((.5f-center.y/center.w*.5f)*extent.y)+.5f;
                const auto reconstruct=[&](const std::array<glm::vec3,3>& w){
                    const auto a=vp*glm::vec4(w[0],1),b=vp*glm::vec4(w[1],1),c=vp*glm::vec4(w[2],1);
                    const auto bary=visibilityBarycentrics(a.x,a.y,a.w,b.x,b.y,b.w,c.x,c.y,c.w,px,py,extent.x,extent.y);
                    REQUIRE(bary.valid);return w[0]*bary.value[0]+w[1]*bary.value[1]+w[2]*bary.value[2];};
                const auto pi=reconstruct(wi),pm=reconstruct(wm);CHECK(pi==pm);
                // Independent double ray/plane intersection, not interpolated
                // depth or a second invocation of the barycentric formula.
                const auto h=glm::dmat4(cameraAt().inverseViewProjection)*glm::dvec4(2*double(px)/extent.x-1,1-2*double(py)/extent.y,1,1);
                const glm::dvec3 ray=glm::dvec3(h)/h.w;
                const auto n=glm::cross(glm::dvec3(wi[1]-wi[0]),glm::dvec3(wi[2]-wi[0]));
                const auto reference=ray*(glm::dot(n,glm::dvec3(wi[0]))/glm::dot(n,ray));
                CHECK(glm::length(glm::dvec3(pi)-reference)<2e-6);
            }
        }
    }
}

// F15.1 (ticket 15): the single-layer transmittance map of a CSM cascade (renderer/shadow_math.h, shared with MSL).
#include "renderer/transmission_math.h"
TEST_CASE("CSM transmittance map: which casters leave the opaque depth maps") {
    const u32 transmissive = MATERIAL_FEATURE_TRANSMISSION << MATERIAL_FEATURE_SHIFT;
    CHECK(shadowCasterTransmissive(transmissive, 0u, 0.0f));
    CHECK(shadowCasterTransmissive(transmissive | (MATERIAL_FEATURE_VOLUME << MATERIAL_FEATURE_SHIFT), 4u, 0.0f));
    CHECK_FALSE(shadowCasterTransmissive(0u, 0u, 0.0f));                                  // opaque
    CHECK_FALSE(shadowCasterTransmissive(MATERIAL_FEATURE_VOLUME << MATERIAL_FEATURE_SHIFT, 0u, 0.0f)); // volume without transmission
    CHECK_FALSE(shadowCasterTransmissive(transmissive, MATERIAL_EXTENSION_INVALID, 0.0f)); // no extension records: nothing to read
    CHECK(shadowCasterTransmissive(transmissive, 0u, 0.5f));                               // alpha-masked: transmissive too (F16 ticket 44a, as RT)
}

TEST_CASE("CSM transmittance map: receiver behind the nearest transmissive depth") {
    // Reverse-Z: larger = nearer the light.  0 = no transmissive caster in the texel.
    CHECK_FALSE(shadowTransmittanceBehind(0.2f, 0.0f, 0.001f));
    CHECK(shadowTransmittanceBehind(0.2f, 0.5f, 0.001f));
    CHECK_FALSE(shadowTransmittanceBehind(0.7f, 0.5f, 0.001f));   // in front of the glass
    CHECK_FALSE(shadowTransmittanceBehind(0.4995f, 0.5f, 0.001f)); // on the glass surface itself: the bias keeps it lit
    CHECK(shadowTransmittanceBehind(0.4985f, 0.5f, 0.001f));
    // A medium cannot amplify: positive sums clamp to transmittance 1.
    CHECK(shadowTransmittanceOfLn(0.7f) == 1.0f);
    CHECK(shadowTransmittanceOfLn(0.0f) == 1.0f);
    CHECK(shadowTransmittanceOfLn(std::log(0.25f)) == doctest::Approx(0.25f).epsilon(1e-6));
}

TEST_CASE("CSM transmittance map: facing of a fragment and the cascade distance origin") {
    // Entry = the surface faces away from the light (a back face in the light's view).  The rasteriser's clockwise winding reports
    // front_facing for such a face on an unmirrored instance; a mirrored instance reverses the world winding.
    CHECK(shadowTransmitEntry(true, false));
    CHECK_FALSE(shadowTransmitEntry(false, false));
    CHECK_FALSE(shadowTransmitEntry(true, true));
    CHECK(shadowTransmitEntry(false, true));
    CHECK(shadowTransmitDistance(0.0f, 80.0f) == 0.0f);   // the far plane of the cascade is the origin
    CHECK(shadowTransmitDistance(1.0f, 80.0f) == 80.0f);  // grows towards the light, like the distance of a ray from a receiver below
}

// A closed absorbing slab seen by the pass as two fragments (entry below, exit above in the light direction): the ln sums of the fragments are
// the ray-traced sums, and the common distance origin cancels so a cascade that is deeper or shallower than the slab gives the same T.
TEST_CASE("CSM transmittance map: the summed ln of a closed slab is independent of the cascade depth origin") {
    const float ior = 1.5f, cosine = std::cos(20.0f * float(M_PI) / 180.0f), thickness = 0.12f;
    const float attenuation[3] = {0.45f, 0.75f, 0.9f}, attenuationDistance = 0.3f;
    for (float range : {5.0f, 80.0f, 400.0f}) {
        // The slab bottom (entry, met first by a ray from below) at distance a, the top (exit) at a + thickness from the cascade far plane.
        const float a = 0.3f * range, tEntry = a, tExit = a + thickness;
        const TransmissionShadowLn entry = transmissionShadowSurfaceLn(cosine, true, true, ior, 1.0f, 1.0f, 1.0f, 1.0f,
                                                                       attenuation[0], attenuation[1], attenuation[2], attenuationDistance, tEntry);
        const TransmissionShadowLn exit = transmissionShadowSurfaceLn(cosine, false, true, ior, 1.0f, 1.0f, 1.0f, 1.0f,
                                                                      attenuation[0], attenuation[1], attenuation[2], attenuationDistance, tExit);
        const double fresnel = double(transmissionShadowLnPass(cosine, ior));
        for (int k = 0; k < 3; ++k) {
            const double sum = double(k == 0 ? entry.r : k == 1 ? entry.g : entry.b) + double(k == 0 ? exit.r : k == 1 ? exit.g : exit.b);
            const double expected = 2.0 * fresnel - double(transmissionShadowSigma(attenuation[k], attenuationDistance)) * thickness;
            CHECK(sum == doctest::Approx(expected).epsilon(1e-3).scale(1.0));
        }
    }
}

TEST_CASE("CSM transmittance map: the entry factor and tint apply once; a thin-walled surface is its own entry") {
    const float ior = 1.5f, cosine = 1.0f;
    const TransmissionShadowLn thin = transmissionShadowSurfaceLn(cosine, false, false, ior, 0.8f, 0.4f, 0.9f, 0.45f, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f);
    const double pass = 0.96;
    CHECK(std::exp(thin.r) == doctest::Approx(pass * 0.8 * 0.4).epsilon(1e-5));
    CHECK(std::exp(thin.g) == doctest::Approx(pass * 0.8 * 0.9).epsilon(1e-5));
    CHECK(std::exp(thin.b) == doctest::Approx(pass * 0.8 * 0.45).epsilon(1e-5));
    // A solid's exit carries only the Fresnel pass and the medium term (no factor, no tint): the entry carries them.
    const TransmissionShadowLn solidExit = transmissionShadowSurfaceLn(cosine, false, true, ior, 0.8f, 0.4f, 0.9f, 0.45f, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f);
    CHECK(std::exp(solidExit.r) == doctest::Approx(pass).epsilon(1e-5));
    const TransmissionShadowLn solidEntry = transmissionShadowSurfaceLn(cosine, true, true, ior, 0.8f, 0.4f, 0.9f, 0.45f, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f);
    CHECK(std::exp(solidEntry.r) == doctest::Approx(pass * 0.8 * 0.4).epsilon(1e-5));
    // Metallic 1 (factor 0) floors at ln(1e-30): finite, T = 0 (the factor path of the ray-traced any-hit).
    const TransmissionShadowLn metal = transmissionShadowSurfaceLn(cosine, false, false, ior, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f);
    CHECK(std::isfinite(metal.r));
    CHECK(std::exp(metal.r) < 1e-29);
}

// F15.1 (ticket 14 closure): a segment that ENDS inside a closed volume.  The signed sum alone keeps +sigma_t t_entry (the exit term is missing);
// the open sigma restores the medium length endDistance - t_entry.
TEST_CASE("RT transmittance: a segment that ends inside a closed volume is attenuated over the open length") {
    const float ior = 1.5f, cosine = 0.8f, attenuation[3] = {0.6f, 0.8f, 0.95f}, attenuationDistance = 0.3f;
    const float tEntry = 0.4f, endDistance = 0.65f;
    const TransmissionShadowLn entry = transmissionShadowSurfaceLn(cosine, true, true, ior, 1.0f, 1.0f, 1.0f, 1.0f,
                                                                   attenuation[0], attenuation[1], attenuation[2], attenuationDistance, tEntry);
    const TransmissionShadowOpen open = transmissionShadowSurfaceOpen(true, true, attenuation[0], attenuation[1], attenuation[2], attenuationDistance);
    const double fresnel = double(transmissionShadowLnPass(cosine, ior));
    const float ln[3] = {entry.r, entry.g, entry.b}, o[3] = {open.r, open.g, open.b};
    for (int k = 0; k < 3; ++k) {
        const double sigma = double(transmissionShadowSigma(attenuation[k], attenuationDistance));
        CHECK(double(o[k]) == doctest::Approx(sigma).epsilon(1e-6));
        // Without the correction the entry term is positive (the pre-closure clamp T <= 1 hid the medium).
        CHECK(double(ln[k]) == doctest::Approx(fresnel + sigma * tEntry).epsilon(1e-4));
        const double corrected = double(ln[k]) + double(transmissionShadowOpenLn(o[k], endDistance));
        CHECK(corrected == doctest::Approx(fresnel - sigma * (endDistance - tEntry)).epsilon(1e-4));
    }
    // A closed pair cancels (net open 0: no correction); a segment that STARTS inside a medium has a negative net (nothing to add).
    const TransmissionShadowOpen exit = transmissionShadowSurfaceOpen(false, true, attenuation[0], attenuation[1], attenuation[2], attenuationDistance);
    CHECK(open.r + exit.r == 0.0f);
    CHECK(transmissionShadowOpenLn(exit.r, endDistance) == 0.0f);
    // A thin-walled or non-solid surface opens nothing; no attenuation (distance infinite) opens nothing.
    const TransmissionShadowOpen thin = transmissionShadowSurfaceOpen(true, false, attenuation[0], attenuation[1], attenuation[2], attenuationDistance);
    CHECK((thin.r == 0.0f && thin.g == 0.0f && thin.b == 0.0f));
    const TransmissionShadowOpen clear = transmissionShadowSurfaceOpen(true, true, attenuation[0], attenuation[1], attenuation[2], 1.0e39f);
    CHECK((clear.r == 0.0f && clear.g == 0.0f && clear.b == 0.0f));
}

TEST_CASE("CSM transmittance map: the divisor is 1, 2 or 4 and keeps a usable map") {
    ShadowSettings settings;
    for (u32 n : {1u, 2u, 4u}) { settings.transmittanceDivisor = n; CHECK_NOTHROW(validateShadowSettings(settings)); }
    settings.transmittanceDivisor = 3; CHECK_THROWS(validateShadowSettings(settings));
    settings.transmittanceDivisor = 0; CHECK_THROWS(validateShadowSettings(settings));
    settings.transmittanceDivisor = 4; settings.mapResolution = 32; CHECK_THROWS(validateShadowSettings(settings)); // 8 texels
}

// ---------------------------------------------------------------------------------------------------------------------------------------
// F16.46 (closure attempt 7, WP CSM, decision D11): the CSM receiver-plane tap (shadowPlaneTapVisible, a one-sided carry with the F15 bias).  The
// fixture rasterises a receiver plane into a cascade map the way the GPU does (the depth of the plane at every texel centre), then applies the
// kernel's tap arithmetic.
namespace {
struct PlaneFixture {
    GPUShadowCascade c{};
    glm::vec3 light{0, 1, 0}, normal{0, 1, 0}, origin{0, 0, 0};
    glm::dmat4 matrix{1.0}, inverse{1.0};
    u32 resolution = 1024;
    float biasWorld = 0.0005f, normalBias = 0.002f;
    glm::vec3 t1{1, 0, 0}, t2{0, 0, 1};

    PlaneFixture(glm::vec3 towardLight, glm::vec3 planeNormal, u32 cascade = 0, u32 mapResolution = 1024) : light(glm::normalize(towardLight)), normal(glm::normalize(planeNormal)), resolution(mapResolution) {
        ShadowSettings s;
        s.mode = ShadowTechnique::Cascaded; s.mapResolution = mapResolution; s.distance = 40.0f; s.depthBiasWorld = biasWorld; s.normalBiasWorld = normalBias;
        const std::array<ShadowBounds, 1> bounds{{{{-60, -60, -60}, {60, 60, 60}}}};
        c = makeShadowCascades(cameraAt({0, 2, 5}), light, s, bounds)[cascade];
        glm::mat4 m; std::memcpy(glm::value_ptr(m), c.viewProjection, 64);
        matrix = glm::dmat4(m); inverse = glm::inverse(matrix);
        origin = glm::vec3(c.center[0], c.center[1], c.center[2]);
        const glm::vec3 helper = std::abs(normal.y) < 0.9f ? glm::vec3(0, 1, 0) : glm::vec3(1, 0, 0);
        t1 = glm::normalize(glm::cross(helper, normal)); t2 = glm::cross(normal, t1);
    }
    // Depth the rasteriser stores at the centre of texel (tx, ty): the plane through `origin` along the light ray of that texel.
    float storedAt(u32 tx, u32 ty, float lift = 0.0f) const {
        const double nx = 2.0 * (double(tx) + 0.5) / resolution - 1.0, ny = 1.0 - 2.0 * (double(ty) + 0.5) / resolution;
        const glm::dvec4 a = inverse * glm::dvec4(nx, ny, 0.0, 1.0), b = inverse * glm::dvec4(nx, ny, 1.0, 1.0);
        const glm::dvec3 p0 = glm::dvec3(a) / a.w, p1 = glm::dvec3(b) / b.w, dir = p1 - p0;
        const double t = glm::dot(glm::dvec3(normal), glm::dvec3(origin) - p0) / glm::dot(glm::dvec3(normal), dir);
        const glm::dvec4 clip = matrix * glm::dvec4(p0 + dir * t, 1.0);
        return float(clip.z + double(lift) / double(c.depthRange));
    }
    // The kernel's receiver (shadowPcss): the point moved along the normal by the normal bias, its uv and depth.
    glm::vec4 receiver(float a, float b) const {
        const glm::vec3 point = origin + t1 * a + t2 * b + normal * normalBias;
        glm::mat4 m; std::memcpy(glm::value_ptr(m), c.viewProjection, 64);
        return m * glm::vec4(point, 1);
    }
    float dzdu() const { return shadowCascadePlaneDzDu(c, normal.x, normal.y, normal.z, glm::dot(normal, light)); }
    float dzdv() const { return shadowCascadePlaneDzDv(c, normal.x, normal.y, normal.z, glm::dot(normal, light)); }
    float slope() const { const float d = glm::dot(normal, light); return std::sqrt(std::max(0.0f, 1 - d * d)) / std::max(std::abs(d), 0.2f); }
    // One tap at uv offset (ou, ov): the plane rule with the kernel's bias (the F15 bias: biasWorld + 0.25 texel * slope), the same rule with the
    // depth bias only (`exact`), the F15 rule (constant receiver depth, the same bias, sampler's nearest texel) and the TWO-sided carry with the
    // F15 bias (`both`, the rejected v2 rule without its extra bias).  `curvature` (1/m) bends the surface the map stores away from the receiver's
    // plane towards the sun (a concave receiver): height 0.5 curvature r^2 above the plane at the lateral distance r to the texel centre, which
    // moves the stored depth by that height times dot(normal, light).
    struct Tap { bool plane, exact, old, both, f151, f151Carry; };
    Tap tap(float a, float b, float ou, float ov, float lift = 0.0f, float curvature = 0.0f, float radiusWorld = 0.0f) const {
        const glm::vec4 clip = receiver(a, b);
        const float u = clip.x * 0.5f + 0.5f, v = clip.y * -0.5f + 0.5f;
        const float n = float(resolution);
        const float tu = std::clamp(std::floor((u + ou) * n), 0.0f, n - 1), tv = std::clamp(std::floor((v + ov) * n), 0.0f, n - 1);
        const float cu = (tu + 0.5f) / n, cv = (tv + 0.5f) / n;
        const float lateral = std::hypot(cu - u, cv - v) * 2.0f * c.radius;
        const float stored = storedAt(u32(tu), u32(tv), lift + 0.5f * curvature * lateral * lateral * glm::dot(normal, light));
        Tap r;
        const float f15 = (c.biasWorld + c.texelWorld * slope() * 0.25f) / c.depthRange;
        r.plane = shadowPlaneTapVisible(clip.z, dzdu(), dzdv(), cu - u, cv - v, stored, f15);
        r.exact = shadowPlaneTapVisible(clip.z, dzdu(), dzdv(), cu - u, cv - v, stored, c.biasWorld / c.depthRange);
        r.old = shadowDepthVisible(clip.z, stored, f15);
        // the F15.1 filter bias of a scene with a transmittance map / feature casters (shadowPcss `filterBias`) for a filter disk of `radiusWorld`
        const float f151 = f15 + (std::max(radiusWorld, c.texelWorld * 0.5f) + c.texelWorld * 0.25f) * slope() / c.depthRange;
        r.f151 = shadowDepthVisible(clip.z, stored, f151);
        r.f151Carry = shadowPlaneTapVisible(clip.z, dzdu(), dzdv(), cu - u, cv - v, stored, f151);
        r.both = shadowDepthVisible(clip.z + dzdu() * (cu - u) + dzdv() * (cv - v), stored, f15);
        return r;
    }
};
float planeHash(u32 x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return float(x >> 8) * (1.0f / 16777216.0f); }
}

TEST_CASE("F16.46 CSM receiver plane: the gradient is the finite difference of the projected depth, for every sun and receiver tilt") {
    for (const glm::vec3 light : {glm::vec3(0.3f, 0.34f, 0.9f), glm::vec3(-0.8f, 0.5f, 0.1f), glm::vec3(0.0f, 1.0f, 0.001f), glm::vec3(0.6f, 0.2f, -0.7f)})
    for (const glm::vec3 normal : {glm::vec3(0, 1, 0), glm::vec3(0.4f, 1, 0.2f), glm::vec3(-0.7f, 0.5f, 0.3f), glm::vec3(0, 0.1f, 1)}) {
        const PlaneFixture f(light, normal);
        if (glm::dot(f.normal, f.light) < 0.3f) continue; // keep the cosine above the clamp: the gradient is then exact
        const glm::vec4 p = f.receiver(0.0f, 0.0f), q = f.receiver(0.7f, -0.4f);
        const float du = (q.x * 0.5f + 0.5f) - (p.x * 0.5f + 0.5f), dv = (q.y * -0.5f + 0.5f) - (p.y * -0.5f + 0.5f);
        CHECK(q.z - p.z == doctest::Approx(f.dzdu() * du + f.dzdv() * dv).epsilon(1e-3).scale(1e-3));
    }
}

TEST_CASE("F16.46 CSM receiver plane: a lit tilted plane never self-shadows; the F15 constant-depth rule does, in bands") {
    // Sun 20 degrees above a floor (the ghost room: slope 2.75) and two more tilts.  Each receiver reads its centre texel and 16 taps of a
    // disk of 6 texels (the PCSS filter / blocker search shapes): the plane rule must call every tap visible.
    struct Case { glm::vec3 light, normal; bool centreLeaks; }; // centreLeaks: the F15 rule already fails at the centre tap (a tilt that outgrows its slope bias)
    const std::array<Case, 4> cases{{{{0.9f, 0.342f, 0.3f}, {0, 1, 0}, true}, {{0.5f, 0.7f, 0.2f}, {0.2f, 1, 0}, true},
                                     {{0.1f, 1.0f, 0.1f}, {0, 1, 0}, false}, {{-0.4f, 0.9f, 0.5f}, {0.3f, 0.8f, -0.2f}, true}}};
    for (const auto& k : cases) {
        const PlaneFixture f(k.light, k.normal, 2); // cascade 2: texel ~1.5 cm, above the 2 mm normal bias (cascade 0's 7 mm texel hides the centre tap)
        u32 taps = 0, planeShadowed = 0, exactShadowed = 0, oldShadowed = 0, centreOld = 0;
        for (u32 i = 0; i < 400; ++i) {
            const float a = (planeHash(i * 7 + 1) - 0.5f) * 8.0f, b = (planeHash(i * 7 + 2) - 0.5f) * 8.0f;
            for (u32 s = 0; s < 17; ++s) {
                float ou = 0, ov = 0;
                if (s) { const float r = 6.0f / float(f.resolution) * std::sqrt((float(s - 1) + 0.5f) / 16.0f), th = 2.399963229728653f * float(s - 1) + 6.2831853f * planeHash(i);
                         ou = r * std::cos(th); ov = r * std::sin(th); }
                const auto t = f.tap(a, b, ou, ov);
                ++taps; planeShadowed += t.plane ? 0u : 1u; exactShadowed += t.exact ? 0u : 1u; oldShadowed += t.old ? 0u : 1u;
                if (s == 0 && !t.old) ++centreOld;
            }
        }
        CHECK(planeShadowed == 0);
        CHECK(exactShadowed == 0); // the one-sided carry alone is exact on a plane (depth bias only): the F15 bias is for curved receivers and rounding
        CHECK(oldShadowed > taps / 20); // the filter taps leak at every tilt (their radius times the slope), the centre tap from a grazing sun
        if (k.centreLeaks) CHECK(centreOld > 400u / 20u);
    }
}

TEST_CASE("F16.46 CSM receiver plane: an occluder blocks from the F15 dead band up, wider where the carry is dropped, and the carry never darkens a tap") {
    // Cascade 3 (texel ~6 cm).  The kernel's dead band is the F15 bias biasWorld + 0.25 texel * slope plus the normal bias seen along the light; where the
    // texel centre lies BELOW the receiver (the one-sided carry is dropped) the band is wider by that distance, at most 0.7071 texel * slope per
    // axis.  So an occluder under the dead band never blocks, one above the band plus the widest drop always does, and the F15 rule (no carry) is
    // never lighter than the kernel on any tap.
    for (const glm::vec3 light : {glm::vec3(0.9f, 0.342f, 0.3f), glm::vec3(0.1f, 1.0f, 0.1f)}) {
        const PlaneFixture f(light, {0, 1, 0}, 3);
        const float normalPart = f.normalBias / glm::dot(f.normal, f.light); // the receiver sits normalBias above its plane
        const float threshold = f.biasWorld + f.c.texelWorld * f.slope() * 0.25f + normalPart;
        const float widest = threshold + 1.4143f * f.c.texelWorld * f.slope();
        u32 blocked = 0, kept = 0, exactKept = 0, total = 0, darker = 0, between = 0, betweenBlocked = 0;
        for (u32 i = 0; i < 300; ++i) {
            const float a = (planeHash(i * 3 + 1) - 0.5f) * 16.0f, b = (planeHash(i * 3 + 2) - 0.5f) * 16.0f;
            const auto above = f.tap(a, b, 0, 0, 1.2f * widest), below = f.tap(a, b, 0, 0, 0.5f * threshold), mid = f.tap(a, b, 0, 0, 1.5f * threshold);
            const auto exactBelow = f.tap(a, b, 0, 0, 0.5f * (f.biasWorld + normalPart));
            ++total; blocked += above.plane ? 0u : 1u; kept += below.plane ? 1u : 0u; exactKept += exactBelow.exact ? 1u : 0u;
            darker += (mid.old && !mid.plane) ? 1u : 0u; // a tap the F15 rule lit, shadowed by the kernel
            ++between; betweenBlocked += mid.plane ? 0u : 1u;
        }
        CHECK(blocked == total);
        CHECK(kept == total);
        CHECK(exactKept == total);
        CHECK(darker == 0);
        CHECK(betweenBlocked > 0); // an occluder 1.5 bands up still blocks the taps whose centre texel is above the receiver ...
        CHECK(betweenBlocked < between); // ... and not those whose carry was dropped
    }
}

TEST_CASE("F16.46 CSM receiver plane: a concave receiver is never darker, tap by tap, than under the F15 rule; the two-sided carry is") {
    // The ToyCar cloth case in one number: a bowl of curvature radius 0.2 m under a sun 20 degrees above its tangent plane (cascade 2, texel ~1.5 cm,
    // the 16 taps of a 6-texel disk).  The map stores the bowl, the receiver carries its tangent plane: every tap rises above the carried depth by
    // 0.5 curvature r^2 dot(n, l).  The two-sided carry (the rejected rule) shadows part of the taps of a surface that is nowhere occluded and the F15
    // rule leaks light there; the one-sided carry reads no tap the F15 rule lit as shadowed and fewer blockers than the F15 rule.
    const PlaneFixture f({0.9f, 0.342f, 0.3f}, {0, 1, 0}, 2);
    u32 taps = 0, planeShadowed = 0, oldShadowed = 0, bothShadowed = 0, darker = 0;
    for (u32 i = 0; i < 400; ++i) {
        const float a = (planeHash(i * 5 + 1) - 0.5f) * 8.0f, b = (planeHash(i * 5 + 2) - 0.5f) * 8.0f;
        for (u32 s = 1; s < 17; ++s) {
            const float r = 6.0f / float(f.resolution) * std::sqrt((float(s - 1) + 0.5f) / 16.0f), th = 2.399963229728653f * float(s - 1) + 6.2831853f * planeHash(i);
            const auto t = f.tap(a, b, r * std::cos(th), r * std::sin(th), 0.0f, 5.0f);
            ++taps; planeShadowed += t.plane ? 0u : 1u; oldShadowed += t.old ? 0u : 1u; bothShadowed += t.both ? 0u : 1u;
            darker += (t.old && !t.plane) ? 1u : 0u;
        }
    }
    CHECK(darker == 0);
    CHECK(planeShadowed <= oldShadowed);
    CHECK(bothShadowed > planeShadowed); // the negative control of the rule: the two-sided carry reads false blockers the one-sided one does not
}

TEST_CASE("F16.46 CSM receiver plane: the cosine clamp bounds the gradient of a receiver edge-on to the sun") {
    const PlaneFixture f({1, 0.0001f, 0}, {0, 1, 0});
    const float bound = 2.0f * f.c.radius / (kShadowPlaneMinCosine * f.c.depthRange);
    CHECK(std::abs(f.dzdu()) <= bound * 1.0001f);
    CHECK(std::abs(f.dzdv()) <= bound * 1.0001f);
    CHECK(std::isfinite(f.dzdu()));
    CHECK(shadowCascadePlaneDzDu(f.c, 0, 1, 0, 0.0f) == shadowCascadePlaneDzDu(f.c, 0, 1, 0, kShadowPlaneMinCosine * 0.5f)); // nLight <= 0 clamps too
}

TEST_CASE("F16.46 CSM receiver plane: the F15.1 filter bias alone leaves self-shadowed taps on a lit plane under a high sun (the bounded residual of featured scenes)") {
    // The F15.1 receiver-plane filter bias (scenes with a transmittance map / feature casters, which keep the F15 tap) is (disk radius + 0.25 texel) * slope
    // on top of the F15 bias: it covers the tap's lateral offset but not the whole half texel of nearest-texel quantisation along a diagonal gradient, and a
    // high sun at the finest cascade (cascade 0: texel ~7 mm against the 2 mm normal bias) leaves part of the centre taps shadowed: the measured residual
    // of those scenes.  The one-sided carry on top of that bias (variant 7) would be exact on the plane, but on the nine Khronos models it moved 32 .. 5426
    // px each and four of them further from the RT sun than F15: it was rejected, the carry stays scoped to scenes without the bias.
    u32 taps = 0, biasOnly = 0, withCarry = 0, f15Only = 0, highSunTaps = 0, highSunBias = 0, highSunCarry = 0;
    for (const glm::vec3 light : {glm::vec3(0.9f, 0.342f, 0.3f), glm::vec3(0.7f, 0.5f, 0.7f), glm::vec3(0.5f, 0.6f, 0.62f), glm::vec3(0.3f, 0.9f, 0.3f), glm::vec3(-0.6f, 0.45f, 0.66f)})
    for (const u32 cascade : {0u, 2u, 3u}) {
        const PlaneFixture f(light, {0, 1, 0}, cascade);
        for (const float rTexels : {0.5f, 2.0f, 6.0f})
        for (u32 i = 0; i < 400; ++i) {
            const float a = (planeHash(i * 7 + 1) - 0.5f) * 8.0f, b = (planeHash(i * 7 + 2) - 0.5f) * 8.0f;
            for (u32 s = 0; s < 17; ++s) {
                float ou = 0, ov = 0;
                if (s) { const float r = rTexels / float(f.resolution) * std::sqrt((float(s - 1) + 0.5f) / 16.0f), th = 2.399963229728653f * float(s - 1) + 6.2831853f * planeHash(i);
                         ou = r * std::cos(th); ov = r * std::sin(th); }
                const auto t = f.tap(a, b, ou, ov, 0.0f, 0.0f, rTexels * f.c.texelWorld);
                ++taps; biasOnly += t.f151 ? 0u : 1u; withCarry += t.f151Carry ? 0u : 1u; f15Only += t.old ? 0u : 1u;
                if (cascade == 0 && light.y == 0.9f) { ++highSunTaps; highSunBias += t.f151 ? 0u : 1u; highSunCarry += t.f151Carry ? 0u : 1u; }
            }
        }
    }
    MESSAGE("lit tilted plane, " << taps << " taps: F15 rule " << f15Only << " shadowed, F15.1 bias " << biasOnly << ", F15.1 bias + one-sided carry " << withCarry
            << "; sun (0.3, 0.9, 0.3), cascade 0: " << highSunTaps << " taps, F15.1 bias " << highSunBias << ", with carry " << highSunCarry);
    CHECK(withCarry == 0);
    CHECK(highSunCarry == 0);
    CHECK(highSunBias > 0);     // the high sun at the finest cascade is where the bias alone leaves the most
    CHECK(biasOnly > 0);        // the F15.1 bias alone still self-shadows a few taps (cascade 0, high sun)
    CHECK(f15Only > taps / 4);  // and the F15 rule alone a third or more of them
}

TEST_CASE("F16.46 CSM receiver plane: a lookup on an exact texel border reads one texel and carries to that texel's own centre") {
    // The kernel reads floor(at * size) by integer coordinates (a sampler's rounding of a coordinate within a fixed-point step of a border is
    // implementation defined) and carries the receiver to the centre of THAT texel.  At every border of the grid, and one ulp either side of it, a tap
    // of a lit plane reads a texel and finds its own plane; pairing the stored depth of the texel across the border with the centre computed from
    // floor() (what a sampler that rounds the other way would give a carry computed from floor()) shadows taps: the control of the rule.
    u32 taps = 0, shadowed = 0, mispaired = 0, f15Shadowed = 0;
    for (const glm::vec3 light : {glm::vec3(0.9f, 0.342f, 0.3f), glm::vec3(0.3f, 0.9f, 0.3f), glm::vec3(-0.6f, 0.45f, 0.66f)})
    for (const u32 cascade : {0u, 2u}) {
        const PlaneFixture f(light, {0, 1, 0}, cascade);
        const float n = float(f.resolution);
        const float biasDepth = (f.c.biasWorld + f.c.texelWorld * f.slope() * 0.25f) / f.c.depthRange;
        for (u32 i = 0; i < 300; ++i) {
            const float a = (planeHash(i * 3 + 1) - 0.5f) * 8.0f, b = (planeHash(i * 3 + 2) - 0.5f) * 8.0f;
            const glm::vec4 clip = f.receiver(a, b);
            const float u = clip.x * 0.5f + 0.5f, v = clip.y * -0.5f + 0.5f;
            for (const bool alongU : {true, false})
            for (const int ulps : {-1, 0, 1}) {
                // a lookup coordinate on the nearest border of the texel grid along one axis (the other one unchanged), moved by `ulps` float steps
                float at[2] = {u, v};
                float& moved = alongU ? at[0] : at[1];
                moved = std::round(moved * n) / n;
                for (int k = 0; k < std::abs(ulps); ++k) moved = std::nextafter(moved, ulps < 0 ? -1.0f : 2.0f);
                const float tu = std::clamp(std::floor(at[0] * n), 0.0f, n - 1), tv = std::clamp(std::floor(at[1] * n), 0.0f, n - 1);
                const float cu = (tu + 0.5f) / n, cv = (tv + 0.5f) / n;
                const float stored = f.storedAt(u32(tu), u32(tv));
                ++taps;
                shadowed += shadowPlaneTapVisible(clip.z, f.dzdu(), f.dzdv(), cu - u, cv - v, stored, biasDepth) ? 0u : 1u;
                f15Shadowed += shadowDepthVisible(clip.z, stored, biasDepth) ? 0u : 1u;
                // the control: the stored depth of the texel across the border (the other side of `at`) with the centre computed from floor()
                const float ou = alongU ? 1.0f : 0.0f, ov = alongU ? 0.0f : 1.0f;
                const float ru = std::clamp(tu + (at[0] * n - tu < 0.5f ? -ou : ou), 0.0f, n - 1), rv = std::clamp(tv + (at[1] * n - tv < 0.5f ? -ov : ov), 0.0f, n - 1);
                const float across = f.storedAt(u32(ru), u32(rv));
                mispaired += shadowPlaneTapVisible(clip.z, f.dzdu(), f.dzdv(), cu - u, cv - v, across, biasDepth) ? 0u : 1u;
            }
        }
    }
    MESSAGE("texel borders, " << taps << " taps: carry to the texel read " << shadowed << " shadowed, F15 rule " << f15Shadowed << ", mispaired texel " << mispaired);
    CHECK(shadowed == 0);
    CHECK(f15Shadowed > 0);    // the F15 rule alone self-shadows some of them
    CHECK(mispaired > 0);      // and the stored depth of the neighbouring texel is what a mismatched read would meet
}

TEST_CASE("F16.46 CSM tap rule: the scene-level rule flags select the carry, key the history, and the host forms the key after the caster scan") {
    // Truth table of the one definition both the kernel and the host use.
    CHECK(shadowPlaneCarryActive(0u));
    CHECK(shadowPlaneCarryActive(SHADOW_FLAG_CSM | SHADOW_FLAG_HISTORY_VALID | SHADOW_FLAG_LIGHT_VALID | SHADOW_FLAG_CONTACT | SHADOW_FLAG_TRANSMITTANCE_IGNORED));
    CHECK_FALSE(shadowPlaneCarryActive(SHADOW_FLAG_TRANSMITTANCE_MAP));
    CHECK_FALSE(shadowPlaneCarryActive(SHADOW_FLAG_RECEIVER_PLANE_BIAS));
    CHECK_FALSE(shadowPlaneCarryActive(SHADOW_FLAG_PLANE_IGNORED));
    // Each flag of the rule changes the history key, and no other flag does: a scope flip (one feature caster appearing or disappearing) restarts the history.
    const u32 base = SHADOW_FLAG_CSM | SHADOW_FLAG_LIGHT_VALID;
    for (const u32 flag : {SHADOW_FLAG_TRANSMITTANCE_MAP, SHADOW_FLAG_RECEIVER_PLANE_BIAS, SHADOW_FLAG_PLANE_IGNORED})
        CHECK(shadowTapRuleKey(base) != shadowTapRuleKey(base | flag));
    for (const u32 flag : {SHADOW_FLAG_HISTORY_VALID, SHADOW_FLAG_CONTACT, SHADOW_FLAG_TRANSMITTANCE_IGNORED, SHADOW_FLAG_RECEIVER_OWN_IGNORED})
        CHECK(shadowTapRuleKey(base) == shadowTapRuleKey(base | flag));
    // The history that a key change feeds: a different scene revision is rejected by the matcher (the host bumps it with the key).
    auto p = historyParams(); const auto s = historySurface(); auto h = historyOf(p, s);
    REQUIRE(shadowHistoryMatches(p, s, h));
    ++p.sceneRevision;
    CHECK_FALSE(shadowHistoryMatches(p, s, h));
    // The wiring, pinned in the sources: the kernel takes the carry from the shared rule; the host keys its signal on the rule and forms the signal after
    // the caster scan that sets hasFeatureCasters / hasTransmissive for the frame and before the history is asked (a key formed before the scan sees the
    // previous frame's rule, and the flip frame blends the two).
    const auto text = [](const char* relative) {
        std::ifstream in(std::filesystem::path(PHOSPHOR_SOURCE_DIR) / relative, std::ios::binary);
        return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    };
    const std::string kernel = text("shaders/shadows.metal"), host = text("src/platform/metal/shadow_passes.cpp");
    REQUIRE_FALSE(kernel.empty());
    REQUIRE_FALSE(host.empty());
    CHECK(kernel.find("const bool planar=shadowPlaneCarryActive(p.flags);") != std::string::npos);
    CHECK(host.find("struct Signal {u64 scene,casters,materials,light,geometry;u32 tapRule;") != std::string::npos);
    CHECK(host.find("shadowTapRuleKey(tapRuleFlags)") != std::string::npos);
    const std::string scanCall = "        fullCasterBounds(store,f);\n";
    const auto ordered = [&](const std::string& source) {
        const size_t scan = source.find(scanCall), key = source.find("const Signal signal{"), begin = source.find("history.begin(f.view");
        return scan != std::string::npos && key != std::string::npos && begin != std::string::npos && scan < key && key < begin;
    };
    CHECK(ordered(host));
    std::string late = host;   // the control: the scan after the history query (the order before this fix)
    late.erase(late.find(scanCall), scanCall.size());
    late.insert(late.find("history.begin(f.view"), scanCall);
    CHECK_FALSE(ordered(late));
}
