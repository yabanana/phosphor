#include "platform/metal/atmosphere_passes.h"
#include "platform/metal/lighting_dispatch.h"
#include "platform/metal/scene_renderer.h"
#include "platform/metal/direct_lighting_passes.h"
#include "platform/metal/acceleration_structures.h"
#include "platform/metal/gi_passes.h"
#include "platform/metal/metal_graph_executor.h"
#include "platform/metal/volume_diagnostics.h"
#include "platform/metal/fog_export.h" // F16 ticket 17: --export-fog
#include "renderer/atmosphere.h"
#include "renderer/fog_settings.h"
#include "renderer/fog_export_files.h" // F16 ticket 17: fogExportFrame
#include "renderer/cloud_settings.h"
#include "renderer/atmosphere_bindings.h"
#include "renderer/lighting_buffers.h"
#include "rendergraph/pass_context.h"
#include "core/log.h"
#include <glm/gtc/type_ptr.hpp>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>

namespace phosphor {
namespace {
MTL::Buffer* volumeBuffer(MetalContext& c,u64 bytes,const char* label,bool shared=false) {
    auto* result=c.memory().newBuffer(std::max<u64>(bytes,16),shared?MTL::ResourceStorageModeShared:MTL::ResourceStorageModePrivate,
                                       MemoryCategory::RenderTargets,label);
    if(!result)throw std::runtime_error("F14 volume buffer allocation failed");return result;
}
MTL::Texture* lutTexture(MetalContext& c,u32 w,u32 h,const char* label) {
    auto* descriptor=MTL::TextureDescriptor::texture2DDescriptor(MTL::PixelFormatRGBA32Float,w,h,false);
    descriptor->setStorageMode(MTL::StorageModePrivate);descriptor->setUsage(MTL::TextureUsageShaderRead|MTL::TextureUsageShaderWrite);
    auto* result=c.memory().newTexture(descriptor,MemoryCategory::RenderTargets,label);
    if(!result)throw std::runtime_error("F14 LUT allocation failed");return result;
}
void copy3(float* target,glm::dvec3 value){target[0]=float(value.x);target[1]=float(value.y);target[2]=float(value.z);}
void dispatch3D(MTL4::ComputeCommandEncoder* encoder,PipelineCache& pipelines,pipe::PipelineHandle handle,MTL4::ArgumentTable* table,
                u32 x,u32 y,u32 z) {
    auto* state=pipelines.compute(handle);if(!state||!x||!y||!z)throw std::logic_error("F14 dispatch missing ready pipeline or work");
    encoder->setComputePipelineState(state);encoder->setArgumentTable(table);
    encoder->dispatchThreads(MTL::Size::Make(x,y,z),MTL::Size::Make(std::min(x,4u),std::min(y,4u),std::min(z,4u)));
}
}
struct AtmospherePasses::Impl {
    enum Pass { Clear,Transmittance,Multiscattering,Sky,AtmosphereApply,FogInject,FogTemporal,FogIntegrate,FogApply,
                CloudMarch,CloudTemporal,CloudApply,Count };
    MetalContext& c;PipelineCache& pipelines;SceneRenderer& scene;
    DirectLightingPasses* direct;AccelerationStructures* rt;GiPasses* gi;ShadowPasses& shadows;
    LaunchOptions options;
    const AtmosphereSettings atmosphere;
    FogSettings fog;CloudSettings clouds;
    DayNightSettings clockSettings;DayNightClock clock;
    DayNightState celestial;bool lightingPrepared=false;u64 lightingCalls=0;
    std::array<pipe::PipelineHandle,Count> handles{};pipe::PipelineHandle fogRtHandle=pipe::INVALID_PIPELINE;
    std::unique_ptr<RtConsumer> fogConsumer;
    std::unique_ptr<VolumeDiagnostics> diagnostics;
    std::unique_ptr<FogExport> fogExport; // F16 ticket 17: --export-fog DIR (null without the option)
    MTL::Texture *transmittance=nullptr,*multiscattering=nullptr;
    HistoryRegistry fogHistory,cloudHistory;
    // The revision that a look-up table holds; 0 when it was never filled. The settings are fixed, so transmittance
    // and multiscattering, which are filled together, change with the pipelines alone.
    u32 physicsFilled=0;
    struct SkyInputs {
        CelestialLight light;glm::dvec3 camera{};u32 physicsRevision=0;
        bool operator==(const SkyInputs&)const=default;
    };
    struct View {
        MTL::Texture* sky=nullptr;
        MTL::Buffer* fog=nullptr;
        SkyInputs skyInputs;u32 skyRevision=0,skyFilled=0;
        std::array<float,16> fogPreviousView{};
        double cloudPreviousTime=0;
    };
    std::array<View,HistoryRegistry::MaxViews> views{};
    ViewHistories<MTL::Buffer*> cloudBuffers;
    u64 cloudCapacity=0; // in pixels; it changes with the backing extent alone
    struct Slot {
        MTL::Buffer *counter=nullptr,*fogFresh=nullptr,*fogFiltered=nullptr,*fogIntegrated=nullptr;
        std::array<MTL4::ArgumentTable*,Count> tables{};
        u64 recordedIndex=0;bool recorded=false;
    };
    std::array<Slot,METAL_FRAMES_IN_FLIGHT> slots{};
    ShadowPasses::Frame frame;
    GPUAtmosphereParams atmosphereParams{};GPUFogParams fogParams{};GPUCloudParams cloudParams{};
    MTL::GPUAddress atmosphereAddress=0,fogAddress=0,cloudAddress=0;
    // What the passes depend on besides the options and the extent of the frame.
    struct GraphInputs {
        bool fillPhysics=false,fillSky=false,fogUsesRt=false,diagnosticSelected=false;
        bool foreignFog=false,foreignClouds=false; // the diagnostic overwrites the history that the frame reads
        bool operator==(const GraphInputs&)const=default;
    } graphInputs;
    u64 fogCells=0,graphVersion=1;
    struct VolumeSignal {
        u64 scene=0,geometry=0,material=0,clock=0,environment=0;
        u32 localLight=0,pipeline=0,nearBits=0,farBits=0;
        bool rayVisibility=false;
        bool operator==(const VolumeSignal&)const=default;
    };
    VolumeSignal previousSignal{~u64(0),0,0,0,0,0,0,0,0,false};u64 volumeEpoch=1;
    // Cloud history domain: discontinuities only. Continuous sun/moon motion,
    // wind time and scene instance motion are handled by the temporal pass
    // (wind advection, opaque-depth and position rejection, neighbourhood
    // clamp); keying them would reset the history every frame of a running
    // clock and leave the advected reconstruction unused.
    struct CloudSignal {
        u64 scene=0,clock=0;u32 pipeline=0;
        bool operator==(const CloudSignal&)const=default;
    };
    CloudSignal previousCloudSignal{~u64(0),0,0};u64 cloudEpoch=1;
    // The settings behind the environment radiance are fixed at construction.
    struct EnvironmentInputs {
        CelestialLight light;u32 pipeline=0;
        bool operator==(const EnvironmentInputs&)const=default;
    };
    GiEnvironment environmentValue;std::optional<EnvironmentInputs> environmentInputs;u64 environmentEpoch=0;
    rg::TextureRef transRef{},multiRef{},skyRef{},sourceRef{},depthRef{},atmosphereOutput{},fogOutput{},cloudRaw{},cloudGuide{},cloudFiltered{},cloudOutput{},outputRef{};
    rg::TextureRef fogInput{},cloudTransmittance{};
    rg::BufferRef counterRef{},fogFreshRef{},fogFilteredRef{},fogIntegratedRef{},fogHistoryRef{};
    rg::BufferRef cloudPreviousRef{},cloudNextRef{};

    static DayNightSettings celestialSettings(const LaunchOptions& o) {
        DayNightSettings settings;settings.dayLengthSeconds=o.atmoDayLength;settings.startDayFraction=double(o.atmoStartHour)/24;return settings;
    }
    static AtmosphereSettings atmosphereSettings(const LaunchOptions& o) {
        AtmosphereSettings settings;
        if(o.forceApple9){
            settings.skyWidth=128;
            settings.skyHeight=72;
            settings.marchSteps=48;
            settings.multiDirections=32;
        }
        // F14.1 extreme parameters (validation controls; defaults unchanged).
        settings.rayleighScattering*=double(o.atmoScatteringScale);
        settings.mieScattering*=double(o.atmoScatteringScale);
        settings.mieAbsorption*=double(o.atmoScatteringScale);
        settings.ozoneAbsorption*=double(o.atmoOzoneScale);
        if(o.atmoMieG>-2)settings.mieG=o.atmoMieG;
        if(o.atmoGroundAlbedo>=0)settings.groundAlbedo=glm::dvec3(o.atmoGroundAlbedo);
        validateAtmosphere(settings);
        return settings;
    }
    Impl(MetalContext& context,PipelineCache& p,SceneRenderer& s,DirectLightingPasses* d,AccelerationStructures* a,
         GiPasses* g,ShadowPasses& sh,const LaunchOptions& o)
        :c(context),pipelines(p),scene(s),direct(d),rt(a),gi(g),shadows(sh),options(o),
         atmosphere(atmosphereSettings(o)),clockSettings(celestialSettings(o)),clock(clockSettings) {
        if(o.fog&&!d)throw std::invalid_argument("The fog needs the direct lighting for its local lights");
        if(o.cloudFullRate&&!o.clouds)throw std::invalid_argument("Cloud full-rate reference requires clouds enabled");
        if(o.forceApple9){fog.gridX=32;fog.gridY=18;}
        // F14.2 validation controls (unset keeps the product fog).
        if(o.fogDensity>0){fog.densityAtBase=o.fogDensity;fog.maxDensity=std::max(fog.maxDensity,double(o.fogDensity));}
        if(o.fogHeightFalloff>=0)fog.heightFalloff=o.fogHeightFalloff;if(o.fogFar>0)fog.farDistance=o.fogFar;
        if(o.fogLocalSamples)fog.maxLocalLights=o.fogLocalSamples;
        if(o.fogGrid[0]){fog.gridX=o.fogGrid[0];fog.gridY=o.fogGrid[1];fog.gridZ=o.fogGrid[2];}
        if(o.cloudMarchSteps)clouds.marchSteps=o.cloudMarchSteps; // F14.3 validation control
        validateFog(fog);validateClouds(clouds);
        const char* names[]={"volume_clear_counters","atmosphere_transmittance","atmosphere_multiscattering","atmosphere_sky_view","atmosphere_apply",
                             "fog_inject","fog_temporal","fog_integrate","fog_apply","clouds_march","clouds_temporal","clouds_apply"};
        for(u32 i=0;i<Count;++i)handles[i]=p.request(lighting::kernel(names[i]));
        if(o.fog&&a){fogRtHandle=p.request(lighting::kernel("fog_inject_rt",true,true));fogConsumer=std::make_unique<RtConsumer>(c,p,*a);}
        if(!o.volumeOracle.empty()||o.debugVolumeCorrupt){
            if(!o.debugLighting)throw std::invalid_argument("Volume oracle requires --debug-lighting N");
            if(o.fogHomogeneous&&(!o.fog||o.volumeOracle.empty()))throw std::invalid_argument("Homogeneous fog requires fog and a volume oracle directory");
            if(o.debugVolumeCorrupt==VOLUME_CORRUPT_HISTORY&&!o.fog&&(!o.clouds||o.cloudFullRate))throw std::invalid_argument("Foreign-history control needs fog or low-rate clouds");
            const bool fixture=o.fogHomogeneous||o.fogFixtureFalloff>0;
            diagnostics=std::make_unique<VolumeDiagnostics>(c,p,VolumeDiagnostics::Config{o.volumeOracle,o.debugLighting,fixture,o.debugVolumeCorrupt,o.fogFixtureFalloff>0?o.fogFixtureFalloff:0.0f});
        }
        try {
            transmittance=lutTexture(c,atmosphere.transmittanceWidth,atmosphere.transmittanceHeight,"Atmosphere transmittance SI LUT");
            multiscattering=lutTexture(c,atmosphere.multiWidth,atmosphere.multiHeight,"Atmosphere isotropic multiple-scattering SI LUT");
            for(auto& v:views)v.sky=lutTexture(c,atmosphere.skyWidth,atmosphere.skyHeight,"Sky view linear radiance per view");
            for(auto& slot:slots){for(auto*& table:slot.tables)table=lighting::table(c);slot.counter=volumeBuffer(c,sizeof(GPUVolumeCounters),"F14 volume diagnostics",true);}
            if(o.fog){
                fogCells=u64(fog.gridX)*fog.gridY*fog.gridZ;
                for(auto& slot:slots){
                    slot.fogFresh=volumeBuffer(c,fogCells*sizeof(GPUFogCell),"Current froxel source");
                    slot.fogFiltered=volumeBuffer(c,fogCells*sizeof(GPUFogCell),"Filtered froxel source");
                    slot.fogIntegrated=volumeBuffer(c,fogCells*sizeof(GPUFogIntegrated),
                                                    "Integrated front-to-back froxels");
                }
                for(auto& view:views)
                    view.fog=volumeBuffer(c,fogCells*sizeof(GPUFogCell),"Persistent froxel history per view");
            }
            if(o.fog&&!o.exportFog.empty()) // F16 ticket 17
                fogExport=std::make_unique<FogExport>(c,o.exportFog,fogExportFrame(o.warmup,o.frames,
                                                      !o.captureLinear.empty(),o.captureLinearFrame),fogCells);
        }catch(...){releaseOwned();throw;}
    }
    void releaseClouds(){
        cloudBuffers.release([this](MTL::Buffer* b){c.memory().release(b,MemoryCategory::RenderTargets);});
    }
    void releaseOwned(){
        for(auto& slot:slots){
            for(auto* b:{slot.counter,slot.fogFresh,slot.fogFiltered,slot.fogIntegrated})
                c.memory().release(b,MemoryCategory::RenderTargets);
            for(auto* t:slot.tables)if(t)t->release();
        }
        for(auto& view:views){
            c.memory().release(view.sky,MemoryCategory::RenderTargets);
            c.memory().release(view.fog,MemoryCategory::RenderTargets);
        }
        releaseClouds();
        c.memory().release(transmittance,MemoryCategory::RenderTargets);c.memory().release(multiscattering,MemoryCategory::RenderTargets);
    }
    ~Impl(){c.waitIdle();releaseOwned();}
    glm::dvec3 groundReference()const{return atmosphere.planetCenter+glm::dvec3(0,atmosphere.bottomRadius+2,0);}
    void updateEnvironment() {
        // Camera and frame age are not part of the world radiance domain.
        const EnvironmentInputs inputs{celestialLight(celestial),pipelines.generation()};
        if(environmentInputs==inputs)return;
        environmentInputs=inputs;++environmentEpoch;
        // Fixed, bounded hemispherical quadrature at ground, independent of the
        // currently rendered camera. This is an explicit isotropic GI adapter.
        glm::dvec3 L(0);const glm::dvec3 point=groundReference();
        const std::array<glm::dvec3,5> rays={glm::dvec3(0,1,0),glm::dvec3(1,0.25,0),glm::dvec3(-1,0.25,0),glm::dvec3(0,0.25,1),glm::dvec3(0,0.25,-1)};
        for(auto ray:rays){ray=glm::normalize(ray);L+=atmosphereSingleScattering(atmosphere,point,ray,celestial.sunDirection,celestial.sunIrradiance,24).radiance;
            L+=atmosphereSingleScattering(atmosphere,point,ray,celestial.moonDirection,celestial.moonIrradiance,24).radiance;}
        L=L/5.0+glm::dvec3(clockSettings.starIntensity);
        for(u32 i=0;i<3;++i)environmentValue.skyRadiance[i]=float(L[i]);
        environmentValue.sunAngularRadius=float(clockSettings.sunAngularRadius);environmentValue.externalRevision=environmentEpoch;
    }
    std::array<GPULight,2> lighting(double seconds,glm::dvec3 camera) {
        if(!std::isfinite(camera.x)||!std::isfinite(camera.y)||!std::isfinite(camera.z))throw std::invalid_argument("F14 camera position is not finite");
        const bool jump=options.timeJumpEveryN&&lightingCalls&&lightingCalls%options.timeJumpEveryN==0;
        ++lightingCalls;celestial=clock.sample(seconds,jump);lightingPrepared=true;updateEnvironment();
        environmentValue.continuousCelestialUpdate=!celestial.reset;
        return atmosphereDirectionalLights(atmosphere,celestial,groundReference());
    }
    void prepare(const ShadowPasses::Frame& f,u64 geometry,u64 material) {
        if(!lightingPrepared)throw std::logic_error("F14 prepareLighting must precede scene/volume preparation");
        if(f.slot>=slots.size()||f.view>=views.size()||!f.width||!f.height||f.index==std::numeric_limits<u64>::max())throw std::invalid_argument("Invalid F14 frame/view or completion timeline");
        auto& slot=slots[f.slot];if(slot.recorded&&c.frameEvent()->signaledValue()<=slot.recordedIndex)throw std::logic_error("F14 frame slot still GPU-owned");
        frame=f;
        lightingPrepared=false;
        const GraphInputs lastInputs=std::exchange(graphInputs,{});
        auto& view=views[f.view];
        const u32 pipelineGeneration=pipelines.generation(),physicsRevision=pipelineGeneration+1;
        const glm::dvec3 camera(glm::make_vec3(f.constants.cameraPosition));
        if(const SkyInputs inputs{celestialLight(celestial),camera,physicsRevision};view.skyInputs!=inputs){
            view.skyInputs=inputs;
            ++view.skyRevision;
        }
        graphInputs.fillPhysics=physicsFilled!=physicsRevision;
        graphInputs.fillSky=view.skyFilled!=view.skyRevision;
        const glm::mat4 inverse=glm::inverse(glm::make_mat4(f.constants.viewProjection));
        atmosphereParams=makeAtmosphereParams(atmosphere,clockSettings,celestial,camera,glm::value_ptr(inverse),
                                              f.constants.viewProjection,f.width,f.height,u32(f.index),f.view);
        atmosphereParams.parameterRevision=physicsRevision;
        atmosphereParams.skyRevision=view.skyRevision;
        GPUAtmosphereParams expected=atmosphereParams; // what the diagnostic computes its references from
        graphInputs.diagnosticSelected=diagnostics&&(f.index+1)%options.debugLighting==0;
        bool diagnosticArmed=false;
        const u32 fault=graphInputs.diagnosticSelected?diagnostics->corruption():0u;
        if(fault==VOLUME_CORRUPT_UNITS){
            atmosphereParams.corruption=fault;
            graphInputs.fillPhysics=true;
            graphInputs.fillSky=true;
            diagnosticArmed=true;
        }
        if(fault==VOLUME_CORRUPT_LIGHT){
            for(auto& value:atmosphereParams.sunIrradiance)value*=8;
            diagnosticArmed=true;
        }
        if(fault==VOLUME_CORRUPT_MOON&&atmosphereParams.moonPhase>2e-6f){
            // Change the disk's phase divisor while preserving the irradiance used by the sky LUT.
            atmosphereParams.moonPhase*=0.5f;
            diagnosticArmed=true;
        }
        if(fault==VOLUME_CORRUPT_OMIT_LUT&&view.skyFilled!=0){
            for(auto& value:atmosphereParams.rayleighScattering)value*=1.5f;
            ++atmosphereParams.parameterRevision;
            ++atmosphereParams.skyRevision;
            expected=atmosphereParams;
            graphInputs.fillPhysics=false;
            graphInputs.fillSky=false;
            diagnosticArmed=true;
        }
        atmosphereAddress=lighting::upload(c,atmosphereParams);
        if(options.fog){
            graphInputs.fogUsesRt=rt&&rt->active();
            const u32 localRevision=direct->lightRevision();
            const float fogNear=float(fog.nearDistance);
            float fogFar=float(fog.farDistance);
            if(!graphInputs.fogUsesRt){
                const float coverage=shadows.readResources().parameters.cascades[3].splitFar;
                if(!(coverage>fogNear))
                    throw std::logic_error("CSM fog requires a prepared positive shadow receiver extent");
                fogFar=std::min(fogFar,std::min(coverage,120.0f));
            }
            const VolumeSignal signal{f.scene,geometry,material,celestial.epoch,environmentEpoch,localRevision,
                                      pipelineGeneration,std::bit_cast<u32>(fogNear),std::bit_cast<u32>(fogFar),
                                      graphInputs.fogUsesRt};
            if(previousSignal!=signal){
                previousSignal=signal;
                ++volumeEpoch;
            }
            // Negative control: a stale froxel history ignores epoch changes and resets.
            const bool staleFog=diagnostics&&diagnostics->corruption()==VOLUME_CORRUPT_STALE_FOG;
            const auto fogDecision=fogHistory.begin(f.view,{fog.gridX,fog.gridY,f.width,f.height},
                                                    staleFog?1:volumeEpoch,!staleFog&&(f.cut||f.reset));
            fogParams={};std::memcpy(fogParams.inverseViewProjection,glm::value_ptr(inverse),64);std::memcpy(fogParams.view,f.constants.view,64);
            std::memcpy(fogParams.previousViewProjection,fogHistory.get(f.view).previousViewProjection.data(),64);
            std::memcpy(fogParams.previousView,view.fogPreviousView.data(),64);
            fogParams.materialExtensions=scene.materialExtensionsAddress();fogParams.vertexColors=scene.vertexColorsAddress();fogParams.gridX=fog.gridX;fogParams.gridY=fog.gridY;fogParams.gridZ=fog.gridZ;fogParams.maxLocalLights=fog.maxLocalLights;
            fogParams.outputWidth=f.width;fogParams.outputHeight=f.height;fogParams.frameIndex=u32(f.index);fogParams.viewID=f.view;
            fogParams.nearDistance=fogNear;fogParams.farDistance=fogFar;
            fogParams.densityAtBase=float(fog.densityAtBase);fogParams.heightBase=float(fog.heightBase);fogParams.heightFalloff=float(fog.heightFalloff);fogParams.maxDensity=float(fog.maxDensity);
            copy3(fogParams.albedo,fog.albedo);fogParams.anisotropy=float(fog.anisotropy);fogParams.historyWeight=float(fog.historyWeight);fogParams.positionThreshold=float(fog.positionThreshold);
            fogParams.maxHistoryAge=fog.maxHistoryAge;fogParams.depthRelativeThreshold=float(fog.depthRelativeThreshold);fogParams.maxTraceDistance=1e6f;
            copy3(fogParams.cameraPosition,camera);
            fogParams.timeSeconds=float(celestial.seconds);
            copy3(fogParams.sunDirection,celestial.sunDirection);copy3(fogParams.sunIrradiance,celestial.sunIrradiance);
            copy3(fogParams.moonDirection,celestial.moonDirection);copy3(fogParams.moonIrradiance,celestial.moonIrradiance);
            fogParams.slotCount=scene.buffers().slotCapacity();
            fogParams.lightCount=direct->lightCount();
            fogParams.lightRevision=localRevision;
            fogParams.generation=u32(fogDecision.generation);fogParams.previousViewID=f.view;
            fogParams.flags=(!fogDecision.reset?VOLUME_HISTORY_VALID:0u)|
                            (graphInputs.fogUsesRt?VOLUME_SHADOW_RT:fogReadsCascades()?VOLUME_SHADOW_CSM:0u)|
                            (gi?VOLUME_ENABLE_GI:0u)|(fogParams.lightCount?VOLUME_ENABLE_LOCAL_LIGHTS:0u);
            if(!options.fogHistory)fogParams.flags&=~VOLUME_HISTORY_VALID; // full-rate control without froxel history
            if(diagnostics&&diagnostics->homogeneousFog()){fogParams.heightFalloff=options.fogFixtureFalloff>0?options.fogFixtureFalloff:0.0f;fogParams.heightBase=0;fogParams.densityAtBase=0.01f;fogParams.flags&=~VOLUME_HISTORY_VALID;}
            if(fault==VOLUME_CORRUPT_HISTORY&&(fogParams.flags&VOLUME_HISTORY_VALID)){
                fogParams.corruption=fault;
                graphInputs.foreignFog=true;
                diagnosticArmed=true;
            }
            fogAddress=lighting::upload(c,fogParams);
            if(fogExport&&fogExport->prepare(f.slot,f.index,fogParams))++graphVersion; // F16 ticket 17: the snapshot pass of --export-fog
            if(graphInputs.fogUsesRt)fogConsumer->prepare(f.slot,fogRtHandle);
        }
        if(options.clouds){
            const u32 divisor=options.cloudFullRate?1u:options.forceApple9?4u:2u;
            const u32 cloudWidth=(f.width+divisor-1)/divisor,cloudHeight=(f.height+divisor-1)/divisor;
            if(!options.cloudFullRate){
                const u64 pixels=u64((f.backingWidth+divisor-1)/divisor)*((f.backingHeight+divisor-1)/divisor);
                if(pixels>cloudCapacity){
                    releaseClouds();
                    cloudCapacity=pixels;
                }
                cloudBuffers.prepare(cloudHistory,f.view,[this]{
                    return volumeBuffer(c,cloudCapacity*sizeof(GPUCloudHistory),"Cloud history per view");
                });
            }
            const CloudSignal cloudSignal{f.scene,celestial.epoch,pipelineGeneration};
            if(previousCloudSignal!=cloudSignal){previousCloudSignal=cloudSignal;++cloudEpoch;}
            // F14.3: cloud history follows declared cuts only. The 4 m / 25 degree
            // camera-cut heuristic would drop it in every frame of a flight
            // above 240 m/s; the per-pixel screen-bounds, 100 m world-position,
            // depth and neighbourhood tests already reject what moved.
            const auto decision=cloudHistory.begin(f.view,{cloudWidth,cloudHeight,f.width,f.height},cloudEpoch,
                                                   f.explicitCut||f.reset);
            cloudParams={};std::memcpy(cloudParams.inverseViewProjection,glm::value_ptr(inverse),64);std::memcpy(cloudParams.previousViewProjection,cloudHistory.get(f.view).previousViewProjection.data(),64);
            copy3(cloudParams.cameraPosition,camera);
            copy3(cloudParams.wind,clouds.wind);
            cloudParams.timeSeconds=float(celestial.seconds);
            cloudParams.previousTimeSeconds=float(view.cloudPreviousTime);
            cloudParams.baseHeight=float(clouds.baseHeight);cloudParams.topHeight=float(clouds.topHeight);cloudParams.coverage=float(clouds.coverage);cloudParams.densityScale=float(clouds.densityScale);
            cloudParams.noiseScale=float(clouds.noiseScale);cloudParams.erosionScale=float(clouds.erosionScale);cloudParams.extinction=float(clouds.extinction);cloudParams.albedo=float(clouds.albedo);
            cloudParams.anisotropy=float(clouds.anisotropy);cloudParams.maxDistance=float(clouds.maxDistance);cloudParams.terminationTransmittance=float(clouds.terminationTransmittance);
            cloudParams.historyWeight=float(clouds.historyWeight);
            cloudParams.depthRelativeThreshold=float(clouds.depthRelativeThreshold);cloudParams.positionThreshold=float(clouds.positionThreshold);cloudParams.lightStepDistance=float(clouds.lightStepDistance);
            cloudParams.width=cloudWidth;cloudParams.height=cloudHeight;cloudParams.outputWidth=f.width;cloudParams.outputHeight=f.height;
            cloudParams.marchSteps=clouds.marchSteps;cloudParams.lightSteps=clouds.lightSteps;cloudParams.seed=clouds.seed;cloudParams.generation=u32(decision.generation);
            cloudParams.frameIndex=u32(f.index);
            cloudParams.flags=!decision.reset?VOLUME_HISTORY_VALID:0u;
            if(options.atmosphere)cloudParams.flags|=CLOUD_SCENE_HAS_ATMOSPHERE;
            if(options.captureLinearSignal==11)cloudParams.flags|=CLOUD_EXPORT_TRANSMITTANCE;
            if(diagnostics&&diagnostics->corruption()==VOLUME_CORRUPT_CLOUD_EDGE)cloudParams.corruption=diagnostics->corruption();
            if(fault==VOLUME_CORRUPT_HISTORY&&(cloudParams.flags&VOLUME_HISTORY_VALID)){
                cloudParams.corruption=fault;
                graphInputs.foreignClouds=true;
                diagnosticArmed=true;
            }
            cloudAddress=lighting::upload(c,cloudParams);
        }
        if(diagnostics){
            diagnostics->prepare(f.slot,f.index,f.view,expected,atmosphereParams,fogParams,diagnosticArmed);
            diagnostics->temporalState(celestial,options.atmoFreezeClock,(fogParams.flags&VOLUME_HISTORY_VALID)!=0,
                                       (cloudParams.flags&VOLUME_HISTORY_VALID)!=0);
        }
        if(graphInputs!=lastInputs)++graphVersion;
        if(f.index==0)LOG_INFO("F14 SI: atmosphere=%u fog=%u range=%.1fm shadow=%s locals=%u GI=%u clouds=%u full-reference=%u physical-HDR=RGBA32Float",
                              unsigned(options.atmosphere),unsigned(options.fog),double(fogParams.farDistance),
                              graphInputs.fogUsesRt?"RT-own-IFT":"CSM-bounded120m",
                              fogParams.lightCount,unsigned(gi!=nullptr),unsigned(options.clouds),unsigned(options.cloudFullRate));
    }
    // The fog samples the sun's cascade maps only when the shadow module records them.
    bool fogReadsCascades()const{
        return !graphInputs.fogUsesRt&&(shadows.readResources().parameters.flags&SHADOW_FLAG_CSM);
    }
    void texture(MTL4::ArgumentTable* table,rg::PassContext& ctx,rg::TextureRef ref,u32 index) {
        if(!ref.valid())throw std::logic_error("F14 texture dependency is missing");
        table->setTexture(static_cast<MTL::Texture*>(ctx.texture(ref))->gpuResourceID(),index);
    }
    void atmosphereBindings(MTL4::ArgumentTable* table){table->setAddress(atmosphereAddress,0);table->setAddress(slots[frame.slot].counter->gpuAddress(),15);}
    void physicalSource(rg::PassContext& ctx,rg::TextureRef input)const {
        const auto* texture=static_cast<MTL::Texture*>(ctx.texture(input));
        if(!texture||texture->width()<frame.width||texture->height()<frame.height||
           (texture->pixelFormat()!=MTL::PixelFormatRGBA16Float&&texture->pixelFormat()!=MTL::PixelFormatRGBA32Float))
            throw std::invalid_argument("F14 input must be matching linear floating HDR before exposure/upscale/UI");
    }
    void fogBindings(MTL4::ArgumentTable* table,rg::PassContext& ctx) {
        auto& slot=slots[frame.slot];table->setAddress(fogAddress,0);table->setAddress(slot.counter->gpuAddress(),15);table->setAddress(atmosphereAddress,14);
        if(gi){
            const auto g=gi->readResources();
            table->setAddress(g.params,3);
            table->setAddress(g.states->gpuAddress(),4);
            texture(table,ctx,g.irradiance,0);
            texture(table,ctx,g.moments,1);
        }else{
            // Not read without VOLUME_ENABLE_GI; every declared slot is bound.
            table->setAddress(fogAddress,3);
            table->setAddress(fogAddress,4);
            texture(table,ctx,transRef,0);
            texture(table,ctx,transRef,1);
        }
        table->setAddress(direct->lightsBuffer()->gpuAddress(),5);
        table->setAddress(direct->emittersBuffer()->gpuAddress(),7);
        table->setAddress(scene.buffers().materials()->gpuAddress(),8);table->setAddress(scene.textureTableAddress(),9);
        table->setAddress(scene.buffers().instances()->gpuAddress(),10);texture(table,ctx,transRef,12);
        if(graphInputs.fogUsesRt)fogConsumer->bind(table,11,12);
        else {
            const auto s=shadows.readResources();
            table->setAddress(s.params,13);
            for(u32 i=0;i<4;++i)texture(table,ctx,s.maps[i].valid()?s.maps[i]:depthRef,8+i);
        }
    }
    void cloudBindings(MTL4::ArgumentTable* table){table->setAddress(cloudAddress,0);table->setAddress(atmosphereAddress,1);table->setAddress(slots[frame.slot].counter->gpuAddress(),15);}
    void counterAccess(rg::PassBuilder& b){b.read(counterRef,rg::Usage::ShaderRead,rg::StageDispatch);counterRef=b.write(counterRef,rg::Usage::ShaderWrite,rg::StageDispatch);}
    void fogInputAccess(rg::PassBuilder& b) {
        using namespace rg;b.read(transRef,Usage::ShaderRead,StageDispatch);b.read(scene.dataRef(),Usage::ShaderRead,StageDispatch);
        b.read(direct->lightsRef(),Usage::ShaderRead,StageDispatch);
        b.read(direct->emittersRef(),Usage::ShaderRead,StageDispatch);
        if(gi){
            const auto g=gi->readResources();
            b.read(g.stateRef,Usage::ShaderRead,StageDispatch);
            b.read(g.irradiance,Usage::ShaderRead,StageDispatch);
            b.read(g.moments,Usage::ShaderRead,StageDispatch);
        }
        if(graphInputs.fogUsesRt)rt->declareTraceReads(b);
        else if(fogReadsCascades())for(auto r:shadows.readResources().maps)b.read(r,Usage::ShaderRead,StageDispatch);
        else b.read(depthRef,Usage::ShaderRead,StageDispatch);
    }
    rg::TextureRef add(rg::RenderGraph& graph,rg::TextureRef hdr,rg::TextureRef depth) {
        using namespace rg;
        sourceRef=hdr;
        depthRef=depth;
        if(!hdr.valid()||!depth.valid())throw std::invalid_argument("F14 physical composition requires linear HDR and current scene depth");
        if(options.fog&&(!direct->lightsRef().valid()||!direct->emittersRef().valid()))
            throw std::logic_error("F14 fog local-light graph producer must be declared first");
        if(options.fog&&gi){const auto r=gi->readResources();if(!r.stateRef.valid()||!r.irradiance.valid()||!r.moments.valid())throw std::logic_error("F14 fog DDGI graph producer must be declared first");}
        counterRef=graph.importBuffer("F14 per-slot diagnostics",{sizeof(GPUVolumeCounters)},ImportPerFrame|ImportOutput);
        transRef=graph.importTexture("Persistent atmosphere transmittance",{Format::RGBA32Float,atmosphere.transmittanceWidth,atmosphere.transmittanceHeight},ImportContentsDefined|ImportOutput);
        multiRef=graph.importTexture("Persistent atmosphere multiscattering",{Format::RGBA32Float,atmosphere.multiWidth,atmosphere.multiHeight},ImportContentsDefined|ImportOutput);
        skyRef=graph.importTexture("Persistent sky view per camera",{Format::RGBA32Float,atmosphere.skyWidth,atmosphere.skyHeight},ImportContentsDefined|ImportOutput);
        if(diagnostics)diagnostics->beginGraph(graph);
        graph.addPass("F14 diagnostics clear",PassType::Compute,[&](PassBuilder& b){counterRef=b.write(counterRef,Usage::ShaderWrite,StageDispatch);},[this](PassContext& ctx){auto& s=slots[frame.slot];auto* t=s.tables[Clear];t->setAddress(s.counter->gpuAddress(),15);lighting::dispatch(static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder()),pipelines,handles[Clear],t,8);s.recorded=true;s.recordedIndex=frame.index;});
        if(graphInputs.fillPhysics){
            graph.addPass("Physical atmosphere transmittance LUT",PassType::Compute,[&](PassBuilder& b){
                transRef=b.write(transRef,Usage::ShaderWrite,StageDispatch);
                counterAccess(b);
                b.setProfileShaders("atmosphere_transmittance");
            },[this](PassContext& ctx){
                auto* t=slots[frame.slot].tables[Transmittance];
                atmosphereBindings(t);
                texture(t,ctx,transRef,5);
                lighting::dispatch(static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder()),pipelines,
                                   handles[Transmittance],t,atmosphere.transmittanceWidth,
                                   atmosphere.transmittanceHeight);
            });
            if(diagnostics)diagnostics->stamp(graph,transRef,VOLUME_NUMERIC_TRANS);
            graph.addPass("Physical atmosphere multiscattering LUT",PassType::Compute,[&](PassBuilder& b){
                b.read(transRef,Usage::ShaderRead,StageDispatch);
                multiRef=b.write(multiRef,Usage::ShaderWrite,StageDispatch);
                counterAccess(b);
                b.setProfileShaders("atmosphere_multiscattering");
            },[this](PassContext& ctx){
                auto* t=slots[frame.slot].tables[Multiscattering];
                atmosphereBindings(t);
                texture(t,ctx,transRef,0);
                texture(t,ctx,multiRef,5);
                lighting::dispatch(static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder()),pipelines,
                                   handles[Multiscattering],t,atmosphere.multiWidth,atmosphere.multiHeight);
                physicsFilled=atmosphereParams.parameterRevision;
            });
            if(diagnostics)diagnostics->stamp(graph,multiRef,VOLUME_NUMERIC_MULTI);
        }
        if(graphInputs.fillSky){
            graph.addPass("Physical sky-view LUT",PassType::Compute,[&](PassBuilder& b){
                b.read(transRef,Usage::ShaderRead,StageDispatch);
                b.read(multiRef,Usage::ShaderRead,StageDispatch);
                skyRef=b.write(skyRef,Usage::ShaderWrite,StageDispatch);
                counterAccess(b);
                b.setProfileShaders("atmosphere_sky_view");
            },[this](PassContext& ctx){
                auto* t=slots[frame.slot].tables[Sky];
                atmosphereBindings(t);
                texture(t,ctx,transRef,0);
                texture(t,ctx,multiRef,1);
                texture(t,ctx,skyRef,5);
                lighting::dispatch(static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder()),pipelines,handles[Sky],t,
                                   atmosphere.skyWidth,atmosphere.skyHeight);
                views[frame.view].skyFilled=atmosphereParams.skyRevision;
            });
            if(diagnostics)diagnostics->stamp(graph,skyRef,VOLUME_NUMERIC_SKY);
        }
        outputRef=sourceRef;
        if(options.atmosphere){const TextureRef input=outputRef;graph.addPass("Physical sky and aerial perspective",PassType::Compute,[&,input](PassBuilder& b){for(auto r:{input,depthRef,transRef,multiRef,skyRef})b.read(r,Usage::ShaderRead,StageDispatch);counterAccess(b);atmosphereOutput=b.createTexture("Physical atmosphere RGBA32 HDR",{Format::RGBA32Float,frame.width,frame.height});atmosphereOutput=b.write(atmosphereOutput,Usage::ShaderWrite,StageDispatch);b.setProfileShaders("atmosphere_apply");},[this,input](PassContext& ctx){physicalSource(ctx,input);auto* t=slots[frame.slot].tables[AtmosphereApply];atmosphereBindings(t);texture(t,ctx,transRef,0);texture(t,ctx,multiRef,1);texture(t,ctx,skyRef,2);texture(t,ctx,input,3);texture(t,ctx,depthRef,4);texture(t,ctx,atmosphereOutput,5);lighting::dispatch(static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder()),pipelines,handles[AtmosphereApply],t,frame.width,frame.height);});outputRef=atmosphereOutput;}
        // Clouds are the farther medium in the declared preset; near-ground
        // fog is then composed front-to-back over cloud+scene radiance.
        if(options.clouds)addClouds(graph);
        if(options.fog)addFog(graph);
        if(diagnostics){VolumeDiagnostics::Sources input;input.transmittance=transRef;input.multiple=multiRef;input.sky=skyRef;input.counters=counterRef;
            if(options.fog){input.fogCells=fogFilteredRef;input.fogIntegrated=fogIntegratedRef;input.fogApplyInput=fogInput;input.fogApplyOutput=fogOutput;input.depth=depthRef;}
            diagnostics->collect(graph,input);}
        return outputRef;
    }
    void addClouds(rg::RenderGraph& graph) {
        using namespace rg;
        const char* march=options.cloudFullRate?"Cloud full-rate reference":"Cloud low-rate ray march";
        graph.addPass(march,PassType::Compute,[&](PassBuilder& b){
            for(auto r:{depthRef,transRef,multiRef})b.read(r,Usage::ShaderRead,StageDispatch);
            counterAccess(b);
            cloudRaw=b.createTexture("Cloud raw linear radiance and T",
                                     {Format::RGBA32Float,cloudParams.width,cloudParams.height});
            cloudRaw=b.write(cloudRaw,Usage::ShaderWrite,StageDispatch);
            cloudGuide=b.createTexture("Cloud centroid and opaque metre depths",
                                       {Format::RG32Float,cloudParams.width,cloudParams.height});
            cloudGuide=b.write(cloudGuide,Usage::ShaderWrite,StageDispatch);
            b.setProfileShaders("clouds_march");
        },[this](PassContext& ctx){
            auto* t=slots[frame.slot].tables[CloudMarch];
            cloudBindings(t);
            texture(t,ctx,depthRef,0);
            texture(t,ctx,transRef,1);
            texture(t,ctx,multiRef,2);
            texture(t,ctx,cloudRaw,5);
            texture(t,ctx,cloudGuide,7);
            lighting::dispatch(static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder()),pipelines,handles[CloudMarch],t,
                               cloudParams.width,cloudParams.height);
        });
        TextureRef cloudInput=cloudRaw;
        if(!options.cloudFullRate){
            const rg::BufferDesc history{cloudCapacity*sizeof(GPUCloudHistory)};
            cloudPreviousRef=graph.importBuffer("Cloud history previous per view",history,ImportContentsDefined);
            cloudNextRef=graph.importBuffer("Cloud history next per view",history,ImportOutput);
            if(graphInputs.foreignClouds)
                diagnostics->foreignHistory(graph,cloudPreviousRef,cloudBuffers.at(frame.view).previous,
                                            cloudParams.width*cloudParams.height,true);
            const TextureRef raw=cloudRaw,guide=cloudGuide;
            constexpr const char* temporal="Cloud wind-advection temporal reconstruction";
            graph.addPass(temporal,PassType::Compute,[&,raw,guide](PassBuilder& b){
                b.read(raw,Usage::ShaderRead,StageDispatch);
                b.read(guide,Usage::ShaderRead,StageDispatch);
                b.read(cloudPreviousRef,Usage::ShaderRead,StageDispatch);
                cloudNextRef=b.write(cloudNextRef,Usage::ShaderWrite,StageDispatch);
                counterAccess(b);
                cloudFiltered=b.createTexture("Cloud reconstructed radiance and T",
                                              {Format::RGBA32Float,cloudParams.width,cloudParams.height});
                cloudFiltered=b.write(cloudFiltered,Usage::ShaderWrite,StageDispatch);
                b.setProfileShaders("clouds_temporal");
            },[this,raw,guide](PassContext& ctx){
                auto* t=slots[frame.slot].tables[CloudTemporal];
                const auto& [previous,next]=cloudBuffers.at(frame.view);
                cloudBindings(t);
                t->setAddress(next->gpuAddress(),2);
                t->setAddress(previous->gpuAddress(),3);
                texture(t,ctx,raw,3);
                texture(t,ctx,guide,4);
                texture(t,ctx,cloudFiltered,5);
                lighting::dispatch(static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder()),pipelines,
                                   handles[CloudTemporal],t,cloudParams.width,cloudParams.height);
                cloudHistory.write(frame.view,frame.constants.viewProjection);
                views[frame.view].cloudPreviousTime=celestial.seconds;
            });
            cloudInput=cloudFiltered;
        }
        const TextureRef input=outputRef,cloud=cloudInput,guide=cloudGuide;const bool exportT=options.captureLinearSignal==11;cloudTransmittance={};
        graph.addPass("Cloud depth-aware physical composition",PassType::Compute,[&,input,cloud,guide](PassBuilder& b){for(auto r:{input,cloud,guide,depthRef,transRef,multiRef})b.read(r,Usage::ShaderRead,StageDispatch);counterAccess(b);cloudOutput=b.createTexture("Cloud physical RGBA32 HDR",{Format::RGBA32Float,frame.width,frame.height});cloudOutput=b.write(cloudOutput,Usage::ShaderWrite,StageDispatch);
            if(exportT){cloudTransmittance=b.createTexture("Composed cloud transmittance (capture)",{Format::RGBA32Float,frame.width,frame.height});cloudTransmittance=b.write(cloudTransmittance,Usage::ShaderWrite,StageDispatch);}
            b.setProfileShaders("clouds_apply");},[this,input,cloud,guide,exportT](PassContext& ctx){physicalSource(ctx,input);auto* t=slots[frame.slot].tables[CloudApply];cloudBindings(t);texture(t,ctx,depthRef,0);texture(t,ctx,transRef,1);texture(t,ctx,multiRef,2);texture(t,ctx,cloud,3);texture(t,ctx,guide,4);texture(t,ctx,cloudOutput,5);texture(t,ctx,input,6);
            texture(t,ctx,exportT?cloudTransmittance:cloudOutput,7);lighting::dispatch(static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder()),pipelines,handles[CloudApply],t,frame.width,frame.height);});outputRef=cloudOutput;
    }
    void addFog(rg::RenderGraph& graph) {
        using namespace rg;
        fogFreshRef=graph.importBuffer("Current froxel injection",{fogCells*sizeof(GPUFogCell)},ImportPerFrame);
        fogFilteredRef=graph.importBuffer("Filtered froxel injection",{fogCells*sizeof(GPUFogCell)},ImportPerFrame);
        fogIntegratedRef=graph.importBuffer("Integrated froxel volume",{fogCells*sizeof(GPUFogIntegrated)},ImportPerFrame);
        fogHistoryRef=graph.importBuffer("Persistent froxel history for view",{fogCells*sizeof(GPUFogCell)},ImportContentsDefined|ImportOutput);
        const char* source=graphInputs.fogUsesRt?"Froxel source with independent RT visibility"
                                                :"Froxel source with bounded CSM visibility";
        graph.addPass(source,PassType::Compute,[&](PassBuilder& b){
            fogInputAccess(b);
            counterAccess(b);
            fogFreshRef=b.write(fogFreshRef,Usage::ShaderWrite,StageDispatch);
            b.setProfileShaders(graphInputs.fogUsesRt?"fog_inject_rt":"fog_inject");
        },[this](PassContext& ctx){
            auto* t=slots[frame.slot].tables[FogInject];
            fogBindings(t,ctx);
            t->setAddress(slots[frame.slot].fogFresh->gpuAddress(),1);
            if(diagnostics&&diagnostics->homogeneousFog()){
                diagnostics->homogeneous(ctx,slots[frame.slot].fogFresh,fogAddress);
                return;
            }
            dispatch3D(static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder()),pipelines,
                       graphInputs.fogUsesRt?fogRtHandle:handles[FogInject],t,fog.gridX,fog.gridY,fog.gridZ);
        });
        if(graphInputs.foreignFog)
            diagnostics->foreignHistory(graph,fogHistoryRef,views[frame.view].fog,u32(fogCells),false);
        graph.addPass("Froxel temporal source",PassType::Compute,[&](PassBuilder& b){b.read(fogFreshRef,Usage::ShaderRead,StageDispatch);b.read(fogHistoryRef,Usage::ShaderRead,StageDispatch);counterAccess(b);fogFilteredRef=b.write(fogFilteredRef,Usage::ShaderWrite,StageDispatch);b.setProfileShaders("fog_temporal");},[this](PassContext& ctx){auto* t=slots[frame.slot].tables[FogTemporal];t->setAddress(fogAddress,0);t->setAddress(slots[frame.slot].fogFiltered->gpuAddress(),1);t->setAddress(slots[frame.slot].fogFresh->gpuAddress(),2);t->setAddress(views[frame.view].fog->gpuAddress(),16);t->setAddress(slots[frame.slot].counter->gpuAddress(),15);dispatch3D(static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder()),pipelines,handles[FogTemporal],t,fog.gridX,fog.gridY,fog.gridZ);});
        graph.addPass("Froxel exponential front-to-back integration",PassType::Compute,[&](PassBuilder& b){b.read(fogFilteredRef,Usage::ShaderRead,StageDispatch);fogIntegratedRef=b.write(fogIntegratedRef,Usage::ShaderWrite,StageDispatch);b.setProfileShaders("fog_integrate");},[this](PassContext& ctx){auto* t=slots[frame.slot].tables[FogIntegrate];t->setAddress(fogAddress,0);t->setAddress(slots[frame.slot].fogIntegrated->gpuAddress(),1);t->setAddress(slots[frame.slot].fogFiltered->gpuAddress(),2);lighting::dispatch(static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder()),pipelines,handles[FogIntegrate],t,fog.gridX,fog.gridY);});
        graph.addPass("Froxel history snapshot",PassType::Blit,[&](PassBuilder& b){b.read(fogFilteredRef,Usage::CopySrc,StageBlit);fogHistoryRef=b.write(fogHistoryRef,Usage::CopyDst,StageBlit);},[this](PassContext& ctx){auto* e=static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder());e->copyFromBuffer(slots[frame.slot].fogFiltered,0,views[frame.view].fog,0,fogCells*sizeof(GPUFogCell));fogHistory.write(frame.view,frame.constants.viewProjection);std::copy_n(frame.constants.view,16,views[frame.view].fogPreviousView.begin());});
        const TextureRef input=outputRef;fogInput=input;
        graph.addPass("Near-volume physical fog composition",PassType::Compute,[&,input](PassBuilder& b){b.read(fogFilteredRef,Usage::ShaderRead,StageDispatch);b.read(fogIntegratedRef,Usage::ShaderRead,StageDispatch);b.read(input,Usage::ShaderRead,StageDispatch);b.read(depthRef,Usage::ShaderRead,StageDispatch);fogOutput=b.createTexture("Fog physical RGBA32 HDR",{Format::RGBA32Float,frame.width,frame.height});fogOutput=b.write(fogOutput,Usage::ShaderWrite,StageDispatch);b.setProfileShaders("fog_apply");},[this,input](PassContext& ctx){physicalSource(ctx,input);auto* t=slots[frame.slot].tables[FogApply];t->setAddress(fogAddress,0);t->setAddress(slots[frame.slot].fogIntegrated->gpuAddress(),1);t->setAddress(slots[frame.slot].fogFiltered->gpuAddress(),2);texture(t,ctx,input,2);texture(t,ctx,depthRef,3);texture(t,ctx,fogOutput,4);lighting::dispatch(static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder()),pipelines,handles[FogApply],t,frame.width,frame.height);});outputRef=fogOutput;
        if(fogExport)fogExport->addToGraph(graph,fogIntegratedRef,fogFilteredRef); // F16 ticket 17: on the exported frame only
    }
    void bind(MetalGraphExecutor& executor) {
        if(diagnostics)diagnostics->bindFrame(executor);
        auto& slot=slots[frame.slot];
        auto& view=views[frame.view];
        executor.bindTexture(transRef,transmittance);executor.bindTexture(multiRef,multiscattering);executor.bindTexture(skyRef,view.sky);executor.bindBuffer(counterRef,slot.counter);
        if(options.clouds&&!options.cloudFullRate){
            const auto& [previous,next]=cloudBuffers.at(frame.view);
            executor.bindBuffer(cloudPreviousRef,previous);
            executor.bindBuffer(cloudNextRef,next);
        }
        if(options.fog){
            executor.bindBuffer(fogFreshRef,slot.fogFresh);
            executor.bindBuffer(fogFilteredRef,slot.fogFiltered);
            executor.bindBuffer(fogIntegratedRef,slot.fogIntegrated);
            executor.bindBuffer(fogHistoryRef,view.fog);
        }
        if(fogExport)fogExport->bindFrame(executor); // F16 ticket 17
    }
    bool checkSlot(u32 index)const {
        const auto& slot=slots.at(index);if(!slot.recorded)return true;
        if(c.frameEvent()->signaledValue()<=slot.recordedIndex)throw std::logic_error("F14 check read before GPU frame completion");
        const auto& counters=*static_cast<const GPUVolumeCounters*>(slot.counter->contents());
        if(counters.nonfinite||counters.invalidUnits||counters.invalidHistory){LOG_ERROR("F14 invalid source: nonfinite=%u units=%u history=%u",counters.nonfinite,counters.invalidUnits,counters.invalidHistory);return false;}
        return true;
    }
};
AtmospherePasses::AtmospherePasses(MetalContext& c,PipelineCache& p,SceneRenderer& s,DirectLightingPasses* d,
                                   AccelerationStructures* a,GiPasses* g,ShadowPasses& sh,const LaunchOptions& o)
    :impl_(std::make_unique<Impl>(c,p,s,d,a,g,sh,o)){}
AtmospherePasses::~AtmospherePasses()=default;
std::array<GPULight,2> AtmospherePasses::prepareLighting(double seconds,glm::dvec3 camera){return impl_->lighting(seconds,camera);}
void AtmospherePasses::prepareFrame(const ShadowPasses::Frame& f,u64 geometry,u64 material){impl_->prepare(f,geometry,material);}
rg::TextureRef AtmospherePasses::addToGraph(rg::RenderGraph& g,rg::TextureRef hdr,rg::TextureRef depth){return impl_->add(g,hdr,depth);}
void AtmospherePasses::bindFrame(MetalGraphExecutor& e){impl_->bind(e);}
u64 AtmospherePasses::version()const{return impl_->graphVersion;}
const GiEnvironment& AtmospherePasses::environment()const{return impl_->environmentValue;}
bool AtmospherePasses::clockReset()const{return impl_->celestial.reset;}
float AtmospherePasses::exposureEv100()const{return float(impl_->celestial.exposureEv100);}
AtmospherePasses::ReadResources AtmospherePasses::readResources()const {
    ReadResources out;
    out.cloudTransmittance=impl_->cloudTransmittance;
    // F16 ticket 17: this frame's froxel fog for the Transparency pass (TransparencyPasses::declareFogReads / prepareFog).
    if(impl_->options.fog){const auto& slot=impl_->slots.at(impl_->frame.slot);out.fogIntegratedRef=impl_->fogIntegratedRef;out.fogCellsRef=impl_->fogFilteredRef;
        out.fogIntegrated=slot.fogIntegrated;out.fogCells=slot.fogFiltered;out.fogParams=impl_->fogAddress;}
    return out;
}
bool AtmospherePasses::check(u32 slot)const{return impl_->checkSlot(slot);}
bool AtmospherePasses::consumeDiagnostics(u32 slot){
    if(impl_->fogExport)impl_->fogExport->consume(slot); // F16 ticket 17: --export-fog writes its files once the exported frame completed
    return !impl_->diagnostics||impl_->diagnostics->consume(slot);
}
} // namespace phosphor
