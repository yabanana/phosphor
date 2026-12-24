#include "platform/metal/denoise_passes.h"
#include "renderer/denoise_history_layout.h"
#include "platform/metal/lighting_dispatch.h"
#include "platform/metal/metal_graph_executor.h"
#include "platform/metal/feature_pipelines.h"
#include "rendergraph/pass_context.h"
#include "core/log.h"
#include "renderer/union_owner_readiness.h" // F16.46 (WP UNION) review round 1 (T3)
#include <array>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <limits>
#include <sstream>
#include <stdexcept>
namespace phosphor {
struct DenoisePasses::Impl {
    static constexpr u32 Signals=4,Views=4,MaxAtrous=5;
    static constexpr std::array<u32,3> Diffuse{DENOISE_SIGNAL_DI,DENOISE_SIGNAL_GI,DENOISE_SIGNAL_AO}; // in the binding order of denoise_atrous_diffuse4
    MetalContext& c;PipelineCache& pipelines;LaunchOptions options;DenoiseSettings settings;
    ShadowPasses::Frame frame{};u64 graphVersion=1;
    bool diagnosticHistory=false,diagnosticEndpoints=false,diagnosticReference=false,diagnosticGuide4Reference=false,diagnosticGeneric=false;
    struct Kernels {pipe::PipelineHandle temporal{},atrous{},guide4{},checker{},norm{},energy{};std::array<pipe::PipelineHandle,2> tiled{};};
    std::array<Kernels,Signals> kernels{};
    // F15.1 (ticket 08): lobe-contract variants of the specular kernels ("<name>_lobe", shaders/denoise.metal), specialised by the
    // scene feature union (FeaturePipelines slots 214..218).  The five switch together: lobeActive is true only when all of them are
    // served by lobe variants (history keys written by one kernel are read by the others).  Scenes without features never request them.
    FeaturePipelines features;bool lobeActive=false;u32 lobeDiagnostic=0;
    struct LobeKernels {pipe::PipelineHandle temporal{},atrous{},guide4{};std::array<pipe::PipelineHandle,2> tiled{};} lobeKernels;
    pipe::PipelineHandle clear{},corrupt{},poisonNext{};
    std::array<pipe::PipelineHandle,2> diffuse4{};
    bool diagnosticUnbatched=false;
    std::array<MTL4::ArgumentTable*,METAL_FRAMES_IN_FLIGHT> diffuseTables{};
    std::array<HistoryRegistry,Signals> registries{};
    struct Content {u64 scene=0,external=0,revision=0;bool operator==(const Content&)const=default;};
    struct History {MTL::Buffer* pair[2]{};u64 capacity=0,contentEpoch=0;u32 lastWritten=0;Content content{};bool contentKnown=false;bool endpoint=false;};
    std::array<std::array<History,Signals>,Views> histories{};
    struct SlotSignal {
        std::array<MTL4::ArgumentTable*,2*MaxAtrous+5> tables{}; // [MaxAtrous+5+i]: the energy experiment's weight-sum pass of iteration i
        MTL::Buffer* check=nullptr;
        struct Checkpoint {
            u64 frame=0;u32 view=0,pixels=0,epoch=0,revision=0,atrousIterations=0;
            bool reset=false,scheduled=false;
        } checkpoint;
    };
    std::array<std::array<SlotSignal,Signals>,METAL_FRAMES_IN_FLIGHT> slots{};
    std::array<u32,METAL_FRAMES_IN_FLIGHT> activeSignals{}; // denoisedSignals() of the frame in the slot
    struct Signal {
        u32 readSide=0,writeSide=1;
        GPUDenoiseParams params{};MTL::GPUAddress address=0;
        std::array<MTL::GPUAddress,MaxAtrous> atrousAddress{};
        rg::BufferRef previous{},next{},counts{},surface{},metadata{},lobeGuide{};
        rg::TextureRef raw{},motion{},temporalOutput{},moments{},filtered{};
        std::array<rg::TextureRef,MaxAtrous> atrousNorm{};
        std::array<rg::TextureRef,MaxAtrous> atrousInput{},atrousOutput{};
    };
    std::array<Signal,Signals> signal{};
    Impl(MetalContext& context,PipelineCache& p,const LaunchOptions& o):c(context),pipelines(p),options(o){
        features.setExactLobes(MATERIAL_FEATURE_TRANSMISSION); // F16.46 (WP UNION): reserve() sizes the specular history from TRANSMISSION
        if(const char* value=std::getenv("PHOSPHOR_DIAGNOSTIC_DENOISE_HISTORY");value&&std::strcmp(value,"1")==0){
            if(!o.debugLighting)throw std::invalid_argument("PHOSPHOR_DIAGNOSTIC_DENOISE_HISTORY=1 requires --debug-lighting N");
            diagnosticHistory=true;
        }
        if(const char* value=std::getenv("PHOSPHOR_DIAGNOSTIC_SPECULAR_ENDPOINTS");value&&std::strcmp(value,"1")==0){
            if(!o.debugLighting)throw std::invalid_argument("Specular endpoint negative requires --debug-lighting N");
            diagnosticEndpoints=true;
        }
        if(const char* value=std::getenv("PHOSPHOR_DIAGNOSTIC_DENOISE_REFERENCE");value&&std::strcmp(value,"1")==0)
            diagnosticReference=true;
        if(const char* value=std::getenv("PHOSPHOR_DIAGNOSTIC_DENOISE_GUIDE4_REFERENCE");value&&std::strcmp(value,"1")==0)
            diagnosticGuide4Reference=true;
        if(const char* value=std::getenv("PHOSPHOR_DIAGNOSTIC_DENOISE_LOBE")){
            if(std::strcmp(value,"stripes")==0)lobeDiagnostic=DENOISE_DIAGNOSTIC_LOBE_STRIPES;
            else if(std::strcmp(value,"flip")==0)lobeDiagnostic=DENOISE_DIAGNOSTIC_LOBE_FLIP;
            else if(std::strcmp(value,"reflect-axis")==0)lobeDiagnostic=DENOISE_DIAGNOSTIC_LOBE_REFLECT_AXIS;
            else throw std::invalid_argument("PHOSPHOR_DIAGNOSTIC_DENOISE_LOBE must be stripes, flip or reflect-axis");
            if(!o.debugLighting)throw std::invalid_argument("PHOSPHOR_DIAGNOSTIC_DENOISE_LOBE requires --debug-lighting N");
        }
        LOG_INFO("F13 atrous backend: %s",diagnosticReference?"reference":diagnosticGuide4Reference?"tiled strides 1/2, reference 4+":"tiled strides 1/2, shared guides 4");
        if(o.reducedLighting||o.forceApple9){settings.atrousIterations=2;settings.maxHistory=16;}
        if(const char* value=std::getenv("PHOSPHOR_DIAGNOSTIC_DENOISE_GENERIC");value&&std::strcmp(value,"1")==0)diagnosticGeneric=true;
        for(u32 sig=0;sig<Signals;++sig){
            auto request=[&](const char* name){auto d=lighting::kernel(name);d.constant(40,pipe::ConstantType::UInt,diagnosticGeneric?0xffffffffu:sig);return p.request(d);};
            auto& k=kernels[sig];k.temporal=request("denoise_temporal");k.atrous=request("denoise_atrous");k.guide4=request("denoise_atrous_guide4");k.checker=request("denoise_check");
            for(u32 i=0;i<2;++i)k.tiled[i]=request(("denoise_atrous_tile"+std::to_string(1u<<i)).c_str());
            if(o.lightingDenoiseEnergy){k.norm=request("denoise_atrous_norm");k.energy=request("denoise_atrous_energy");}
        }
        clear=p.request(lighting::kernel("lighting_check_clear"));
        for(const bool withDI:{false,true}) {
            auto d=lighting::kernel("denoise_atrous_diffuse4");
            d.constant(40,pipe::ConstantType::UInt,withDI?DENOISE_SIGNAL_DI:DENOISE_SIGNAL_GI);
            diffuse4[withDI]=p.request(d);
        }
        if(const char* value=std::getenv("PHOSPHOR_DIAGNOSTIC_DENOISE_UNBATCHED");value&&std::strcmp(value,"1")==0)diagnosticUnbatched=true;
        for(auto*& table:diffuseTables)table=lighting::table(c);
        corrupt=p.request(lighting::kernel("denoise_history_corrupt_safe"));
        if(o.debugReflectionCorrupt==1)poisonNext=p.request(lighting::kernel("denoise_next_foreign_view"));
        for(auto& slot:slots)for(auto& s:slot){for(auto*& table:s.tables)table=lighting::table(c);
            s.check=lighting::buffer(c,32,"F13 per-signal denoise checks",true);}
    }
    ~Impl(){c.waitIdle();for(auto& view:histories)for(auto& h:view)for(auto* b:h.pair)c.memory().release(b,MemoryCategory::RayTracing);
        for(auto& slot:slots)for(auto& s:slot){for(auto* t:s.tables)if(t)t->release();c.memory().release(s.check,MemoryCategory::RayTracing);}
        for(auto* table:diffuseTables)if(table)table->release();}
    void invalidate(const char* reason){for(auto& r:registries)for(u32 v=0;v<Views;++v)r.invalidate(v,reason);}
    void reserve(u32 sig,bool endpoint){auto& h=histories.at(frame.view).at(sig);const u64 count=u64(frame.backingWidth)*frame.backingHeight;
        if(count<=h.capacity&&endpoint==h.endpoint)return;h.endpoint=endpoint;for(auto* b:h.pair)c.memory().release(b,MemoryCategory::RayTracing);
        h.capacity=std::max<u64>(count,h.capacity);h.lastWritten=0;for(auto*& b:h.pair)b=lighting::buffer(c,denoiseHistoryBytes(std::max<u64>(count,h.capacity),sig==DENOISE_SIGNAL_SPECULAR,endpoint),"F13 view signal history");
        registries[sig].invalidate(frame.view,"denoise allocation growth");++graphVersion;
    }
    // Chooses the specular kernel set of this frame (all lobe variants, or all base kernels).
    // The union-0 descriptor of one specular lobe kernel (FeaturePipelines specialises it by the mask).
    pipe::PipelineDesc lobeKernelDesc(const char* name)const{auto d=lighting::kernel(name);d.constant(40,pipe::ConstantType::UInt,diagnosticGeneric?0xffffffffu:DENOISE_SIGNAL_SPECULAR);return d;}
    // F16 R7 (third review): the five lobe kernels of `mask`, requested and waited for (the load of a scene whose lobe guide appears at run time).
    void prewarmLobe(u32 mask){if(!mask)return;
        for(const auto& [slot,name,rt]:union_owners::kDenoiseLobes)pipelines.waitReady(features.request(pipelines,slot,mask,[&]{return lobeKernelDesc(name);}));}
    void resolveLobe(u32 lobeMask,bool lobeGuide){
        const bool wasActive=lobeActive;lobeActive=false;
        if(lobeMask){const auto& base=kernels[DENOISE_SIGNAL_SPECULAR];
            auto serve=[&](u32 slot,pipe::PipelineHandle handle,const char* name){
                return features.serve(pipelines,slot,handle,lobeMask,[&]{return lobeKernelDesc(name);});};
            constexpr auto& lobes=union_owners::kDenoiseLobes;
            const std::array<pipe::PipelineHandle,lobes.size()> bases{base.temporal,base.atrous,base.guide4,base.tiled[0],base.tiled[1]}; // the order of the list
            std::array<pipe::PipelineHandle,lobes.size()> served{};bool all=true;
            for(size_t k=0;k<lobes.size();++k){served[k]=serve(lobes[k].slot,bases[k],lobes[k].name);all=all&&served[k]!=bases[k];}
            if(lobeGuide&&all){lobeKernels={served[0],served[1],served[2],{served[3],served[4]}};lobeActive=true;}
        }
        if(lobeActive==wasActive)return;
        LOG_INFO("F15 specular denoiser: %s kernels (feature union %u)",lobeActive?"lobe-contract":"base",lobeMask);
        if(options.lightingDenoiseEnergy)++graphVersion; // the energy a-trous passes are declared for the base kernels only
    }
    [[nodiscard]] bool active(u32 slot,u32 sig)const{return ((activeSignals.at(slot)>>sig)&1u)!=0;}
    [[nodiscard]] bool lobeFor(u32 sig)const{return sig==DENOISE_SIGNAL_SPECULAR&&lobeActive;}
    [[nodiscard]] pipe::PipelineHandle temporalKernel(u32 sig)const{return lobeFor(sig)?lobeKernels.temporal:kernels[sig].temporal;}
    [[nodiscard]] pipe::PipelineHandle atrousKernel(u32 sig)const{return lobeFor(sig)?lobeKernels.atrous:kernels[sig].atrous;}
    [[nodiscard]] pipe::PipelineHandle guide4Kernel(u32 sig)const{return lobeFor(sig)?lobeKernels.guide4:kernels[sig].guide4;}
    [[nodiscard]] pipe::PipelineHandle tiledKernel(u32 sig,u32 i)const{return lobeFor(sig)?lobeKernels.tiled[i]:kernels[sig].tiled[i];}
    void updateSignal(u32 sig,u64 geometryEpoch,u64 revision,const ViewChangeTracker::Change& change){auto& h=histories[frame.view][sig];auto& s=signal[sig];
        // Specular keeps its history across continuous scene changes: only its
        // own hard revision resets it; the change is then judged per pixel.
        const bool soft=sig==DENOISE_SIGNAL_SPECULAR;
        const Content content{frame.scene,soft?0:geometryEpoch,revision};if(!h.contentKnown||h.content!=content){h.content=content;h.contentKnown=true;++h.contentEpoch;}
        const auto decision=registries[sig].begin(frame.view,{frame.width,frame.height,frame.backingWidth,frame.backingHeight},h.contentEpoch,frame.cut,frame.reset);
        s.params=denoiseParameters(settings,frame.width,frame.height,sig,frame.view,u32(decision.generation),u32(h.contentEpoch),decision.reset);
        if(soft){
            // Its own history cap, --specular-max-history, above or below the preset's.
            s.params.maxHistory=options.specularMaxHistory;
            if(change.softChange)s.params.flags|=DENOISE_SOFT_CHANGE;
            else if(change.sameCamera)s.params.flags|=DENOISE_STATIONARY;
            if(diagnosticEndpoints)s.params.flags|=DENOISE_DIAGNOSTIC_ENDPOINTS;
        }
        for(u32 c=0;c<4;++c)s.params.currentViewDepthRow[c]=frame.constants.view[c*4+2];
        s.params.flags|=lobeDiagnostic; // read by the lobe kernels only
        s.params.frameIndex=u32(frame.index);s.address=lighting::upload(c,s.params);s.readSide=h.lastWritten;s.writeSide=1u-s.readSide;
        for(u32 i=0;i<settings.atrousIterations;++i){auto p=s.params;p.atrousStep=1u<<i;s.atrousAddress[i]=lighting::upload(c,p);}
    }
    void prepare(const ShadowPasses::Frame& f,u64 geometryEpoch,const std::array<u64,Signals>& revisions,bool localLights,
                 u32 lobeMask,bool lobeGuide,const ViewChangeTracker::Change& change){frame=f;
        resolveLobe(lobeMask,lobeGuide);
        if(!f.width||!f.height||f.width>f.backingWidth||f.height>f.backingHeight||f.slot>=METAL_FRAMES_IN_FLIGHT||f.view>=Views||
            u64(f.backingWidth)*f.backingHeight>std::numeric_limits<u32>::max())throw std::invalid_argument("Invalid F13 denoise frame extent or view");
        activeSignals[f.slot]=denoisedSignals(options,localLights);
        for(u32 sig=0;sig<Signals;++sig){auto& tag=slots[f.slot][sig].checkpoint;
            if(tag.scheduled&&c.frameEvent()->signaledValue()<=tag.frame)throw std::logic_error("Denoise checkpoint slot is still GPU-owned");
            tag.scheduled=false;
            if(!active(f.slot,sig))continue;
            // Before the graph callbacks: first use and resize allocate, steady frames do not.
            // The specular history carries the endpoint extension only while the lobe kernels are wanted on a scene with transmission.
            reserve(sig,sig==DENOISE_SIGNAL_SPECULAR&&lobeGuide&&(lobeMask&MATERIAL_FEATURE_TRANSMISSION)!=0u);
            updateSignal(sig,geometryEpoch,revisions[sig],change);
        }
    }
    void texture(MTL4::ArgumentTable* t,rg::PassContext& ctx,rg::TextureRef r,u32 index){
        t->setTexture(static_cast<MTL::Texture*>(ctx.texture(r))->gpuResourceID(),index);
    }
    rg::TextureRef add(rg::RenderGraph& g,u32 sig,rg::TextureRef raw,rg::TextureRef motion,rg::BufferRef surfaces,rg::BufferRef metadata,rg::BufferRef lobeGuide,bool deferFinal){
        using namespace rg;if(!raw.valid()||!motion.valid()||!surfaces.valid())throw std::invalid_argument("invalid denoise signal graph inputs");
        if(sig==DENOISE_SIGNAL_SPECULAR&&!metadata.valid())throw std::invalid_argument("specular denoise requires hit metadata");
        if(lobeFor(sig)&&!lobeGuide.valid())throw std::logic_error("lobe denoiser kernels need the lobe guide");
        auto& h=histories[frame.view][sig];auto& s=signal[sig];
        s.raw=raw;s.motion=motion;s.surface=surfaces;s.metadata=metadata;s.lobeGuide=lobeGuide; // declared whenever it exists: the graph does not depend on which kernels serve
        const std::string label="F13 denoise "+std::to_string(sig);
        s.previous=g.importBuffer(label+" previous history",{denoiseHistoryBytes(h.capacity,sig==DENOISE_SIGNAL_SPECULAR,h.endpoint)},ImportContentsDefined);
        s.next=g.importBuffer(label+" next history",{denoiseHistoryBytes(h.capacity,sig==DENOISE_SIGNAL_SPECULAR,h.endpoint)},ImportOutput);
        if(options.debugHistoryCorrupt)g.addPass(label+" negative view",PassType::Compute,[this,sig](PassBuilder& b){
            auto& s=signal[sig];b.read(s.previous,Usage::ShaderRead,StageDispatch);s.previous=b.write(s.previous,Usage::ShaderWrite,StageDispatch);
        },[this,sig](PassContext& ctx){auto& s=signal[sig];auto& h=histories[frame.view][sig];auto* t=slots[frame.slot][sig].tables[MaxAtrous+3];
            t->setAddress(s.address,0);t->setAddress(h.pair[s.readSide]->gpuAddress(),1);lighting::dispatch(static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder()),pipelines,corrupt,t,frame.width*frame.height);});
        g.addPass(label+" temporal",PassType::Compute,[this,sig](PassBuilder& b){auto& s=signal[sig];
            b.read(s.raw,Usage::ShaderRead,StageDispatch);b.read(s.motion,Usage::ShaderRead,StageDispatch);b.read(s.surface,Usage::ShaderRead,StageDispatch);b.read(s.previous,Usage::ShaderRead,StageDispatch);
            if(s.metadata.valid())b.read(s.metadata,Usage::ShaderRead,StageDispatch);if(s.lobeGuide.valid())b.read(s.lobeGuide,Usage::ShaderRead,StageDispatch);s.next=b.write(s.next,Usage::ShaderWrite,StageDispatch);
            s.temporalOutput=b.createTexture("F13 temporal signal "+std::to_string(sig),{Format::RGBA32Float,frame.width,frame.height});s.temporalOutput=b.write(s.temporalOutput,Usage::ShaderWrite,StageDispatch);
            s.moments=b.createTexture("F13 moments variance "+std::to_string(sig),{Format::RGBA32Float,frame.width,frame.height});s.moments=b.write(s.moments,Usage::ShaderWrite,StageDispatch);b.setProfileShaders("denoise_temporal");
        },[this,sig](PassContext& ctx){auto& s=signal[sig];auto& h=histories[frame.view][sig];auto* t=slots[frame.slot][sig].tables[0];
            t->setAddress(s.address,0);t->setAddress(static_cast<MTL::Buffer*>(ctx.buffer(s.surface))->gpuAddress(),1);
            if(s.metadata.valid())t->setAddress(static_cast<MTL::Buffer*>(ctx.buffer(s.metadata))->gpuAddress(),3);else t->setAddress(h.pair[s.readSide]->gpuAddress(),3);
            // Header at the buffer start, records after it, then the specular
            // extension (only allocated, and only read, for the specular signal).
            const bool specularSignal=sig==DENOISE_SIGNAL_SPECULAR;
            for(const auto& [side,header,records,extension]:{std::array<u32,4>{s.readSide,5,2,7},std::array<u32,4>{s.writeSide,6,4,8}}){const auto base=h.pair[side]->gpuAddress();
                t->setAddress(base,header);t->setAddress(base+denoiseHistoryRecordsOffset(),records);t->setAddress(specularSignal?base+denoiseHistorySpecularOffset(h.capacity):base,extension);}
            if(s.lobeGuide.valid())t->setAddress(static_cast<MTL::Buffer*>(ctx.buffer(s.lobeGuide))->gpuAddress(),9);
            for(const auto& [side,index]:{std::array<u32,2>{s.readSide,10},std::array<u32,2>{s.writeSide,11}}){const auto base=h.pair[side]->gpuAddress();t->setAddress(specularSignal&&h.endpoint?base+denoiseHistoryEndpointOffset(h.capacity):base,index);}
            texture(t,ctx,s.raw,0);texture(t,ctx,s.motion,1);texture(t,ctx,s.temporalOutput,2);texture(t,ctx,s.moments,3);
            lighting::dispatch(static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder()),pipelines,temporalKernel(sig),t,frame.width*frame.height);
            registries[sig].write(frame.view,frame.unjitteredVP);h.lastWritten=s.writeSide;
        });
        s.filtered=s.temporalOutput;
        // Specular may run fewer strides: the reflection-lobe bound leaves the
        // widest one little to do (--specular-atrous-iterations, measured).
        const u32 iterations=sig==DENOISE_SIGNAL_SPECULAR?std::min(settings.atrousIterations,options.specularAtrousIterations):
            sig==DENOISE_SIGNAL_AO?std::min(settings.atrousIterations,options.aoAtrousIterations):settings.atrousIterations;
        for(u32 iteration=0;iteration<iterations-(deferFinal?1u:0u);++iteration){s.atrousInput[iteration]=s.filtered;
            if(options.lightingDenoiseEnergy&&sig!=DENOISE_SIGNAL_AO&&!lobeFor(sig)){addEnergyIteration(g,sig,iteration,label);s.filtered=s.atrousOutput[iteration];continue;}
            g.addPass(label+" atrous "+std::to_string(iteration),PassType::Compute,[this,sig,iteration](PassBuilder& b){auto& s=signal[sig];
                b.read(s.atrousInput[iteration],Usage::ShaderRead,StageDispatch);b.read(s.moments,Usage::ShaderRead,StageDispatch);b.read(s.surface,Usage::ShaderRead,StageDispatch);
                if(s.metadata.valid())b.read(s.metadata,Usage::ShaderRead,StageDispatch);if(s.lobeGuide.valid())b.read(s.lobeGuide,Usage::ShaderRead,StageDispatch);s.atrousOutput[iteration]=b.createTexture("F13 filtered signal "+std::to_string(sig)+" "+std::to_string(iteration),{Format::RGBA32Float,frame.width,frame.height});
                s.atrousOutput[iteration]=b.write(s.atrousOutput[iteration],Usage::ShaderWrite,StageDispatch);b.setProfileShaders(iteration<2&&!diagnosticReference?("denoise_atrous_tile"+std::to_string(1u<<iteration)).c_str():iteration==2&&!diagnosticReference&&!diagnosticGuide4Reference?"denoise_atrous_guide4":"denoise_atrous");
            },[this,sig,iteration](PassContext& ctx){auto& s=signal[sig];auto* t=slots[frame.slot][sig].tables[1+iteration];t->setAddress(s.atrousAddress[iteration],0);
                t->setAddress(static_cast<MTL::Buffer*>(ctx.buffer(s.surface))->gpuAddress(),1);t->setAddress(s.metadata.valid()?static_cast<MTL::Buffer*>(ctx.buffer(s.metadata))->gpuAddress():histories[frame.view][sig].pair[s.readSide]->gpuAddress(),3);
                if(s.lobeGuide.valid())t->setAddress(static_cast<MTL::Buffer*>(ctx.buffer(s.lobeGuide))->gpuAddress(),4);
                texture(t,ctx,s.atrousInput[iteration],0);texture(t,ctx,s.moments,1);texture(t,ctx,s.atrousOutput[iteration],2);
                if(iteration<2&&!diagnosticReference) {
                    auto* encoder=static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder());
                    encoder->setComputePipelineState(pipelines.compute(tiledKernel(sig,iteration)));encoder->setArgumentTable(t);
                    encoder->dispatchThreadgroups(MTL::Size::Make((frame.width+15)/16,(frame.height+7)/8,1),MTL::Size::Make(16,8,1));
                } else if(iteration==2&&!diagnosticReference&&!diagnosticGuide4Reference) {
                    auto* encoder=static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder());
                    encoder->setComputePipelineState(pipelines.compute(guide4Kernel(sig)));encoder->setArgumentTable(t);
                    encoder->dispatchThreadgroups(MTL::Size::Make((frame.width+7)/8,(frame.height+7)/8,1),MTL::Size::Make(8,8,1));
                } else lighting::dispatch(static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder()),pipelines,atrousKernel(sig),t,frame.width*frame.height);});s.filtered=s.atrousOutput[iteration];}
        // Independent state checks are a --debug-lighting diagnostic (the F13/F14
        // runner always passes it); product frames do not pay for them.
        if(!deferFinal&&options.debugLighting)addChecks(g,sig);
        return s.filtered;
    }
    // F13.4 experiment: energy-preserving a-trous iteration (denoise.metal denoise_atrous_norm + denoise_atrous_energy), base kernels only.
    void addEnergyIteration(rg::RenderGraph& g,u32 sig,u32 iteration,const std::string& label){
        using namespace rg;const std::string suffix=std::to_string(sig)+" "+std::to_string(iteration);
        g.addPass(label+" atrous weight sums "+std::to_string(iteration),PassType::Compute,[this,sig,iteration,suffix](PassBuilder& b){auto& s=signal[sig];
            b.read(s.atrousInput[iteration],Usage::ShaderRead,StageDispatch);b.read(s.moments,Usage::ShaderRead,StageDispatch);b.read(s.surface,Usage::ShaderRead,StageDispatch);
            if(s.metadata.valid())b.read(s.metadata,Usage::ShaderRead,StageDispatch);
            s.atrousNorm[iteration]=b.createTexture("F13 energy weight sums "+suffix,{Format::RGBA32Float,frame.width,frame.height});
            s.atrousNorm[iteration]=b.write(s.atrousNorm[iteration],Usage::ShaderWrite,StageDispatch);b.setProfileShaders("denoise_atrous_norm");
        },[this,sig,iteration](PassContext& ctx){auto& s=signal[sig];auto* t=slots[frame.slot][sig].tables[MaxAtrous+5+iteration];t->setAddress(s.atrousAddress[iteration],0);
            t->setAddress(static_cast<MTL::Buffer*>(ctx.buffer(s.surface))->gpuAddress(),1);t->setAddress(s.metadata.valid()?static_cast<MTL::Buffer*>(ctx.buffer(s.metadata))->gpuAddress():histories[frame.view][sig].pair[s.readSide]->gpuAddress(),3);
            texture(t,ctx,s.atrousInput[iteration],0);texture(t,ctx,s.moments,1);texture(t,ctx,s.atrousNorm[iteration],2);
            lighting::dispatch(static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder()),pipelines,kernels[sig].norm,t,frame.width*frame.height);});
        g.addPass(label+" atrous energy "+std::to_string(iteration),PassType::Compute,[this,sig,iteration,suffix](PassBuilder& b){auto& s=signal[sig];
            b.read(s.atrousInput[iteration],Usage::ShaderRead,StageDispatch);b.read(s.moments,Usage::ShaderRead,StageDispatch);b.read(s.surface,Usage::ShaderRead,StageDispatch);
            b.read(s.atrousNorm[iteration],Usage::ShaderRead,StageDispatch);if(s.metadata.valid())b.read(s.metadata,Usage::ShaderRead,StageDispatch);
            s.atrousOutput[iteration]=b.createTexture("F13 filtered signal "+suffix,{Format::RGBA32Float,frame.width,frame.height});
            s.atrousOutput[iteration]=b.write(s.atrousOutput[iteration],Usage::ShaderWrite,StageDispatch);b.setProfileShaders("denoise_atrous_energy");
        },[this,sig,iteration](PassContext& ctx){auto& s=signal[sig];auto* t=slots[frame.slot][sig].tables[1+iteration];t->setAddress(s.atrousAddress[iteration],0);
            t->setAddress(static_cast<MTL::Buffer*>(ctx.buffer(s.surface))->gpuAddress(),1);t->setAddress(s.metadata.valid()?static_cast<MTL::Buffer*>(ctx.buffer(s.metadata))->gpuAddress():histories[frame.view][sig].pair[s.readSide]->gpuAddress(),3);
            texture(t,ctx,s.atrousInput[iteration],0);texture(t,ctx,s.moments,1);texture(t,ctx,s.atrousOutput[iteration],2);texture(t,ctx,s.atrousNorm[iteration],3);
            lighting::dispatch(static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder()),pipelines,kernels[sig].energy,t,frame.width*frame.height);});
    }
    void addChecks(rg::RenderGraph& g,u32 sig){using namespace rg;auto& s=signal[sig];const std::string label="F13 denoise "+std::to_string(sig);
        if(options.debugReflectionCorrupt==1)g.addPass(label+" negative NEXT foreign view",PassType::Compute,[this,sig](PassBuilder& b){auto& s=signal[sig];
            b.read(s.next,Usage::ShaderRead,StageDispatch);s.next=b.write(s.next,Usage::ShaderWrite,StageDispatch);b.setProfileShaders("denoise_next_foreign_view");
        },[this,sig](PassContext& ctx){auto& s=signal[sig];auto* t=slots[frame.slot][sig].tables[MaxAtrous+4];t->setAddress(s.address,0);t->setAddress(histories[frame.view][sig].pair[s.writeSide]->gpuAddress(),1);
            lighting::dispatch(static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder()),pipelines,poisonNext,t,frame.width*frame.height);});
        {s.counts=g.importBuffer(label+" check counts",{32},ImportPerFrame|ImportOutput);
            g.addPass(label+" checks clear",PassType::Compute,[this,sig](PassBuilder& b){signal[sig].counts=b.write(signal[sig].counts,Usage::ShaderWrite,StageDispatch);},[this,sig](PassContext& ctx){auto* t=slots[frame.slot][sig].tables[MaxAtrous+1];t->setAddress(slots[frame.slot][sig].check->gpuAddress(),0);lighting::dispatch(static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder()),pipelines,clear,t,8);});
            g.addPass(label+" independent state check",PassType::Compute,[this,sig](PassBuilder& b){auto& s=signal[sig];b.read(s.next,Usage::ShaderRead,StageDispatch);b.read(s.filtered,Usage::ShaderRead,StageDispatch);b.read(s.counts,Usage::ShaderRead,StageDispatch);s.counts=b.write(s.counts,Usage::ShaderWrite,StageDispatch);},[this,sig](PassContext& ctx){auto& s=signal[sig];auto& state=slots[frame.slot][sig];auto* t=state.tables[MaxAtrous+2];const auto next=histories[frame.view][sig].pair[s.writeSide]->gpuAddress();t->setAddress(s.address,0);t->setAddress(next+denoiseHistoryRecordsOffset(),1);t->setAddress(state.check->gpuAddress(),2);t->setAddress(next,3);texture(t,ctx,s.filtered,0);
                lighting::dispatch(static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder()),pipelines,kernels[sig].checker,t,frame.width*frame.height);
                // Tag only the check actually encoded, never graph definition
                // or prepare. Later frame/view params cannot rewrite this tag.
                state.checkpoint={frame.index,s.params.viewID,s.params.width*s.params.height,s.params.historyEpoch,s.params.signalRevision,
                                  settings.atrousIterations,(s.params.flags&DENOISE_RESET)!=0,true};});}
    }
    std::array<rg::TextureRef,Signals> addSignals(rg::RenderGraph& g,std::array<rg::TextureRef,Signals> signals,rg::TextureRef motion,
                                                  rg::BufferRef surfaces,rg::BufferRef metadata,rg::BufferRef lobeGuide){
        using namespace rg;const u32 slot=frame.slot;const bool withDI=active(slot,DENOISE_SIGNAL_DI);
        const bool batch=active(slot,DENOISE_SIGNAL_GI)&&active(slot,DENOISE_SIGNAL_AO)&&settings.atrousIterations==3&&!options.lightingDenoiseEnergy&&
            options.aoAtrousIterations>=3&&!diagnosticUnbatched&&!diagnosticReference&&!diagnosticGuide4Reference;
        for(const u32 sig:Diffuse)if(active(slot,sig))signals[sig]=add(g,sig,signals[sig],motion,surfaces,{},{},batch);
        if(batch){const u32 first=withDI?0u:1u;
            g.addPass("F13 denoise diffuse atrous 2",PassType::Compute,[this,first](PassBuilder& b){
                b.read(signal[DENOISE_SIGNAL_GI].surface,Usage::ShaderRead,StageDispatch);
                for(u32 i=first;i<3;++i){const auto sig=Diffuse[i];auto& s=signal[sig];s.atrousInput[2]=s.filtered;
                    b.read(s.atrousInput[2],Usage::ShaderRead,StageDispatch);b.read(s.moments,Usage::ShaderRead,StageDispatch);
                    s.atrousOutput[2]=b.createTexture("F13 filtered diffuse "+std::to_string(sig),{Format::RGBA32Float,frame.width,frame.height});
                    s.atrousOutput[2]=b.write(s.atrousOutput[2],Usage::ShaderWrite,StageDispatch);s.filtered=s.atrousOutput[2];}
                b.setProfileShaders("denoise_atrous_diffuse4");
            },[this,first,withDI](PassContext& ctx){auto* table=diffuseTables[frame.slot];table->setAddress(signal[DENOISE_SIGNAL_GI].atrousAddress[2],0);
                table->setAddress(static_cast<MTL::Buffer*>(ctx.buffer(signal[DENOISE_SIGNAL_GI].surface))->gpuAddress(),1);
                for(u32 index=first;index<3;++index){const auto& s=signal[Diffuse[index]];
                    texture(table,ctx,s.atrousInput[2],index);texture(table,ctx,s.moments,index+3);texture(table,ctx,s.filtered,index+6);}
                auto* encoder=static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder());encoder->setComputePipelineState(pipelines.compute(diffuse4[withDI]));encoder->setArgumentTable(table);
                encoder->dispatchThreadgroups(MTL::Size::Make((frame.width+7)/8,(frame.height+7)/8,1),MTL::Size::Make(8,8,1));
            });
            for(u32 i=first;i<3;++i){const auto sig=Diffuse[i];if(options.debugLighting)addChecks(g,sig);signals[sig]=signal[sig].filtered;}
        }
        if(active(slot,DENOISE_SIGNAL_SPECULAR))signals[DENOISE_SIGNAL_SPECULAR]=add(g,DENOISE_SIGNAL_SPECULAR,signals[DENOISE_SIGNAL_SPECULAR],motion,surfaces,metadata,lobeGuide,false);
        return signals;
    }
    void bind(MetalGraphExecutor& e){for(u32 sig=0;sig<Signals;++sig){if(!active(frame.slot,sig))continue;const auto& s=signal[sig];const auto& h=histories[frame.view][sig];
        e.bindBuffer(s.previous,h.pair[s.readSide]);e.bindBuffer(s.next,h.pair[s.writeSide]);if(options.debugLighting)e.bindBuffer(s.counts,slots[frame.slot][sig].check);}}
};
DenoisePasses::DenoisePasses(MetalContext& c,PipelineCache& p,const LaunchOptions& o):impl_(std::make_unique<Impl>(c,p,o)){}
DenoisePasses::~DenoisePasses()=default;
void DenoisePasses::prepareFrame(const ShadowPasses::Frame& f,u64 geometryEpoch,const std::array<u64,4>& revisions,bool localLights,
                                u32 lobeFeatures,bool lobeGuide,const ViewChangeTracker::Change& change){impl_->prepare(f,geometryEpoch,revisions,localLights,lobeFeatures,lobeGuide,change);}
void DenoisePasses::invalidateAll(const char* reason){impl_->invalidate(reason);}
std::array<rg::TextureRef,4> DenoisePasses::addSignals(rg::RenderGraph& g,const std::array<rg::TextureRef,4>& s,rg::TextureRef m,rg::BufferRef b,rg::BufferRef metadata,rg::BufferRef lobeGuide){return impl_->addSignals(g,s,m,b,metadata,lobeGuide);}
void DenoisePasses::prewarmLobe(u32 featureMask){impl_->prewarmLobe(featureMask);}
bool DenoisePasses::lobeReady(u32 featureMask){auto& i=*impl_; // review round 1 (T3): the portable body (renderer/union_owner_readiness.h)
    return union_owners::denoiseLobeReady(i.pipelines,i.features,featureMask,[&](const char* name){return i.lobeKernelDesc(name);});}
void DenoisePasses::bindFrame(MetalGraphExecutor& e){impl_->bind(e);}u64 DenoisePasses::version()const{return impl_->graphVersion;}
bool DenoisePasses::check(u32 slot)const{if(!impl_->options.debugLighting)return true; // checks not encoded
    for(u32 sig=0;sig<Impl::Signals;++sig){if(!impl_->active(slot,sig))continue;const auto& s=impl_->slots[slot][sig];const auto& tag=s.checkpoint;
    if(!tag.scheduled||impl_->c.frameEvent()->signaledValue()<=tag.frame){std::fprintf(stderr,"DENOISE check slot %u before completed GPU frame %llu\n",slot,static_cast<unsigned long long>(tag.frame));return false;}
    const auto* words=static_cast<const u32*>(s.check->contents());
    if(impl_->diagnosticHistory&&words&&words[0]==tag.pixels&&words[6]==tag.view&&words[7]==u32(tag.frame)) {
        // Completed, existing GPU counters only: no new readback, shader or
        // history mutation. The JSON includes reset/epoch/revision and actual
        // valid/reused/max_length counts for this exact frame/view/signal.
        const auto checkpoint=completedCheckpoint(slot,sig);
        std::printf("DENOISE-HISTORY slot %u signal %u %s\n",slot,sig,checkpoint.c_str());std::fflush(stdout);
    }
    if(!words||words[0]!=tag.pixels||words[2]||words[3]||words[6]!=tag.view||words[7]!=u32(tag.frame)){if(words)std::fprintf(stderr,"DENOISE check slot %u expected %u pixels %u valid %u stateErrors %u outputErrors %u view %u/%u frame %u/%u\n",slot,tag.pixels,words[0],words[1],words[2],words[3],words[6],tag.view,words[7],u32(tag.frame));return false;}}return true;}
std::string DenoisePasses::completedCheckpoint(u32 slot,u32 sig)const{
    if(!impl_->active(slot,sig))return {};
    const auto& state=impl_->slots[slot][sig];const auto& tag=state.checkpoint;
    if(!tag.scheduled)throw std::logic_error("Denoise checkpoint was not actually encoded for this slot/signal");
    if(impl_->c.frameEvent()->signaledValue()<=tag.frame)throw std::logic_error("Denoise checkpoint read before real GPU completion");
    const auto* words=static_cast<const u32*>(state.check->contents());
    if(!words||words[0]!=tag.pixels||words[6]!=tag.view||words[7]!=u32(tag.frame))throw std::logic_error("Denoise checkpoint GPU frame/view/pixel identity mismatch");
    std::ostringstream out;out<<"{\"frame\":"<<tag.frame<<",\"view\":"<<words[6]<<",\"pixels\":"<<words[0]<<",\"valid\":"<<words[1]
        <<",\"reused\":"<<words[4]<<",\"max_length\":"<<words[5]<<",\"invalid\":"<<words[2]<<",\"invalid_output\":"<<words[3]
        <<",\"epoch\":"<<tag.epoch<<",\"revision\":"<<tag.revision<<",\"reset\":"<<(tag.reset?"true":"false")
        <<",\"atrous_iterations\":"<<tag.atrousIterations<<'}';return out.str();
}
u32 DenoisePasses::historyFrames(u32 sig)const{return impl_->registries.at(sig).get(impl_->frame.view).sample+1u;}
bool DenoisePasses::ready()const{
    for(const auto& k:impl_->kernels){
        for(auto h:{k.temporal,k.atrous,k.guide4,k.checker,k.tiled[0],k.tiled[1]})if(!impl_->pipelines.compute(h))return false;
        if(impl_->options.lightingDenoiseEnergy&&(!impl_->pipelines.compute(k.norm)||!impl_->pipelines.compute(k.energy)))return false;
    }
    return impl_->pipelines.compute(impl_->clear)&&impl_->pipelines.compute(impl_->diffuse4[0])&&impl_->pipelines.compute(impl_->diffuse4[1])&&(!impl_->options.debugHistoryCorrupt||impl_->pipelines.compute(impl_->corrupt))&&
        (impl_->options.debugReflectionCorrupt!=1||impl_->pipelines.compute(impl_->poisonNext));
}
} // namespace phosphor
