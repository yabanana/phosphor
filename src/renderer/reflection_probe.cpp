#include "renderer/reflection_probe.h"
#include "renderer/dfg_table.h"
#include <glm/gtc/type_ptr.hpp>
#include "renderer/cull_math.h"
#include "renderer/transparent_candidates.h"
#include <glm/gtc/matrix_transform.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace phosphor {
namespace {
glm::vec3 v3(const float* p){return {p[0],p[1],p[2]};}bool finite(glm::vec3 p){return std::isfinite(p.x)&&std::isfinite(p.y)&&std::isfinite(p.z);}
float radicalInverse(u32 v){v=(v<<16)|(v>>16);v=((v&0x55555555u)<<1)|((v&0xaaaaaaaau)>>1);v=((v&0x33333333u)<<2)|((v&0xccccccccu)>>2);v=((v&0x0f0f0f0fu)<<4)|((v&0xf0f0f0f0u)>>4);v=((v&0x00ff00ffu)<<8)|((v&0xff00ff00u)>>8);return float(v)*2.3283064365386963e-10f;}
}
void reflectionProbeStaticSlots(std::span<const GPUInstance> instances,std::span<const GPUTransformNode> nodes,
                                std::span<const u32> motionSlots,std::vector<u32>& output) {
    if(nodes.size()!=instances.size())throw std::invalid_argument("Probe hierarchy extent mismatch");
    std::vector<u8> moving(instances.size(),0);
    for(u32 slot:motionSlots){if(slot>=instances.size())throw std::invalid_argument("Probe motion slot outside scene");moving[slot]=1;}
    output.clear();
    for(u32 slot=0;slot<instances.size();++slot) {
        u32 current=slot;bool eligible=false;
        for(u32 level=0;level<SCENE_MAX_LEVELS;++level) {
            const auto& instance=instances[current];const auto& node=nodes[current];
            if(!(instance.flags&INSTANCE_FLAG_VALID)||!(instance.flags&INSTANCE_FLAG_VISIBLE)||!(instance.flags&INSTANCE_FLAG_STATIC)||moving[current])break;
            if(node.depth==0){eligible=true;break;}
            if(node.depth>=SCENE_MAX_LEVELS||node.parentSlot>=instances.size()||nodes[node.parentSlot].depth+1!=node.depth)break;
            current=node.parentSlot;
        }
        if(eligible)output.push_back(slot);
    }
}
std::vector<ReflectionProbeDraw> reflectionProbeDraws(
    std::span<const GPUInstance> instances, std::span<const GPUMaterial> materials, u32 meshCount, std::span<const u32> slots) {
    std::vector<ReflectionProbeDraw> draws;
    draws.reserve(slots.size());
    for (u32 slot : slots) {
        const GPUInstance& instance = instances[slot];
        if (instance.meshIndex >= meshCount || instance.materialIndex >= materials.size()) continue;
        const CullClass cull = static_cast<CullClass>(candidateCullClass(instance.flags, materials[instance.materialIndex].flags));
        draws.push_back({slot, instance.meshIndex, cull});
    }
    return draws;
}
std::optional<ReflectionProbeBounds> reflectionProbeWorldBounds(std::span<const GPUInstance> instances,
    std::span<const MeshLocalBounds> meshes,std::span<const float> worlds,std::span<const u32> selection) {
    if(worlds.size()!=instances.size()*16)throw std::invalid_argument("Probe world matrix extent mismatch");
    glm::vec3 low(std::numeric_limits<float>::infinity()),high(-std::numeric_limits<float>::infinity());bool any=false;
    const auto add=[&](u32 slot) {
        if(slot>=instances.size())throw std::invalid_argument("Probe selection outside scene");
        const auto& instance=instances[slot];if(!(instance.flags&INSTANCE_FLAG_VALID)||!(instance.flags&INSTANCE_FLAG_VISIBLE)||instance.meshIndex>=meshes.size())return;
        const auto* world=worlds.data()+size_t(slot)*16;
        if(!std::all_of(world,world+16,[](float x){return std::isfinite(x);}))throw std::invalid_argument("Nonfinite probe world matrix");
        const auto& box=meshes[instance.meshIndex];
        if(!finite(box.minimum)||!finite(box.maximum)||glm::any(glm::greaterThan(box.minimum,box.maximum)))throw std::invalid_argument("Invalid probe mesh bounds");
        const glm::mat4 m=glm::make_mat4(world);
        for(u32 corner=0;corner<8;++corner){
            const glm::vec3 local(corner&1u?box.maximum.x:box.minimum.x,corner&2u?box.maximum.y:box.minimum.y,corner&4u?box.maximum.z:box.minimum.z);
            const glm::vec3 p=glm::vec3(m*glm::vec4(local,1));if(!finite(p))throw std::invalid_argument("Invalid probe world bounds");
            low=glm::min(low,p);high=glm::max(high,p);}
        any=true;
    };
    if(selection.empty())for(u32 slot=0;slot<instances.size();++slot)add(slot);else for(u32 slot:selection)add(slot);
    return any?std::optional(ReflectionProbeBounds{low,high}):std::nullopt;
}
ReflectionProbeBounds reflectionProbePlacementBox(ReflectionProbeBounds box){
    for(u32 i=0;i<3;++i){
        if(box.maximum[i]>box.minimum[i])continue;
        const float low=box.minimum[i]-ReflectionProbeMinHalfExtent,high=box.maximum[i]+ReflectionProbeMinHalfExtent;
        box.minimum[i]=high>low?low:std::nextafter(box.minimum[i],-std::numeric_limits<float>::infinity());
        box.maximum[i]=high>low?high:std::nextafter(box.maximum[i],std::numeric_limits<float>::infinity());
    }
    return box;
}
bool validReflectionProbe(const GPUReflectionProbe& p){return p.enabled&&finite(v3(p.boxMin))&&finite(v3(p.boxMax))&&finite(v3(p.capturePosition))&&
    glm::all(glm::greaterThan(v3(p.boxMax),v3(p.boxMin)))&&glm::all(glm::greaterThanEqual(v3(p.capturePosition),v3(p.boxMin)))&&glm::all(glm::lessThanEqual(v3(p.capturePosition),v3(p.boxMax)))&&
    std::isfinite(p.blendDistance)&&p.blendDistance>0&&std::isfinite(p.mipCount)&&p.mipCount>=1&&p.mipCount<=16&&std::floor(p.mipCount)==p.mipCount;}
float reflectionProbeWeight(const GPUReflectionProbe& p,glm::vec3 x){if(!validReflectionProbe(p)||!finite(x))return 0;
    const auto out=glm::max(glm::max(v3(p.boxMin)-x,x-v3(p.boxMax)),glm::vec3(0));
    return std::clamp(1.f-std::max({out.x,out.y,out.z})/p.blendDistance,0.f,1.f);}
glm::vec3 reflectionProbeDominantDirection(glm::vec3 n,glm::vec3 r,float roughness){
    const float a=roughness*roughness,k=(1.0f-a)*(std::sqrt(1.0f-a)+a);
    return glm::normalize(glm::mix(n,r,k));
}
std::optional<glm::vec3> reflectionProbeParallax(const GPUReflectionProbe& p,glm::vec3 x,glm::vec3 d){
    if(!validReflectionProbe(p)||!finite(x)||!finite(d)||glm::dot(d,d)<=0||!(reflectionProbeWeight(p,x)>0))return std::nullopt;
    d=glm::normalize(d);float exit=std::numeric_limits<float>::infinity();for(u32 i=0;i<3;++i)if(std::abs(d[i])>1e-8f)exit=std::min(exit,((d[i]>0?p.boxMax[i]:p.boxMin[i])-x[i])/d[i]);
    exit=std::max(exit,0.f); // outside the box (fade band): no backward projection
    const auto corrected=x+d*exit-v3(p.capturePosition);return std::isfinite(exit)&&glm::dot(corrected,corrected)>1e-20f?std::optional(glm::normalize(corrected)):std::nullopt;
}
glm::vec3 reflectionCubeDirection(u32 face,glm::vec2 uv){const auto p=uv*2.f-1.f;switch(face){case 0:return glm::normalize(glm::vec3(1,-p.y,-p.x));case 1:return glm::normalize(glm::vec3(-1,-p.y,p.x));case 2:return glm::normalize(glm::vec3(p.x,1,p.y));case 3:return glm::normalize(glm::vec3(p.x,-1,-p.y));case 4:return glm::normalize(glm::vec3(p.x,-p.y,1));case 5:return glm::normalize(glm::vec3(-p.x,-p.y,-1));default:return {};}}
std::optional<CubeCoordinate> reflectionCubeCoordinate(glm::vec3 d){if(!finite(d)||glm::dot(d,d)<=0)return std::nullopt;const auto a=glm::abs(d);u32 face;glm::vec2 uv;
    if(a.x>=a.y&&a.x>=a.z){face=d.x>=0?0:1;uv={d.x>=0?-d.z:d.z,-d.y};uv/=a.x;}
    else if(a.y>=a.z){face=d.y>=0?2:3;uv={d.x,d.y>=0?d.z:-d.z};uv/=a.y;}
    else{face=d.z>=0?4:5;uv={d.z>=0?d.x:-d.x,-d.y};uv/=a.z;}return CubeCoordinate{face,uv*.5f+.5f};}
glm::mat4 reflectionProbeViewProjection(const GPUReflectionProbe& p,u32 face,float near,float far){if(!validReflectionProbe(p)||face>5||near<=0||far<=near)throw std::invalid_argument("invalid probe capture");
    const auto center=v3(p.capturePosition),forward=reflectionCubeDirection(face,{.5f,.5f});const glm::vec3 up=face==2?glm::vec3(0,0,1):face==3?glm::vec3(0,0,-1):glm::vec3(0,-1,0);
    // Reverse-Z zero-to-one, matching the engine. Independent of GLM depth mode.
    glm::mat4 projection(0);projection[0][0]=1;projection[1][1]=-1;projection[2][2]=near/(far-near);projection[2][3]=-1;projection[3][2]=far*near/(far-near);
    return projection*glm::lookAtRH(center,center+forward,up);
}
glm::vec3 reflectionProbePrefilter(glm::vec3 n,float roughness,u32 count,ProbeRadiance source,void* user){if(!source||!count||!finite(n)||glm::dot(n,n)<=0||!std::isfinite(roughness)||roughness<0||roughness>1)return {};
    n=glm::normalize(n);const auto t=glm::normalize(glm::cross(std::abs(n.z)<.999f?glm::vec3(0,0,1):glm::vec3(0,1,0),n)),b=glm::cross(n,t);
    if(roughness==0)return source(n,user);const float a=std::max(roughness*roughness,.002f),a2=a*a;glm::vec3 sum(0);float weights=0;
    for(u32 i=0;i<count;++i){const float u=(float(i)+.5f)/count,v=radicalInverse(i),c=std::sqrt((1-u)/(1+(a2-1)*u)),r=std::sqrt(std::max(0.f,1-c*c)),phi=6.28318530718f*v;
        const auto h=t*(r*std::cos(phi))+b*(r*std::sin(phi))+n*c,l=glm::reflect(-n,h);const float nl=std::max(0.f,glm::dot(n,l));sum+=source(l,user)*nl;weights+=nl;}
    return weights>0?sum/weights:glm::vec3(0);
}
glm::vec3 reflectionProbeContribution(const GPUDISurface& s,glm::vec3 L){
    if(!s.valid||!finite(L)||!finite(v3(s.shadingNormal))||!finite(v3(s.viewDirection))||glm::dot(v3(s.shadingNormal),v3(s.shadingNormal))<=0||glm::dot(v3(s.viewDirection),v3(s.viewDirection))<=0||!std::isfinite(s.roughness))return {};
    const float nv=std::max(0.f,glm::dot(glm::normalize(v3(s.shadingNormal)),glm::normalize(v3(s.viewDirection))));
    const glm::vec2 ab(dfgTableLookup(nv,s.roughness,0),dfgTableLookup(nv,s.roughness,1)); // F13.5 tabulated DFG
    const auto f0=glm::mix(glm::vec3(.04f),v3(s.albedo),std::clamp(s.metallic,0.f,1.f));
    const auto weight=f0*ab.x+ab.y;
    // The table is physical (A+B <= 1); the bound only guards interpolation.
    // Preserve nonfinite weight so the caller can observe invalid source data.
    return glm::max(L,glm::vec3(0))*(finite(weight)?glm::clamp(weight,glm::vec3(0),glm::vec3(1)):weight);
}
} // namespace phosphor
