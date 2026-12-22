#pragma once
#include "gi_cache_common.h"
#include "materials/bsdf.h"
#include "reflection_lobe.h"
#include "light_visibility.h"
#include "surface_geometry.h"
#include "renderer/reflection_probe_storage.h"
#include "reflection_reduce.h"
#include "renderer/emission_pack.h"
constexpr sampler kReflectionProbeSampler(filter::linear,mip_filter::linear,address::clamp_to_edge);
inline float4x4 reflectionMatrix(constant float* m){return float4x4(float4(m[0],m[1],m[2],m[3]),float4(m[4],m[5],m[6],m[7]),float4(m[8],m[9],m[10],m[11]),float4(m[12],m[13],m[14],m[15]));}
inline float3 reflectionConstantVec(constant float* p){return float3(p[0],p[1],p[2]);}
inline float3 reflectionTangent(float3 n){return normalize(cross(abs(n.z)<.999f?float3(0,0,1):float3(0,1,0),n));}
inline float3 reflectionSampleVisibleNormal(float3 n,float3 v,float alpha,float2 u){
    const float3 t=reflectionTangent(n),b=cross(n,t);const float3 ve=float3(dot(v,t),dot(v,b),dot(v,n));
    const float3 vh=normalize(float3(alpha*ve.x,alpha*ve.y,ve.z));const float lensq=vh.x*vh.x+vh.y*vh.y;
    const float3 t1=lensq>1e-12f?float3(-vh.y,vh.x,0.0f)*rsqrt(lensq):float3(1,0,0),t2=cross(vh,t1);
    const float r=sqrt(u.x),phi=2*M_PI_F*u.y,p1=r*cos(phi);float p2=r*sin(phi);const float s=.5f*(1+vh.z);
    p2=(1-s)*sqrt(max(0.0f,1-p1*p1))+s*p2;
    const float3 nh=p1*t1+p2*t2+sqrt(max(0.0f,1-p1*p1-p2*p2))*vh;
    const float3 ne=normalize(float3(alpha*nh.x,alpha*nh.y,max(0.0f,nh.z)));
    return t*ne.x+b*ne.y+n*ne.z;
}
inline float3 reflectionSpecularBRDF(GPUDISurface s,float3 wi){
    float3 n=normalize(diVec(s.shadingNormal)),v=normalize(diVec(s.viewDirection));float nl=dot(n,wi),nv=dot(n,v);
    if(nl<=0||nv<=0||dot(v+wi,v+wi)<1e-20f)return 0;float3 h=normalize(v+wi);float nh=saturate(dot(n,h)),vh=saturate(dot(v,h));
    return bsdfBaseSpecular(nl,nv,nh,vh,bsdfBaseF0(diVec(s.albedo),saturate(s.metallic)),bsdfAlpha(s.roughness));
}
struct ReflectionDirection {float3 direction,weight;float pdf;bool valid,error;float coatShare;};
inline ReflectionDirection reflectionDirection(GPUDISurface s,float2 u){
    ReflectionDirection out{};float3 n=diVec(s.shadingNormal),v=diVec(s.viewDirection);
    if(!s.valid)return out;if(!all(isfinite(n))||!all(isfinite(v))||dot(n,n)<=0||dot(v,v)<=0){out.error=true;return out;}
    n=normalize(n);v=normalize(v);float3 t=reflectionTangent(n),b=cross(n,t);
    float a=bsdfAlpha(s.roughness),a2=a*a,c=sqrt((1-u.x)/(1+(a2-1)*u.x)),r=sqrt(max(0.0f,1-c*c)),phi=2*M_PI_F*u.y;
    float3 h=t*(r*cos(phi))+b*(r*sin(phi))+n*c;float vh=dot(v,h);if(vh<=0)return out;
    out.direction=reflect(-v,h);out.pdf=bsdfDGGX(c,a)*c/(4*vh);
    out.valid=all(isfinite(out.direction))&&isfinite(out.pdf)&&out.pdf>0;if(!out.valid)out.error=true;
    if(out.valid&&dot(n,out.direction)>0){out.weight=reflectionSpecularBRDF(s,out.direction)*dot(n,out.direction)/out.pdf;
        if(!all(isfinite(out.weight))||any(out.weight<0)){out.error=true;out.weight=0;}}
    return out;
}
#ifdef PHOSPHOR_REFL_LOBE
// F15.1 (ticket 11): the anisotropic lobe frame of the primary surface (unit n).
inline BsdfAniso reflectionAnisoFrame(GPUDISurface s, float3 n, ReflectionLobe lobe) {
    return bsdfAnisoFrame(n, lobe.anisoDirection, s.roughness, lobe.anisoStrength);
}
// Sample weight f * cos / pdf of the (single) lobe for the sampled direction; same clamps as reflectionSpecularBRDF.
inline float3 reflectionLobeWeight(GPUDISurface s, float3 wi, float pdf, ReflectionLobe lobe) {
    const float3 n = normalize(diVec(s.shadingNormal)), v = normalize(diVec(s.viewDirection));
    const float nl = dot(n, wi), nv = dot(n, v);
    if (nl <= 0 || nv <= 0 || dot(v + wi, v + wi) < 1e-20f) return 0;
    const float3 h = normalize(v + wi);
    const float nh = saturate(dot(n, h)), vh = saturate(dot(v, h)), a = bsdfAlpha(s.roughness);
    const float3 Fd = bsdfSpecFresnel(lobe.spec, vh);
    // F15.1 (ticket 11): the anisotropic D V of the primary lobe frame (the same expression as the DI and resolve lobes).
    const float dv = lobe.aniso ? bsdfAnisoDV(reflectionAnisoFrame(s, n, lobe), v, wi, h, nl, nv, nh)
                                : bsdfDGGX(nh, a) * bsdfVSmithGGXCorrelated(nv, nl, a);
    const float3 f = dv * bsdfSpecColorIrid(lobe.spec, lobe.irid, Fd, diVec(s.albedo), saturate(s.metallic), vh); // F15.1 ticket 12: the film at the sampled V.H
    return f * lobe.sheenScale * nl / pdf; // F15.1 ticket 10: the view-only sheen albedo scaling (1 without sheen)
}
// GGX half-vector proposal density of one lobe (normal n, alpha a) for the direction wi: D(n.h) n.h / (4 v.h), 0 outside the lobe's hemisphere.
inline float reflectionLobePdf(float3 n, float3 v, float3 wi, float a) {
    const float3 h = normalize(v + wi);
    const float nh = dot(n, h), vh = dot(v, h);
    return (nh > 0 && vh > 0) ? bsdfDGGX(nh, a) * nh / (4 * vh) : 0.0f;
}
// Proposal density of the BASE lobe: the anisotropic visible-normal density with anisotropy, the GGX half-vector density otherwise.
inline float reflectionBasePdf(GPUDISurface s, float3 n, float3 v, float3 wi, ReflectionLobe lobe) {
    return lobe.aniso ? bsdfAnisoVndfPdf(reflectionAnisoFrame(s, n, lobe), n, v, wi) : reflectionLobePdf(n, v, wi, bsdfAlpha(s.roughness));
}
// Two-lobe weight: ((1 - c F_c) f_base cos + c F_c D Vis_c cos_c) / (P_c pdf_c + (1 - P_c) pdf_b), the one-sample MIS estimator
// of the coated specular BSDF.  `s` is the primary surface (base roughness, base normal).  `coatShare` returns the coat term's
// share of the BSDF value at this direction (the emitter-ownership lobe is drawn from it, reflectionOwnerSurface).
inline float3 reflectionCoatWeight(GPUDISurface s, float3 wi, ReflectionLobe lobe, thread float& coatShare) {
    const float3 n = normalize(diVec(s.shadingNormal)), v = normalize(diVec(s.viewDirection)), nc = lobe.coatNormal;
    const float ab = bsdfAlpha(s.roughness), ac = bsdfAlpha(lobe.coatRoughness);
    const float pdf = lobe.pCoat * reflectionLobePdf(nc, v, wi, ac) + (1.0f - lobe.pCoat) * reflectionBasePdf(s, n, v, wi, lobe);
    coatShare = 0.0f;
    if (!(pdf > 0)) return 0;
    float3 base = 0;
    float coat = 0;
    const float nl = dot(n, wi), nv = dot(n, v), fc = bsdfCoatFresnel(abs(dot(nc, v)));
    if (nl > 0 && nv > 0 && dot(v + wi, v + wi) >= 1e-20f) {
        const float3 h = normalize(v + wi);
        const float nh = saturate(dot(n, h)), vh = saturate(dot(v, h));
        const float3 Fd = bsdfSpecFresnel(lobe.spec, vh);
        const float dv = lobe.aniso ? bsdfAnisoDV(reflectionAnisoFrame(s, n, lobe), v, wi, h, nl, nv, nh)
                                    : bsdfDGGX(nh, ab) * bsdfVSmithGGXCorrelated(nv, nl, ab);
        base = (1.0f - lobe.coatFactor * fc) * lobe.sheenScale * (dv *
                                                bsdfSpecColorIrid(lobe.spec, lobe.irid, Fd, diVec(s.albedo), saturate(s.metallic), vh)) * nl;
    }
    const float ncl = dot(nc, wi), ncv = max(dot(nc, v), 1e-4f);
    if (ncl > 0 && dot(v + wi, v + wi) >= 1e-20f) {
        const float3 h = normalize(v + wi);
        coat = lobe.coatFactor * fc * bsdfCoatSpecular(ncl, ncv, saturate(dot(nc, h)), ac) * ncl;
    }
    const float baseLuminance = dot(base, float3(.2126f, .7152f, .0722f));
    coatShare = (coat + baseLuminance) > 0 ? coat / (coat + baseLuminance) : lobe.pCoat;
    return (base + coat) / pdf;
}
// Emitter ownership (decision 06): the coat lobe's DI/RT emitter share uses the coat roughness, the base lobe's the base roughness.
// The RT-or-fallback decision, the emission share of the fallback and the regularisation floor of one sample use the roughness of
// an OWNER lobe drawn with the coat's share of the BSDF value at the sampled direction (uOwner uniform in [0,1)); the expected
// RT-owned fraction is then (f_c g(r_c) + f_b g(r_b)) / (f_c + f_b), each lobe owned by its own roughness (a mixture's RT/DI split
// would otherwise follow the SAMPLED lobe, not the lobe that carries the value).
inline GPUDISurface reflectionOwnerSurface(GPUDISurface s, ReflectionLobe lobe, float coatShare, float uOwner) {
    lobe.sampleCoat = lobe.coat && uOwner < coatShare;
    return reflectionLobeSurface(s, lobe);
}
// GGX proposal of reflectionDirection (same stream of random numbers, same direction and pdf); the weight of an
// extended pixel uses the extended lobe colour instead of Schlick(f0), with the same finite-clamp rule.  For a coated pixel the
// direction comes from the lobe picked by reflectionLobePick, and weight and pdf are those of the two-lobe mixture.
// F15.1 (ticket 11): the proposal of the anisotropic base lobe, visible-normal sampling (Heitz 2018).  The density is that of the direction
// at the recomputed half vector (bsdfAnisoVndfPdf), the same value the coat mixture evaluates; weight and validity follow
// reflectionDirection (a proposal below the horizon contributes zero to the estimator).
inline ReflectionDirection reflectionDirectionAniso(GPUDISurface s, float2 u, ReflectionLobe lobe) {
    ReflectionDirection out{};float3 n=diVec(s.shadingNormal),v=diVec(s.viewDirection);
    if(!s.valid)return out;if(!all(isfinite(n))||!all(isfinite(v))||dot(n,n)<=0||dot(v,v)<=0){out.error=true;return out;}
    n=normalize(n);v=normalize(v);
    const BsdfAniso an=reflectionAnisoFrame(s,n,lobe);
    const float3 h=bsdfAnisoSampleVndf(an,n,v,u);if(dot(v,h)<=0)return out;
    out.direction=reflect(-v,h);out.pdf=bsdfAnisoVndfPdf(an,n,v,out.direction);
    // A sample in the extreme tail of the visible-normal density (n.h or v.h of the recomputed half vector rounds to <= 0) has density 0:
    // it contributes zero to the estimator (like the rejected proposal of reflectionDirection), it is not an error.
    if(!all(isfinite(out.direction))||!isfinite(out.pdf)){out.error=true;return out;}
    out.valid=out.pdf>0;
    return out;
}
// F15 closure (transport): the reflection branch of a TRANSMISSIVE pixel (isotropic base lobe, no coat) draws its half vector from the visible-normal
// density like the refraction branch (reflectionRefractSample), so the one-sample estimator's weights stay bounded by the branch probability floor
// (1/32) times a Fresnel/G1 factor <= 1.  The D(h) n.h proposal weighs F V 4 (v.h)(n.l) / (n.h): unbounded at grazing views.  pdf = D G1(v) / (4 n.v).
inline ReflectionDirection reflectionDirectionVndf(GPUDISurface s, float2 u) {
    ReflectionDirection out{};
    float3 n = diVec(s.shadingNormal), v = diVec(s.viewDirection);
    if (!s.valid) return out;
    if (!all(isfinite(n)) || !all(isfinite(v)) || dot(n, n) <= 0 || dot(v, v) <= 0) { out.error = true; return out; }
    n = normalize(n); v = normalize(v);
    const float a = bsdfAlpha(s.roughness), nv = dot(n, v);
    const float3 h = reflectionSampleVisibleNormal(n, v, a, u);
    if (dot(v, h) <= 0 || !(nv > 0)) return out;
    out.direction = reflect(-v, h);
    const float g1 = 2.0f * nv / (nv + sqrt(a * a + (1.0f - a * a) * nv * nv));
    out.pdf = bsdfDGGX(dot(n, h), a) * g1 / (4.0f * nv);
    out.valid = all(isfinite(out.direction)) && isfinite(out.pdf) && out.pdf > 0;
    if (!out.valid) { out.error = true; return out; }
    if (dot(n, out.direction) > 0) {
        out.weight = reflectionSpecularBRDF(s, out.direction) * dot(n, out.direction) / out.pdf;
        if (!all(isfinite(out.weight)) || any(out.weight < 0)) { out.error = true; out.weight = 0; }
    }
    return out;
}
// The Fresnel-chosen branch probability of a transmissive pixel evaluated at the half vector the refraction proposal draws from `u` (a function of u
// only: the estimator stays unbiased for any p(u), and p follows the F(v.h) the sample weights carry instead of F(n.v), whose mismatch let a tail
// sample reach 1 / (1 - p) = 32).  A smooth interface (alpha at the floor) has h = n: the value of the guide's pReflect.
inline float reflectionTransmissiveSelect(GPUDISurface s, float2 u, ReflectionLobe lobe) {
    float3 n = diVec(s.shadingNormal), v = diVec(s.viewDirection);
    if (!s.valid || !all(isfinite(n)) || !all(isfinite(v)) || dot(n, n) <= 0 || dot(v, v) <= 0) return lobe.pReflect;
    n = normalize(n); v = normalize(v);
    const float a = bsdfAlpha(s.roughness);
    const float3 h = a <= phosphor::kTransmissionSmoothAlpha ? n : reflectionSampleVisibleNormal(n, v, a, u);
    const float vh = dot(v, h);
    if (!(vh > 0)) return lobe.pReflect;
    const float fe = bsdfMax3(bsdfSpecFresnel(lobe.spec, saturate(vh)));
    const float tw = (1.0f - fe) * lobe.transFactor * (1.0f - saturate(s.metallic)) * bsdfMax3(max(diVec(s.albedo), 0.0f));
    return phosphor::transmissionSelect(fe, tw);
}
inline ReflectionDirection reflectionDirectionLobe(GPUDISurface s, float2 u, ReflectionLobe lobe) {
    ReflectionDirection out = (lobe.aniso && !(lobe.coat && lobe.sampleCoat)) ? reflectionDirectionAniso(s, u, lobe)
                              : (lobe.trans && !lobe.coat) ? reflectionDirectionVndf(s, u)
                                                           : reflectionDirection(reflectionLobeSurface(s, lobe), u);
    if (!lobe.extended || !out.valid || out.error) return out;
    if (lobe.coat) {
        const float3 nc = lobe.coatNormal, v = normalize(diVec(s.viewDirection)), n = normalize(diVec(s.shadingNormal));
        // The mixture pdf is evaluated at the recomputed half vector; a sample in the extreme tail of its lobe (n.h rounds to
        // <= 0) has density 0 in both lobes: it contributes zero to the estimator, it is not an error.
        const float mixture = lobe.pCoat * reflectionLobePdf(nc, v, out.direction, bsdfAlpha(lobe.coatRoughness)) +
                              (1.0f - lobe.pCoat) * reflectionBasePdf(s, n, v, out.direction, lobe);
        if (mixture > 0) {
            out.pdf = mixture;
            out.weight = reflectionCoatWeight(s, out.direction, lobe, out.coatShare);
        } else { out.weight = 0; out.coatShare = 0; }
        if (!all(isfinite(out.weight)) || any(out.weight < 0)) { out.error = true; out.weight = 0; }
    } else if (dot(normalize(diVec(s.shadingNormal)), out.direction) > 0) {
        out.weight = reflectionLobeWeight(s, out.direction, out.pdf, lobe);
        if (!all(isfinite(out.weight)) || any(out.weight < 0)) { out.error = true; out.weight = 0; }
    }
    return out;
}
#endif
inline float reflectionRTWeight(float roughness,constant GPUReflectionParams& p){return (p.flags&REFLECTION_ENABLE_RT)?1-smoothstep(p.rtRoughnessLow,p.rtRoughnessHigh,roughness):0;}

inline bool reflectionProbeDirection(GPUReflectionProbe p,float3 point,float3 direction,thread float3& corrected,thread float& weight){
    // F13.5 (CPU mirror reflectionProbeWeight/Parallax): full weight inside the
    // geometry-fitted projection box, its faces included, fading to the
    // environment over blendDistance outside it.
    const float3 lo=diVec(p.boxMin),hi=diVec(p.boxMax);if(!p.enabled||p.blendDistance<=0)return false;
    const float3 outside=max(max(lo-point,point-hi),0.0f);weight=saturate(1-max(max(outside.x,outside.y),outside.z)/p.blendDistance);
    if(!(weight>0))return false;
    float exit=INFINITY;for(uint i=0;i<3;++i)if(abs(direction[i])>1e-8f)exit=min(exit,((direction[i]>0?hi[i]:lo[i])-point[i])/direction[i]);
    exit=max(exit,0.0f);corrected=point+direction*exit-diVec(p.capturePosition);
    if(!isfinite(exit)||!all(isfinite(corrected))||dot(corrected,corrected)<1e-20f)return false;corrected=normalize(corrected);return true;
}
// F13.1 (CPU mirror reflectionFallbackEmissionShare): share of a geometry
// emitter's specular lobe that a non-RT reflection path keeps for this receiver.
inline float reflectionFallbackEmissionShare(constant GPUReflectionParams& p,float roughness){
    if(!(p.flags&REFLECTION_EXCLUDE_DI_EMISSION))return 1.0f;
    if((p.flags&REFLECTION_ENABLE_RT)||!(p.flags&REFLECTION_DI_EMITTER_BAND))return 0.0f;
    return 1.0f-smoothstep(p.rtRoughnessLow,p.rtRoughnessHigh,roughness);}
// Probe texels carry the captured emission luminance in alpha (F13.1); the
// emitted part of a filtered texel is estimated with the texel's own chroma.
inline float reflectionProbeLuminance(float3 c){return dot(c,float3(.2126f,.7152f,.0722f));}
inline float3 reflectionProbeRadiance(float3 point,float3 direction,float roughness,bool prefiltered,
    constant GPUReflectionParams& p,const device GPUReflectionProbe* probes,texturecube_array<float> atlas,thread uint& path){
    float3 sum=0;float total=0;path=REFLECTION_PATH_ENVIRONMENT;
    if(p.flags&REFLECTION_ENABLE_PROBES)for(uint i=0;i<p.probeCount;++i){const GPUReflectionProbe probe=probes[i];float3 corrected;float weight;
        if(reflectionProbeDirection(probe,point,direction,corrected,weight)){if(p.flags&REFLECTION_DEBUG_NO_PARALLAX)corrected=direction;const float lod=prefiltered?roughness*max(probe.mipCount-1,0.0f):0;
            const float4 texel=atlas.sample(kReflectionProbeSampler,corrected,probe.cubeIndex,level(lod));float3 L=texel.rgb;
            const float keep=reflectionFallbackEmissionShare(p,roughness),luminance=reflectionProbeLuminance(L);
            if(keep<1.0f&&luminance>0&&texel.a>0)L-=(1.0f-keep)*L*saturate(texel.a/luminance);
            if(all(isfinite(L))&&all(L>=0)){sum+=L*weight;total+=weight;}}
    }
    if(total>0){path=REFLECTION_PATH_PROBE;float coverage=saturate(total);return (sum/total)*coverage+reflectionConstantVec(p.environment)*(1-coverage);}
    return reflectionConstantVec(p.environment);
}
#ifdef PHOSPHOR_REFL_LOBE
// F15.1 (ticket 13): the declared --rt off transmitted radiance of a transmissive pixel (decision 09): the probe/environment radiance along the
// refracted direction (a closed volume bends once through the shading normal, a thin-walled surface does not), weighted by
// (1 - E) t (1 - metallic) tint T with E the split-sum albedo of the dielectric layer and T the Beer-Lambert absorption over the volume's
// thickness hint (the only path length available without RT).  Deterministic: the weight is the closed form tools/f15_transmission_reference.py
// `declared` evaluates.  The stochastic RT transport owns the refraction when RT is on (reflectionRefractSample).
inline float3 reflectionDeclaredTransmission(GPUDISurface s,ReflectionLobe lobe,constant GPUReflectionParams& p,const device GPUReflectionProbe* probes,
    texturecube_array<float> atlas,thread uint& path){
    path=REFLECTION_PATH_NONE;if(!lobe.trans||!s.valid)return 0;
    float3 n=diVec(s.shadingNormal),v=diVec(s.viewDirection);if(!all(isfinite(n))||!all(isfinite(v))||dot(n,n)<=0||dot(v,v)<=0)return 0;
    n=normalize(n);v=normalize(v);const float nv=max(dot(n,v),1e-4f);
    const float diffuseWeight=bsdfSpecEnvIrid(lobe.spec,lobe.irid,diVec(s.albedo),saturate(s.metallic),lobe.envRoughness,nv,phosphor::DfgTable).diffuseWeight;
    const bool volume=lobe.transThickness>0;
    const float3 absorption=volume?bsdfVolumeAbsorption(lobe.transAttenuationColor,lobe.transAttenuationDistance,lobe.transThickness):float3(1.0f);
    float3 direction=-v;if(volume){const float3 refracted=refract(-v,n,1.0f/lobe.transIor);if(dot(refracted,refracted)>0)direction=normalize(refracted);}
    const float3 L=reflectionProbeRadiance(diVec(s.position),direction,s.roughness,true,p,probes,atlas,path);
    return bsdfTransmissionEnvWeight(lobe.transFactor,saturate(s.metallic),diffuseWeight,diVec(s.albedo),absorption,
        bsdfAboveBase(lobe.coatFactor,lobe.coatNormal,v,lobe.sheenScale))*L;
}
#endif
struct ReflectionSSRHit {uint pixel;float distance;float3 point;bool valid;};
inline bool reflectionSSRPoint(float3 origin,float3 direction,float distance,constant GPUReflectionParams& p,
    texture2d<float,access::read> depth,thread ReflectionSSRHit& hit,thread float& delta){
    const float3 point=origin+direction*distance;const float4 clip=reflectionMatrix(p.viewProjection)*float4(point,1);
    if(!all(isfinite(clip))||clip.w<=0)return false;const float2 uv=(clip.xy/clip.w)*float2(.5f,-.5f)+.5f;
    if(any(uv<0)||any(uv>=1))return false;const uint2 pixel=uint2(uv*float2(p.width,p.height));
    // Integer logical pixels, never normalized against a larger F8 backing.
    const float z=depth.read(pixel).x;if(!isfinite(z)||z<=0||z>1)return false;
    const float2 ndc=(float2(pixel)+.5f)*float2(2,-2)/float2(p.width,p.height)+float2(-1,1);
    const float4 world=reflectionMatrix(p.inverseViewProjection)*float4(ndc,z,1);if(!all(isfinite(world))||abs(world.w)<1e-20f)return false;
    hit.point=world.xyz/world.w;hit.pixel=pixel.y*p.width+pixel.x;hit.distance=length(hit.point-origin);
    delta=-(reflectionMatrix(p.view)*float4(point,1)).z+(reflectionMatrix(p.view)*float4(hit.point,1)).z;return isfinite(delta);
}
inline ReflectionSSRHit reflectionSSR(float3 origin,float3 direction,constant GPUReflectionParams& p,texture2d<float,access::read> depth,float roughness=0.0f){
    ReflectionSSRHit hit{};hit.pixel=~0u;float previous=0;bool front=false;
    if(!(p.flags&REFLECTION_ENABLE_SSR))return hit;
    // Rough lobes reflect a blurred image: march fewer steps above the RT band
    // (ssrRoughSteps at roughness 1, 0 keeps the full count everywhere).
    const uint full=clamp(p.ssrSteps,2u,512u);
    const uint count=p.ssrRoughSteps?uint(mix(float(full),float(clamp(p.ssrRoughSteps,2u,full)),smoothstep(p.rtRoughnessHigh,1.0f,roughness))+.5f):full;
    for(uint step=1;step<=count;++step){float f=float(step)/float(count),distance=p.maxDistance*f*f,delta;
        ReflectionSSRHit candidate{};if(!reflectionSSRPoint(origin,direction,distance,p,depth,candidate,delta)){previous=distance;front=false;continue;}
        if(front&&delta>=0){float low=previous,high=distance;for(uint j=0;j<min(p.ssrBinarySteps,16u);++j){float m=(low+high)*.5f,md;ReflectionSSRHit mid;
            if(!reflectionSSRPoint(origin,direction,m,p,depth,mid,md)||md<0)low=m;else{high=m;candidate=mid;}}
            float last;if(reflectionSSRPoint(origin,direction,high,p,depth,candidate,last)&&last>=0&&last<=p.ssrThickness){candidate.valid=true;return candidate;}}
        previous=distance;front=delta<0;
    }return hit;
}
inline GPUSpecularSample reflectionEmpty(){GPUSpecularSample s{};s.secondarySlot=~0u;return s;}
inline GPUSpecularSample reflectionFallback(GPUDISurface surface,ReflectionDirection direction,
    constant GPUReflectionParams& p,const device GPUDISurface* surfaces,const device GPURadianceCacheEntry* cache,
    constant GPUProbeGridParams& gi,const device GPUReflectionProbe* probes,
    texture2d<float,access::read> baseRadiance,texture2d<float,access::read> depth,texturecube_array<float> probeAtlas){
    GPUSpecularSample out=reflectionEmpty();if(direction.error){out.flags|=SPECULAR_SAMPLE_ERROR;return out;}
    if(!surface.valid)return out;
    out.flags|=SPECULAR_SAMPLE_VALID|SPECULAR_SAMPLE_STOCHASTIC;
    // A rejected NDF proposal (e.g. V.H <=0) contributes zero to the same
    // estimator. Keep that zero in history, rather than resetting its mean.
    if(!direction.valid)return out;
    for(uint i=0;i<3;++i)out.direction[i]=direction.direction[i];out.proposalSolidAngle=direction.pdf;
    if(!any(direction.weight>0))return out;float3 L;
    const auto hit=reflectionSSR(diVec(surface.position),direction.direction,p,depth,surface.roughness);
    if(hit.valid&&surfaces[hit.pixel].valid){const GPUDISurface secondary=surfaces[hit.pixel];out.path=REFLECTION_PATH_SSR;out.hitDistance=hit.distance;
        out.secondarySlot=secondary.instanceSlot;out.secondaryGeneration=secondary.instanceGeneration;
        // The SSR source omits emission when DI integrates emitters (pre-
        // compose) and the cached outgoing radiance includes it: both keep
        // exactly the fallback's share of the hit receiver's emission.
        const float share=reflectionFallbackEmissionShare(p,surface.roughness);const float3 emission=unpackEmission3(secondary.pad[1]);
        if((p.flags&REFLECTION_ENABLE_CACHE)&&giCacheLookup(hit.point,diVec(secondary.geometricNormal),-direction.direction,gi,cache,L)){out.path=REFLECTION_PATH_CACHE;
            if(p.flags&REFLECTION_EXCLUDE_DI_EMISSION)L=max(L-(1.0f-share)*emission,0.0f);}
        else{L=baseRadiance.read(uint2(hit.pixel%p.width,hit.pixel/p.width)).rgb;if(p.flags&REFLECTION_EXCLUDE_DI_EMISSION)L+=share*emission;}
    }else L=reflectionProbeRadiance(diVec(surface.position),direction.direction,surface.roughness,false,p,probes,probeAtlas,out.path);
    float3 result=L*direction.weight;if(!all(isfinite(L))||any(L<0)||!all(isfinite(result))||any(result<0)){out.flags|=SPECULAR_SAMPLE_ERROR;result=0;}
    for(uint i=0;i<3;++i)out.radiance[i]=result[i];return out;
}
