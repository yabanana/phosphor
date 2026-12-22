// L09: the history length kept by DENOISE_STATIONARY is a frame count, not the weight the history really has.
// Compiles the engine's own CPU mirror (src/renderer/denoise_settings.cpp). No GPU.
// Scenario "stop":  N moving frames (alpha floor temporalAlpha), then a stationary view.
// Scenario "step":  a converged stationary history, one soft change accepted by the neighbourhood test, then stationary.
// Variant  "fix":   after a non-stationary frame length = min(length, round(1/alpha)), nothing else changes.
#include "renderer/denoise_settings.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
using namespace phosphor;
static GPUDISurface receiver(){GPUDISurface s{};s.valid=1;s.depth=2;s.position[2]=-2;s.geometricNormal[2]=1;s.shadingNormal[2]=1;s.viewDirection[2]=1;s.roughness=.1f;s.instanceSlot=1;s.instanceGeneration=1;s.materialRevision=1;return s;}
static GPUSpecularSample spec(){GPUSpecularSample m{};m.flags=SPECULAR_SAMPLE_VALID|SPECULAR_SAMPLE_STOCHASTIC;m.path=REFLECTION_PATH_RT;m.hitDistance=1;return m;}
struct Run{double residual=1,variance=0;DenoiseHistory h{};};
// Impulse response gives the weight of the current frame: alpha = d(color)/d(current).
static double step(Run& r,GPUDenoiseParams p,bool fix,float current,glm::vec3 mean,glm::vec3 sigma){
    const auto s=receiver();const auto m=spec();
    const auto a=denoiseTemporal(s,glm::vec3(current),r.h,p,{},{},m,-1,mean,sigma);
    auto probe=r.h;const auto b=denoiseTemporal(s,glm::vec3(current+1),probe,p,{},{},m,-1,mean,sigma);
    const double alpha=double(b.color[0])-double(a.color[0]);
    r.h=a;if(fix&&!(p.flags&DENOISE_STATIONARY))r.h.length=std::min<u32>(r.h.length,std::max<u32>(1,u32(std::lround(1/alpha))));
    r.variance=(1-alpha)*(1-alpha)*r.variance+alpha*alpha;return alpha;}
int main(){
    DenoiseSettings settings;auto p=denoiseParameters(settings,1,1,DENOISE_SIGNAL_SPECULAR,0,1,1,false);p.maxHistory=128; // LaunchOptions::specularMaxHistory
    auto still=p;still.flags|=DENOISE_STATIONARY;auto soft=p;soft.flags|=DENOISE_SOFT_CHANGE;
    std::printf("temporalAlpha %.3f maxHistory %u\n",settings.temporalAlpha,p.maxHistory);
    for(const bool fix:{false,true}){
        Run r;for(int i=0;i<200;++i)step(r,p,fix,1,{},glm::vec3(-1));
        std::printf("%s stop: length after 200 moving frames %u | noise variance (raw=1) at stop %.4f",fix?"fix    ":"current",r.h.length,r.variance);
        double v32=0,v64=0,v128=0;for(int i=1;i<=128;++i){step(r,still,fix,1,{},glm::vec3(-1));if(i==32)v32=r.variance;if(i==64)v64=r.variance;if(i==128)v128=r.variance;}
        std::printf(" | +32 %.4f +64 %.4f +128 %.4f\n",v32,v64,v128);
    }
    for(const bool fix:{false,true}){
        Run r;for(int i=0;i<400;++i)step(r,still,fix,1,{},glm::vec3(-1));
        // radiance 1 -> 1.5, raw neighbourhood sigma .5: |old-mean|=.5 <= 2*sigma, so the soft test keeps the history
        step(r,soft,fix,1.5f,glm::vec3(1.5f),glm::vec3(.5f));const double first=(1.5-r.h.color[0])/.5;const u32 length=r.h.length;
        int f50=-1,f10=-1,f5=-1;double at64=0;for(int i=1;i<=4000;++i){step(r,still,fix,1.5f,{},glm::vec3(-1));const double e=(1.5-r.h.color[0])/.5;if(i==64)at64=e;if(f50<0&&e<=.5)f50=i;if(f10<0&&e<=.1)f10=i;if(f5<0&&e<=.05)f5=i;}
        std::printf("%s step: length %u, stale share after the change frame %.3f, after 64 frames %.3f | frames to 50%% %d, 10%% %d, 5%% %d\n",fix?"fix    ":"current",length,first,at64,f50,f10,f5);
    }
    // Reference: the same step when the camera keeps moving (alpha floor only).
    {Run r;for(int i=0;i<400;++i)step(r,p,false,1,{},glm::vec3(-1));int f10=-1;for(int i=1;i<=4000;++i){step(r,p,false,1.5f,{},glm::vec3(-1));if(f10<0&&(1.5-r.h.color[0])/.5<=.1)f10=i;}std::printf("moving camera reference: frames to 10%% %d\n",f10);}
    // Negative control: a history that was always stationary must be identical with and without the fix.
    {Run a,b;bool same=true;for(int i=0;i<300;++i){const float v=float(i%7);step(a,still,false,v,{},glm::vec3(-1));step(b,still,true,v,{},glm::vec3(-1));same&=a.h.color[0]==b.h.color[0]&&a.h.length==b.h.length;}std::printf("control always-stationary identical: %s\n",same?"PASS":"FAIL");}
}
