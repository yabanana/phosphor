#include "renderer/gpu_types.h"
#include "renderer/denoise_history_layout.h"
#include "core/memory/tlsf_allocator.h"
#include <cstdio>
#include <algorithm>
using namespace phosphor;
int main(){ const u64 M=1u<<20, page=128*M; struct R{const char*n;u64 b;}; 
 struct Res{const char*n;u64 w,h;} res[]={{"1280x720",1280,720},{"1920x1080",1920,1080},{"2560x1440",2560,1440},{"3200x1800",3200,1800},{"3840x2160",3840,2160}};
 for(auto&r:res){ u64 p=r.w*r.h; R rs[]={{"GPUDISurface",p*sizeof(GPUDISurface)},{"GPUDIReservoir",p*sizeof(GPUDIReservoir)},{"GPUGiReservoir",p*sizeof(GPUGiReservoir)},{"GPUShadowSurface",p*sizeof(GPUShadowSurface)},{"GPUShadowHistory",p*sizeof(GPUShadowHistory)},{"GPUSpecularSample",p*sizeof(GPUSpecularSample)},{"GPULobeGuide",p*sizeof(GPULobeGuide)},{"denoise diffuse",denoiseHistoryBytes(p,false)},{"denoise specular",denoiseHistoryBytes(p,true)}};
  printf("%s\n",r.n); for(auto&x:rs){ if(x.b+255<=page) {TlsfAllocator t(page); if(t.allocate(x.b,256).valid())continue;} u64 cap=std::max(page,(x.b+255)/256*256); TlsfAllocator t(cap); printf("   %-18s %llu B/px  %.1f MiB  heap %.1f MiB placed=%d\n",x.n,(unsigned long long)(x.b/p),double(x.b)/M,double(cap)/M,t.allocate(x.b,256).valid()); } }
 printf("GPUInstance %zu\n",sizeof(GPUInstance)); }