// GpuMemory::place + standalone fallback, real TlsfAllocator, for the DirectLightingPasses::Impl::reserve order (3 slots, 4 views).
#include "renderer/gpu_types.h"
#include "renderer/denoise_history_layout.h"
#include "core/memory/tlsf_allocator.h"
#include <cstdio>
#include <vector>
#include <algorithm>
using namespace phosphor; constexpr u64 M=1u<<20;
struct Sim{ u64 page; bool fix; std::vector<TlsfAllocator> h; std::vector<u64> caps; u64 alone=0,req=0;
 void add(u64 b){ const u64 al=256; b=(b+al-1)/al*al; req+=b; if(fix && TlsfAllocator(page).allocate(b,al).valid()==false){alone+=b;return;}
  for(auto&t:h) if(t.allocate(b,al).valid()) return; const u64 c=std::max(page,b); h.emplace_back(c); caps.push_back(c); if(!h.back().allocate(b,al).valid()) alone+=b; }
 void print(const char*n){u64 cap=0,used=0,empty=0; for(size_t i=0;i<h.size();++i){cap+=caps[i];used+=h[i].stats().usedBytes; if(h[i].stats().allocationCount==0)empty+=caps[i];}
  printf("  %-26s requested %.0f MiB, heaps %.0f (used %.0f, wholly empty %.0f), standalone %.0f, total %.0f = %.2fx\n",n,double(req)/M,double(cap)/M,double(used)/M,double(empty)/M,double(alone)/M,double(cap+alone)/M,double(cap+alone)/double(req));}};
static void di(Sim&s,u64 p){ for(int i=0;i<3;++i){s.add(p*sizeof(GPUDISurface));for(int k=0;k<3;++k)s.add(p*sizeof(GPUDIReservoir));} for(int v=0;v<4;++v){s.add(p*sizeof(GPUDIReservoir));s.add(p*sizeof(GPUDISurface));} }
static void gi(Sim&s,u64 p){ for(int i=0;i<13;++i) s.add(p*sizeof(GPUGiReservoir)); }
int main(){ struct{const char*n;u64 p;}r[]={{"1280x720",1280*720},{"1920x1080",1920*1080},{"3840x2160",3840*2160}};
 for(auto&x:r){ printf("%s, page 128 MiB\n",x.n); for(bool fix:{false,true}){ Sim a{128*M,fix}; di(a,x.p); a.print(fix?"DI, B":"DI, now"); Sim b{128*M,fix}; di(b,x.p); gi(b,x.p); b.print(fix?"DI + GI ReSTIR, B":"DI + GI ReSTIR, now"); } } }
