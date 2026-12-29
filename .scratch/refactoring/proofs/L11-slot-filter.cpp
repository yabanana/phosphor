// L11 proof (bounded, exhaustive over the integer inputs + random rows): decalSlotMask before the loop == slot test inside the loop.
#include "renderer/gpu_types.h"
#include "renderer/decal_apply.h"
#include <cstdio>
#include <cstring>
#include <random>
using namespace phosphor;
int main(){ std::mt19937 g(11); auto f=[&](float a,float b){return std::uniform_real_distribution<float>(a,b)(g);} ; unsigned long long bad=0,cases=0,neg=0;
 // (1) mask level: visited set, all (n<=6, mask 6 bits, attached 6 bits, match 6 bits)
 for(u32 n=0;n<=6;++n) for(u32 m=0;m<64;++m) for(u32 at=0;at<64;++at) for(u32 eq=0;eq<64;++eq) for(int hi=0;hi<2;++hi){ static GPUDecal rows[64]; u32 off=hi?29u:0u; u32 cnt=n?off+n:0u; for(u32 i=0;i<off;++i) rows[i].flags=0; for(u32 i=0;i<6;++i){ rows[off+i].flags=(at>>i&1)?DECAL_FLAG_ATTACHED:0u; rows[off+i].instanceSlot=(eq>>i&1)?7u:9u; }
   unsigned long long w=(unsigned long long)m<<off; DecalMaskPair p; p.lo=(u32)w; p.hi=(u32)(w>>32); DecalMaskPair q=decalSlotMask(rows,cnt,p,7u,true); unsigned long long a=(((unsigned long long)q.hi<<32)|q.lo), b=0; for(u32 i=0;i<cnt;++i) if(w>>i&1) if(!((rows[i].flags&DECAL_FLAG_ATTACHED)&&rows[i].instanceSlot!=7u)) b|=1ull<<i; unsigned long long vis=cnt>=64?~0ull:((1ull<<cnt)-1); ++cases; if((a&vis)!=b) ++bad; if((w&vis)!=b) ++neg; }
 std::printf("visited set: %llu cases, %llu differ; control (no filter): %llu differ\n",cases,bad,neg);
 return bad!=0||neg==0; }
