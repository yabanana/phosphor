#include "core/memory/tlsf_allocator.h"
#include <cstdio>
#include <algorithm>
#include <random>
using namespace phosphor;
static u64 alignUp(u64 v,u64 a){return (v+a-1)&~(a-1);}
int main(){
  const u64 MiB=1ull<<20;
  // GpuMemory::place on a fresh heap: capacity = max(page, alignUp(size, align)), then allocate(size, align)
  for(u64 page: {16*MiB, 32*MiB, 64*MiB, 128*MiB}) for(u64 align: {u64(256),u64(16384),u64(65536)}){
    u64 tried=0, fail=0, failSmall=0, small=0, firstFail=0;
    for(u64 size=1*MiB; size<=512*MiB; size+=16384){
      u64 cap=std::max(page, alignUp(size,align)); TlsfAllocator t(cap); bool ok=t.allocate(size,align).valid();
      if(size>page){++tried; fail+=!ok;} else {++small; failSmall+=!ok; if(!ok&&!firstFail) firstFail=size;}
    }
    printf("page %4llu MiB align %6llu: size>page %llu tried, %llu fail | size<=page %llu tried, %llu fail (first %llu, page-size %llu)\n",page/MiB,align,tried,fail,small,failSmall,firstFail,firstFail?page-firstFail:0);
  }
  // concrete: 2048x2048 RGBA8 with mips (about 21.34 MiB, 16 KiB aligned) on a 16 MiB page
  u64 s=alignUp(22369620,16384); TlsfAllocator t(std::max(16*MiB,s)); printf("2K RGBA8 mips %llu B on own heap: %s\n",s,t.allocate(s,16384).valid()?"placed":"NOT placed");
  // K equal resources: heaps created and bytes left empty with the present rule
  {std::vector<u64> caps; std::vector<TlsfAllocator> h; u64 standalone=0; for(int k=0;k<10;++k){bool ok=false; for(auto&x:h) if(x.allocate(s,16384).valid()){ok=true;break;} if(!ok){h.emplace_back(std::max(16*MiB,s)); ok=h.back().allocate(s,16384).valid();} if(!ok) standalone+=s;} u64 empty=0; for(auto&x:h) if(x.stats().allocationCount==0) empty+=x.capacity(); printf("10 such: heaps %zu, empty heap bytes %llu, standalone bytes %llu\n",h.size(),empty,standalone);}
  // negative control: capacity rounded to the list boundary of size+align-1
  auto boundary=[](u64 v){u64 g=(1ull<<(63-__builtin_clzll(v)))>>4; return alignUp(v,g);};
  std::mt19937_64 r(1); u64 bad=0; for(int i=0;i<200000;++i){u64 a=1ull<<(8+r()%9); u64 z=1+r()%(1ull<<30); TlsfAllocator q(boundary(z+a-1)); bad+=!q.allocate(z,a).valid();} printf("control (rounded capacity): %llu failures of 200000\n",bad);
}
