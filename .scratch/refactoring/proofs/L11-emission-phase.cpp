// L11 probe: birth schedule of today's clock (floor(rate * sum dt) - emitted) against a phase accumulator (phase += rate * dt; n = floor(phase); phase -= n).
#include <cmath>
#include <cstdio>
#include <algorithm>
int main(){ const float rates[]={2,3,6,12,60,100,600,900,1024,1200,6000,16384,32768,524288}; const float dt=1.0f/60.0f;
 for(float r:rates){ double t=0,ph=0; unsigned long long a=0,b=0; int diff=0; long long mx=0; for(int i=0;i<36000;++i){ t+=dt; unsigned long long ta=(unsigned long long)std::floor((double)r*t); unsigned na=(unsigned)(ta-a); a=ta; ph+=(double)r*dt; double n=std::floor(ph); ph-=n; b+=(unsigned long long)n; diff+=na!=(unsigned)n; mx=std::max(mx,std::llabs((long long)a-(long long)b)); } std::printf("rate %8.0f: steps with a different count %d of 36000, max cumulative difference %lld birth(s)\n",r,diff,mx); } }
