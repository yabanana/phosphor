#include "L07-base.h"
#include <random>
#include <string>
static float3 vndf(float3 v,float a,float2 u){BsdfAniso an;an.t=float3(1,0,0);an.b=float3(0,1,0);an.at=an.ab=a;return bsdfAnisoSampleVndf(an,float3(0,0,1),v,u);}
int main(){std::mt19937 g(7);std::uniform_real_distribution<float>U(0,1);const float3 N(0,0,1);
 printf("isotropic base lobe, white metal: share of samples with N.L>0 and V.H>0, mean and std dev of f cos/pdf, max weight; 1e6 samples\n");
 for(float r:{.2f,.35f,.5f,.75f,1.f})for(float nv:{.1f,.3f,.7f,1.f}){float3 V=sph(std::min(nv,.99999f),.4);float a=bsdfAlpha(r);double m[2]={},q[2]={},mx[2]={};int ok[2]={};const int K=1000000;
  for(int i=0;i<K;++i){float2 u(U(g),U(g));for(int k=0;k<2;++k){float3 h;if(k==0){float a2=a*a,c=std::sqrt((1-u.x)/(1+(a2-1)*u.x)),s=std::sqrt(std::max(0.f,1-c*c)),p=2*M_PI_F*u.y;h=float3(s*std::cos(p),s*std::sin(p),c);}else h=vndf(V,a,u);
    float vh=metal::dot(V,h);if(vh<=0)continue;float3 L=metal::reflect(-V,h);if(L.z<=0)continue;++ok[k];float nh=h.z;
    float pdf=k==0?bsdfDGGX(nh,a)*nh/(4*vh):bsdfDGGX(nh,a)*(2*nv/(nv+std::sqrt(a*a+(1-a*a)*nv*nv)))/(4*nv);
    double w=bsdfBaseSpecular(L.z,V.z,nh,vh,float3(1.f),a).x*L.z/pdf;m[k]+=w;q[k]+=w*w;mx[k]=std::max(mx[k],w);}}
  auto sd=[&](int k){return std::sqrt(q[k]/K-(m[k]/K)*(m[k]/K));};
  printf(" r %.2f NV %.1f  NDF use %.3f mean %.4f sd %.3f max %6.1f | VNDF use %.3f mean %.4f sd %.3f max %.3f\n",r,nv,ok[0]/double(K),m[0]/K,sd(0),mx[0],ok[1]/double(K),m[1]/K,sd(1),mx[1]);}
 int neg=0;double mn=0;const int T=3000000;BsdfDielectricSpec sp=bsdfSpecularParams(1.5f,1.f,1.f);for(int i=0;i<T;++i){float3 A=sph(U(g),6.283*U(g)),B=sph(U(g),6.283*U(g));BsdfIrid ir;ir.strength=1;ir.ior=1+1.5f*U(g);ir.thickness=100+900*U(g);float3 c=evaluateLightSpec(N,A,B,1.f,1.f,0,.04f+.96f*U(g),sp,ir);double m=std::min(c.x,std::min(c.y,c.z));if(m<0){++neg;mn=std::min(mn,m);}}
 printf("film: negative radiance in %d of %d random (V,L), minimum %.5f\n",neg,T,mn);
}