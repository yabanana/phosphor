#include "L07-base.h"
#include <random>
static double Dd(double nh,double a){double a2=a*a,d=nh*nh*(a2-1)+1;return a2/(M_PI*d*d);}
int main(){
 std::mt19937 g(1);std::uniform_real_distribution<float>U(0,1);const float3 N(0,0,1);
 printf("D conditioning: max relative error of bsdfDGGX(float N.H) against the double value of the same unit h, within theta<4a\n");
 for(float r:{0.04f,0.0447f,0.06f,0.1f,0.2f,0.5f}){float a=bsdfAlpha(r);double worst=0,worstA=0;for(int i=0;i<200000;++i){double th=4*a*U(g);float3 h(float(std::sin(th)),0,float(std::cos(th)));double nh=std::cos(th);
   double ref=Dd(nh,a);worst=std::max(worst,std::fabs(bsdfDGGX(h.z,a)-ref)/ref);worstA=std::max(worstA,std::fabs(bsdfDAniso(h.z,h.x,h.y,a,a)-ref)/ref);}
   printf(" rough %.4f alpha %.5f iso %.4f anisoform %.6f\n",r,a,worst,worstA);}
 double rec=0,recA=0,recI=0,recS=0;int bad=0;BsdfDielectricSpec sp=bsdfSpecularParams(1.7f,.8f,float3(.9f,.5f,.3f));
 BsdfIrid ir;ir.strength=1;ir.ior=1.3f;ir.thickness=400;
 for(int i=0;i<200000;++i){float3 A=sph(.02+.98*U(g),6.283*U(g)),B=sph(.02+.98*U(g),6.283*U(g));float r=.04f+.96f*U(g);float3 alb(.8f,.4f,.2f);
  auto rel=[](float a,float b){return std::fabs(double(a)-b)/std::max(1e-6,double(std::max(std::fabs(a),std::fabs(b))));};
  float3 x=evaluateLightSpec(N,A,B,1.f,alb,.3f,r,sp)*(1/B.z),y=evaluateLightSpec(N,B,A,1.f,alb,.3f,r,sp)*(1/A.z);rec=std::max(rec,rel(x.y,y.y));
  BsdfAniso an=bsdfAnisoFrame(N,float3(1,0,0),r,U(g));x=evaluateLightAniso(N,A,B,1.f,alb,.3f,sp,an)*(1/B.z);y=evaluateLightAniso(N,B,A,1.f,alb,.3f,sp,an)*(1/A.z);recA=std::max(recA,rel(x.y,y.y));
  x=evaluateLightSpec(N,A,B,1.f,alb,.3f,r,sp,ir)*(1/B.z);y=evaluateLightSpec(N,B,A,1.f,alb,.3f,r,sp,ir)*(1/A.z);recI=std::max(recI,rel(x.y,y.y));if(!std::isfinite(x.x+x.y+x.z))++bad;
  SheenParams sh{float3(1.f),bsdfSheenRoughness(r)};x=sheenLayerLight(evaluateLightSpec(N,A,B,1.f,alb,.3f,r,sp),N,A,B,sh,SheenTable)*(1/B.z);y=sheenLayerLight(evaluateLightSpec(N,B,A,1.f,alb,.3f,r,sp),N,B,A,sh,SheenTable)*(1/A.z);recS=std::max(recS,rel(x.y,y.y));}
 printf("reciprocity max rel diff: spec %.2e aniso %.2e film %.2e sheen-layer %.2e; nonfinite film %d\n",rec,recA,recI,recS,bad);
 CoatParams co{1,.1f,N};float3 A=sph(.2,0),B=sph(.9,1);printf("coat (glTF V.Nc Fresnel) f(A,B)=%.4f f(B,A)=%.4f\n",evaluateLightCoat(N,A,B,1.f,.5f,0,.5f,sp,co).x/B.z,evaluateLightCoat(N,B,A,1.f,.5f,0,.5f,sp,co).x/A.z);
 printf("pdf normalisation of reflection proposals (integral over the sphere of directions)\n");
 for(float r:{.2f,.5f,1.f})for(float nv:{.1f,.7f}){float3 V=sph(nv,.3);float a=bsdfAlpha(r);
  double hp=integrate([&](float3 L){float3 h=normalize(V+L);float nh=h.z,vh=dot(V,h);return nh>0&&vh>0?bsdfDGGX(nh,a)*nh/(4*vh):0.f;},-1,1,2000,1000);
  BsdfAniso an=bsdfAnisoFrame(N,float3(1,0,0),r,.6f);double vn=integrate([&](float3 L){return bsdfAnisoVndfPdf(an,N,V,L);},-1,1,2000,1000);
  printf(" rough %.1f NV %.1f half-vector %.4f  aniso VNDF %.4f\n",r,nv,hp,vn);}
 printf("white furnace direct (sphere of lights), dielectric base 1: ");for(float r:{.2f,.5f,1.f})for(float nv:{.1f,.5f,1.f}){float3 V=sph(std::min(nv,.9999f),0);printf("%.4f ",integrate([&](float3 L){return evaluateLight(N,V,L,1.f,1.f,0,r).x;},0,1,1500,400));}
 {double mx=0,mn=1e9;int neg=0,tot=0;float bi=0,bt=0,bc=0;for(float f0:{.04f,.17f,1.f})for(float io=1.0f;io<=2.5f;io+=.05f)for(float th=0;th<=1200;th+=10)for(float c=0;c<=1.0001f;c+=.02f){float3 F=bsdfIridFresnel(BsdfIrid{1,io,th},float3(f0),c);float m=bsdfMax3(F);++tot;if(m>1)++neg;if(m>mx){mx=m;bi=io;bt=th;bc=c;}mn=std::min(mn,double(m));}
 printf("\nthin film: max F %.4f (ior %.2f, %.0f nm, cos %.2f), F>1 (negative diffuse weight) in %d of %d grid points\n",mx,bi,bt,bc,neg,tot);}
 {double mx=0;int neg=0,tot=0;for(float io=1.0f;io<=2.5f;io+=.05f)for(float th=0;th<=1200;th+=10)for(float c=.05;c<=1.0001f;c+=.02f){float m=bsdfMax3(bsdfIridFresnel(BsdfIrid{1,io,th},float3(.04f),c));++tot;if(m>1)++neg;mx=std::max(mx,double(m));}printf("dielectric f0 .04, cos>=.05: max F %.4f, >1 in %d of %d\n",mx,neg,tot);}
 printf("\ninvalid glTF numbers kept by the loader: ior -1 -> f0 %f ; film ior 0 -> %f ; film ior .5 F(.3)= %f\n",bsdfSpecularParams(-1.f,1.f,1.f).f0.x,bsdfIridFresnel(BsdfIrid{1,0.f,400},.04f,.3f).x,bsdfIridFresnel(BsdfIrid{1,.5f,400},.04f,.3f).x);
 auto s=bsdfSpecularParams(-1.f,1.f,1.f);float3 v=evaluateLightSpec(N,sph(.7,0),sph(.6,1),1.f,.5f,0,.5f,s);printf("ior -1 light value %f\n",v.x);auto e=bsdfSpecEnvIrid(s,bsdfIridNone(),.5f,0,.5f,.7f,DfgTable);printf("ior -1 env specular %f diffuseWeight %f\n",e.specular.x,e.diffuseWeight);
}
