#include "L07-base.h"
int main(){
 const float3 N(0,0,1);const float3 white(1.0f);
 BsdfDielectricSpec sp=bsdfSpecularParams(1.5f,1.0f,white);
 printf("A coated clear glass, environment (resolve 1190-1245,1322; t=1, metallic 0, base 1, base rough 0.1, coat 1 rough 0.1)\n NV   current  attenuated\n");
 double w=0,meanc=0,meanf=0;
 for(int i=0;i<100;++i){float nv=(i+.5f)/100;BsdfSpecEnv e=bsdfSpecEnvIrid(sp,bsdfIridNone(),white,0,0.1f,nv,DfgTable);
  float fc=bsdfCoatFresnel(nv),att=1-fc;float coat=fc*bsdfCoatEnvAlbedo(0.1f,nv,DfgTable);float tr=bsdfTransmissionEnvWeight(1,0,e.diffuseWeight,white,white).x;
  double cur=e.specular.x*att+coat+tr,fix=(e.specular.x+tr)*att+coat;meanc+=2*nv*cur/100;meanf+=2*nv*fix/100;w=std::max(w,cur);
  if(i==5||i==10||i==20||i==30||i==50||i==70||i==99)printf(" %.3f %.4f %.4f\n",nv,cur,fix);}
 printf(" max current %.4f; cosine mean current %.4f attenuated %.4f\n",w,meanc,meanf);
 printf("A2 no coat control: ");{float nv=.3f;BsdfSpecEnv e=bsdfSpecEnvIrid(sp,bsdfIridNone(),white,0,0.1f,nv,DfgTable);printf("%.5f\n",e.specular.x+bsdfTransmissionEnvWeight(1,0,e.diffuseWeight,white,white).x);}
 printf("A3 sheen S=1 rough .5 over clear glass, NV .3: ");{float nv=.3f;BsdfSpecEnv e=bsdfSpecEnvIrid(sp,bsdfIridNone(),white,0,0.1f,nv,DfgTable);float E=bsdfSheenE(.5f,nv,SheenTable),tr=e.diffuseWeight;printf("current %.4f scaled %.4f\n",e.specular.x*(1-E)+E+tr,(e.specular.x+tr)*(1-E)+E);}
 printf("B thin subsurface + transmission, direct lights: sphere-integrated reflected+transmitted, rough .5, base 1, colour 1\n  t    w    front   back    total | (1-t) rule: front back(thin) back(glass) total\n");
 float3 V=sph(.7,0);
 for(float t:{0.f,.5f,1.f})for(float ww:{0.f,.5f,1.f}){BsdfThin th;th.weight=ww;th.color=white;
  // current code: material_shading.h 1106-1133 (thinResolved iff subsurface active, so w=0 -> the diffuseT path)
  double front=integrate([&](float3 L){return ww>0?evaluateLightThin(N,V,L,white,white,0,.5f,sp,th).x:evaluateLightSpec(N,V,L,white,white,0,.5f,sp,bsdfIridNone(),1-t).x;},0,1);
  double glass=integrate([&](float3 L){return bsdfThinGlassTransmitted(sp,t,0,white,N,V,L,bsdfAlpha(.5f)).x;},-1,0);
  double thinb=integrate([&](float3 L){return evaluateLightThin(N,V,L,white,white,0,.5f,sp,th).x;},-1,0);
  double back=t>0?glass:thinb;
  double rf=integrate([&](float3 L){return evaluateLightSpec(N,V,L,white,white,0,.5f,sp,bsdfIridNone(),(1-ww)*(1-t)).x;},0,1);
  double rb=(1-t)*thinb;
  printf(" %.1f  %.1f  %.4f  %.4f  %.4f | %.4f %.4f %.4f  %.4f\n",t,ww,front,back,front+back,rf,rb,glass,rf+rb+glass);}
 printf("C thin transmitted lobe at V.H=1, w=1: DI (bsdfThinTransmitted) vs resolve (bsdfThinTransmittedSpec), x pi\n");
 struct{const char*n;float ior,s;}c[]={{"default",1.5f,1},{"ior 2.4",2.4f,1},{"specular 0",1.5f,0},{"ior 0",0,1}};
 BsdfThin th;th.weight=1;th.color=white;
 for(auto&k:c){auto s=bsdfSpecularParams(k.ior,k.s,white);printf(" %-10s DI %.4f resolve %.4f\n",k.n,bsdfThinTransmitted(th,1,0).x*M_PI_F,bsdfThinTransmittedSpec(s,bsdfIridNone(),th,1,0).x*M_PI_F);}
}
