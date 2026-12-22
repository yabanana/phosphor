// CPU probe of the real BSDF headers: see L07-run.sh. lights.inc is the text of the light functions of shaders/material_shading.h (lines 134-445).
#include <metal_stdlib>
#include "renderer/ms_table.h"
#include "materials/bsdf.h"
using namespace phosphor;
#include "lights.inc"
#include <cstdio>
#include <functional>
static float3 sph(double mu,double ph){double s=std::sqrt(std::max(0.0,1-mu*mu));return float3(float(s*std::cos(ph)),float(s*std::sin(ph)),float(mu));}
// (1/pi)*integral over directions of f(L) (f already carries the cosine), i.e. reflected radiance under unit radiance = sum f dw
static double integrate(std::function<double(float3)> f,double lo,double hi,int nm=400,int np=400){double s=0;for(int i=0;i<nm;++i)for(int j=0;j<np;++j){double mu=lo+(hi-lo)*(i+.5)/nm;s+=f(sph(mu,2*M_PI*(j+.5)/np));}return s*(hi-lo)*2*M_PI/(double(nm)*np);}
