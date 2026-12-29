#pragma once
#include <cmath>
#include <algorithm>
#include <cstdint>
#define constant
#define device
#define thread
#ifndef M_PI_F
#define M_PI_F 3.14159265358979323846f
#endif
typedef unsigned int uint;
struct float2 { float x=0,y=0; float2()=default; explicit float2(float v):x(v),y(v){} float2(float a,float b):x(a),y(b){} };
struct float3 { float x=0,y=0,z=0; float3()=default; float3(float v):x(v),y(v),z(v){} float3(double v):float3(float(v)){} float3(int v):float3(float(v)){} float3(float a,float b,float c):x(a),y(b),z(c){} };
#define OP(o) inline float3 operator o(float3 a,float3 b){return {a.x o b.x,a.y o b.y,a.z o b.z};}
OP(+) OP(-) OP(*) OP(/)
#undef OP
inline float2 operator*(float2 a,float b){return {a.x*b,a.y*b};} inline float2 operator+(float2 a,float2 b){return {a.x+b.x,a.y+b.y};}
inline float3 operator-(float3 a){return {-a.x,-a.y,-a.z};}
inline float3& operator+=(float3&a,float3 b){a=a+b;return a;} inline float3& operator*=(float3&a,float3 b){a=a*b;return a;}
struct bool3{bool x,y,z;};
inline bool all(bool3 b){return b.x&&b.y&&b.z;} inline bool any(bool3 b){return b.x||b.y||b.z;}
namespace metal {
using std::sqrt;using std::exp;using std::log;using std::sin;using std::cos;using std::acos;using std::atan2;using std::pow;using std::abs;using std::isfinite; inline float rsqrt(float v){return 1.0f/std::sqrt(v);}



inline float3 pow(float3 a,float3 b){return {std::pow(a.x,b.x),std::pow(a.y,b.y),std::pow(a.z,b.z)};}
inline float3 exp(float3 a){return {std::exp(a.x),std::exp(a.y),std::exp(a.z)};} inline float3 cos(float3 a){return {std::cos(a.x),std::cos(a.y),std::cos(a.z)};}
inline float3 sqrt(float3 a){return {std::sqrt(a.x),std::sqrt(a.y),std::sqrt(a.z)};}

inline float max(float a,float b){return std::fmax(a,b);} inline float max(float a,double b){return std::fmax(a,float(b));} inline float min(float a,float b){return std::fmin(a,b);}
inline float3 max(float3 a,float3 b){return {max(a.x,b.x),max(a.y,b.y),max(a.z,b.z)};} inline float3 min(float3 a,float3 b){return {min(a.x,b.x),min(a.y,b.y),min(a.z,b.z)};}
inline uint max(uint a,uint b){return a>b?a:b;} inline uint min(uint a,uint b){return a<b?a:b;}
inline float clamp(float v,float a,float b){return min(max(v,a),b);} inline float3 clamp(float3 v,float a,float b){return {clamp(v.x,a,b),clamp(v.y,a,b),clamp(v.z,a,b)};}
inline float saturate(float v){return clamp(v,0,1);}
inline float mix(float a,float b,float t){return a+(b-a)*t;} inline float3 mix(float3 a,float3 b,float3 t){return a+(b-a)*t;}
inline float dot(float3 a,float3 b){return a.x*b.x+a.y*b.y+a.z*b.z;} inline float length(float3 a){return std::sqrt(dot(a,a));}
inline float3 normalize(float3 a){return a*(1.0f/length(a));} inline float3 cross(float3 a,float3 b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
inline float3 reflect(float3 i,float3 n){return i-2.0f*dot(n,i)*n;}
inline float smoothstep(float a,float b,float x){float t=saturate((x-a)/(b-a));return t*t*(3-2*t);}
inline bool3 isfinite(float3 v){return {std::isfinite(v.x),std::isfinite(v.y),std::isfinite(v.z)};}
inline float3 select(float3 a,float3 b,bool3 c){return {c.x?b.x:a.x,c.y?b.y:a.y,c.z?b.z:a.z};}
namespace precise{using metal::exp;using metal::cos;using metal::sin;using metal::sqrt;using metal::pow;using metal::log;}
}
inline float3& operator/=(float3&a,float3 b){a=a/b;return a;}
#define CMP(o) inline bool3 operator o(float3 a,float3 b){return {a.x o b.x,a.y o b.y,a.z o b.z};}
CMP(<) CMP(<=) CMP(>) CMP(>=) CMP(==) CMP(!=)
