#pragma once
// Included inside the exact-maths region of material_shading.h; the includer provides materials/bsdf.h.
static float3 evaluateLight(float3 N, float3 V, float3 L, float3 radiance, float3 albedo, float metallic,
                            float roughness) {
    const float3 H = normalize(V + L);
    const float NdotL = saturate(dot(N, L));
    const float NdotV = max(dot(N, V), 1e-4);
    const float NdotH = saturate(dot(N, H));
    const float VdotH = saturate(dot(V, H));
    if (NdotL <= 0.0) {
        return float3(0.0);
    }

    const BsdfBaseLobes lobes =
        bsdfBaseEval(NdotL, NdotV, NdotH, VdotH, albedo, metallic, bsdfAlpha(roughness), 1.0f);
    return (lobes.diffuse + lobes.specular) * radiance * NdotL;
}

// F13: the sun is a disk of uniform radiance and angular radius r (the same
// disk shadows, reflections and the reference use). Returns the irradiance-
// normalised term, (1/Omega) * integral over the disk of `lobe` (f_s cos) of
// a lobe of width `alpha` peaking at `axis`.
// Where the lobe is wide or far from the disk, the point evaluation already
// equals the integral; elsewhere a deterministic uniform solid-angle
// quadrature (golden-angle spiral) is used at the pixel centre.
template <typename Lobe>
static auto sunDiskIntegrate(float3 axis, float3 L, float angularRadius, float alpha, Lobe lobe) -> decltype(lobe(L)) {
    const float separation = acos(clamp(dot(axis, L), -1.0f, 1.0f));
    const bool narrow = alpha < 0.05f && separation < 4.0f * angularRadius + 16.0f * alpha;
    const uint count = !narrow ? 1u : (alpha < 2.0f * angularRadius ? 128u : 32u);
    const float3 t = normalize(cross(abs(L.z) < 0.999f ? float3(0, 0, 1) : float3(0, 1, 0), L)), b = cross(L, t);
    const float oneMinusCos = 1.0f - cos(angularRadius);
    decltype(lobe(L)) sum(0.0f);
    for (uint k = 0; k < count; ++k) {
        float3 Lk = L;
        if (count > 1u) {
            const float z = 1.0f - (float(k) + 0.5f) / float(count) * oneMinusCos, s = sqrt(max(0.0f, 1.0f - z * z));
            const float phi = 2.39996323f * float(k);
            Lk = t * (s * cos(phi)) + b * (s * sin(phi)) + L * z;
        }
        sum += lobe(Lk);
    }
    return sum / float(count);
}

struct SunBaseSpecular {
    float3 N, V, f0;
    float NdotV, a;
    float3 operator()(float3 L) const {
        const float NdotL = saturate(dot(N, L));
        if (NdotL <= 0.0f) return float3(0.0);
        const float3 H = normalize(V + L);
        return bsdfBaseSpecular(NdotL, NdotV, saturate(dot(N, H)), saturate(dot(V, H)), f0, a) * NdotL;
    }
};
static float3 sunDiskSpecular(float3 N, float3 V, float3 L, float3 albedo, float metallic, float roughness,
                              float angularRadius) {
    const float a = bsdfAlpha(roughness);
    const SunBaseSpecular lobe{N, V, bsdfBaseF0(albedo, metallic), max(dot(N, V), 1e-4), a};
    return sunDiskIntegrate(reflect(-V, N), L, angularRadius, a, lobe);
}

// F15.1: the same two functions for a material with KHR_materials_ior/specular (bsdf.h, section
// "KHR_materials_ior + KHR_materials_specular"); the base versions above stay untouched.
static float3 evaluateLightSpec(float3 N, float3 V, float3 L, float3 radiance, float3 albedo, float metallic,
                                float roughness, BsdfDielectricSpec spec, BsdfIrid irid = bsdfIridNone(), float diffuseScale = 1.0f) {
    const float3 H = normalize(V + L);
    const float NdotL = saturate(dot(N, L));
    const float NdotV = max(dot(N, V), 1e-4);
    const float NdotH = saturate(dot(N, H));
    const float VdotH = saturate(dot(V, H));
    if (NdotL <= 0.0) {
        return float3(0.0);
    }
    // F15.1 (ticket 12): with a film the Fresnel is evaluated at this sample's V.H (bsdfSpecEvalIrid; no film = bsdfSpecEval's expression).
    const float a = bsdfAlpha(roughness);
    const BsdfBaseLobes lobes = bsdfSpecEvalIrid(spec, irid, bsdfDGGX(NdotH, a) * bsdfVSmithGGXCorrelated(NdotV, NdotL, a), VdotH, albedo, metallic);
    return (lobes.diffuse * diffuseScale + lobes.specular) * radiance * NdotL; // ticket 13: the diffuse base of a transmissive material is mixed by 1 - t
}

struct SunSpecSpecular {
    float3 N, V, albedo;
    float metallic, NdotV, a;
    BsdfDielectricSpec spec;
    BsdfIrid irid;
    float3 operator()(float3 L) const {
        const float NdotL = saturate(dot(N, L));
        if (NdotL <= 0.0f) return float3(0.0);
        const float3 H = normalize(V + L);
        const float NdotH = saturate(dot(N, H)), VdotH = saturate(dot(V, H));
        return bsdfDGGX(NdotH, a) * bsdfVSmithGGXCorrelated(NdotV, NdotL, a) *
               bsdfSpecColorIrid(spec, irid, bsdfSpecFresnel(spec, VdotH), albedo, metallic, VdotH) * NdotL;
    }
};
static float3 sunDiskSpecularSpec(float3 N, float3 V, float3 L, float3 albedo, float metallic, float roughness,
                                  float angularRadius, BsdfDielectricSpec spec, BsdfIrid irid = bsdfIridNone()) {
    const float a = bsdfAlpha(roughness);
    const SunSpecSpecular lobe{N, V, albedo, metallic, max(dot(N, V), 1e-4), a, spec, irid};
    return sunDiskIntegrate(reflect(-V, N), L, angularRadius, a, lobe);
}

// F15.1 (ticket 16): subsurface thin mode (bsdf.h).  A light on the FRONT hemisphere sees the reflected lobes with the diffuse scaled
// by 1 - w; a light on the BACK hemisphere lights the visible face through the transmitted lobe w (1 - F(V.H)) color / pi |N.L|.
// `spec` is the dielectric of the extended path (the default f0 0.04, f90 1 for a thin-only material).  `diffuseT` = 1 - transmission:
// the thin lobe is part of the diffuse base, so it shares the base with the transmitted glass lobe.
static float3 evaluateLightThin(float3 N, float3 V, float3 L, float3 radiance, float3 albedo, float metallic, float roughness,
                                BsdfDielectricSpec spec, BsdfThin thin, float diffuseT) {
    const float3 H = normalize(V + L);
    const float NdotLs = dot(N, L);
    const float NdotV = max(dot(N, V), 1e-4);
    if (NdotLs > 0.0f) {
        const float NdotL = saturate(NdotLs);
        const float NdotH = saturate(dot(N, H));
        const float VdotH = saturate(dot(V, H));
        const float a = bsdfAlpha(roughness);
        const BsdfBaseLobes lobes = bsdfSpecEval(spec, NdotL, NdotV, NdotH, VdotH, albedo, metallic, a);
        return (lobes.diffuse * bsdfThinReflectScale(thin) * diffuseT + lobes.specular) * radiance * NdotL;
    }
    if (NdotLs < 0.0f && dot(V + L, V + L) > 1e-20f)
        return bsdfThinTransmitted(thin, saturate(dot(V, H)), metallic) * diffuseT * radiance * (-NdotLs);
    return float3(0.0);
}
// The sun of a thin material: reflected and transmitted terms at the disk centre (the diffuse rule), the specular lobe over the disk.
static float3 sunThinDiffuse(float3 N, float3 V, float3 L, float3 albedo, float metallic, BsdfDielectricSpec spec, BsdfThin thin, float diffuseT) {
    const float NdotLs = dot(N, L);
    if (!(dot(V + L, V + L) > 1e-20f)) return float3(0.0);
    const float VdotH = saturate(dot(V, normalize(V + L)));
    if (NdotLs > 0.0f) return bsdfSpecDiffuse(bsdfSpecFresnel(spec, VdotH), metallic, albedo) * bsdfThinReflectScale(thin) * diffuseT * NdotLs;
    if (NdotLs < 0.0f) return bsdfThinTransmitted(thin, VdotH, metallic) * diffuseT * (-NdotLs);
    return float3(0.0);
}

// F15.1 (ticket 11): KHR_materials_anisotropy.  The ior/specular dielectric (or the metal) with the anisotropic D V of bsdf.h in place
// of the isotropic GGX; the same two functions as evaluateLightSpec / sunDiskSpecularSpec otherwise.
static float3 evaluateLightAniso(float3 N, float3 V, float3 L, float3 radiance, float3 albedo, float metallic,
                                 BsdfDielectricSpec spec, BsdfAniso an, BsdfIrid irid = bsdfIridNone(), float diffuseScale = 1.0f) {
    const float3 H = normalize(V + L);
    const float NdotL = saturate(dot(N, L));
    const float NdotV = max(dot(N, V), 1e-4);
    const float NdotH = saturate(dot(N, H));
    const float VdotH = saturate(dot(V, H));
    if (NdotL <= 0.0) {
        return float3(0.0);
    }
    const BsdfBaseLobes lobes = bsdfSpecEvalIrid(spec, irid, bsdfAnisoDV(an, V, L, H, NdotL, NdotV, NdotH), VdotH, albedo, metallic);
    return (lobes.diffuse * diffuseScale + lobes.specular) * radiance * NdotL;
}
// Sun disk of an anisotropic lobe: the disk rule keys on the NARROWEST axis alpha_b = alpha and on the reflection axis of the
// isotropic lobe about N (the anisotropic lobe is only wider along T'): alpha >= 0.05 evaluates the lobe at the disk centre (the
// reference's rule).
struct SunAnisoSpecular {
    float3 N, V, albedo;
    float metallic, NdotV;
    BsdfDielectricSpec spec;
    BsdfAniso an;
    BsdfIrid irid;
    float3 operator()(float3 L) const {
        const float NdotL = saturate(dot(N, L));
        if (NdotL <= 0.0f) return float3(0.0);
        const float3 H = normalize(V + L);
        const float NdotH = saturate(dot(N, H)), VdotH = saturate(dot(V, H));
        return bsdfAnisoDV(an, V, L, H, NdotL, NdotV, NdotH) *
               bsdfSpecColorIrid(spec, irid, bsdfSpecFresnel(spec, VdotH), albedo, metallic, VdotH) * NdotL;
    }
};
static float3 sunDiskSpecularAniso(float3 N, float3 V, float3 L, float3 albedo, float metallic, float angularRadius,
                                   BsdfDielectricSpec spec, BsdfAniso an, BsdfIrid irid = bsdfIridNone()) {
    const SunAnisoSpecular lobe{N, V, albedo, metallic, max(dot(N, V), 1e-4), spec, an, irid};
    return sunDiskIntegrate(reflect(-V, N), L, angularRadius, an.ab, lobe);
}

// F15.1 (ticket 09): KHR_materials_clearcoat.  The coat lobe c F_c D Vis (bsdf.h) over the layered material: the
// material terms carry the pixel-wide attenuation 1 - c F_c(|V.Nc|), the coat term its own cosine max(Nc.L, 0).
struct CoatParams {
    float factor;    // c
    float roughness; // clamped [0.04, 1]
    float3 normal;   // Nc
};
inline float coatAttenuation(CoatParams coat, float3 V) {
    return bsdfAboveBase(coat.factor, coat.normal, V, 1.0f);
}
// The coat lobe alone for one light, irradiance-normalised: c F_c D Vis max(Nc.L, 0).
static float coatLobeLight(float3 V, float3 L, CoatParams coat) {
    const float ncl = saturate(dot(coat.normal, L));
    if (!(ncl > 0.0f)) return 0.0f;
    const float3 H = normalize(V + L);
    const float ncv = max(dot(coat.normal, V), 1e-4f);
    const float fc = bsdfCoatFresnel(abs(dot(coat.normal, V)));
    return coat.factor * fc * bsdfCoatSpecular(ncl, ncv, saturate(dot(coat.normal, H)), bsdfAlpha(coat.roughness)) * ncl;
}

static float3 evaluateLightCoat(float3 N, float3 V, float3 L, float3 radiance, float3 albedo, float metallic, float roughness,
                                BsdfDielectricSpec spec, CoatParams coat, BsdfIrid irid = bsdfIridNone(), float diffuseScale = 1.0f) {
    return evaluateLightSpec(N, V, L, radiance, albedo, metallic, roughness, spec, irid, diffuseScale) * coatAttenuation(coat, V) +
           coatLobeLight(V, L, coat) * radiance;
}
// Irradiance-normalised coat term of the sun disk: the disk rule with the coat's own alpha and reflection axis (about Nc).
struct SunCoat {
    float3 V;
    CoatParams coat;
    float operator()(float3 L) const { return coatLobeLight(V, L, coat); }
};
static float sunDiskCoat(float3 V, float3 L, float angularRadius, CoatParams coat) {
    return sunDiskIntegrate(reflect(-V, coat.normal), L, angularRadius, bsdfAlpha(coat.roughness), SunCoat{V, coat});
}

// F15.1 (ticket 13): the thin-walled transmitted term of the sun disk (a light behind a transmissive surface), irradiance-normalised:
// (1 / Omega) * integral over the disk of f_t |N.L| (bsdfThinGlassTransmitted without the radiance).  The lobe peaks at L = -V (straight
// through).
struct SunThinGlass {
    float3 N, V, tint;
    float metallic, t, a;
    BsdfDielectricSpec spec;
    float3 operator()(float3 L) const { return bsdfThinGlassTransmitted(spec, t, metallic, tint, N, V, L, a); }
};
static float3 sunDiskThinGlass(float3 N, float3 V, float3 L, float3 tint, float metallic, float t, float roughness, float angularRadius,
                               BsdfDielectricSpec spec) {
    const float a = bsdfAlpha(roughness);
    return sunDiskIntegrate(-V, L, angularRadius, a, SunThinGlass{N, V, tint, metallic, t, a, spec});
}

// F15.1 (ticket 10): KHR_materials_sheen.  The sheen layer sits between the material and the coat: f = S D V + f_material scaling
// (bsdf.h).  `value` is the material term for one light (f cos x `incident`; irradiance-normalised with incident 1): the analytic lights
// and the sun disk centre use the min form of the albedo scaling, the sheen lobe is point-evaluated (the lobe is wide against the sun).
struct SheenParams {
    float3 color;    // S
    float roughness; // clamped [0.07, 1]
};
static float3 sheenLayerLight(float3 value, float3 N, float3 V, float3 L, SheenParams sheen, const constant float* table,
                              float3 incident = float3(1.0f)) {
    const float NdotL = saturate(dot(N, L));
    if (NdotL <= 0.0f) return float3(0.0);
    const float3 H = normalize(V + L);
    const float NdotV = max(dot(N, V), 1e-4f), NdotH = saturate(dot(N, H));
    const float scale = bsdfSheenScaleLight(sheen.color, sheen.roughness, NdotV, NdotL, table);
    return value * scale + bsdfSheenLobe(sheen.color, sheen.roughness, NdotL, NdotV, NdotH) * incident * NdotL;
}
// The coat over everything under it, for one light; a sunRadius above 0 is the sun disk of that angular radius.
static float3 coatLayerLight(float3 value, float3 V, float3 L, CoatParams coat, float sunRadius) {
    return value * coatAttenuation(coat, V) + (sunRadius > 0.0f ? sunDiskCoat(V, L, sunRadius, coat) : coatLobeLight(V, L, coat));
}
// The layers above a material for one light: the sheen over the material, the coat over both.
static float3 layerLight(float3 value, float3 N, float3 V, float3 L, bool sheenOn, SheenParams sheen, bool coatOn, CoatParams coat,
                         float sunRadius, const constant float* sheenTable) {
    if (sheenOn) value = sheenLayerLight(value, N, V, L, sheen, sheenTable);
    if (coatOn) value = coatLayerLight(value, V, L, coat, sunRadius);
    return value;
}
// F15.3 (ticket 16 closure): a thin material that also carries ior/specular, iridescence, anisotropy or sheen.  The layered value of those
// lobes with the diffuse base scaled by 1 - w (the diffuseScale of evaluateLightSpec / evaluateLightAniso) and the transmitted lobe under the same
// dielectric Fresnel layer (bsdfThinTransmittedSpec).  Behind the surface thinSurfaceLight adds the sheen scaling.
static float3 thinLayerLight(float3 N, float3 V, float3 L, float3 albedo, float metallic, float roughness, BsdfDielectricSpec spec, BsdfThin thin,
                             bool anisoActive, BsdfAniso an, BsdfIrid irid, bool sheenOn, SheenParams sheen, const constant float* sheenTable, float diffuseT) {
    const float NdotLs = dot(N, L);
    if (NdotLs > 0.0f) {
        const float diffuseScale = bsdfThinReflectScale(thin) * diffuseT;
        const float3 front = anisoActive ? evaluateLightAniso(N, V, L, float3(1.0f), albedo, metallic, spec, an, irid, diffuseScale)
                                         : evaluateLightSpec(N, V, L, float3(1.0f), albedo, metallic, roughness, spec, irid, diffuseScale);
        return sheenOn ? sheenLayerLight(front, N, V, L, sheen, sheenTable) : front;
    }
    if (NdotLs < 0.0f && dot(V + L, V + L) > 1e-20f)
        return bsdfThinTransmittedSpec(spec, irid, thin, saturate(dot(V, normalize(V + L))), metallic) * diffuseT * (-NdotLs);
    return float3(0.0);
}
// The sun of a thin layered material: diffuse reflection and transmission at the disk centre, the specular lobe (anisotropic or not) over the disk.
static float3 sunThinLayer(float3 N, float3 V, float3 L, float3 albedo, float metallic, float roughness, float angularRadius, BsdfDielectricSpec spec,
                           BsdfThin thin, bool anisoActive, BsdfAniso an, BsdfIrid irid, bool sheenOn, SheenParams sheen, const constant float* sheenTable,
                           float diffuseT) {
    const float NdotLs = dot(N, L);
    float3 sum = float3(0.0);
    if (dot(V + L, V + L) > 1e-20f) {
        const float VdotH = saturate(dot(V, normalize(V + L)));
        if (NdotLs > 0.0f) sum = bsdfSpecDiffuseIrid(spec, irid, bsdfSpecFresnel(spec, VdotH), metallic, albedo, VdotH) * bsdfThinReflectScale(thin) * diffuseT * NdotLs;
        else if (NdotLs < 0.0f) sum = bsdfThinTransmittedSpec(spec, irid, thin, VdotH, metallic) * diffuseT * (-NdotLs);
    }
    if (NdotLs > 0.0f) {
        sum += anisoActive ? sunDiskSpecularAniso(N, V, L, albedo, metallic, angularRadius, spec, an, irid)
                           : sunDiskSpecularSpec(N, V, L, albedo, metallic, roughness, angularRadius, spec, irid);
        return sheenOn ? sheenLayerLight(sum, N, V, L, sheen, sheenTable) : sum;
    }
    return sum;
}
// A material that a light can cross: thin subsurface and / or thin-walled glass, under the sheen and the coat.
struct ThinSurface {
    float3 albedo;
    float metallic, roughness;
    BsdfDielectricSpec spec;
    bool specExt; // ior / specular of its own
    bool thinOn;
    BsdfThin thin;
    bool thinWalledGlass;
    float transmission;
    bool anisoOn;
    BsdfAniso aniso;
    BsdfIrid irid;
    bool sheenOn;
    SheenParams sheen;
    bool coatOn;
    CoatParams coat;
};
// One light on such a material, irradiance-normalised.  sunRadius 0 is a delta light, else the sun disk of that angular radius.
static float3 thinSurfaceLight(ThinSurface s, float3 N, float3 V, float3 L, float sunRadius, const constant float* sheenTable) {
    const float diffuseT = 1.0f - s.transmission; // thin and glass share the diffuse base: (1 - t) thin + t glass
    const bool back = dot(N, L) < 0.0f;
    const bool sunDisk = sunRadius > 0.0f;
    float3 sum = float3(0.0f);
    if (s.thinOn) {
        const bool layered = s.specExt || s.sheenOn || s.anisoOn || bsdfIridActive(s.irid);
        if (sunDisk)
            sum = layered ? sunThinLayer(N, V, L, s.albedo, s.metallic, s.roughness, sunRadius, s.spec, s.thin, s.anisoOn, s.aniso, s.irid, s.sheenOn, s.sheen, sheenTable, diffuseT)
                          : sunThinDiffuse(N, V, L, s.albedo, s.metallic, s.spec, s.thin, diffuseT) +
                                sunDiskSpecularSpec(N, V, L, s.albedo, s.metallic, s.roughness, sunRadius, s.spec);
        else
            sum = layered ? thinLayerLight(N, V, L, s.albedo, s.metallic, s.roughness, s.spec, s.thin, s.anisoOn, s.aniso, s.irid, s.sheenOn, s.sheen, sheenTable, diffuseT)
                          : evaluateLightThin(N, V, L, float3(1.0f), s.albedo, s.metallic, s.roughness, s.spec, s.thin, diffuseT);
    }
    // The area emitters a refracted or straight ray hits behind the glass belong to the transport.
    if (s.thinWalledGlass && back)
        sum += sunDisk ? sunDiskThinGlass(N, V, L, s.albedo, s.metallic, s.transmission, s.roughness, sunRadius, s.spec)
                       : bsdfThinGlassTransmitted(s.spec, s.transmission, s.metallic, s.albedo, N, V, L, bsdfAlpha(s.roughness));
    if (s.sheenOn && back) sum *= bsdfSheenScaleBack(s.sheen.color, s.sheen.roughness, max(dot(N, V), 1e-4f), sheenTable);
    if (s.coatOn) sum = coatLayerLight(sum, V, L, s.coat, sunRadius);
    return sum;
}
