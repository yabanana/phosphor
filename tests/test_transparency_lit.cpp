// F16 ticket 14a: the lit fragment of the Transparency pass.  L1-L4 the portable pieces (the lit pipeline descriptors, the lit
// parameter words, the FrameConstants copy), P1-P8 the source scans of the shader module, its shared header and the host code
// (shaders/transparency_lit.metal, shaders/transparency_shading.h, transparency_passes{,_lit}.cpp, pipeline_cache.cpp, the lane,
// SceneRenderer, VisibilityRenderer).  The light-list cases S1-S4 are in tests/test_scene_extract.cpp.  Every expected value is
// typed from the ticket, decisions 06 / 12 or the brief (.scratch/f16/briefs/14a.md); none is produced by the code under test.
// No GPU.
#include <doctest/doctest.h>

#include "pipeline/pipeline_desc.h"
#include "pipeline/pipeline_key.h"
#include "renderer/gpu_types.h"
#include "renderer/oit_layout.h"
#include "renderer/transparency_pass_rules.h"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace phosphor;

namespace {

// --- source scan helpers (verbatim copies of tests/test_transparency_draw.cpp) -------------------------------------------------------
std::string readFile(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

std::string stripNonCode(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    bool lineStart = true;
    size_t i = 0;
    while (i < s.size()) {
        const char c = s[i];
        if (lineStart && c != ' ' && c != '\t' && c != '\n' && c != '\r') {
            lineStart = false;
            if (c == '#') {
                while (i < s.size() && s[i] != '\n') {
                    if (s[i] == '\\' && i + 1 < s.size() && s[i + 1] == '\n') ++i;
                    ++i;
                }
                continue;
            }
        }
        if (c == '\n') {
            out += c;
            lineStart = true;
            ++i;
        } else if (c == '/' && i + 1 < s.size() && s[i + 1] == '/') {
            while (i < s.size() && s[i] != '\n') ++i;
        } else if (c == '/' && i + 1 < s.size() && s[i + 1] == '*') {
            i += 2;
            while (i + 1 < s.size() && !(s[i] == '*' && s[i + 1] == '/')) {
                if (s[i] == '\n') out += '\n';
                ++i;
            }
            i += 2;
            out += ' ';
        } else if (c == '"' || c == '\'') {
            ++i;
            while (i < s.size() && s[i] != c) {
                if (s[i] == '\\') ++i;
                ++i;
            }
            ++i;
            out += ' ';
        } else {
            out += c;
            ++i;
        }
    }
    return out;
}

size_t matching(const std::string& s, size_t open) {
    const char o = s[open];
    const char c = o == '(' ? ')' : '}';
    int depth = 0;
    for (size_t i = open; i < s.size(); ++i) {
        if (s[i] == o) ++depth;
        if (s[i] == c && --depth == 0) return i;
    }
    return std::string::npos;
}

bool isIdentChar(char c) { return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_'; }

std::vector<std::string> identifiers(const std::string& code) {
    std::vector<std::string> ids;
    std::string current;
    for (const char c : code) {
        if (isIdentChar(c)) {
            current += c;
        } else if (!current.empty()) {
            ids.push_back(current);
            current.clear();
        }
    }
    if (!current.empty()) ids.push_back(current);
    return ids;
}

size_t countOf(const std::string& text, const std::string& needle) {
    size_t n = 0;
    for (size_t at = text.find(needle); at != std::string::npos; at = text.find(needle, at + needle.size())) ++n;
    return n;
}

size_t countIdent(const std::string& code, const std::string& name) {
    const std::vector<std::string> ids = identifiers(code);
    return static_cast<size_t>(std::count(ids.begin(), ids.end(), name));
}

std::string replaceOnce(const std::string& text, const std::string& from, const std::string& to) {
    const size_t at = text.find(from);
    if (at == std::string::npos) return text;
    return text.substr(0, at) + to + text.substr(at + from.size());
}

std::string repoText(const char* relative) { return readFile(std::filesystem::path(PHOSPHOR_SOURCE_DIR) / relative); }

std::string noWs(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (const char c : s) {
        if (std::isspace(static_cast<unsigned char>(c)) == 0) out += c;
    }
    return out;
}

std::string codeOf(const char* relative) { return noWs(stripNonCode(repoText(relative))); }

std::string bodyAfter(const std::string& code, const std::string& head) {
    const size_t at = code.find(head);
    if (at == std::string::npos) return {};
    const size_t open  = at + head.size() - 1;
    const size_t close = matching(code, open);
    if (close == std::string::npos) return {};
    return code.substr(open + 1, close - open - 1);
}

bool inOrderOnce(const std::string& hay, const std::vector<std::string>& needles) {
    size_t previous = 0;
    for (const std::string& n : needles) {
        if (countOf(hay, n) != 1) return false;
        const size_t at = hay.find(n);
        if (at < previous) return false;
        previous = at + n.size();
    }
    return true;
}

bool eachOnce(const std::string& hay, const std::vector<std::string>& needles) {
    for (const std::string& n : needles) {
        if (countOf(hay, n) != 1) return false;
    }
    return true;
}

std::string damage(const std::string& code, const std::string& from, const std::string& to) {
    REQUIRE(countOf(code, from) == 1);
    return replaceOnce(code, from, to);
}

// The text without comments and whitespace, each preprocessor line on a line of its own: moving one across code changes the text.
std::string withDirectives(const std::string& raw) {
    std::string out;
    std::istringstream in(raw);
    for (std::string line; std::getline(in, line);) {
        const std::string code = noWs(line.substr(0, line.find("//")));
        out += code.starts_with('#') ? '\n' + code + '\n' : code;
    }
    return out;
}

} // namespace

// ===== L: the portable pieces =====================================================================================================

TEST_CASE("F16 14a L1: the lit mesh pipeline descriptor, for union 0 and for a feature union") {
    const pipe::PipelineDesc d = transparencyLitMeshDesc(0u);
    CHECK(d.kind == pipe::PipelineKind::Mesh);
    CHECK(d.label == "Transparency lit");
    CHECK(d.functions[0] == "transparency_object");
    CHECK(d.functions[1] == "transparency_mesh");
    CHECK(d.functions[2] == "transparency_lit_fs");
    CHECK(d.mesh == pipe::MeshPipelineLimits{32, 128, 384, 32});
    CHECK(d.colorCount == 1u);
    CHECK(d.color[0].format == rg::Format::RGBA16Float);
    CHECK(d.imageblockSampleLength == 56u);
    CHECK_FALSE(d.indirectCommandBuffers);
    CHECK(d.constantCount == 1u);
    CHECK(d.constants[0] == pipe::FunctionConstant{28, pipe::ConstantType::UInt, 9});
    CHECK_FALSE(d.allowsFlexibleFallback());
    // A feature union with a marker bit: MATERIAL_FEATURES (22) = the lobe bits, then (ticket 14b) TEXTURE_TRANSFORM (26) for the
    // marker; the object stage keeps its name (no exact-module rename).
    const pipe::PipelineDesc f = transparencyLitMeshDesc(MATERIAL_FEATURE_SPECULAR_IOR | FEATURE_UNION_TEXTURE_TRANSFORM);
    CHECK(f.functions[0] == "transparency_object");
    CHECK(f.functions[2] == "transparency_lit_fs");
    REQUIRE(f.constantCount == 3u);
    CHECK(f.constants[0] == pipe::FunctionConstant{28, pipe::ConstantType::UInt, 9});
    CHECK(f.constants[1] == pipe::FunctionConstant{22, pipe::ConstantType::UInt, 1});
    CHECK(f.constants[2] == pipe::FunctionConstant{26, pipe::ConstantType::UInt, 1}); // F16 ticket 14b
    // Control (code under test): the union is part of the key.
    CHECK(pipe::pipelineKey(f) != pipe::pipelineKey(d));
    // Ticket 24's list bits: constant 28 = bits | 8 (11 with a routed instance, 15 with --transmission raster), the union kept.
    const pipe::PipelineDesc routed = transparencyLitMeshDesc(MATERIAL_FEATURE_SPECULAR_IOR, 7u);
    REQUIRE(routed.constantCount == 2u);
    CHECK(routed.constants[0] == pipe::FunctionConstant{28, pipe::ConstantType::UInt, 15});
    CHECK(routed.constants[1] == pipe::FunctionConstant{22, pipe::ConstantType::UInt, 1});
    CHECK(transparencyLitMeshDesc(0u, 3u).constants[0] == pipe::FunctionConstant{28, pipe::ConstantType::UInt, 11});
    // Control (code under test): the default bits are TRANSPARENCY_BLEND's (the base key of a scene without a routed instance).
    CHECK(pipe::pipelineKey(transparencyLitMeshDesc(0u, 1u)) == pipe::pipelineKey(d));
    CHECK(pipe::pipelineKey(transparencyLitMeshDesc(0u, 3u)) != pipe::pipelineKey(d));
}

TEST_CASE("F16 14a L2: the lit indexed pipeline descriptor (13b's draw)") {
    const pipe::PipelineDesc d = transparencyLitIndexedDesc(0u);
    CHECK(d.kind == pipe::PipelineKind::Render);
    CHECK(d.label == "Transparency lit indexed");
    CHECK(d.functions[0] == "transparency_vs");
    CHECK(d.functions[1] == "transparency_lit_fs");
    CHECK(d.functions[2].empty());
    CHECK(d.colorCount == 1u);
    CHECK(d.color[0].format == rg::Format::RGBA16Float);
    CHECK(d.indirectCommandBuffers);
    CHECK(d.imageblockSampleLength == 56u);
    CHECK(d.constantCount == 1u);
    CHECK(d.constants[0] == pipe::FunctionConstant{28, pipe::ConstantType::UInt, 9});
    CHECK_FALSE(d.allowsFlexibleFallback());
    const pipe::PipelineDesc f = transparencyLitIndexedDesc(MATERIAL_FEATURE_CLEARCOAT);
    REQUIRE(f.constantCount == 2u);
    CHECK(f.constants[1] == pipe::FunctionConstant{22, pipe::ConstantType::UInt, 2});
    CHECK(f.functions[0] == "transparency_vs");
    // Control (code under test): the indexed and the mesh pipeline are two pipelines.
    CHECK(pipe::pipelineKey(d) != pipe::pipelineKey(transparencyLitMeshDesc(0u)));
    // Ticket 24's list bits, as the mesh pipeline's.
    CHECK(transparencyLitIndexedDesc(0u, 3u).constants[0] == pipe::FunctionConstant{28, pipe::ConstantType::UInt, 11});
    CHECK(transparencyLitIndexedDesc(MATERIAL_FEATURE_CLEARCOAT, 7u).constants[0] == pipe::FunctionConstant{28, pipe::ConstantType::UInt, 15});
    CHECK(pipe::pipelineKey(transparencyLitIndexedDesc(0u, 1u)) == pipe::pipelineKey(d));
}

TEST_CASE("rf.73a.pair_descriptors_by_sun_source") {
    using Desc = pipe::PipelineDesc (*)(u32, u32);
    struct Row {
        TransparencySun sun;
        Desc            mesh;
        Desc            indexed;
    };
    const Row rows[] = {{TransparencySun::Unshadowed, transparencyLitMeshDesc, transparencyLitIndexedDesc},
                        {TransparencySun::Csm, transparencyLitCsmMeshDesc, transparencyLitCsmIndexedDesc},
                        {TransparencySun::RayTraced, transparencyLitRtMeshDesc, transparencyLitRtIndexedDesc}};
    for (const Row& row : rows)
        for (const u32 featureUnion : {0u, FEATURE_UNION_VERTEX_COLOR})
            for (const u32 listBits : {TRANSPARENCY_BLEND, TRANSPARENCY_BLEND | TRANSPARENCY_RASTER_TRANSPORT}) {
                const TransparencyLitDescs descs = transparencyLitDescs(row.sun, featureUnion, listBits);
                CHECK(pipe::canonicalString(descs.mesh) == pipe::canonicalString(row.mesh(featureUnion, listBits)));
                CHECK(pipe::canonicalString(descs.indexed) == pipe::canonicalString(row.indexed(featureUnion, listBits)));
            }
}

TEST_CASE("rf.73a.sun_source_from_run") {
    CHECK(transparencySun(false, false) == TransparencySun::Unshadowed);
    CHECK(transparencySun(false, true) == TransparencySun::Csm);
    CHECK(transparencySun(true, false) == TransparencySun::RayTraced);
    CHECK(transparencySun(true, true) == TransparencySun::RayTraced);
}

TEST_CASE("F16 14a L3: the lit fields of the parameter word") {
    TransparencyFrameParams f;
    f.width            = 1920;
    f.height           = 1080;
    f.regionWidth      = 1280;
    f.regionHeight     = 720;
    f.sunIndex         = 3;
    f.physicalGI       = true;
    f.environment      = {0.25f, 0.5f, 0.75f};
    f.sunAngularRadius = 0.00465f;
    const GPUTransparencyParams base = transparencyParams(f);
    CHECK(base.lightLimit == 0u); // 09a's word leaves the lit fields alone (09a E and 09b D2 unchanged)
    const GPUTransparencyParams p = transparencyLitParams(base, f, 1u);
    GPUTransparencyParams e{};
    e.width            = 1920;
    e.height           = 1080;
    e.regionWidth      = 1280;
    e.regionHeight     = 720;
    e.rows             = 4;
    e.flags            = 128;
    e.lightLimit       = 8;
    e.sunIndex         = 1;
    e.environment[0]   = 0.25f;
    e.environment[1]   = 0.5f;
    e.environment[2]   = 0.75f;
    e.sunAngularRadius = 0.00465f;
    CHECK(std::memcmp(&p, &e, sizeof p) == 0);
    // Control (code under test): without the physical-GI copy the flag bit is clear and the word differs.
    f.physicalGI = false;
    const GPUTransparencyParams q = transparencyLitParams(transparencyParams(f), f, 1u);
    CHECK((q.flags & 128u) == 0u);
    CHECK(std::memcmp(&q, &e, sizeof q) != 0);
}

TEST_CASE("F16 14a L4: the FrameConstants copy differs from the scene renderer's record only in lightCount") {
    FrameConstants record;
    std::memset(&record, 0x5A, sizeof record); // every byte set
    record.lightCount         = 13;            // 12 local lights and the sun
    record.materialExtensions = 0x10000u;      // set by SceneRenderer::prepareFrame
    record.vertexColors       = 0x20000u;
    record.decalFrame         = 0x30000u;
    const FrameConstants copy = transparentFrameConstants(record, 9u); // the sun and the 8 nearest local lights
    CHECK(copy.lightCount == 9u);
    const size_t at = offsetof(FrameConstants, lightCount);
    const auto* a = reinterpret_cast<const unsigned char*>(&copy);
    const auto* b = reinterpret_cast<const unsigned char*>(&record);
    size_t differing = 0;
    for (size_t i = 0; i < sizeof(FrameConstants); ++i)
        if ((i < at || i >= at + sizeof(u32)) && a[i] != b[i]) ++differing;
    CHECK(differing == 0u);
    // Control (code under test): a copy built from the engine's constants (before SceneRenderer set materialExtensions and
    // vertexColors) differs from the copy of the uploaded record.
    FrameConstants engine = record;
    engine.materialExtensions = 0;
    engine.vertexColors       = 0;
    const FrameConstants wrong = transparentFrameConstants(engine, 9u);
    CHECK(std::memcmp(&wrong, &copy, sizeof copy) != 0);
}

// ===== P: the source scans ========================================================================================================

namespace {

// The TF_TEXTURES handle table in TF_TEX_* slot order (renderer/transparency_bindings.h).
const char* const EXPECTED_HANDLES =
    "texture2d<float>hiz;texture2d<float>irradiance;texture2d<float>moments;depth2d<float>cascade0;depth2d<float>cascade1;"
    "depth2d<float>cascade2;depth2d<float>cascade3;texture2d<float>pyramid;texture2d<float>opaqueDepth;texture2d<float>reserved;";

// The lit modules without a stage of their own, whole: the sun visibility the module provides and the inclusions of the body.
const char* const EXPECTED_MODULE =
    "\n#include\"transparency_shading.h\"\n"
    "\n#defineTL_ENTRYtransparency_lit_fs\n"
    "\n#include\"transparency_lit_body.inc\"\n";

// The ray: the opaque kernel's origin rule (shadowSunRt), the sun centre, the lite any-hit ray.
const char* const EXPECTED_RT_MODULE =
    "\n#include\"transparency_shading.h\"\n"
    "\n#include\"rt_common.h\"\n"
    "staticfloattransparencySunVisibility(float3worldPos,float3normal,constantGPUShadowParams&shadow,"
    "instance_acceleration_structuretlas,intersection_function_table<triangle_data,instancing>ift,constdeviceGPUInstance*instances){"
    "if((shadow.flags&SHADOW_FLAG_LIGHT_VALID)==0u)return1.0f;"
    "constfloat3towardSun=normalize(float3(shadow.lightDirection[0],shadow.lightDirection[1],shadow.lightDirection[2]));"
    "if(dot(normal,towardSun)<0.0f)normal=-normal;constfloat3origin=rtOffsetRay(worldPos,normal);GPURtRayray{};"
    "ray.ox=origin.x;ray.oy=origin.y;ray.oz=origin.z;ray.tmin=0.0f;ray.dx=towardSun.x;ray.dy=towardSun.y;ray.dz=towardSun.z;"
    "ray.tmax=shadow.maxTraceDistance;ray.mask=RT_MASK_SHADOW;ray.type=RT_PROBE_SHADOW;ray.coneWidth=0.0f;RtPayloadLitepayload{};"
    "constGPURtHithit=rtTrace(ray,tlas,ift,instances,shadow.slotCount,payload);returnhit.hit!=0u?0.0f:1.0f;}"
    "\n#defineTL_SUN_RT\n"
    "\n#defineTL_ENTRYtransparency_lit_rt_fs\n"
    "\n#include\"transparency_lit_body.inc\"\n"
    "\n#defineTL_SUN_RT\n"
    "\n#defineTL_VERTEX_COLOR\n"
    "\n#defineTL_ENTRYtransparency_lit_rt_fs_vc\n"
    "\n#include\"transparency_lit_body.inc\"\n";

const char* const EXPECTED_CSM_MODULE =
    "\n#include\"transparency_shading.h\"\n"
    "\n#include\"shadow_csm_lookup.h\"\n"
    "\n#defineTL_SUN_CSM\n"
    "\n#defineTL_ENTRYtransparency_lit_csm_fs\n"
    "\n#include\"transparency_lit_body.inc\"\n"
    "\n#defineTL_SUN_CSM\n"
    "\n#defineTL_VERTEX_COLOR\n"
    "\n#defineTL_ENTRYtransparency_lit_csm_fs_vc\n"
    "\n#include\"transparency_lit_body.inc\"\n";

// The first lines of the shared header: the define that shadeSurface reads, and unused functions allowed in material_shading.h only.
const char* const EXPECTED_HEADER_START =
    "\n#pragmaonce\n"
    "\n#definePHOSPHOR_TRANSPARENCY_FRAGMENT_MODULE1\n"
    "\n#pragmaclangdiagnosticpush\n"
    "\n#pragmaclangdiagnosticignored\"-Wunused-function\"\n"
    "\n#include\"material_shading.h\"\n"
    "\n#pragmaclangdiagnosticpop\n";

// The one lit fragment (shaders/transparency_lit_body.inc).  Every parameter and statement is on the right side of its switch: only
// the RT entry points declare an acceleration structure and an intersection table.
const char* const EXPECTED_LIT_FRAGMENT =
    "\n#ifdefined(TL_SUN_RT)&&defined(TL_SUN_CSM)\n"
    "\n#error\"onesunsourceperentrypoint\"\n"
    "\n#endif\n"
    "fragmentOitOutTL_ENTRY("
    "\n#ifdefTL_VERTEX_COLOR\n"
    "TransparencyVertexOutVCin[[stage_in]],"
    "\n#else\n"
    "TransparencyVertexOutin[[stage_in]],"
    "\n#endif\n"
    "boolfrontFacing[[front_facing]],OitBlendingArrayib[[imageblock_data]],constantFrameConstants&frame[[buffer(MR_FRAME)]],"
    "constdeviceGPUMaterial*materials[[buffer(MR_MATERIALS)]],constdeviceGPULight*lights[[buffer(MR_LIGHTS)]],"
    "constdeviceTextureHandle*textures[[buffer(MR_TEXTURES)]],constantGPUTransparencyParams&p[[buffer(TF_PARAMS)]],"
    "constantGPUShadowParams&shadow[[buffer(TF_SHADOW)]],constantGPUProbeGridParams&probeGrid[[buffer(TF_PROBE_GRID)]],"
    "constdeviceGPUProbeState*probeStates[[buffer(TF_PROBE_STATES)]],constantGPUFogParams&fog[[buffer(TF_FOG_PARAMS)]],"
    "constdeviceGPUFogIntegrated*fogIntegrated[[buffer(TF_FOG_INTEGRATED)]],"
    "constdeviceGPUFogCell*fogCells[[buffer(TF_FOG_CELLS)]],"
    "constdeviceTransparencySurfaceTextures&surfaceTextures[[buffer(TF_TEXTURES)]]"
    "\n#ifdefTL_SUN_RT\n"
    ",constdeviceGPUInstance*instances[[buffer(MR_INSTANCES)]],instance_acceleration_structuretlas[[buffer(TF_TLAS)]],"
    "intersection_function_table<triangle_data,instancing>ift[[buffer(TF_IFT)]]"
    "\n#endif\n"
    "){constTransparencyFootprintfootprint=transparencyFootprint(p,in.uv,materials,in.materialIndex,textures,frame);"
    "constfloat3geometric=cross(dfdx(in.worldPos),dfdy(in.worldPos));"
    "constdeviceGPUMaterial&material=materials[in.materialIndex];"
    "constboolfront=frontFacing!=(in.mirrored!=0u&&p.corrupt!=TRANSPARENCY_CORRUPT_CULL_MIRRORED);"
    "if(((material.flags&MATERIAL_FLAG_DOUBLE_SIDED)==0u||transparencyVolumeBoundary(material.flags))&&!front)discard_fragment();"
    "constfloatviewDepth=1.0f/in.position.w;floatsunVisibility=1.0f;"
    "\n#ifdefined(TL_SUN_RT)\n"
    "if((p.flags&TRANSPARENCY_PARAM_SUN_RT)!=0u)sunVisibility=transparencySunVisibility(in.worldPos,"
    "transparencySunNormal(geometric,in.normal),shadow,tlas,ift,instances);"
    "\n#elifdefined(TL_SUN_CSM)\n"
    "if((p.flags&TRANSPARENCY_PARAM_SUN_CSM)!=0u)sunVisibility=csmSurfaceVisibility(in.worldPos,"
    "transparencySunNormal(geometric,in.normal),viewDepth,shadow,surfaceTextures.cascade0,surfaceTextures.cascade1,"
    "surfaceTextures.cascade2,surfaceTextures.cascade3);"
    "\n#endif\n"
    "constboolgi=(p.flags&TRANSPARENCY_PARAM_GI)!=0u;float3giE=float3(0.0f);if(gi){"
    "constfloat3eye(frame.cameraPosition[0],frame.cameraPosition[1],frame.cameraPosition[2]);"
    "float3giNormal=dot(geometric,eye-in.worldPos)<0.0f?-geometric:geometric;"
    "if(p.corrupt==TRANSPARENCY_CORRUPT_GI_NORMAL)giNormal=-giNormal;"
    "giE=giIrradiance(in.worldPos,giNormal,probeGrid,probeStates,surfaceTextures.irradiance,surfaceTextures.moments,true);}"
    "SurfaceInputsurface{"
    "in.worldPos,in.normal,in.tangent,in.uv,footprint.uvDx,footprint.uvDy,in.materialIndex,in.mirrored,frontFacing,in.volumeScale};"
    "\n#ifdefTL_VERTEX_COLOR\n"
    "surface.vertexColor=in.color;"
    "\n#endif\n"
    "ShadingResultvalue=shadeSurface(surface,frame,materials,lights,textures,false,float3(sunVisibility),p.sunIndex,false,"
    "float3(0.0f),gi,giE,false,(p.flags&TRANSPARENCY_PARAM_PHYSICAL_GI)!=0u,false,float3(p.environment[0],p.environment[1],"
    "p.environment[2]),p.sunAngularRadius);"
    "if(p.corrupt!=TRANSPARENCY_CORRUPT_STACK_RASTER)value.alpha=footprint.coverage*surface.vertexColor.a;"
    "if(transparencyCutOut(value.alpha,material.alphaCutoff,material.flags))discard_fragment();"
    "constboolfogOn=(p.flags&TRANSPARENCY_PARAM_FOG)!=0u;"
    "constfloat4fogLT=fogOn?fogLookup(uint2(in.position.xy),min(fog.farDistance,viewDepth),fog,fogIntegrated,"
    "fogCells):float4(0.0f,0.0f,0.0f,1.0f);"
    "constTransparencyRowrow=transparencyRowAt(value,surfaceTextures.pyramid,uint2(in.position.xy),p.regionWidth,p.regionHeight,"
    "p.pyramidLevels,material.flags,fogOn,fogLT,rasterTransportDispersion(frame,material),"
    "in.normal,surfaceTextures.opaqueDepth,in.position.z,rasterTransportFallback(p),in.worldPos,rasterTransportView(frame));"
    "oitSkewDelay(in.position.x,in.materialIndex,p.skewIterations);constOitRowf=OitRow{"
    "float(row.premul.r),float(row.premul.g),float(row.premul.b),float(row.transmittance),in.position.z};"
    "returnoitStoreRows(oitInsert(oitLoadRows(ib),f));}"
    "\n#undefTL_ENTRY\n"
    "\n#undefTL_SUN_RT\n"
    "\n#undefTL_SUN_CSM\n"
    "\n#undefTL_VERTEX_COLOR\n";

// The row conversion the fragment ends with (shaders/oit_imageblock.h).
const char* const EXPECTED_IMAGEBLOCK =
    "structOitOut{phosphor::OitBlendingArrayib[[imageblock_data]];};"
    "staticvoidoitSkewDelay(floatpositionX,uintmaterialIndex,uintiterations){constexpruintMAX_ITERATIONS=100000u;floatskew=positionX;"
    "if((materialIndex&1u)==0u){constuintn=min(iterations,MAX_ITERATIONS);for(uinti=0u;i<n;++i)skew=skew*1.0001f+0.25f;}"
    "if(skew<0.0f)discard_fragment();}staticphosphor::OitRowsoitLoadRows(phosphor::OitBlendingArrayib){"
    "usingphosphor::OitRow;phosphor::OitRowsrows;rows.r0=OitRow{float(ib.c0.r),float(ib.c0.g),float(ib.c0.b),float(ib.c0.a),ib.z0};"
    "rows.r1=OitRow{float(ib.c1.r),float(ib.c1.g),float(ib.c1.b),float(ib.c1.a),ib.z1};rows.r2=OitRow{"
    "float(ib.c2.r),float(ib.c2.g),float(ib.c2.b),float(ib.c2.a),ib.z2};rows.r3=OitRow{"
    "float(ib.c3.r),float(ib.c3.g),float(ib.c3.b),float(ib.c3.a),ib.z3};returnrows;}statichalf4oitStoreColour(phosphor::OitRowrow){"
    "usingphosphor::oitHalfRange;"
    "returnhalf4(half(oitHalfRange(row.r)),half(oitHalfRange(row.g)),half(oitHalfRange(row.b)),half(row.t));}"
    "staticOitOutoitStoreRows(phosphor::OitRowsrows){OitOutout;out.ib.c0=oitStoreColour(rows.r0);out.ib.c1=oitStoreColour(rows.r1);"
    "out.ib.c2=oitStoreColour(rows.r2);out.ib.c3=oitStoreColour(rows.r3);out.ib.z0=rows.r0.z;out.ib.z1=rows.r1.z;out.ib.z2=rows.r2.z;"
    "out.ib.z3=rows.r3.z;returnout;}";

const char* const ROW_HEAD = "static__attribute__((unused))TransparencyRowtransparencyRow(ShadingResultvalue){";
const char* const EXPECTED_ROW =
    "constfloata=saturate(value.alpha);constfloat3premul=a*value.color;"
    "returnTransparencyRow{half3(half(oitHalfRange(premul.r)),half(oitHalfRange(premul.g)),half(oitHalfRange(premul.b))),"
    "half(1.0f-a)};";

const char* const SUN_NORMAL_HEAD =
    "static__attribute__((unused))float3transparencySunNormal(float3geometric,float3interpolated){";
const char* const EXPECTED_SUN_NORMAL = "returnnormalize(dot(geometric,geometric)<1e-20f?interpolated:geometric);";

// P1: the lit stage-in equals the transparent stages' struct member for member.
bool stageInOk(const std::string& header, const std::string& drawModule) {
    const std::string head = "struct TransparencyVertexOut {";
    const std::string lit  = bodyAfter(stripNonCode(header), head);
    return !lit.empty() && noWs(lit) == noWs(bodyAfter(stripNonCode(drawModule), head));
}

// P4: the shared header names no address space (shader validation corrupts the reads of a program-scope constant array), no
// argument-table texture and no rule of another pass.
bool headerScanOk(const std::string& rawHeader) {
    if (countIdent(stripNonCode(rawHeader), "constant") != 0) return false;
    const std::vector<const char*> banned{"MATERIAL_FLAG_BLEND", "TRANSPARENCY_BLEND", "PHOSPHOR_ANISO_TABLE_DATA", "PHOSPHOR_EXACT_MODULE",
                                          "PHOSPHOR_DECAL_MODULE", "raster_order_group", "threadgroup_barrier", "[[texture("};
    return std::none_of(banned.begin(), banned.end(), [&](const char* token) { return rawHeader.find(token) != std::string::npos; });
}

// P5: the cache appends SPECULAR_MS to the lit fragment's pipelines (raw text: the names are string literals).
bool shadeListOk(const std::string& rawCache) {
    const std::string head = "static constexpr const char* names[] = {";
    const size_t at        = rawCache.find(head);
    if (at == std::string::npos || countOf(rawCache, head) != 1) return false;
    const size_t end = rawCache.find("};", at);
    if (end == std::string::npos) return false;
    return countOf(rawCache.substr(at, end - at), "\"transparency_lit_fs\"") == 1 && countOf(rawCache, "\"transparency_lit_fs\"") == 1;
}

// P6: both transparent draws use the lit pipelines and bind the lit slots after their own slots; readiness, the list bits
// (setListBits only selects: requestLit requests with the caller's loading flag) and parameters.
bool drawCodeOk(const std::string& code) {
    if (bodyAfter(code, "boolTransparencyPasses::drawReady()const{") !=
        "if(!depthTest_||!mesh_||!mesh_->transparentDrawReady())returnfalse;returnlitReady()&&indexedReady();")
        return false;
    if (bodyAfter(code, "voidTransparencyPasses::setListBits(u32bits){") != "if(bits==0u||bits==listBits_)return;listBits_=bits;")
        return false;
    if (countOf(bodyAfter(code, "voidTransparencyPasses::requestAll(boolloading){"), "transparencyRequestList();") != 1) return false;
    const std::string indexed = bodyAfter(code, "voidTransparencyPasses::encodeIndexedDraw(MTL4::RenderCommandEncoder*enc)const{");
    if (!inOrderOnce(indexed, {"MTL::RenderPipelineState*indexed=pipelines_.render(litIndexedHandle());",
                               "scene_->bindIcbInputs(indexedTable_);indexedTable_->setAddress(paramsAddress_,TF_PARAMS);"
                               "bindLitSlots(indexedTable_);",
                               "scene_->encodeIcb(enc,indexed,depthTest_,indexedTable_,"}))
        return false;
    if (countOf(bodyAfter(code, "boolTransparencyPasses::indexedReady()const{"), "constpipe::PipelineHandleh=litIndexedHandle();") != 1)
        return false;
    const std::string draw = bodyAfter(code, "voidTransparencyPasses::encodeTransparentDraws(MTL4::RenderCommandEncoder*enc)const{");
    if (!inOrderOnce(draw, {"MTL::RenderPipelineState*lit=pipelines_.render(litMeshHandle());", "if(!lit||!depthTest_||args==0)",
                            "mesh_->bindTransparentDraw(rasterTable_);bindLitSlots(rasterTable_);", "enc->setRenderPipelineState(lit);",
                            "enc->setArgumentTable(rasterTable_,MTL::RenderStageObject|MTL::RenderStageMesh|MTL::RenderStageFragment);",
                            "enc->drawMeshThreadgroups(args,"}))
        return false;
    const std::string prepare =
        bodyAfter(code, "voidTransparencyPasses::prepareFrame(TransparencyFrameFactsfacts,constTransparencyFrameParams&params){");
    if (countOf(prepare, "paramsAddress_=present()?lighting::upload(context_,prepareLights(word)):0;") != 1) return false;
    if (countOf(bodyAfter(code, "TransparencyPasses::~TransparencyPasses(){"), "releaseLit();") != 1) return false;
    return countOf(code, "TRANSPARENCY_UNLIT_PIPELINE") == 0 && countOf(code, "TRANSPARENCY_INDEXED_PIPELINE") == 0 &&
           countOf(code, "bindLitSlots(") == 2 && countOf(code, "prepareLights(") == 1;
}

// P7: the lit host code binds every declared slot once, creates the dummies at the first request and selects the lights.
bool litHostOk(const std::string& code) {
    const std::string bind = bodyAfter(code, "voidTransparencyPasses::bindLitSlots(MTL4::ArgumentTable*table)const{");
    const std::vector<std::string> slots = {
        "table->setAddress(litFrameAddress_,MR_FRAME);",   "table->setAddress(litLightsAddress_,MR_LIGHTS);",
        "table->setAddress(zeros,TF_SHADOW);",             "table->setAddress(zeros,TF_PROBE_GRID);",
        "table->setAddress(zeros,TF_PROBE_STATES);",       "table->setAddress(zeros,TF_FOG_PARAMS);",
        "table->setAddress(zeros,TF_FOG_INTEGRATED);",     "table->setAddress(zeros,TF_FOG_CELLS);",
        "bindSurfaceTexture(table,litColour_,TF_TEX_IRRADIANCE);", // battery fix F3: the TF_TEXTURES handles
        "bindSurfaceTexture(table,litColour_,TF_TEX_MOMENTS);",
        "bindSurfaceTexture(table,litDepth_,TF_TEX_CASCADE0);", "bindSurfaceTexture(table,litDepth_,TF_TEX_CASCADE1);",
        "bindSurfaceTexture(table,litDepth_,TF_TEX_CASCADE2);", "bindSurfaceTexture(table,litDepth_,TF_TEX_CASCADE3);"};
    if (!eachOnce(bind, slots) || countOf(bind, "table->setAddress(") != 8 || countOf(bind, "bindSurfaceTexture(table,") != 6 ||
        countOf(bind, "setTexture(") != 0)
        return false;
    const std::string request = bodyAfter(code, "voidTransparencyPasses::requestLit(boolloading,u32featureUnion){");
    if (request.rfind("if(!litZeros_){litZeros_=context_.memory().newBuffer(TRANSPARENCY_LIT_ZERO_BYTES,MTL::ResourceStorageModeShared,"
                      "MemoryCategory::Other,);",
                      0) != 0)
        return false;
    if (countOf(code, "newBuffer(") != 1 || countOf(code, "newTexture(") != 1 || countOf(code, "litDummyTexture(") != 3) return false;
    if (!inOrderOnce(request, {"litMask_=transparencyLitMask(featureUnion);", "requestPair(litMask_,listBits_,loading);"}))
        return false;
    const std::string pair = bodyAfter(code, "constTransparencyPasses::LitPipelines&TransparencyPasses::requestPair(u32mask,u32bits,boolloading){");
    if (!inOrderOnce(pair, {"findPair(mask,bits);", "pipelines_.request(descs.mesh,loading)", "pipelines_.request(descs.indexed,loading)",
                            "if(loading){pipelines_.waitReady(pair->mesh);pipelines_.waitReady(pair->indexed);}"}))
        return false;
    if (bodyAfter(code, "constTransparencyPasses::LitPipelines*TransparencyPasses::findPair(u32mask,u32bits)const{") !=
        "for(constLitPipelines&pair:lit_)if(pair.mask==mask&&pair.bits==bits)return&pair;returnnullptr;")
        return false;
    const std::string lights = bodyAfter(code, "GPUTransparencyParamsTransparencyPasses::prepareLights(constTransparencyFrameParams&params){");
    if (!inOrderOnce(lights, {"constbooldropSun=params.corrupt==TRANSPARENCY_CORRUPT_SUN;",
                              "if(selectTransparentLights(params.lights,camera,TRANSPARENT_LIGHT_LIMIT,params.sunIndex,dropSun,litLights_,sunOut)){",
                              "transparentFrameConstants(*params.sceneConstants,static_cast<u32>(litLights_.size()))",
                              "litFrameAddress_=params.sceneConstantsAddress;", "litLightsAddress_=params.sceneLightsAddress;",
                              "returntransparencyLitParams(transparencyParams(params),params,sunOut);"}))
        return false;
    const std::string ready = bodyAfter(code, "boolTransparencyPasses::litReady()const{");
    return eachOnce(ready, {"pipelines_.isFinal(pair->mesh)", "pipelines_.isFinal(pair->indexed)"});
}

// P8: the lane hands the union, the scene renderer's record and the resolve's lighting words over; the two records it reads.
bool laneOk14a(const std::string& lane, const std::string& scene, const std::string& visibility) {
    if (!eachOnce(lane, {"transparency_->requestAll(true);if(transparency_&&transparentKernelsWanted(facts))transparency_->requestLit(true,"
                         "store_->pipelineFeatureUnion());",
                         "transparency_->requestAll(false);if(transparentKernelsWanted(list))transparency_->requestLit(false,"
                         "store_->pipelineFeatureUnion());"}))
        return false;
    // The load: the list bits first, then the waited-for loading requests (decision 11 R7; the 24 review's reload case).
    if (!inOrderOnce(bodyAfter(lane, "voidEngine::loadF16TransparentList(){"),
                     {"if(transparency_)transparency_->setListBits(transparentListBits(facts));", "transparency_->requestAll(true);",
                      "transparency_->requestLit(true,store_->pipelineFeatureUnion());"}))
        return false;
    const std::string prepare = bodyAfter(lane, "voidEngine::prepareF16Transparency(constTransparentListFacts&list,booltoggled,u32renderWidth,u32renderHeight,floatmipBias){");
    if (!inOrderOnce(prepare, {"constFrameConstants&sceneConstants=renderer_->frameConstantsData();", "params.lights=lights_;",
                               "params.sceneConstants=&sceneConstants;", "params.sceneConstantsAddress=renderer_->frameConstantsAddress();",
                               "params.sceneLightsAddress=renderer_->lightsAddress();", "if(shadows_&&visibility_){",
                               "constGPUResolveLightingParams&resolve=visibility_->lightingParams();",
                               "params.sunIndex=shadows_->sunIndex();", "params.physicalGI=(resolve.flags&16u)!=0u;",
                               "transparency_->prepareFrame(facts,params);"}))
        return false;
    if (countOf(scene, "constMTL::GPUAddressframeConstants=put(&frameConstantsData,sizeof(frameConstantsData));"
                       "frameConstantsData_=frameConstantsData;") != 1)
        return false;
    const std::string lighting = bodyAfter(visibility, "voidVisibilityRenderer::prepareLighting(u32flags,u32sunIndex,std::array<float,3>"
                                                       "environment,floatsunAngularRadius){");
    return countOf(lighting, "lightingRecord_=p;") == 1 && countOf(visibility, "lightingRecord_=p;") == 1;
}

} // namespace

TEST_CASE("F16 14a P1: the lit stage-in equals the transparent stages' struct") {
    const std::string header = repoText("shaders/transparency_shading.h");
    const std::string draw   = repoText("shaders/transparency_draw.metal");
    REQUIRE_FALSE(header.empty());
    REQUIRE_FALSE(draw.empty());
    CHECK(stageInOk(header, draw));
    REQUIRE(countOf(header, "float volumeScale [[flat]];") == 2);
    CHECK_FALSE(stageInOk(replaceOnce(header, "float volumeScale [[flat]];", ""), draw));
    REQUIRE(countOf(header, "uint   mirrored [[flat]];") == 2);
    CHECK_FALSE(stageInOk(replaceOnce(header, "uint   mirrored [[flat]];", "uint   mirrored;"), draw));
}

TEST_CASE("F16 14a P2: the lit textures are one handle table in slot order") {
    CHECK(bodyAfter(codeOf("shaders/transparency_shading.h"), "structTransparencySurfaceTextures{") == EXPECTED_HANDLES);
}

TEST_CASE("F16 14a P3: the one lit fragment, its sun normal, its row and the row conversion") {
    const std::string raw = repoText("shaders/transparency_lit_body.inc");
    CHECK(withDirectives(raw) == EXPECTED_LIT_FRAGMENT);
    const std::string shading = codeOf("shaders/transparency_shading.h");
    CHECK(bodyAfter(shading, SUN_NORMAL_HEAD) == EXPECTED_SUN_NORMAL);
    CHECK(bodyAfter(shading, ROW_HEAD) == EXPECTED_ROW);
    CHECK(codeOf("shaders/oit_imageblock.h") == EXPECTED_IMAGEBLOCK);
    // Canary: the RT parameters outside their switch, in every module.  It still compiles: the types are visible everywhere.
    const std::string rtParams = "    , const device GPUInstance* instances [[buffer(MR_INSTANCES)]],\n"
                                 "    instance_acceleration_structure tlas [[buffer(TF_TLAS)]],\n"
                                 "    intersection_function_table<triangle_data, instancing> ift [[buffer(TF_IFT)]]\n";
    CHECK(withDirectives(damage(raw, "#ifdef TL_SUN_RT\n" + rtParams + "#endif\n", "#ifdef TL_SUN_RT\n#endif\n" + rtParams)) !=
          EXPECTED_LIT_FRAGMENT);
}

TEST_CASE("F16 14a P4: the lit modules are inclusions of the body; the shared header holds no table and no rule of another pass") {
    CHECK(withDirectives(repoText("shaders/transparency_lit.metal")) == EXPECTED_MODULE);
    CHECK(withDirectives(repoText("shaders/transparency_lit_rt.metal")) == EXPECTED_RT_MODULE);
    CHECK(withDirectives(repoText("shaders/transparency_lit_csm.metal")) == EXPECTED_CSM_MODULE);
    const std::string header = repoText("shaders/transparency_shading.h");
    CHECK(withDirectives(header).starts_with(EXPECTED_HEADER_START));
    // Canary: without the pop the lit modules compile with unused functions of their own.
    CHECK_FALSE(withDirectives(damage(header, "#pragma clang diagnostic pop\n", "")).starts_with(EXPECTED_HEADER_START));
    CHECK(headerScanOk(header));
    CHECK_FALSE(headerScanOk(header + "\nconstant float kLitTable[2] = {0.0f, 1.0f};\n"));
}

TEST_CASE("F16 14a P5: runsShadeSurface names transparency_lit_fs (SPECULAR_MS reaches the lit pipelines)") {
    const std::string cache = repoText("src/platform/metal/pipeline_cache.cpp");
    REQUIRE_FALSE(cache.empty());
    CHECK(shadeListOk(cache));
    REQUIRE(countOf(cache, ", \"transparency_lit_fs\"") == 1);
    CHECK_FALSE(shadeListOk(replaceOnce(cache, ", \"transparency_lit_fs\"", "")));
}

TEST_CASE("F16 14a P6: the transparent draw uses the lit pipeline and binds the lit slots after the meshlet slots") {
    const std::string code = codeOf("src/platform/metal/transparency_passes.cpp");
    REQUIRE(code.find("voidTransparencyPasses::encodeTransparentDraws(") != std::string::npos);
    CHECK(drawCodeOk(code));
    CHECK_FALSE(drawCodeOk(damage(code, "bindLitSlots(rasterTable_);", "")));
    CHECK_FALSE(drawCodeOk(damage(code, "mesh_->bindTransparentDraw(rasterTable_);bindLitSlots(rasterTable_);",
                                  "bindLitSlots(rasterTable_);mesh_->bindTransparentDraw(rasterTable_);")));
    CHECK_FALSE(drawCodeOk(damage(code, "returnlitReady()&&indexedReady();", "returnindexedReady();")));
    CHECK_FALSE(drawCodeOk(damage(code, "prepareLights(word)", "transparencyParams(word)")));
    // Canaries: the indexed table without the lit slots (slot 4 unbound, the scene's lightCount); the indexed draw on the mesh
    // pipeline; a request in setListBits (the form the 24 review found requesting with loading = false on a reload).
    CHECK_FALSE(drawCodeOk(damage(code, "bindLitSlots(indexedTable_);", "")));
    CHECK_FALSE(drawCodeOk(damage(code, "pipelines_.render(litIndexedHandle());if(!indexed", "pipelines_.render(litMeshHandle());if(!indexed")));
    CHECK_FALSE(drawCodeOk(damage(code, "listBits_=bits;}", "listBits_=bits;handles_[0]=pipelines_.request(transparencyClearRowsDesc());}")));
}

TEST_CASE("F16 14a P7: the lit host code binds every declared slot, creates the dummies at the first request, selects the lights") {
    const std::string code = codeOf("src/platform/metal/transparency_passes_lit.cpp");
    REQUIRE(code.find("voidTransparencyPasses::bindLitSlots(") != std::string::npos);
    CHECK(litHostOk(code));
    CHECK_FALSE(litHostOk(damage(code, "table->setAddress(zeros,TF_FOG_CELLS);", "")));
    CHECK_FALSE(litHostOk(damage(code, "constbooldropSun=params.corrupt==TRANSPARENCY_CORRUPT_SUN;", "constbooldropSun=false;")));
    CHECK_FALSE(litHostOk(damage(code, "pipelines_.isFinal(pair->indexed)&&", "")));
    CHECK_FALSE(litHostOk(damage(code, "transparentFrameConstants(*params.sceneConstants,", "transparentFrameConstants(FrameConstants{},")));
    // Canaries: the load path requesting without the loading flag (a non-loading request at load), the pair without its bits.
    CHECK_FALSE(litHostOk(damage(code, "pipelines_.request(descs.mesh,loading)", "pipelines_.request(descs.mesh,false)")));
    CHECK_FALSE(litHostOk(damage(code, "pair.mask==mask&&pair.bits==bits", "pair.mask==mask")));
}

TEST_CASE("F16 14a P8: the lane hands the union, the scene renderer's record and the resolve's lighting words over") {
    const std::string lane       = codeOf("src/app/engine_f16_oit.cpp");
    const std::string scene      = codeOf("src/platform/metal/scene_renderer.cpp");
    const std::string visibility = codeOf("src/platform/metal/visibility_renderer.cpp");
    REQUIRE(lane.find("voidEngine::prepareF16Transparency(") != std::string::npos);
    CHECK(laneOk14a(lane, scene, visibility));
    CHECK_FALSE(laneOk14a(damage(lane, "if(transparency_&&transparentKernelsWanted(facts))transparency_->requestLit(true,store_->pipelineFeatureUnion());", ""),
                          scene, visibility));
    CHECK_FALSE(laneOk14a(damage(lane, "params.sceneConstants=&sceneConstants;", ""), scene, visibility));
    // Canary: the load's lit request before its list bits.
    const std::string bits = "if(transparency_)transparency_->setListBits(transparentListBits(facts));";
    const std::string litLoad = "if(transparency_&&transparentKernelsWanted(facts))transparency_->requestLit(true,store_->pipelineFeatureUnion());";
    CHECK_FALSE(laneOk14a(damage(damage(lane, bits, ""), litLoad, litLoad + bits), scene, visibility));
    CHECK_FALSE(laneOk14a(lane, damage(scene, "frameConstantsData_=frameConstantsData;", ""), visibility));
    CHECK_FALSE(laneOk14a(lane, scene, damage(visibility, "lightingRecord_=p;", "")));
}

// ===== F16 battery fix F3 (2026-12-02): the TF_TEXTURES handle table ===============================================================
// The final battery's rows 6 and 8 failed with "Fragment shader cannot be used with indirect command buffers": Metal refuses an
// ICB-capable render pipeline whose fragment reads an argument-table texture (13b's "Transparency lit indexed" / "lit rt indexed"
// with every texture-reading specialisation), and accepts the same texture read through a handle in a buffer (device probe,
// .scratch/f16/battery/icb-texture-probe.swift).  The lit fragments read textures 1..8 from TF_TEXTURES; the host records each
// handle per argument table and uploads the table right before each surface draw.

namespace {

struct IcbTextureCode {
    std::string passes;               // transparency_passes.cpp
    std::vector<std::string> binders; // transparency_passes_{lit,gi,csm,raster}.cpp
};

IcbTextureCode icbTextureCode() {
    IcbTextureCode c;
    c.passes = codeOf("src/platform/metal/transparency_passes.cpp");
    for (const char* b : {"src/platform/metal/transparency_passes_lit.cpp", "src/platform/metal/transparency_passes_gi.cpp",
                          "src/platform/metal/transparency_passes_csm.cpp", "src/platform/metal/transparency_passes_raster.cpp"})
        c.binders.push_back(codeOf(b));
    return c;
}

bool icbTexturesOk(const IcbTextureCode& c) {
    // The surface binders write handles only; the upload runs after every binding of its table and before its draw.
    for (const std::string& b : c.binders)
        if (countOf(b, "setTexture(") != 0) return false;
    const std::string mesh = bodyAfter(c.passes, "voidTransparencyPasses::encodeTransparentDraws(MTL4::RenderCommandEncoder*enc)const{");
    if (!inOrderOnce(mesh, {"bindFogSlots(rasterTable_);", "enc->setRenderPipelineState(lit);", "uploadSurfaceTextures(rasterTable_);",
                            "enc->setArgumentTable(rasterTable_,MTL::RenderStageObject|MTL::RenderStageMesh|MTL::RenderStageFragment);",
                            "enc->drawMeshThreadgroups(args,"}))
        return false;
    const std::string indexed = bodyAfter(c.passes, "voidTransparencyPasses::encodeIndexedDraw(MTL4::RenderCommandEncoder*enc)const{");
    if (!inOrderOnce(indexed, {"bindFogSlots(indexedTable_);", "mesh_->bindTransparentAdmission(indexedTable_);",
                               "uploadSurfaceTextures(indexedTable_);", "scene_->encodeIcb(enc,indexed,depthTest_,indexedTable_,"}))
        return false;
    if (countOf(c.passes, "uploadSurfaceTextures(") != 3) return false; // the two calls and the definition
    const std::string upload = bodyAfter(c.passes, "voidTransparencyPasses::uploadSurfaceTextures(MTL4::ArgumentTable*table)const{");
    return inOrderOnce(upload, {"for(u32slot=TF_TEX_IRRADIANCE;slot<=TF_TEX_OPAQUE_DEPTH;++slot)if((*handles)[slot]._impl==0)throwstd::logic_error();",
                                "table->setAddress(lighting::upload(context_,*handles),TF_TEXTURES);"}) &&
           countOf(bodyAfter(c.passes, "voidTransparencyPasses::bindSurfaceTexture(MTL4::ArgumentTable*table,MTL::Texture*texture,u32slot)const{"),
                   "(*handles)[slot]=texture->gpuResourceID();") == 1;
}

} // namespace

TEST_CASE("F16 battery fix F3: the host writes the lit textures as TF_TEXTURES handles, uploaded before both surface draws") {
    const IcbTextureCode c = icbTextureCode();
    CHECK(icbTexturesOk(c));
    // Canaries: a binder writing the table again; the indexed upload dropped; the mesh upload after its draw; the unbound-handle
    // check removed.
    IcbTextureCode table = c;
    table.binders[1]     = damage(c.binders[1], "bindSurfaceTexture(table,giMoments_,TF_TEX_MOMENTS);",
                                  "table->setTexture(giMoments_->gpuResourceID(),TF_TEX_MOMENTS);");
    CHECK_FALSE(icbTexturesOk(table));
    IcbTextureCode noIndexed = c;
    noIndexed.passes         = damage(c.passes, "uploadSurfaceTextures(indexedTable_);", "");
    CHECK_FALSE(icbTexturesOk(noIndexed));
    IcbTextureCode late = c;
    late.passes         = damage(damage(c.passes, "uploadSurfaceTextures(rasterTable_);", ""),
                                 "enc->drawMeshThreadgroups(args,MTL::Size::Make(MESHLET_OBJECT_GROUP,1,1),MTL::Size::Make(MESHLET_MESH_GROUP,1,1));",
                                 "enc->drawMeshThreadgroups(args,MTL::Size::Make(MESHLET_OBJECT_GROUP,1,1),MTL::Size::Make(MESHLET_MESH_GROUP,1,1));"
                                 "uploadSurfaceTextures(rasterTable_);");
    CHECK_FALSE(icbTexturesOk(late));
    IcbTextureCode unchecked = c;
    unchecked.passes         = damage(c.passes, "if((*handles)[slot]._impl==0)throwstd::logic_error();", ";");
    CHECK_FALSE(icbTexturesOk(unchecked));
}
