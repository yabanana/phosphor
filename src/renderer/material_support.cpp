#include "renderer/material_support.h"

#include <json.hpp> // nlohmann/json, shipped with tinygltf

#include <algorithm>
#include <array>
#include <map>

namespace phosphor {

const char* supportLevelName(SupportLevel level) {
    switch (level) {
        case SupportLevel::Implemented:  return "implemented";
        case SupportLevel::Approximated: return "approximated";
        case SupportLevel::Unsupported:  return "unsupported";
    }
    return "unsupported";
}

const char* inputLabelName(InputLabel label) {
    switch (label) {
        case InputLabel::Ratified:         return "ratified";
        case InputLabel::ReleaseCandidate: return "release-candidate";
        case InputLabel::Draft:            return "draft";
        case InputLabel::Phosphor:         return "phosphor";
    }
    return "ratified";
}

const MaterialSupportTable& currentSupportTable() {
    // F15.1: the base model, the folded emissive strength, the baked uniform
    // texture transform and (ticket 05) ior + specular are rendered.  Each later
    // ticket flips its feature here (and names its approximation).
    static const MaterialSupportTable table = [] {
        MaterialSupportTable t;
        t.base.level                    = SupportLevel::Implemented;
        t.emissiveStrength.level        = SupportLevel::Implemented;
        t.textureTransformUniform.level = SupportLevel::Implemented;
        t.textureTransformPerSlot.level = SupportLevel::Implemented;
        // F15 closure: KHR_materials_unlit is lowered onto the emission path (emission = base colour, no reflection, features
        // dropped) and excluded from the sampled emitters and the GI hit emission, so it lights nothing.  COLOR_0 multiplies the displayed colour (the
        // vertex colour stream, F15 closure: tools/f15_vertex_color_check.py), so the extension is complete: Implemented.
        // KHR_lights_punctual: the spot cone falloff of every engine light path is smoothstep(cosOuter, cosInner, cos angle) (measured on legacy, ReSTIR and clustered DI,
        // tools/f15_spot_falloff_check.py); the informative formula of the extension is its square-of-linear t^2, the blend between the cones being implementation-defined.
        t.punctualLights.level         = SupportLevel::Approximated;
        t.punctualLights.approximation = "spot_falloff_smoothstep_not_informative_t2";
        t.unlit.level         = SupportLevel::Implemented;
        // F15.1: ior + specular shade every primary light path: the resolve and forward paths (direct sun and
        // analytic lights, environment, GI diffuse weight), ReSTIR and clustered DI (ticket 07: lobe guide), and
        // (ticket 08) the specular transport (SSR, RT reflections, probes/environment split-sum) and the composite
        // diffuse weight.  The remaining declared approximation (decision 06): secondary RT hits (reflection, GI
        // and probe-capture hit surfaces) keep the base reduction albedo * (1 - metallic) + GGX.
        FeatureSupportEntry& specular = t.features[static_cast<u32>(MaterialFeature::SpecularIor)];
        specular.level                = SupportLevel::Approximated;
        specular.approximation        = "secondary_rt_hits_use_base_reduction";
        // F15.1 (ticket 09): clearcoat shades every primary light path: resolve/forward (analytic lights, the sun disk
        // quadrature of the coat lobe, environment split-sum, emission and base attenuated by 1 - c F_c), ReSTIR and
        // clustered DI (the coated BSDF in target and shading, the coat lobe's emitter share by the coat roughness),
        // the transport (one sample chooses the coat or the base lobe by albedo weight, mixture pdf) and the composite,
        // the denoiser (stable lobe key, sharper roughness).  Declared approximations (decision 06): secondary RT hits
        // ignore the coat, and emissive materials keep their uncoated emission as sampled DI emitters.
        FeatureSupportEntry& clearcoat = t.features[static_cast<u32>(MaterialFeature::Clearcoat)];
        clearcoat.level                = SupportLevel::Approximated;
        clearcoat.approximation        = "secondary_rt_hits_ignore_coat;di_emitters_uncoated";
        // F15.1 (ticket 10): sheen shades every primary light path: resolve/forward (Charlie D and V on analytic lights and the
        // sun, the sun lobe point-evaluated at the disk centre; base and environment scaled by the albedo scaling from the
        // sheen table, the exact min form for lights, the view-only form for the environment), ReSTIR and clustered DI
        // (target and shading), the transport weight and the composite (the sheen environment term S E L(N) lives in the
        // composition: GI irradiance / pi, the declared environment without GI).  Declared approximations (decision 06): the
        // transport does not sample the lobe, captured probes do not light the sheen term (the declared environment does),
        // secondary RT hits ignore sheen, and the Charlie visibility albedo is clamped to 1 at grazing views of narrow lobes.
        FeatureSupportEntry& sheen = t.features[static_cast<u32>(MaterialFeature::Sheen)];
        sheen.level                = SupportLevel::Approximated;
        sheen.approximation        = "lobe_not_sampled_environment_term_in_composition;sun_disk_point_evaluated;secondary_rt_hits_ignore_sheen";
        // F15.1 (ticket 11): anisotropy shades every primary light path with the exact anisotropic GGX D and V of the rotated tangent frame
        // (the vertex tangent's handedness and the mirrored-instance sign give a mirrored instance the exact mirror image): resolve/forward
        // (analytic lights, the sun disk keyed on the narrow axis alpha_b), ReSTIR and clustered DI (target and shading), and the transport
        // (anisotropic visible-normal sampling, exact weight).  Declared approximations (decision 06): the environment term keeps the bent
        // normal for the fetch direction and evaluates the split sum at the effective roughness sqrt(alpha_eff), alpha_eff =
        // sqrt((alpha_t^2 + alpha_b^2) / 2) (6-7 % above the exact quadrature at strength 1 on a metal), secondary RT hits ignore the
        // anisotropy, a primitive without tangents resolves it as strength 0, and the narrow-lobe (alpha < 0.05) sun disk and the
        // anisotropy texture are not validated against an independent reference yet.
        FeatureSupportEntry& anisotropy = t.features[static_cast<u32>(MaterialFeature::Anisotropy)];
        anisotropy.level                = SupportLevel::Approximated;
        anisotropy.approximation        = "environment_split_sum_at_effective_roughness;secondary_rt_hits_ignore_anisotropy;no_tangents_means_isotropic";
        // F15.1 (ticket 12): iridescence replaces the Fresnel of the specular lobe with the specification's thin-film Fresnel (the
        // Belcour-Barla closed form of the README, dielectric and metal layers with rgb_mix) at the V.H of every light sample: analytic
        // lights, each sun-disk sample, ReSTIR and clustered DI (target and shading) and the transport weight at the sampled V.H.
        // Declared approximations (decision 06): the environment, the composite diffuse weight 1 - max(E_irid) and the probe split sum
        // evaluate the film once at N.V and hold it constant over the lobe (3.8 % worst on the fixture films against the exact quadrature),
        // secondary RT hits ignore the film.  Interpretation of the unspecified d = 0 (orchestrator decision 2026-11-13): thickness 0
        // disables the film exactly (the base model); positive thicknesses use the specification's function as written, without the
        // smoothstep towards the outside ior of the Sample Viewer.  Combinations with the other lobes are composed (the film only replaces
        // the Fresnel; the coat ignores the interface between coat and film as the specification says) but not validated; the
        // factor and thickness textures are not validated against an independent reference yet.
        FeatureSupportEntry& iridescence = t.features[static_cast<u32>(MaterialFeature::Iridescence)];
        iridescence.level                = SupportLevel::Approximated;
        iridescence.approximation        = "environment_film_at_nv_constant_over_lobe;thickness_zero_disables_film;secondary_rt_hits_ignore_iridescence";
        // F15.1 (ticket 16): the subsurface feature in THIN mode (KHR_materials_diffuse_transmission, the draft scatter without a volume, the
        // description file): the Lambert BTDF of lights behind the surface (analytic lights, the sun disk centre, ReSTIR and clustered DI in
        // target and shading with visibility rays leaving from the light's side), the back-side environment (declared weight
        // w color (1 - E_d) (1 - 0.16 N.V), exact within 3 % of the quadrature), and the composite.  Declared approximations (decision 06):
        // the transmitted GI term reads the probe-grid irradiance at -N (ticket 19: a second lookup of the pixel's position with the
        // geometric normal negated, written next to the GI irradiance in EVERY GI mode: DDGI, the radiance cache and ReSTIR GI maintain the same
        // probe atlas, and in the legacy resolve path without a reflection composite as well, F15 closure), secondary RT hits ignore the transmission, the draft's
        // anisotropic scatter split and the weight/colour textures are not validated against an independent reference.  Ticket 19 composes the
        // thin lobe with a clearcoat on every primary path (the coat attenuates the reflected and transmitted lobes by 1 - c F_c and adds its
        // own lobe, validated against the independent reference); thin + sheen, anisotropy, iridescence or ior/specular are not composed in the
        // resolve branch and the reference refuses them.  The volumetric mode (ticket 17) is declared Approximated below.
        FeatureSupportEntry& subsurface = t.features[static_cast<u32>(MaterialFeature::Subsurface)];
        subsurface.level                = SupportLevel::Approximated;
        subsurface.approximation        = "thin_mode_only;gi_at_minus_n_probe_grid_lookup_in_every_gi_mode;secondary_rt_hits_ignore_transmission;thin_composed_with_clearcoat_only";
        // F15.1 (ticket 17): the VOLUMETRIC mode.  Screen-space Burley normalised diffusion (ADR-0005): the resolve strips the diffuse term of
        // the pixel (lights and ambient) into a diffuse-irradiance target, subsurface.metal spreads it with the Christensen-Burley profile
        // (21 or 55 golden-angle samples at the equal-mass radii of the mixture of the three channel profiles, metres to pixels from the
        // pixel's depth, sub-pixel footprint skipped, same material, 3D distance and surface-area factor, self-normalised) and adds it to the
        // colour before reflections, atmosphere and post.  Declared approximations: only the diffuse term the resolve evaluates is diffused (its
        // analytic lights and sun, and the ambient where no composite owns it); the DI local-light, GI and ambient terms of the reflection
        // composite and the denoiser stay on the base model of the pixel: not diffused, no back-lit translucency of thick volumes
        // (a screen-space gather sees only the visible surface), the profile is a diffusion approximation (the pixels with a mean free path
        // above 10 % of the piece size are reported, not gated), colour / radius-scale / weight textures modulate the irradiance but not the
        // profile shape, the anisotropy enters through the similarity relation (radius / (1 - rho g)), combinations with a coat, sheen,
        // anisotropy, iridescence or transmission lobe keep the base diffuse of that pixel, the local lights supplied by DI (localDirect) are not
        // diffused, and the on-tile resolve experiment has no diffusion.
        t.subsurfaceVolumetric.level    = SupportLevel::Approximated;
        t.subsurfaceVolumetric.approximation =
            "screen_space_burley_diffusion;resolve_lights_only_di_gi_composite_terms_not_diffused;no_back_lit_translucency;"
            "profile_shape_ignores_textures;anisotropy_by_similarity_relation;not_composed_with_other_diffuse_lobes;"
            "optional_rt_walk_tier_see_the_subsurface_report_object";
        // F15.1 (ticket 13): KHR_materials_transmission + KHR_materials_volume, ray-traced (ADR-0004).  The diffuse base of the visible surface is
        // mixed by 1 - t in every primary path; the reflected lobes keep DI, RT reflections and the denoiser.  With --rt on the transport draws
        // ONE Fresnel-chosen sample per pixel: reflection (today's lobes) or refraction through a GGX microfacet (rough BTDF, separable Smith),
        // traced with RT whatever the reflection roughness band, crossing at most 4 interface events (the visible surface included) that accept the
        // inside back faces of the medium (single-sided closed meshes too), Beer-Lambert c^(x/d) along the real inside segment, thin-walled
        // surfaces without bend or offset, glass behind glass, emitters hit by refracted rays owned by the transport (thin-walled DI covers
        // delta lights behind the pane through the glTF thin BTDF); the denoiser gets the refract lobe id/axis and the IOR-scaled roughness;
        // MetalFX temporal treats the pixel as reactive.  Declared approximations (decisions 06/09): without RT the transmitted radiance is the
        // probe/environment along the refracted direction with the volume thickness hint as path length (never SSR); the transmission factor
        // applies at the camera-visible surface only (interior crossings are pure dielectric interfaces); an event beyond the 4th ends in the
        // environment; Schlick Fresnel (the exact one differs by <= 1.2 % mean on the fixtures); direct light through two interfaces is
        // excluded (caustics); non-shadow GI/probe/secondary RT hits see glass as an opaque base reduction; AO, RT froxel fog, ReSTIR
        // reconnection and sky visibility rays see glass as opaque (owner exclusion (a), docs/plans/F15.md); a rough thin-walled surface and the
        // thickness/transmission textures are not validated against an independent reference.
        // F15.1 (ticket 14): RT shadow rays (sun, DI visibility ReSTIR and clustered, GI shadow rays, reflection secondary lighting) cross glass
        // on a straight line and multiply an RGB transmittance: (1 - Schlick F) per surface at the ray angle, transmission x (1 - metallic) x
        // baseColor tint once at the entry surface (a thin-walled surface counts once), Beer-Lambert from the signed entry/exit distance sum,
        // order independent; non-transmissive casters (opaque or alpha-masked) stop the ray; the shadow is NOT shifted by refraction (a planar
        // slab shifts it by centimetres) and focuses no light (caustics).  F15.1 (ticket 15): the CSM path draws transmissive casters into a
        // per-cascade transmittance map (one layer per texel, resolution of the cascade), alpha-masked ones too with their cut-out texels
        // discarded (F16 ticket 44a); the map is drawn every frame also with --shadow-cache on (F15 closure, ticket 44b).  Ticket 20 measured
        // it on 2 cm curved glass: the default 2048 map loses the shadow (T = 1.03), an 8192 map gives T = 0.47 against 0.39 for RT.
        // The froxel fog without RT (fogCsm, shaders/fog.metal) reads only the opaque depth maps: glass drawn into the map casts no fog shadow.
        FeatureSupportEntry& transmission = t.features[static_cast<u32>(MaterialFeature::Transmission)];
        transmission.level                = SupportLevel::Approximated;
        transmission.approximation        = "rt_refraction_one_fresnel_chosen_sample;rt_off_probes_environment_along_refracted_ray;factor_at_visible_surface_only;"
                                            "at_most_4_interface_events;schlick_fresnel;caustics_excluded;secondary_gi_and_probe_hits_ignore_transmission;"
                                            "ao_fog_reconnection_sky_rays_see_glass_opaque;"
                                            "rt_shadow_rays_attenuate_through_glass_straight_line;csm_shadows_one_transmittance_layer_per_texel;"
                                            "csm_transmittance_map_ignores_color0_alpha;csm_fog_ignores_glass_in_transmittance_map";
        FeatureSupportEntry& volume = t.features[static_cast<u32>(MaterialFeature::Volume)];
        volume.level                = SupportLevel::Approximated;
        volume.approximation        = "beer_lambert_along_real_inside_segment_with_rt;rt_off_uses_thickness_hint;thickness_texture_ignored_with_rt;no_scattering";

        // F16 (ticket 03): the frozen ids of the transparency, particle and decal systems (78 ids, each in exactly one entry; the ticket
        // names the ticket that implements or first verifies each).  Ids are appended in the ticket's row order.  The F16 closure (OIT5,
        // 9cc079cd) retired indexed_overflow_frames_not_sorted_back_to_front: overflow frames are drawn in the transparent list's order.
        t.alphaBlend.level = SupportLevel::Approximated;
        t.alphaBlend.approximation =
            "blending_array_exact_up_to_4_fragments_per_pixel;"
            "beyond_4_farthest_rows_merged_weakly_order_dependent_counted;"
            "transparent_geometry_capped_at_4m_triangles_per_pass_excess_not_drawn_counted;"
            "partial_render_flush_not_reproducible;"
            "lighting_sun_one_unfiltered_shadow_ray;"
            "local_lights_unshadowed_at_most_8_nearest;"
            "no_restir_rt_reflections_probes_or_emissive_triangle_lights;"
            "lite_shadow_rays_see_glass_opaque;"
            "rt_sun_ray_on_transparent_fragments_with_csm_opaque_receivers;"
            "textured_surfaces_use_raster_derivatives;"
            "transparent_fragments_use_fast_resolve_module;"
            "no_csm_shadow_from_blended_casters_on_transparent_fragments;"
            "thin_subsurface_back_lobe_uses_own_front_irradiance;"
            "no_aerial_perspective;"
            "excluded_inside_or_above_cloud_layer;"
            "invisible_to_reflection_gi_ao_fog_rays;"
            "coverage_shadows_only_by_transmitted_shadow_rays_and_csm_transmittance_map;"
            "blended_transmissive_casts_coverage_only;"
            "blended_emissive_mesh_not_a_light;"
            "csm_coverage_of_blended_casters_ignores_color0_alpha;"
            "no_decals_on_blended_surfaces;"
            "no_depth_or_motion_written;"
            "lit_blended_surfaces_not_under_metalfx_temporal;"
            "metalfx_temporal_denoised_composited_with_reactive_1;"
            "runtime_blend_edit_held_until_pipelines_final_counted;"
            "legacy_forward_path_renders_opaque;"
            "csm_lookup_on_transparent_fragments_single_cascade_no_blend";
        t.rasterTransport.level = SupportLevel::Approximated;
        t.rasterTransport.approximation =
            "one_refraction_at_entry_exit_from_thickness_hint_times_instance_scale;"
            "one_pyramid_sample_roughness_lod;"
            "no_transparents_in_the_refraction;"
            "scalar_transmittance_for_what_is_behind;"
            "refraction_samples_fogged_opaque_image_layer_adds_own_in_scatter;"
            "thin_walled_closed_meshes_refract_on_both_faces;"
            "composite_clamped_at_zero;"
            "blend_alpha_is_coverage_on_raster_transport;"
            "back_faces_of_volume_boundaries_discarded;"
            "foreground_test_relative_view_depth_margin_0_001;"
            "offscreen_exit_uses_declared_environment_edge_fade_0_05_inside_screen;"
            "liquid_thickness_from_one_scene_depth_lookup_exact_for_plane_parallel_layer;"
            "liquid_depth_lookup_at_own_pixel_not_refracted_texel;"
            "glass_opaque_to_ao_gi_fog_reflection_rays;"
            "refused_with_metalfx_temporal_denoised;"
            "not_validated_under_metalfx_temporal;"
            "raster_transport_under_fog_measured_not_validated";
        t.dispersion.level = SupportLevel::Approximated;
        t.dispersion.approximation =
            "three_pyramid_taps_per_channel_ior;"
            "green_channel_decides_path_foreground_and_fade;"
            "ignored_on_rt_transport_and_probes";
        t.systems.particles.level = SupportLevel::Approximated;
        t.systems.particles.approximation =
            "collision_only_against_camera_visible_depth_thickness_window;"
            "collision_resting_contact_tolerance_1mm_put_back_on_surface;"
            "collision_against_tangent_plane_per_pixel;"
            "no_shadows_cast;"
            "not_in_tlas_reflections_or_gi;"
            "not_light_sources;"
            "no_local_light_di;"
            "lighting_isotropic_no_normal;"
            "sun_visibility_1_without_rt;"
            "additive_particles_add_no_in_scatter;"
            "additive_particles_do_not_raise_reactive_mask;"
            "no_decals_on_particles;"
            "no_motion_vectors;"
            "not_drawn_on_legacy_forward_path;"
            "full_pool_drops_counted";
        t.systems.decals.level = SupportLevel::Approximated;
        t.systems.decals.approximation =
            "opaque_and_alpha_tested_receivers_only;"
            "absent_at_secondary_rt_hits;"
            "absent_on_legacy_forward_path;"
            "feature_lobes_not_modified_by_decals;"
            "volumetric_subsurface_walk_ignores_decal_base_color;"
            "inactive_with_tile_resolve_or_adaptive_shading;"
            "class_pipelines_compile_on_demand_with_material_binning;"
            "at_most_64_excess_dropped_counted;"
            "free_decals_under_hierarchy_or_motion_rejected_counted;"
            "overflow_fragments_plane_from_triangle_derivatives;"
            "decal_textures_isotropic_trilinear;"
            "emissive_decal_not_a_light;"
            "decal_emission_not_attenuated_by_coat;"
            "decal_normal_not_applied_to_clearcoat_or_anisotropy_direction;"
            "ddgi_irradiance_ignores_decal_normal;"
            "no_reactive_rule_for_moving_decals_metalfx_temporal";
        return t;
    }();
    return table;
}

namespace {

bool hasExtension(const std::vector<std::string>& list, const char* name) {
    return std::find(list.begin(), list.end(), name) != list.end();
}

std::string join(const std::vector<std::string>& v) {
    std::string out;
    for (size_t i = 0; i < v.size(); ++i) out += (i ? "," : "") + v[i];
    return out;
}

void describeSource(MaterialFeature f, const MaterialDescription& desc, const MaterialSourceInfo& info,
                    std::string& source, InputLabel& label) {
    std::vector<std::string> names;
    auto add = [&](const char* ext) {
        if (hasExtension(info.extensions, ext)) names.emplace_back(ext);
    };
    switch (f) {
        case MaterialFeature::SpecularIor:
            add("KHR_materials_specular");
            add("KHR_materials_ior");
            break;
        case MaterialFeature::Clearcoat:    add("KHR_materials_clearcoat"); break;
        case MaterialFeature::Sheen:        add("KHR_materials_sheen"); break;
        case MaterialFeature::Anisotropy:   add("KHR_materials_anisotropy"); break;
        case MaterialFeature::Iridescence:  add("KHR_materials_iridescence"); break;
        case MaterialFeature::Transmission: add("KHR_materials_transmission"); break;
        case MaterialFeature::Volume:       add("KHR_materials_volume"); break;
        case MaterialFeature::Subsurface:
            if (desc.subsurface) {
                switch (desc.subsurface->source) {
                    case SubsurfaceSource::KhrMaterialsScatterDraft:
                        source = "KHR_materials_scatter";
                        label  = InputLabel::Draft;
                        return;
                    case SubsurfaceSource::KhrMaterialsDiffuseTransmission:
                        source = "KHR_materials_diffuse_transmission";
                        label  = InputLabel::ReleaseCandidate;
                        return;
                    case SubsurfaceSource::DescriptionFile: break;
                }
            }
            break;
        case MaterialFeature::Layers: break;
    }
    if (names.empty()) {
        source = "material-description-file";
        label  = InputLabel::Phosphor;
    } else {
        source = join(names);
        label  = InputLabel::Ratified;
    }
}

FeatureSupport entry(const char* feature, const FeatureSupportEntry& e, std::string source, InputLabel label) {
    FeatureSupport f;
    f.feature       = feature;
    f.level         = e.level;
    f.approximation = e.level == SupportLevel::Approximated ? e.approximation : "";
    f.source        = std::move(source);
    f.label         = label;
    return f;
}

// F16 ticket 28: the encoding of a scene-depth thickness (a liquid), a Phosphor description field: the two liquid ids of 03's
// rasterTransport entry (tests/test_raster_transport_liquid.cpp S2 checks them against currentSupportTable()).
constexpr FeatureSupportEntry kThicknessSource{SupportLevel::Approximated,
                                               "liquid_thickness_from_one_scene_depth_lookup_exact_for_plane_parallel_layer;"
                                               "liquid_depth_lookup_at_own_pixel_not_refracted_texel"};

} // namespace

MaterialSupportReport buildSupportReport(const MaterialDescription& desc, const MaterialSourceInfo& info,
                                         const MaterialSupportTable& table) {
    MaterialSupportReport r;
    r.name              = info.name;
    r.unknownExtensions = info.unknownExtensions;
    r.warnings          = info.warnings;

    r.base = entry("base", table.base, "glTF 2.0 core", InputLabel::Ratified);

    // An unlit material carries only the lowering's internal specular block: it reports the encoding, not features.
    const u32 mask = desc.base.unlit ? 0u : featureMask(desc);
    for (u32 i = 0; i < MATERIAL_FEATURE_COUNT; ++i) {
        const auto f = static_cast<MaterialFeature>(i);
        if (!(mask & featureBit(f))) continue;
        std::string source;
        InputLabel  label = InputLabel::Ratified;
        describeSource(f, desc, info, source, label);
        const FeatureSupportEntry* support = &table.features[i];
        if (f == MaterialFeature::Subsurface && desc.subsurface) {
            if (desc.subsurface->mode == SubsurfaceMode::Volumetric) support = &table.subsurfaceVolumetric;
            if (desc.subsurface->source == SubsurfaceSource::KhrMaterialsScatterDraft) support = &table.scatterDraft;
        }
        r.features.push_back(entry(featureName(f), *support, source, label));
    }
    // glTF encodings that carry no material feature of their own.
    if (info.emissiveStrengthUsed)
        r.encodings.push_back(entry("emissive_strength", table.emissiveStrength, "KHR_materials_emissive_strength",
                                    InputLabel::Ratified));
    if (desc.base.unlit)
        r.encodings.push_back(entry("unlit", table.unlit, "KHR_materials_unlit", InputLabel::Ratified));
    // F16 (ticket 06): an encoding, not a feature (features mirror GPU constants); the approximation ids are the table's (ticket 03).
    if (desc.base.alphaMode == MaterialAlphaMode::Blend)
        r.encodings.push_back(entry("alpha_blend", table.alphaBlend, "alphaMode BLEND", InputLabel::Ratified));
    // F16 (ticket 28): the scene-depth thickness source (decision 07 "Liquids") is reported as an encoding labelled Phosphor.
    if (sceneDepthThickness(desc))
        r.encodings.push_back(entry("thickness_source", kThicknessSource, "material-description-file", InputLabel::Phosphor));
    // F16 (ticket 29): KHR_materials_dispersion on an active transmissive volume (the shader reads the word only for TRANSMISSION and
    // VOLUME) is an encoding (no feature bit of its own) with 03's ids; its transport is attached with the transmission's
    // (withTransmissionTransport: raster = three pyramid taps; rt / probes = ignored, declared).
    if (!desc.base.unlit && desc.volume && packedDispersion(desc.volume->dispersion) > 0.0f && featureActive(desc, MaterialFeature::Volume) &&
        featureActive(desc, MaterialFeature::Transmission)) {
        const bool gltf = hasExtension(info.extensions, "KHR_materials_dispersion");
        r.encodings.push_back(entry("dispersion", table.dispersion, gltf ? "KHR_materials_dispersion" : "material-description-file",
                                    gltf ? InputLabel::Ratified : InputLabel::Phosphor));
    }
    switch (info.transformStatus) {
        case TextureTransformStatus::None: break;
        case TextureTransformStatus::Uniform:
            r.encodings.push_back(entry("texture_transform", table.textureTransformUniform, "KHR_texture_transform",
                                        InputLabel::Ratified));
            break;
        case TextureTransformStatus::PerSlot:
            r.encodings.push_back(entry("texture_transform", table.textureTransformPerSlot, "KHR_texture_transform (per slot)",
                                        InputLabel::Ratified));
            break;
        case TextureTransformStatus::Unsupported:
            r.encodings.push_back(entry("texture_transform", FeatureSupportEntry{}, "KHR_texture_transform",
                                        InputLabel::Ratified));
            r.warnings.push_back("texture_transform: " + info.transformReason);
            break;
    }
    return r;
}

namespace {

using LevelCounts = std::array<u32, 3>;

std::string levelList(const std::map<std::string, LevelCounts>& perName) {
    std::string out;
    bool first = true;
    for (const auto& [name, c] : perName)
        for (size_t level = 0; level < 3; ++level) {
            if (!c[level]) continue;
            out += (first ? "" : " ") + name + ":" + supportLevelName(static_cast<SupportLevel>(level)) + "(" +
                   std::to_string(c[level]) + ")";
            first = false;
        }
    return out;
}

void addUnknown(std::vector<std::string>& unknown, const std::vector<std::string>& more) {
    for (const auto& e : more)
        if (!hasExtension(unknown, e.c_str())) unknown.push_back(e);
}

} // namespace

std::string formatSupportSummary(const std::vector<MaterialSupportReport>& materials,
                                 const std::vector<std::string>& assetUnknown) {
    LevelCounts totals{}, base{};
    std::map<std::string, LevelCounts> perFeature, perEncoding;
    std::vector<std::string> unknown = assetUnknown;
    for (const auto& m : materials) {
        if (m.valid()) ++base[static_cast<size_t>(m.base.level)];
        for (const auto& f : m.features) {
            ++totals[static_cast<size_t>(f.level)];
            ++perFeature[f.feature][static_cast<size_t>(f.level)];
        }
        for (const auto& e : m.encodings) ++perEncoding[e.feature][static_cast<size_t>(e.level)];
        addUnknown(unknown, m.unknownExtensions);
    }
    std::string baseText;
    for (size_t level = 0; level < 3; ++level)
        if (base[level])
            baseText += (baseText.empty() ? "" : " ") + std::string(supportLevelName(static_cast<SupportLevel>(level))) +
                        "(" + std::to_string(base[level]) + ")";
    return "MATERIALS count=" + std::to_string(materials.size()) + " base=[" + baseText + "]" +
           " implemented=" + std::to_string(totals[0]) + " approximated=" + std::to_string(totals[1]) +
           " unsupported=" + std::to_string(totals[2]) + " features=[" + levelList(perFeature) + "] encodings=[" +
           levelList(perEncoding) + "] unknown_extensions=[" + join(unknown) + "]";
}

std::string formatSupportDetail(const MaterialSupportReport& report) {
    auto one = [](const FeatureSupport& f) {
        std::string out = " " + f.feature + "=" + supportLevelName(f.level);
        if (!f.approximation.empty()) out += "(" + f.approximation + ")";
        if (f.label != InputLabel::Ratified) out += "[" + std::string(inputLabelName(f.label)) + "]";
        return out;
    };
    std::string out = "MATERIAL '" + report.name + "':" + one(report.base);
    if (!report.features.empty()) {
        out += " features:";
        for (const auto& f : report.features) out += one(f);
    }
    if (!report.encodings.empty()) {
        out += " encodings:";
        for (const auto& f : report.encodings) out += one(f);
    }
    if (!report.unknownExtensions.empty()) out += " unknown_extensions=" + join(report.unknownExtensions);
    for (const auto& w : report.warnings) out += " warning: " + w;
    return out;
}

std::string supportToJson(const std::vector<MaterialSupportReport>& materials,
                          const std::vector<std::string>& assetUnknown) {
    using Json = nlohmann::json;
    auto supportJson = [](const FeatureSupport& f) {
        Json e;
        e["feature"]       = f.feature;
        e["support"]       = supportLevelName(f.level);
        e["approximation"] = f.approximation;
        e["source"]        = f.source;
        e["label"]         = inputLabelName(f.label);
        if (!f.transport.empty()) e["transport"] = f.transport; // F16 ticket 24: omitted when empty (review m15)
        return e;
    };
    auto countsJson = [](const LevelCounts& c) {
        return Json{{"implemented", c[0]}, {"approximated", c[1]}, {"unsupported", c[2]}};
    };
    Json root;
    root["schema"] = "phosphor.materials.v3"; // v3 (F16 ticket 03): root `systems` (particles, decals); per-material keys are the v2 keys
    root["count"]  = materials.size();
    LevelCounts base{}, features{}, encodings{};
    Json list = Json::array();
    std::vector<std::string> unknown = assetUnknown;
    for (const auto& m : materials) {
        Json mj;
        mj["name"] = m.name;
        if (m.valid()) {
            ++base[static_cast<size_t>(m.base.level)];
            mj["base"] = supportJson(m.base);
        }
        Json fj = Json::array(), ej = Json::array();
        for (const auto& f : m.features) {
            ++features[static_cast<size_t>(f.level)];
            fj.push_back(supportJson(f));
        }
        for (const auto& f : m.encodings) {
            ++encodings[static_cast<size_t>(f.level)];
            ej.push_back(supportJson(f));
        }
        mj["features"]           = std::move(fj);
        mj["encodings"]          = std::move(ej);
        mj["unknown_extensions"] = m.unknownExtensions;
        mj["warnings"]           = m.warnings;
        addUnknown(unknown, m.unknownExtensions);
        list.push_back(std::move(mj));
    }
    root["base"]                     = countsJson(base);
    root["features"]                 = countsJson(features);
    root["encodings"]                = countsJson(encodings);
    root["unknown_extensions"]       = unknown;
    root["asset_unknown_extensions"] = assetUnknown;
    root["materials"]                = std::move(list);
    {
        // F16: particles and decals are not materials; their declared approximations live in a systems section.
        const MaterialSupportTable& table = currentSupportTable();
        Json systems = Json::array();
        const auto addSystem = [&](const char* name, const FeatureSupportEntry& entry) {
            systems.push_back(Json{{"system", name}, {"support", supportLevelName(entry.level)}, {"approximation", entry.approximation}});
        };
        addSystem("particles", table.systems.particles);
        addSystem("decals", table.systems.decals);
        root["systems"] = std::move(systems);
    }
    return root.dump(2);
}

std::vector<MaterialSupportReport> withTransmissionTransport(const std::vector<MaterialSupportReport>& reports, std::span<const u8> routed,
                                                             const std::string& unrouted, const MaterialSupportTable& table) {
    std::vector<MaterialSupportReport> out = reports;
    const std::string transmission = featureName(MaterialFeature::Transmission);
    for (size_t i = 0; i < out.size(); ++i) {
        if (!out[i].valid()) continue;
        const bool isRouted = i < routed.size() && routed[i] != 0;
        for (FeatureSupport& f : out[i].features) {
            if (f.feature != transmission) continue;
            f.transport = isRouted ? "raster" : unrouted;
            if (isRouted) f.approximation = table.rasterTransport.approximation;
        }
        for (FeatureSupport& e : out[i].encodings) { // F16 ticket 29: the dispersion encoding follows the transmission's transport
            if (e.feature == "dispersion") e.transport = isRouted ? "raster" : unrouted;
        }
    }
    return out;
}

} // namespace phosphor
