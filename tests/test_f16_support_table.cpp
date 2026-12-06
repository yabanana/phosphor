// F16 ticket 03: the support-table entries of the transparency, particle and decal systems.  The id lists are typed from the ticket's
// "Support table" section (78 ids: the ticket's 77 plus the two late additions, residue W4-R1, minus the id the F16 closure retired:
// indexed_overflow_frames_not_sorted_back_to_front, OIT5 9cc079cd), never generated from the table under test.
#include "renderer/material_support.h"

#include <doctest/doctest.h>
#include <json.hpp>

#include <algorithm>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace phosphor;
using Json = nlohmann::json;

namespace {

using IdList = std::vector<std::string>;

const std::vector<std::pair<std::string, IdList>>& literalEntries() {
    static const std::vector<std::pair<std::string, IdList>> entries = {
        {"alphaBlend",
         {"blending_array_exact_up_to_4_fragments_per_pixel",
          "beyond_4_farthest_rows_merged_weakly_order_dependent_counted",
          "transparent_geometry_capped_at_4m_triangles_per_pass_excess_not_drawn_counted",
          "partial_render_flush_not_reproducible",
          "lighting_sun_one_unfiltered_shadow_ray",
          "local_lights_unshadowed_at_most_8_nearest",
          "no_restir_rt_reflections_probes_or_emissive_triangle_lights",
          "lite_shadow_rays_see_glass_opaque",
          "rt_sun_ray_on_transparent_fragments_with_csm_opaque_receivers",
          "textured_surfaces_use_raster_derivatives",
          "transparent_fragments_use_fast_resolve_module",
          "no_csm_shadow_from_blended_casters_on_transparent_fragments",
          "thin_subsurface_back_lobe_uses_own_front_irradiance",
          "no_aerial_perspective",
          "excluded_inside_or_above_cloud_layer",
          "invisible_to_reflection_gi_ao_fog_rays",
          "coverage_shadows_only_by_transmitted_shadow_rays_and_csm_transmittance_map",
          "blended_transmissive_casts_coverage_only",
          "blended_emissive_mesh_not_a_light",
          "csm_coverage_of_blended_casters_ignores_color0_alpha",
          "no_decals_on_blended_surfaces",
          "no_depth_or_motion_written",
          "lit_blended_surfaces_not_under_metalfx_temporal",
          "metalfx_temporal_denoised_composited_with_reactive_1",
          "runtime_blend_edit_held_until_pipelines_final_counted",
          "legacy_forward_path_renders_opaque",
          "csm_lookup_on_transparent_fragments_single_cascade_no_blend"}},
        {"rasterTransport",
         {"one_refraction_at_entry_exit_from_thickness_hint_times_instance_scale",
          "one_pyramid_sample_roughness_lod",
          "no_transparents_in_the_refraction",
          "scalar_transmittance_for_what_is_behind",
          "refraction_samples_fogged_opaque_image_layer_adds_own_in_scatter",
          "thin_walled_closed_meshes_refract_on_both_faces",
          "composite_clamped_at_zero",
          "blend_alpha_is_coverage_on_raster_transport",
          "back_faces_of_volume_boundaries_discarded",
          "foreground_test_relative_view_depth_margin_0_001",
          "offscreen_exit_uses_declared_environment_edge_fade_0_05_inside_screen",
          "liquid_thickness_from_one_scene_depth_lookup_exact_for_plane_parallel_layer",
          "liquid_depth_lookup_at_own_pixel_not_refracted_texel",
          "glass_opaque_to_ao_gi_fog_reflection_rays",
          "refused_with_metalfx_temporal_denoised",
          "not_validated_under_metalfx_temporal",
          "raster_transport_under_fog_measured_not_validated"}},
        {"dispersion",
         {"three_pyramid_taps_per_channel_ior",
          "green_channel_decides_path_foreground_and_fade",
          "ignored_on_rt_transport_and_probes"}},
        {"particles",
         {"collision_only_against_camera_visible_depth_thickness_window",
          "collision_resting_contact_tolerance_1mm_put_back_on_surface",
          "collision_against_tangent_plane_per_pixel",
          "no_shadows_cast",
          "not_in_tlas_reflections_or_gi",
          "not_light_sources",
          "no_local_light_di",
          "lighting_isotropic_no_normal",
          "sun_visibility_1_without_rt",
          "additive_particles_add_no_in_scatter",
          "additive_particles_do_not_raise_reactive_mask",
          "no_decals_on_particles",
          "no_motion_vectors",
          "not_drawn_on_legacy_forward_path",
          "full_pool_drops_counted"}},
        {"decals",
         {"opaque_and_alpha_tested_receivers_only",
          "absent_at_secondary_rt_hits",
          "absent_on_legacy_forward_path",
          "feature_lobes_not_modified_by_decals",
          "volumetric_subsurface_walk_ignores_decal_base_color",
          "inactive_with_tile_resolve_or_adaptive_shading",
          "class_pipelines_compile_on_demand_with_material_binning",
          "at_most_64_excess_dropped_counted",
          "free_decals_under_hierarchy_or_motion_rejected_counted",
          "overflow_fragments_plane_from_triangle_derivatives",
          "decal_textures_isotropic_trilinear",
          "emissive_decal_not_a_light",
          "decal_emission_not_attenuated_by_coat",
          "decal_normal_not_applied_to_clearcoat_or_anisotropy_direction",
          "ddgi_irradiance_ignores_decal_normal",
          "no_reactive_rule_for_moving_decals_metalfx_temporal"}},
    };
    return entries;
}

// Fallback-only ids: added to their entry (and to the literal list above) in the same commit as the fallback, never otherwise.
const IdList& fallbackOnlyIds() {
    static const IdList ids = {"transparent_draws_indexed_every_frame", "attached_decal_local_transform_change_not_a_history_revision"};
    return ids;
}

// Retired ids: declarations a later fix made false; they must stay absent from every entry.  The F16 closure (OIT5, 9cc079cd) draws the
// overflow frames through the transparent order ICB in the transparent list's order.
const IdList& retiredIds() {
    static const IdList ids = {"indexed_overflow_frames_not_sorted_back_to_front"};
    return ids;
}

// The spec's eleven declared approximations (spec.md:528-549), by id.
const std::vector<std::pair<int, IdList>>& specCoverage() {
    static const std::vector<std::pair<int, IdList>> map = {
        {1, {"blending_array_exact_up_to_4_fragments_per_pixel", "beyond_4_farthest_rows_merged_weakly_order_dependent_counted"}},
        {2, {"lighting_sun_one_unfiltered_shadow_ray", "local_lights_unshadowed_at_most_8_nearest",
             "no_restir_rt_reflections_probes_or_emissive_triangle_lights", "lite_shadow_rays_see_glass_opaque"}},
        {3, {"no_aerial_perspective", "excluded_inside_or_above_cloud_layer", "metalfx_temporal_denoised_composited_with_reactive_1",
             "refused_with_metalfx_temporal_denoised"}},
        {4, {"one_refraction_at_entry_exit_from_thickness_hint_times_instance_scale", "one_pyramid_sample_roughness_lod",
             "no_transparents_in_the_refraction", "scalar_transmittance_for_what_is_behind"}},
        {5, {"liquid_thickness_from_one_scene_depth_lookup_exact_for_plane_parallel_layer"}},
        {6, {"collision_only_against_camera_visible_depth_thickness_window", "no_shadows_cast", "not_in_tlas_reflections_or_gi"}},
        {7, {"opaque_and_alpha_tested_receivers_only", "absent_at_secondary_rt_hits"}},
        {8, {"invisible_to_reflection_gi_ao_fog_rays", "coverage_shadows_only_by_transmitted_shadow_rays_and_csm_transmittance_map"}},
        {9, {"legacy_forward_path_renders_opaque", "not_drawn_on_legacy_forward_path", "absent_on_legacy_forward_path"}},
        {10, {"transparent_geometry_capped_at_4m_triangles_per_pass_excess_not_drawn_counted", "partial_render_flush_not_reproducible"}},
        {11, {"lighting_isotropic_no_normal", "ddgi_irradiance_ignores_decal_normal"}},
    };
    return map;
}

IdList split(const std::string& joined) {
    IdList out;
    size_t start = 0;
    while (start <= joined.size()) {
        const size_t end = joined.find(';', start);
        const size_t stop = end == std::string::npos ? joined.size() : end;
        if (stop > start) out.push_back(joined.substr(start, stop - start));
        if (end == std::string::npos) break;
        start = end + 1;
    }
    return out;
}

/// Every entry of a table as (name, ';'-joined ids): the five F16 entries and all the older ones (the ids must live in exactly one).
std::vector<std::pair<std::string, std::string>> tableEntries(const MaterialSupportTable& t) {
    std::vector<std::pair<std::string, std::string>> out = {
        {"alphaBlend", t.alphaBlend.approximation},
        {"rasterTransport", t.rasterTransport.approximation},
        {"dispersion", t.dispersion.approximation},
        {"particles", t.systems.particles.approximation},
        {"decals", t.systems.decals.approximation},
    };
    for (u32 i = 0; i < MATERIAL_FEATURE_COUNT; ++i) out.emplace_back("feature" + std::to_string(i), t.features[i].approximation);
    for (const auto& [name, entry] : std::vector<std::pair<const char*, const FeatureSupportEntry*>>{
             {"subsurfaceVolumetric", &t.subsurfaceVolumetric}, {"base", &t.base}, {"emissiveStrength", &t.emissiveStrength},
             {"textureTransformUniform", &t.textureTransformUniform}, {"textureTransformPerSlot", &t.textureTransformPerSlot},
             {"punctualLights", &t.punctualLights}, {"unlit", &t.unlit}})
        out.emplace_back(name, entry->approximation);
    return out;
}

/// The completeness check of the ticket: each literal id lives in exactly one entry (its own), none is missing, no table id of the five
/// entries is absent from the literal list, the fallback-only and retired ids are absent.  Returns the first problem, empty when complete.
std::string completeness(const std::vector<std::pair<std::string, std::string>>& entries) {
    std::map<std::string, std::vector<std::string>> owners; // id -> entries holding it
    std::map<std::string, IdList> byName;
    for (const auto& [name, joined] : entries) {
        byName[name] = split(joined);
        for (const std::string& id : byName[name]) owners[id].push_back(name);
    }
    size_t total = 0;
    for (const auto& [name, literal] : literalEntries()) {
        total += literal.size();
        if (byName[name] != literal) return "entry " + name + " differs from its literal list (ids or order)";
        for (const std::string& id : literal) {
            const auto it = owners.find(id);
            if (it == owners.end()) return "missing id " + id;
            if (it->second.size() != 1) return "id " + id + " is in " + std::to_string(it->second.size()) + " entries";
        }
    }
    if (total != 78) return "the literal list holds " + std::to_string(total) + " ids, expected 78";
    for (const std::string& id : fallbackOnlyIds())
        if (owners.count(id)) return "fallback-only id " + id + " is present";
    for (const std::string& id : retiredIds())
        if (owners.count(id)) return "retired id " + id + " is present";
    return {};
}

} // namespace

TEST_CASE("F16 03 support: the literal list holds 78 distinct ids in the ticket's per-entry counts") {
    std::set<std::string> distinct;
    std::map<std::string, size_t> counts;
    for (const auto& [name, ids] : literalEntries()) {
        counts[name] = ids.size();
        for (const std::string& id : ids) distinct.insert(id);
    }
    CHECK(counts["alphaBlend"] == 27);       // the row's 27 plus csm_lookup_on_transparent_fragments_single_cascade_no_blend (15b), minus the
                                             // retired indexed_overflow_frames_not_sorted_back_to_front (F16 closure OIT5)
    CHECK(counts["rasterTransport"] == 17);  // the row's 16 live ids plus raster_transport_under_fog_measured_not_validated (26b)
    CHECK(counts["dispersion"] == 3);
    CHECK(counts["particles"] == 15);
    CHECK(counts["decals"] == 16);
    CHECK(distinct.size() == 78);
    CHECK(literalEntries().front().second.back() == "csm_lookup_on_transparent_fragments_single_cascade_no_blend"); // appended last
    CHECK(literalEntries()[1].second.back() == "raster_transport_under_fog_measured_not_validated");                // appended last
}

TEST_CASE("F16 03 support: every entry is Approximated with the ticket's ids, each id in exactly one entry") {
    const MaterialSupportTable& t = currentSupportTable();
    CHECK(t.alphaBlend.level == SupportLevel::Approximated);
    CHECK(t.rasterTransport.level == SupportLevel::Approximated);
    CHECK(t.dispersion.level == SupportLevel::Approximated);
    CHECK(t.systems.particles.level == SupportLevel::Approximated);
    CHECK(t.systems.decals.level == SupportLevel::Approximated);
    const std::string problem = completeness(tableEntries(t));
    CHECK(problem.empty());
    CAPTURE(problem);
}

TEST_CASE("F16 03 support: the completeness check fails on its own copy without no_shadows_cast (negative control missing-id)") {
    auto entries = tableEntries(currentSupportTable());
    REQUIRE(completeness(entries).empty());
    for (auto& [name, joined] : entries) {
        if (name != "particles") continue;
        IdList ids = split(joined);
        ids.erase(std::remove(ids.begin(), ids.end(), "no_shadows_cast"), ids.end());
        joined.clear();
        for (const std::string& id : ids) joined += (joined.empty() ? "" : ";") + id;
    }
    const std::string problem = completeness(entries);
    CHECK_FALSE(problem.empty());
    CHECK(problem.find("particles") != std::string::npos);
    // A duplicated id is caught as well, and so is a fallback-only id added early.
    auto duplicated = tableEntries(currentSupportTable());
    duplicated[2].second += ";no_shadows_cast"; // dispersion gets an id of particles
    CHECK_FALSE(completeness(duplicated).empty());
    auto early = tableEntries(currentSupportTable());
    early[0].second += ";transparent_draws_indexed_every_frame";
    CHECK_FALSE(completeness(early).empty());
    // A retired id back in an entry outside the literal lists (feature 0) is caught only by the retired-id rule.
    auto retired = tableEntries(currentSupportTable());
    REQUIRE(retired[5].first == "feature0");
    retired[5].second += ";indexed_overflow_frames_not_sorted_back_to_front";
    CHECK(completeness(retired) == "retired id indexed_overflow_frames_not_sorted_back_to_front is present");
}

TEST_CASE("F16 03 support: the spec's eleven declared approximations are covered by ids of the table") {
    std::set<std::string> present;
    for (const auto& [name, joined] : tableEntries(currentSupportTable()))
        for (const std::string& id : split(joined)) present.insert(id);
    REQUIRE(specCoverage().size() == 11);
    for (const auto& [number, ids] : specCoverage()) {
        CAPTURE(number);
        CHECK_FALSE(ids.empty());
        for (const std::string& id : ids) {
            CAPTURE(id);
            CHECK(present.count(id) == 1);
        }
    }
}

TEST_CASE("F16 03 support: the materials JSON is v3 with a systems array, per-material keys unchanged") {
    const Json json = Json::parse(supportToJson({}, {}));
    CHECK(json.at("schema") == "phosphor.materials.v3");
    REQUIRE(json.contains("systems"));
    REQUIRE(json.at("systems").is_array());
    REQUIRE(json.at("systems").size() == 2);
    const MaterialSupportTable& t = currentSupportTable();
    CHECK(json.at("systems").at(0).at("system") == "particles");
    CHECK(json.at("systems").at(0).at("support") == "approximated");
    CHECK(json.at("systems").at(0).at("approximation") == std::string(t.systems.particles.approximation));
    CHECK(json.at("systems").at(1).at("system") == "decals");
    CHECK(json.at("systems").at(1).at("approximation") == std::string(t.systems.decals.approximation));
    // The root keys of v2 are all still there.
    for (const char* key : {"count", "base", "features", "encodings", "unknown_extensions", "asset_unknown_extensions", "materials"}) {
        CAPTURE(key);
        CHECK(json.contains(key));
    }
}

TEST_CASE("F16 03 support: the entries of the older features are untouched by the new ids") {
    // F16 ticket 44b (D02): the F15 transmission entry no longer declares the CSM static-cache id (the transmittance map is drawn every
    // frame with --shadow-cache on since the F15 closure); its whole id list is checked by the case "F16 44b support" below.
    const std::string transmission = currentSupportTable().features[static_cast<u32>(MaterialFeature::Transmission)].approximation;
    CHECK(transmission.find("csm_static_cache_keeps_casters_opaque") == std::string::npos);
    CHECK(transmission.find("rt_shadow_rays_attenuate_through_glass_straight_line") != std::string::npos);
}

namespace {

/// True when the F15 transmission entry of `t` is Approximated and holds exactly the twelve ids of F16 ticket 44b, in order.
bool transmissionEntryCurrent(const MaterialSupportTable& t) {
    const FeatureSupportEntry& entry = t.features[static_cast<u32>(MaterialFeature::Transmission)];
    const IdList expected = {"rt_refraction_one_fresnel_chosen_sample",
                             "rt_off_probes_environment_along_refracted_ray",
                             "factor_at_visible_surface_only",
                             "at_most_4_interface_events",
                             "schlick_fresnel",
                             "caustics_excluded",
                             "secondary_gi_and_probe_hits_ignore_transmission",
                             "ao_fog_reconnection_sky_rays_see_glass_opaque",
                             "rt_shadow_rays_attenuate_through_glass_straight_line",
                             "csm_shadows_one_transmittance_layer_per_texel",
                             "csm_transmittance_map_ignores_color0_alpha",
                             "csm_fog_ignores_glass_in_transmittance_map"};
    return entry.level == SupportLevel::Approximated && split(entry.approximation) == expected;
}

} // namespace

TEST_CASE("F16 44b support: the F15 transmission entry holds its ids in order, the static-cache id replaced by the COLOR_0 and CSM fog limits of the transmittance map") {
    const MaterialSupportTable& real = currentSupportTable();
    CHECK(transmissionEntryCurrent(real));

    const IdList ids = {"rt_refraction_one_fresnel_chosen_sample",
                        "rt_off_probes_environment_along_refracted_ray",
                        "factor_at_visible_surface_only",
                        "at_most_4_interface_events",
                        "schlick_fresnel",
                        "caustics_excluded",
                        "secondary_gi_and_probe_hits_ignore_transmission",
                        "ao_fog_reconnection_sky_rays_see_glass_opaque",
                        "rt_shadow_rays_attenuate_through_glass_straight_line",
                        "csm_shadows_one_transmittance_layer_per_texel",
                        "csm_transmittance_map_ignores_color0_alpha",
                        "csm_fog_ignores_glass_in_transmittance_map"};
    REQUIRE(ids.size() == 12u);
    const std::vector<std::pair<std::string, std::string>> entries = tableEntries(real);
    for (const std::string& id : ids) {
        CAPTURE(id);
        size_t holders = 0;
        for (const auto& [name, joined] : entries) {
            const IdList split_ids = split(joined);
            if (std::find(split_ids.begin(), split_ids.end(), id) != split_ids.end()) ++holders;
        }
        CHECK(holders == 1u);
    }

    // Controls, built from the real table: the stale id appended, and the last id dropped.
    const std::string realString = real.features[static_cast<u32>(MaterialFeature::Transmission)].approximation;
    MaterialSupportTable withStale = real;
    std::string staleString = realString;
    staleString.append(";csm_static_cache_keeps_casters_opaque");
    withStale.features[static_cast<u32>(MaterialFeature::Transmission)].approximation = staleString.c_str();
    CHECK_FALSE(transmissionEntryCurrent(withStale));

    MaterialSupportTable withoutLast = real;
    const IdList realIds = split(realString);
    REQUIRE(realIds.size() >= 2u);
    std::string shortened;
    for (size_t i = 0; i + 1u < realIds.size(); ++i) {
        if (i > 0u) shortened.push_back(';');
        shortened.append(realIds[i]);
    }
    withoutLast.features[static_cast<u32>(MaterialFeature::Transmission)].approximation = shortened.c_str();
    CHECK_FALSE(transmissionEntryCurrent(withoutLast));
}
