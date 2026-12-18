# One-entry script from scratch, the shape PipelineCache::buildDescriptor gives a desc (both/all stage functions
# specialised with the same constants $consts = [[id, uint]...], colour 0 = RGBA16Float, blending disabled = no key).
# $kind: "render" (vertex $f0, fragment $f1, ICB $icb) or "mesh" (object $f0, mesh $f1, fragment $f2, limits 32/128/384/32).
def h($s): ($s | @base64 | explode | map(. % 16) | map("0123456789ABCDEF"[.:.+1]) | join("") + "0000000000000000000000000000000000000000000000000000000000000000")[0:64];
def lib($n): {label: h("lib:" + $n), library: $liblabel, name: $n};
def spec($n): {constant_values: [$consts[] | {id: {data: .[0]}, id_type: "FunctionConstantIndex", value: {data: .[1]}, value_type: "ConstantUInt"}],
               function_descriptor: ("fnd:" + h("lib:" + $n)), label: h("spec:" + $n)};
def ref($n): "fnd:" + h("spec:" + $n);
(if $kind == "render" then [$f0, $f1] else [$f0, $f1, $f2] end) as $names
| {generator: "MetalFramework", version: {major: 0, minor: 1, sub_minor: 0},
   libraries: [{label: $liblabel, path: $lib}],
   function_descriptors: {library_function_descriptors: [$names[] | lib(.)], specialized_function_descriptors: [$names[] | spec(.)]},
   pipeline_descriptors: {compute_pipeline_descriptors: [], tile_render_pipeline_descriptors: [],
     render_pipeline_descriptors: (if $kind == "render" then
        [{color_attachments: [{pixel_format: "RGBA16Float"}], vertex_function_descriptor: ref($f0), fragment_function_descriptor: ref($f1)}
         + (if $icb == "on" then {support_indirect_command_buffers: "Enabled"} else {} end)] else [] end),
     mesh_render_pipeline_descriptors: (if $kind == "mesh" then
        [{color_attachments: [{pixel_format: "RGBA16Float"}], object_function_descriptor: ref($f0), mesh_function_descriptor: ref($f1),
          fragment_function_descriptor: ref($f2), max_total_threads_per_object_threadgroup: 32, max_total_threads_per_mesh_threadgroup: 128,
          payload_memory_length: 384, max_total_threadgroups_per_mesh_grid: 32,
          required_threads_per_mesh_threadgroup: [0, 0, 0], required_threads_per_object_threadgroup: [0, 0, 0]}] else [] end)}}
