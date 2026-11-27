# One-entry script: pipeline_descriptors[$kind][$idx] of the input, with exactly the function descriptors it references
# (specialized ones plus the library ones they point to) and the libraries rewritten to $lib.
.function_descriptors as $fd
| (.pipeline_descriptors[$kind][$idx | tonumber]) as $p
| [$p | to_entries[] | select(.key | endswith("_function_descriptor")) | .value | select(type == "string") | .[4:]] as $refs
| ($fd.specialized_function_descriptors | map(select(.label as $l | $refs | index($l)))) as $specs
| ($refs + [$specs[].function_descriptor[4:]]) as $all
| ($fd.library_function_descriptors | map(select(.label as $l | $all | index($l)))) as $libs
| {generator, version, libraries: (.libraries | map(.path = $lib)),
   function_descriptors: {library_function_descriptors: $libs, specialized_function_descriptors: $specs},
   pipeline_descriptors: ({compute_pipeline_descriptors: [], render_pipeline_descriptors: [], tile_render_pipeline_descriptors: [],
                           mesh_render_pipeline_descriptors: []} | .[$kind] = [$p])}
