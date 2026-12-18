# One-entry mesh pipeline script: the archived meshlet_object | meshlet_mesh | forward_fs[0=1,1=true,2=0,22=1,25=1] entry with its
# three library functions renamed to $obj / $mesh / $frag, the fragment's constants replaced by $consts (array of [id, value]),
# colour 0 = RGBA16Float.  $consts empty = the fragment unspecialised.
(.function_descriptors.library_function_descriptors | map({(.label): .}) | add) as $lib
| (.function_descriptors.specialized_function_descriptors | map({(.label): .}) | add) as $spec
| (.pipeline_descriptors.mesh_render_pipeline_descriptors
   | map(select(($lib[(.object_function_descriptor // "fnd:")[4:]].name // "") == "meshlet_object"
          and ($lib[.mesh_function_descriptor[4:]].name // "") == "meshlet_mesh"
          and ($spec[(.fragment_function_descriptor // "fnd:")[4:]] // {}) as $s
          | ($lib[($s.function_descriptor // "fnd:")[4:]].name // "") == "forward_fs"
            and ([($s.constant_values // [])[] | "\(.id.data)=\(.value.data)"] | sort) == (["0=1","1=true","2=0","22=1","25=1"] | sort))) | first) as $pipe
| ($lib[$pipe.object_function_descriptor[4:]] | .name = $obj) as $o
| ($lib[$pipe.mesh_function_descriptor[4:]] | .name = $mesh) as $m
| ($spec[$pipe.fragment_function_descriptor[4:]]) as $fs
| ($lib[$fs.function_descriptor[4:]] | .name = $frag) as $f
| ($fs | .constant_values = [$consts[] | {"id": {"data": .[0]}, "id_type": "FunctionConstantIndex",
                                           "value": {"data": .[1]}, "value_type": "ConstantUInt"}]) as $fsx
| {generator, version, libraries,
   function_descriptors: {library_function_descriptors: [$o, $m, $f],
                          specialized_function_descriptors: (if ($consts | length) > 0 then [$fsx] else [] end)},
   pipeline_descriptors: {compute_pipeline_descriptors: [], render_pipeline_descriptors: [], tile_render_pipeline_descriptors: [],
     mesh_render_pipeline_descriptors: [$pipe | .color_attachments = [{"pixel_format": "RGBA16Float"}]
       | if ($consts | length) > 0 then . else .fragment_function_descriptor = ("fnd:" + $f.label) end]}}
