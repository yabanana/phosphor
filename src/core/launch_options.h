#pragma once

#include "core/oit_order.h"
#include "core/types.h"
#include "renderer/gpu_types.h"
#include "renderer/f17_names.h"
#include "renderer/post/post_settings.h"

#include <optional>
#include <string>
#include <vector>

namespace phosphor {

// ---------------------------------------------------------------------------
// LaunchOptions -- command-line switches of the app.
//
//   --bench N          start on test bench N (1-based, like the hotkeys)
//   --frames N         benchmark mode: measure N frames, print a summary, exit;
//                      keyboard and mouse input is ignored (reproducible runs)
//   --warmup N         frames skipped before measuring (default 120)
//   --no-vsync         disable display sync (uncapped frame rate)
//   --no-ui            do not draw the ImGui overlay
//   --fixed-timestep   advance the simulation by 1/60 s per frame regardless
//                      of real time (deterministic captures)
//   --switch-every N   switch to the next test bench every N frames, through
//                      the same path as the 1-8 hotkeys (switching tests)
//   --switch-sequence A,B,..  with --switch-every: visit these benches (1-based, like
//                      --bench) in order and cyclically instead of the next bench; the first
//                      must be --bench (F16 6.14a.d12: 2,4 = declared <-> routed scene)
//   --resize-every N   resize the window every N frames, alternating between
//                      two sizes (tests the render graph recompilation)
//   --simulate-pressure  inject a memory-pressure warning at frame 10 and a
//                      critical notification at frame 20 (F1.5 tests)
//   --memory-stress N  create/destroy N GPU resources, check that device
//                      memory does not grow, exit (F1.6); exit code 1 on failure
//   --transient-test   aliasing self-test of the transient heap, exit (F1.1)
//   --debug-graph-transients  add a synthetic chain of compute/raster passes on
//                      transient resources (F2.2) whose result is read back and
//                      checked exactly on the CPU; prints a GRAPH-TRANSIENTS line
//                      and exits with code 1 on any mismatch or if nothing was
//                      aliased.  The drawable is untouched.
//   --inject-input     push synthetic key/mouse events every frame (tests
//                      that benchmark mode is immune to user input)
//   --capture FILE     write a frame to FILE (PNG): the last measured frame in
//                      benchmark mode, otherwise the first frame
//   --report FILE      write the benchmark summary to FILE (JSON)
//   --dump-graph FILE  write the frame's render graph (Graphviz dot, with the
//                      estimated DRAM bytes per resource) whenever it is compiled
//   --debug-split-encoding  encode the forward pass on several threads, in
//                      render passes suspended/resumed across command buffers (F2.5)
//   --debug-async-compute   add a synthetic compute pass on the second queue,
//                      synchronised with events (F2.6)
//   --pipeline-archive FILE  MTL4Archive to look pipelines up in (F3.4); by
//                      default shaders/phosphor-archive.metallib next to the
//                      shader library, if it exists
//   --no-pipeline-archive    ignore any archive: every pipeline is compiled
//   --debug-shader-log DEBUG (F16-B0): load shaders/phosphor-shader-log.metallib (build
//                      target phosphor_shader_log_shaders: the same shaders with MSL
//                      logging), attach a log state to every frame command buffer and
//                      print each shader log message as "[shader] ..."; implies
//                      --no-pipeline-archive
//   --harvest-pipelines FILE  record every pipeline descriptor the app creates
//                      (plus the whole variant table) into FILE (.mtl4-json)
//   --pipeline-sync    compile requested pipelines on the render thread
//                      (negative control for the async path, F3.1/F3.2)
//   --compile-qos Q    QoS of the compile threads: utility (default) or
//                      interactive (negative control, F3.1)
//   --pipeline-salt N  add a salt constant to every specialized variant so
//                      the OS shader cache cannot serve it (cold compiles)
//   --frame-trace FILE write per-frame times and bench-switch phases (CSV)
//   --debug-pipeline-fallback  the forward pass never requests its
//                      specialised variants and draws with the generic
//                      pipeline, the fallback a new variant uses while it
//                      compiles (F3.2/F3.3 check: same pixels as before F3)
//   --debug-material-module exact|fast|exact-all  DEBUG: exact (default) = scenes with
//                      material features use the exact-maths resolve module;
//                      fast = they keep the base fast-maths kernels (A/B of the
//                      module's cost inside one binary; needs --pipeline-sync);
//                      exact-all = TEST: scenes without material features use
//                      the exact module too (layer-equal comparisons, F15.4)
//   --debug-pipeline-xpc-fail N  the first N pipeline compile attempts of
//                      the run fail with a synthetic "interrupted connection"
//                      error (XPC_ERROR_CONNECTION_INTERRUPTED), injected
//                      before the real compile call: N up to 3 is absorbed
//                      by the bounded retry, a larger N must fail (control)
//   --debug-pipeline-delay N  TEST (F16 R7): the pipelines whose function
//                      constant 28 (TRANSPARENT_LIST_BITS) carries
//                      TRANSPARENCY_BLEND (the overflow-skip twins, the lit
//                      pair, the transparent kernels) publish their results
//                      N frames late; waits (scene loads) are exempt.  Host
//                      only and deterministic: a compile latency of N frames
//                      for the BLEND gate rigs (0 = off)
//   --debug-pipeline-delay-scope blend|union  TEST (F16.46, WP UNION): which
//                      pipelines --debug-pipeline-delay N delays: blend (the
//                      default, above) or union -- the union-keyed pipelines
//                      that are not BLEND forms (a material-feature, texture-
//                      transform or vertex-colour constant: the feature-union
//                      owners' pipelines), so a held delta that moves the
//                      union waits on the owners' term alone.  Needs
//                      --debug-pipeline-delay N
//   --debug-blend-gate-lag N  TEST (F16 R7 residual review 1): the BLEND gate
//                      stays closed for the first N syncs of every held
//                      episode while the routed half decides alone (the state
//                      "BLEND gate closed, routed half open"); the run prints
//                      BLEND-GATE-LAG (0 = off)
//   --debug-route-depth-unheld  TEST (F16 R7, ras-volume-toggle@deferral):
//                      the routed hold does not wait for the opaque depth
//                      copy's pipeline and a held routed volume does not
//                      prewarm it -- the order before R7: a routed volume
//                      applies once the routed gate opens, its first frame
//                      requests the copy and R20's deferral (the volume's
//                      draw skipped, transparency.deferred_draws) covers the
//                      compile.  The product never reaches that deferral
//                      (the hold replaces it); this keeps it testable
//   --debug-mode N     start in debug view N (0 lit, 1 normals, 2 base colour;
//                      the F1-F3 keys, for benchmark/capture runs)
//   --force-variant N  the forward pass always draws with variant N of the
//                      generated table, even if it does not match the scene
//                      (tools/variant_check.sh: pixel check of every variant)
//   --debug-flexible-pipelines  render pipelines stay on their Metal 4
//                      flexible fallback (never the final object): measures
//                      what the flexible path changes (F3.2)
//   --debug-compile-storm  F3.1 spike: after 60 measured frames request every
//                      forward variant at once (with --pipeline-salt: real
//                      compiles) while the frames keep being measured
//   --shader-dir DIR   Debug: watch DIR's .metal files and hot-reload the
//                      pipelines when they change (F3.6)
//   --debug-hot-reload FILE  Debug self-test: after a few frames swap in the
//                      pipelines of the probe library FILE (.metallib) through
//                      the hot-reload path, then check the drawable exactly
//   --no-gpu-timing    F4.1: no GPU timestamps (profiling off: no counter
//                      heap, no timestamp commands)
//   --gpu-timing-unfused  F4.1 attribution: compile the graph without raster
//                      pass fusion, so every pass gets its own GPU time (costs
//                      the extra attachment store/load; declared in the report)
//   --gpu-timing-serial  F4.1: wait for each frame's GPU work before the next
//                      one (no overlap between frames: per-pass times without
//                      the neighbouring frame's work; use with --no-vsync)
//   --debug-gpu-cost N add a compute pass of known cost (N iterations of an
//                      LCG per thread; negative control of the pass timings)
//   --gpu-capture      F4.3: insert the Metal capture layer (F12 captures the
//                      next frame into a .gputrace document)
//   --gpu-capture-frame N  capture presented frame N (0-based; implies --gpu-capture)
//   --gpu-capture-over MS  capture the frame after one whose GPU time (sum of
//                      the timed passes) exceeds MS (implies --gpu-capture)
//   --gpu-capture-dir DIR  where .gputrace documents go (default: captures)
//   --gpu-capture-max K    at most K captures per run (default 1)
//   --overlay MODE     F4.7 debug overlay: none, overdraw, lights, tilecost,
//                      timings
//   --graph-scenario N OPT-1: the frame graph is graph scenario N
//                      (rendergraph/scenario.h: 0 deferred, 1 forward-plus,
//                      2 post-chain, 3 async-compute) of synthetic passes
//                      instead of the test bench's forward pass
//   --graph-scenario-size WxH  internal resolution of the scenario (2560x1440)
//   --graph-scenario-work F    scale of the scenario's ALU work and triangles
//   --graph-scenario-wide      RGBA16Float intermediates become RGBA32Float
//                      (2x bytes, same work: bandwidth control)
//   --graph-scenario-no-async  scenario 3's eligible passes stay on the
//                      graphics queue
//   --graph-scenario-views N   N independent copies of the scenario (split
//                      screen) composited by the present pass (1..6)
//   --graph-remat LIST comma-separated scenario signals recomputed by their
//                      consumers instead of stored (OPT-1.2)
//   --graph-remat-cost N  ALU steps a consumer spends per recomputed signal
//                      (default 16; break-even sweeps)
//   --graph-order LIST comma-separated pass names: the execution order the
//                      graph compiler must use (OPT-1 spike; validated)
//   --graph-no-alias   every transient gets its own memory (no aliasing:
//                      no aliasing barriers; OPT-1 spike)
//   --graph-opt MODE   OPT-1 graph compilation: off (the compiler of the end
//                      of F4: greedy aliasing, conservative barriers), greedy
//                      (OPT-1 heuristics without a plan: interval-colouring
//                      aliasing, minimal barriers), plan (the offline plan of
//                      the graph's family when its key matches, else greedy)
//   --graph-plan FILE  plans file (default: shaders/graph-plans.json next to
//                      the shader library)
//   --gpu-driven off|on  F5.3 how the scene's draws are submitted: off = the
//                      CPU encodes one draw per (cull class, mesh) bucket; on =
//                      GPU culling writes the indirect command buffer (default
//                      on; both draw the same image)
//   --instances N      bench 8: number of instances (default 1,000,000)
//   --scene-meshes K   bench 8: number of distinct meshes (1..1024, default 8)
//   --dynamic-cpu PCT  bench 8: percentage of the instances whose transform
//                      the CPU changes every frame (0..100, default 1)
//   --churn N          bench 8: N leaf instances destroyed and N created per frame
//   --scene-blend N    bench 8: every N-th library material is BLEND (alpha 0.5; 0 = none, the default; F16 closure, OIT5)
//   --scene-burst N    bench 8: N extra leaf instances created once and kept (0 = none; F16 closure, OIT5 fifth review)
//   --scene-burst-at F bench 8: the burst happens on bench update F (0-based, one per iteration; default 0)
//   --scene-burst-count C / --scene-burst-every E  bench 8: C bursts, E updates apart (default 1; E >= 1 when C > 1)
//   --scene-burst-mesh K  bench 8: burst k's roots all use mesh (K + k) % meshes (default: random meshes)
//   --scene-burst-material own|none|random  bench 8: burst roots with an own material always / never / ~1 % (default)
//   --scene-burst-motion      bench 8: burst roots carry a MotionComponent (moving roots: a structure change per burst)
//   --scene-static-hierarchy  bench 8: the satellites hang off static roots (no motion parent; F16 closure, OIT5 sixth review)
//   --scene-static-touch      bench 8: with --scene-static-hierarchy, every static parent moves once, on update 0
//   --cull-distance D  F5.5: instances farther than D from the camera are
//                      culled (0 = off)
//   --cull-min-pixels P  F5.5: instances whose projected size is below P
//                      pixels are culled (0 = off)
//   --debug-gpu-scene N  F5 self-check: every N frames the GPU scene is read
//                      back and compared exactly with the CPU model (prints a
//                      GPU-SCENE line, exit code 1 on mismatch; 0 = off)
//   --debug-drop-drawable N  F16 closure (OIT5, third review): before every N-th produced frame one loop iteration treats
//                      its beginFrame as unacquired (no drawable: the iteration's syncs never reach the GPU), debug only
//   --debug-gpu-scene-corrupt KIND  negative control of the check above:
//                      delta, plane, command or touch (one deliberate
//                      corruption that the check must report)
//   --debug-lobe-guide N  F15.1 self-check: every N frames the per-pixel lobe
//                      guide and the DI surfaces are read back and the guide is
//                      compared bit for bit with the CPU reconstruction (prints
//                      a LOBE-GUIDE line, exit code 1 on FAIL; 0 = off; needs
//                      the visibility + mesh path with direct-lighting passes)
//   --debug-lobe-guide-corrupt  negative control of the check above
//   --debug-lobe-guide-no-rog  overflow receivers without the raster order group on the guide (negative control of the coplanar fixture)
//   --debug-lobe-guide-delay  bounded per-fragment delay before the guide write (lets overlapping fragments finish out of order)
//   --debug-lobe-guide-dump FILE  raw guide bytes of the last checked frame
//   --debug-transmittance-dedup on|off  F15.1 (ticket 14): off removes the
//                      per-primitive duplicate filter of the shadow-ray
//                      transmittance accumulation (negative control; needs
//                      --rt on; default on)
//   --debug-transmittance-inject  F15.1 (ticket 14): every transmissive
//                      triangle accumulates twice (spike control of the
//                      duplicate filter; needs --rt on)
//   --geometry-path indexed|mesh  F6.3: the scene is drawn with indexed draws
//                      (the F5 reference, default) or with object + mesh
//                      shaders over meshlets (needs --gpu-driven on)
//   --meshlet-cull off|frustum|two-phase  F6.2/F6.5 (mesh path): no meshlet
//                      culling, conservative frustum + normal cone, or both
//                      plus two-phase Hi-Z occlusion (default two-phase)
//   --hiz-path compute|sampler|auto  F6.4 pyramid build: compute (Apple9,
//                      always available), sampler min reduction (Apple10
//                      only; refused when the effective family lacks it), auto
//                      = the backend chosen by spike S3 for the effective family
//   --force-family apple9  F6: restrict the EFFECTIVE GPU capabilities to
//                      Apple9 (Apple10 specialisations off, fallbacks used);
//                      the physical device, its memory and budget are
//                      unchanged and reported as such (not an M3 emulation)
//   --debug-meshlets N F6.7 self-check: every N frames the meshlet lists,
//                      decisions, counters and pyramids are read back and
//                      checked against the CPU references (MESHLETS line,
//                      exit code 1 on mismatch; 0 = off)
//   --debug-meshlets-corrupt KIND  negative control of the check above: id,
//                      depth or count (one deliberate corruption that the check
//                      must report)
//   --debug-view MODE  F6.7 mesh-path views: none, meshlets (colour per
//                      meshlet), cull (colour per decision: phase A, recovered
//                      in B, rejected by cone/occlusion), hiz (pyramid level
//                      overlay; --debug-hiz-level L, default 3)
//   --meshlet-builder standard|spatial, --meshlet-max-vertices N,
//   --meshlet-max-triangles N  F6.1 cook options (default standard 64/124)
//   --resolution WxH   drawable size in pixels (the window is sized for it;
//                      the F6 gate preset is 1920x1080)
//   --culling-script   bench 7: the F6 scripted Culling Viz (dense
//                      buildings, fly-through camera, disappearing occluder,
//                      camera cut, fast object, spawn/delete/reuse)
//   --meshlet-min-pixels P  F6.2 APPROXIMATE: meshlets whose projected bound
//                      covers less than P x P pixels are culled (0 = off,
//                      never in the exact/gate preset)
//   --meshlet-triangle-cull on|off  F6.3 option: the mesh shader also drops
//                      back/front-facing triangles and compacts the rest
//                      (default off: measured slower on M5 Max)
//   --specular-ms on|off  F15 closure (ADR-0007): Kulla-Conty multiple-scattering energy compensation of the GGX
//                      specular lobes (lights, sun, DI/ReSTIR/clustered, environment, GI-fed ambient); default ON (owner
//                      decision 2026-11-15, a declared deviation from glTF Appendix B); off = the Appendix B model of
//                      ADR-0006, bit-identical to the tree before the option existed
//   --thin-gi-back on|off  F15.1 (ticket 19): thin-walled subsurface pixels read the DDGI probe
//                      irradiance at -N for the transmitted GI term (default on; off = the
//                      pixel's own GI irradiance at N stands for it: the control)
//   F16 (ticket 03: parsing, refusals and report fields only; the behaviour behind each name is its first user's ticket):
//   --transparency on|off  the F16 transparency module and the particles of the visibility path (default on; off = F15; decals keep their own --decals state)
//   --transmission rt|probes|raster|auto  transport of transmissive materials (default auto: rt with RT active, else probes;
//                      rt needs --rt on, probes is refused with --rt on, raster needs --transparency on, --render-path visibility
//                      and no --lighting-denoise metalfx)
//   --particles on|off  emitters (default on; neither simulated nor drawn with --transparency off)
//   --particle-capacity N  pool size, 1 ... 1048576 (default 65536; refused with --particles off)
//   --particle-sort on|off  depth ordering of particles (default on; refused with --particles off)
//   --decals on|off    decal rows and guides (default on; inactive with --tile-resolve or --adaptive-shading, reported)
//   --oit-debug rows|overflow  OIT debug view (needs --render-path visibility, refused with --transparency off)
//   --debug-oit-order forward|reversed|shuffle:N  creation order of the transparency bench's blended instances (N = 1 ... 2^32-1
//                      is the Fisher-Yates seed; needs a --material-scenario of the transparency bench)
//   --debug-oit-skew N  N dummy iterations in the transparent fragment shader, 1 ... 100000 (visibility path, transparency on)
//   --debug-oit-burst  replaces the unlit transparent pipeline by the 16-float4-varying burst pipeline (visibility path, transparency on)
//   --debug-imageblock N  explicit imageblock bytes, 4 ... 128, multiple of 4 (needs --render-path visibility and --frames)
//   --export-fog DIR   export the fog volume of the run (needs --fog on and --frames)
//   --debug-transparency-corrupt unsorted|overflow-opaque|sun|visibility|gi-normal|fog-opaque-depth|caster-opaque|tlas-opaque|
//                      cull-mirrored|lag|reactive-off|reactive-limit-1|always-present|blend-gate-off|tt-gradient|lag-no-reset|
//                      footprint-lit|stack-raster|no-full-twins|drawn-held|held-unroute|rebuild-unroute|union-unwaited  negative controls of the transparency checks (visibility path,
//                      transparency on; each value has its own prerequisite)
//   --debug-transparency-indexed  draw transparent instances through the every-frame ICB instead of the meshlet draw
//   --debug-meshlets-corrupt tcount  (existing option, F16 value) transparent list capacity forced to 0
//   --debug-meshlets-corrupt ocount  (existing option, F16 closure value) transparent order ICB of one command on a forced-overflow frame
//   --debug-particles N  particle self-check every N frames (needs --frames and --fixed-timestep, particles and transparency on)
//   --debug-particles-corrupt order|seed|drop|skip-group|reseed  negative controls of the particle checks
//   --debug-particles-dump DIR  pool export at every check frame (needs --debug-particles N)
//   --debug-decals N   decal mask readback self-check every N frames (needs --decals on)
//   --debug-decals-corrupt mask|after-guides|no-overflow|quad-derivatives|normal-lerp|emission-guide|order|attach|stale
//   --debug-opaque-pyramid  force the opaque colour pyramid pass (visibility path, transparency on, no --lighting-denoise metalfx)
//   --debug-opaque-pyramid-corrupt box  2x2 box filter instead of {1,3,3,1}/8
//   --debug-opaque-depth N  force the opaque depth copy and self-check it every N frames (visibility path, transparency on)
//   --debug-opaque-depth-corrupt meshlet-depth  the copy reads the depth before the receiver prepass (needs --debug-opaque-depth N)
//   --capture-linear-level N  mip level of --capture-linear-signal opaque-pyramid
//   --debug-transmission-route on|off  off forces routeAll false (needs --transmission raster)
//   --capture-linear-signal also takes opaque, opaque-pyramid, opaque-depth, guide-albedo, guide-normal, guide-material,
//                      guide-emission and resolve-normal (ids 13-20)
//   --meshlet-object off  spike S2: mesh-only pipeline without object stage
//                      (needs --meshlet-cull off; a measurement variant)
//   --history-reset-every N  F6.5: invalidate the Hi-Z history every N
//                      frames (camera-cut path; 0 = only on real cuts)
//
//   --rt off|on        F9 BLAS/TLAS infrastructure (default off)
//   --subsurface-mode diffusion|rt-walk  F15.1 (ticket 17/18): the volumetric-subsurface technique: the screen-space Burley diffusion
//                      (default) or the optional ray-traced random walk (needs --rt on; otherwise the diffusion serves, logged)
//   --subsurface-samples N  walks per pixel and frame of rt-walk (default 16)
//   --subsurface-accumulate on|off  temporal accumulation (reprojection, depth / material rejection) + 9x9 edge-aware prefilter of the walk (default on)
//   --subsurface-history N  bound of the accumulated history length (default 64)
//   --subsurface-steps N    hard bound of the events of one walk (default 512)
//   --subsurface-walk-shadows on|off  occlude the lights at the exits of the walk by a shadow ray (default: on with --shadows other than off)
//   --debug-subsurface-walk-lights off  negative control: the walk lights nothing
//   --debug-subsurface-di-diffuse keep  negative control: DI keeps the diffuse of walk pixels (double counted)
//   --rt-tlas-rebuild-every N  periodic TLAS rebuild, 0 = structural changes only
//   --rt-proxy off|manifest    RT geometry source (default full geometry)
//   --rt-proxy-manifest PATH   explicit measured manifest (needs manifest mode)
//   --material-overrides FILE  F15.1: name-keyed phosphor-material-overrides JSON applied over the loaded glTF
//                      (needs --bench 4 and --scene FILE; unknown names or invalid values abort the load)
//   --terrain-textures DIR  F15.4: the unpacked CC0 terrain sets (tools/fetch_terrain_materials.py) for a terrain --material-scenario
//   --debug-view rt    RT primary-hit diagnostic, also on the indexed path
//   --debug-rt N       CPU reference comparison every N frames (0 = disabled)
//   --debug-rt-deform  deform mesh 0 for BLAS lifecycle diagnostics; requires
//                      --rt on --debug-rt N>0 --debug-view rt --rt-proxy off
//   --debug-rt-corrupt transform|mask|blas  negative control (needs --debug-rt N>0)
//   --debug-rt-proxy-transition mask|emissive|reassign|full-upload
//                      diagnostic material transition on a measured proxy;
//                      requires RT, manifest proxies, checks, and no bench switching
//   --rt-probe primary|shadow|ao|diffuse    per-ray traversal measurement
//                      RT settings require --rt on; synthetic graph scenarios,
//                      memory-stress and transient-only tests cannot use RT.
//   F17 (ticket 03a: parsing and refusals only; every effect is off by default and an option that turns one on implies --post):
//   --post-chain explicit|fused  F17: how the post effects are scheduled (default explicit)
//   --post-fixture none|impulse|edge|focus-chart|motion-bars|gamut-chart|impulse-sweep  F17: synthetic scene signals replace the scene (default none)
//   --post-scene <name>  F17: named scene of bench 2: dof-pane, dof-occluders, mb-object, mb-camera, mb-spin, mb-disocclusion, mb-cut, mb-paused, mb-transparent or grade-rig
//   --post-reference none|lens:<n>|shutter:<n>  F17: accumulation reference of n sub-frames per frame, 2 <= n <= 1024 (default none)
//   --fov-y <deg>  F17: vertical field of view of the camera, 1 < v < 150 (default 60)
//   --lens-sensor-height <mm>  F17: sensor height in millimetres, 0 < v <= 100 (default 24)
//   --lens-f-number <n>  F17: lens aperture number, 0.5 <= v <= 64 (default 2.8)
//   --lens-focus-distance <m>  F17: focus distance along the view axis in metres, above the focal length (default 3)
//   --lens-focus-script <start>:<end>:<frames>  F17: focus distance in metres moving linearly over frames steps, then held (needs --fixed-timestep and --frames)
//   --lens-blades <n>  F17: aperture blades, 0 = circular or 3 <= n <= 16 (default 0)
//   --lens-blade-rotation <deg>  F17: rotation of the aperture polygon in degrees (default 0)
//   --bloom on|off  F17: bloom (default off)
//   --bloom-strength <v>  F17: bloom strength, 0 <= v <= 1 (default 0.04)
//   --bloom-levels <n>  F17: bloom pyramid levels, 1 <= n <= 8 (default 6)
//   --bloom-dirt <file>  F17: lens dirt texture of the bloom (needs --bloom on; default none)
//   --bloom-dirt-intensity <v>  F17: lens dirt intensity, 0 <= v <= 16 (needs --bloom-dirt; default 0)
//   --dof on|off  F17: depth of field (default off)
//   --dof-max-radius <px>  F17: largest circle of confusion radius in output pixels, 1 <= v <= 64 (default 32)
//   --motion-blur on|off  F17: motion blur (default off)
//   --motion-blur-shutter <v>  F17: shutter as a fraction of the frame time, 0 < v <= 1 (default 0.5)
//   --motion-blur-max-radius <px>  F17: half-spread R of the motion blur, output pixels (vector clamped to 2R, tile R), default 32
//   --motion-blur-samples <n>  F17: samples along the blur vector, 4 <= n <= 32 (default 12)
//   --grade-lut <file>  F17: .cube look table of the grade (default none)
//   --grade-ev-min <stops>  F17: lowest exposure of the grade in stops about 0.18 (default -12)
//   --grade-ev-max <stops>  F17: highest exposure of the grade in stops about 0.18 (default 12)
//   --chromatic-aberration <v>  F17: chromatic aberration strength, 0 <= v <= 1 (default 0)
//   --vignette <v>  F17: vignette strength, 0 <= v <= 1 (default 0)
//   --grain <v>  F17: film grain strength, 0 <= v <= 1 (default 0)
//   --grain-seed <n>  F17: film grain seed (default 0)
//   --debug-post-view none|coc|dof-near|dof-far|blur-vector|blur-tiles|bloom-level:<n>  F17: show an intermediate of the chain (default none)
//   --debug-post-corrupt <name>  F17: negative control: one named corruption of a stage that must be on (closed list of f17::corrupt)
//   --debug-display-headroom <h>  F17: force the display headroom the tone map receives, 1 <= h <= 16 (needs --output edr or auto)
//   --capture-linear-signal post-input|post-dof|post-motion-blur|post-bloom|post-coc|post-blur-vector|post-blur-tiles|post-display
//                      F17: ids 21-28 of the linear capture; post-before-dof|post-before-motion-blur|post-before-bloom|post-before-display
//                      resolve to the signal before that effect in the same run
//
// Arguments not starting with "--" are ignored: macOS may add its own
// (e.g. -NSDocumentRevisionsDebugMode when launched from Xcode).
// ---------------------------------------------------------------------------

/// F5.3 submission of the scene's draws (--gpu-driven).
enum class GpuDrivenMode : u8 { Off, On };
/// F5 self-check negative controls (--debug-gpu-scene-corrupt).
enum class SceneCorruption : u8 { None, Delta, Plane, Command, Touch, Extension };

/// F6 geometry submission and meshlet culling.
enum class GeometryPath : u8 { Indexed, Mesh };
enum class MeshletCull : u8 { Off, Frustum, TwoPhase };
enum class HiZPath : u8 { Auto, Compute, Sampler };
enum class MeshletCorruption : u8 { None, Id, Depth, Count, TCount, OCount }; // TCount (F16 ticket 03): the transparent list capacity forced to 0
// OCount (F16 closure, OIT5 review R1): the transparent order ICB executes at most one command on a forced-overflow frame (the detection
// control, guard = detection: GPUTransparentCounters::orderShortfall > 0 on every frame, no transparent instance drawn, the self-check fails)
enum class MeshletDebugView : u8 { None, Meshlets, Cull, HiZ, RT };

/// F16 (ticket 03): requested transport of transmissive materials (--transmission) and the OIT debug view (--oit-debug).
enum class TransmissionTransport : u8 { Auto, Rt, Probes, Raster };
enum class OitDebug : u8 { Off, Rows, Overflow };
[[nodiscard]] const char* transmissionTransportName(TransmissionTransport transport);
[[nodiscard]] const char* geometryPathName(GeometryPath path);
[[nodiscard]] const char* meshletCullName(MeshletCull cull);
[[nodiscard]] const char* hizPathName(HiZPath path);
[[nodiscard]] const char* meshletDebugViewName(MeshletDebugView view);

/// F9 ray-tracing diagnostics (available on indexed and mesh paths).
enum class RtCorruption : u8 { None, Transform, Mask, Blas };
enum class RtProbe : u8 { None, Primary, Shadow, AO, Diffuse };
enum class RtProxyTransition : u8 { None, Mask, Emissive, Reassign, FullUpload };
[[nodiscard]] const char* rtCorruptionName(RtCorruption corruption);
[[nodiscard]] const char* rtProbeName(RtProbe probe);
[[nodiscard]] const char* rtProxyTransitionName(RtProxyTransition transition);

// F10-F12 experimental lighting paths. Defaults preserve the F9 baseline.
enum class ShadowMode : u8 { Off, CSM, RT };
enum class DirectLightingMode : u8 { Legacy, BruteForce, Clustered, ReSTIR };
enum class GiMode : u8 { Off, DDGI, Cache, ReSTIR };
enum class ReflectionMode : u8 { Off, SSR, RT, Probes };
enum class AoMode : u8 { Off, GTAO, RTAO };
enum class LightingDenoiseMode : u8 { Off, Custom, MetalFX };
[[nodiscard]] const char* shadowModeName(ShadowMode);
[[nodiscard]] const char* directLightingModeName(DirectLightingMode);
[[nodiscard]] const char* giModeName(GiMode);

/// OPT-1 graph compilation modes (--graph-opt).
enum class GraphOptMode : u8 { Off, Greedy, Plan };
[[nodiscard]] const char* graphOptModeName(GraphOptMode mode);

/// F4.7 debug overlays.
enum class OverlayMode : u8 { None, Overdraw, LightCount, TileCost, Timings };
[[nodiscard]] const char* overlayName(OverlayMode mode);

struct LaunchOptions {
    std::optional<int> bench;  // 0-based TestBenchType index
    u32         frames = 0;    // 0 = interactive
    u32         warmup = 120;
    bool        vsync  = true;
    bool        ui     = true;
    bool        fixedTimestep = false;
    u32         switchEvery   = 0; // 0 = never
    std::vector<u32> switchSequence; // --switch-sequence: 0-based benches --switch-every visits in order (cyclic); empty = the next bench
    u32         resizeEvery   = 0; // 0 = never
    bool        simulatePressure = false;
    u32         memoryStress  = 0; // cycles; 0 = off
    bool        transientTest = false;
    bool        debugGraphTransients = false; // F2.2 aliasing self-test on the GPU
    bool        injectInput   = false; // test: synthetic keys/mouse every frame
    std::string capturePath;
    std::string reportPath;
    std::string reportFramesPath; // F14.2: --report-frames, per-frame GPU pass timeline (CSV)
    std::string dumpGraphPath;
    bool        debugSplitEncoding = false;
    bool        debugAsyncCompute  = false;
    // F3: pipelines.
    std::string pipelineArchivePath;          // empty: default location
    bool        noPipelineArchive  = false;
    bool        debugShaderLog     = false; // F16-B0: --debug-shader-log (implies noPipelineArchive)
    std::string harvestPipelinesPath;
    bool        pipelineSync       = false;
    bool        compileQosInteractive = false; // --compile-qos interactive
    u32         pipelineSalt       = 0;        // 0 = no salt
    std::string frameTracePath;
    bool        debugCompileStorm  = false;
    bool        debugPipelineFallback = false;
    bool        debugMaterialModuleFast = false; // --debug-material-module fast
    bool        debugMaterialModuleAll  = false; // --debug-material-module exact-all
    u32         debugPipelineXpcFail  = 0;    // --debug-pipeline-xpc-fail N (0 = off)
    u32         debugPipelineDelay    = 0;    // --debug-pipeline-delay N (0 = off; F16 R7)
    bool        debugPipelineDelayUnion = false; // --debug-pipeline-delay-scope union (F16.46 WP UNION, TEST; default blend)
    u32         debugBlendGateLag     = 0;    // --debug-blend-gate-lag N (0 = off; F16 R7 residual review 1)
    bool        debugRouteDepthUnheld = false; // --debug-route-depth-unheld (F16 R7, TEST: R20's routed-volume deferral)
    bool        debugFlexiblePipelines = false;
    u32         debugMode      = 0;
    std::optional<u32> forceVariant;
    std::string shaderDir;                     // hot reload (Debug)
    std::string debugHotReloadPath;
    // F4: observability.
    bool        gpuTiming        = true;
    bool        gpuTimingUnfused = false;
    bool        gpuTimingSerial  = false;
    u32         debugGpuCost     = 0;      // 0 = no known-cost pass
    bool        gpuCapture       = false;  // capture layer inserted
    std::optional<u32> gpuCaptureFrame;
    float       gpuCaptureOverMs = 0.0f;   // 0 = off
    std::string gpuCaptureDir    = "captures";
    u32         gpuCaptureMax    = 1;
    OverlayMode overlay          = OverlayMode::None;
    // OPT-1: graph scenarios and plans.
    std::optional<u32> graphScenario;
    u32         scenarioWidth    = 2560;
    u32         scenarioHeight   = 1440;
    float       scenarioWork     = 1.0f;
    bool        scenarioWide     = false;
    bool        scenarioAsync    = true;
    u32         scenarioViews    = 1;
    std::vector<std::string> graphRemat;
    u32         graphRematCost   = 16;
    std::vector<std::string> graphOrder;
    bool        graphNoAlias     = false;
    GraphOptMode graphOpt        = GraphOptMode::Off;
    std::string graphPlanPath;               // empty: default location

    /// True when the app runs a fixed number of frames and then exits.
    // F5: GPU scene and GPU-driven submission.
    GpuDrivenMode gpuDriven      = GpuDrivenMode::On; // --gpu-driven off|on
    u32         sceneInstances   = 0;     // --instances N (bench 8; 0 = bench default)
    u32         sceneMeshes      = 0;     // --scene-meshes K (bench 8; 0 = bench default)
    float       dynamicCpuPercent = -1.0f; // --dynamic-cpu PCT (bench 8; < 0 = bench default)
    u32         churn            = 0;     // --churn N spawn + despawn per frame (bench 8)
    u32         sceneBlendEvery  = 0;     // --scene-blend N: every N-th library material BLEND (bench 8; 0 = none)
    u32         sceneBurst       = 0;     // --scene-burst N: extra leaf instances created once (bench 8; 0 = none)
    u32         sceneBurstAt     = 0;     // --scene-burst-at F: the bench update of the burst (bench 8)
    u32         sceneBurstCount  = 1;     // --scene-burst-count C (bench 8, OIT5 sixth review)
    u32         sceneBurstEvery  = 0;     // --scene-burst-every E: updates between bursts
    u32         sceneBurstMesh   = ~0u;   // --scene-burst-mesh K (~0u = random meshes)
    u32         sceneBurstMaterial = 0;   // --scene-burst-material: 0 random, 1 own, 2 none
    bool        sceneBurstMotion = false; // --scene-burst-motion (bench 8, OIT5 seventh review)
    bool        sceneStaticHierarchy = false; // --scene-static-hierarchy
    bool        sceneStaticTouch = false;     // --scene-static-touch
    float       cullDistance     = 0.0f;  // --cull-distance D (0 = off)
    float       cullMinPixels    = 0.0f;  // --cull-min-pixels P (0 = off)
    u32         debugGpuScene    = 0;     // --debug-gpu-scene N: exact readback check every N frames (0 = off)
    u32         debugDropDrawable = 0;    // --debug-drop-drawable N: an unacquired iteration before every N-th frame (0 = off)
    SceneCorruption debugGpuSceneCorrupt = SceneCorruption::None; // --debug-gpu-scene-corrupt KIND
    // F6: mesh shaders, meshlet culling, Hi-Z, capabilities.
    GeometryPath geometryPath    = GeometryPath::Indexed;
    MeshletCull  meshletCull     = MeshletCull::TwoPhase;
    HiZPath      hizPath         = HiZPath::Auto;
    bool         forceApple9     = false;
    u32          debugMeshlets   = 0;     // --debug-meshlets N (0 = off)
    MeshletCorruption debugMeshletsCorrupt = MeshletCorruption::None;
    MeshletDebugView debugView   = MeshletDebugView::None;
    u32          debugHiZLevel   = 3;
    bool         meshletSpatial  = false; // --meshlet-builder spatial
    u32          meshletMaxVertices  = 0; // 0 = default (64)
    u32          meshletMaxTriangles = 0; // 0 = default (124)
    // F9: RT infrastructure is opt-in until a lighting consumer needs it.
    bool         rtEnabled = false;           // --rt off|on
    // F15.1 (ticket 17/18): the volumetric-subsurface technique (SubsurfaceMode::RtWalk needs rtEnabled).
    enum class SubsurfaceMode : u8 { Diffusion, RtWalk };
    SubsurfaceMode subsurfaceMode = SubsurfaceMode::Diffusion;
    u32          subsurfaceSamples = 16;       // walks per pixel and frame (accumulated over frames: the product default)
    bool         subsurfaceAccumulate = true;  // --subsurface-accumulate on|off: temporal accumulation + spatial prefilter of the walk signal
    u32          subsurfaceHistory = 64;       // --subsurface-history N: bound of the accumulated history length (frames, <= 255)
    u32          subsurfaceSteps = 512;
    int          subsurfaceWalkShadows = -1;  // -1 = follows --shadows, 0 off, 1 on
    bool         debugSubsurfaceDiDiffuse = false; // --debug-subsurface-di-diffuse keep: negative control, DI keeps its full diffuse on top of the walk
    bool         debugSubsurfaceWalkLights = true; // false = negative control: the walk lights nothing
    u32          rtTlasRebuildEvery = 0;        // 0 = structural changes only; cadence needs engine measurements
    bool         rtProxyManifest = false;      // --rt-proxy off|manifest
    std::string  rtProxyManifestPath;          // empty = scene's default manifest, missing = full geometry
    std::string  terrainTexturesPath;          // F15.4 --terrain-textures DIR (empty = procedural stand-ins)
    std::string  materialOverridesPath;        // F15.1 --material-overrides FILE (empty = none), applied by the scene viewer
    bool         corpusRig = false;            // F15.3 ticket 22 --corpus-rig YAW,PITCH: declared light rig + bounds framing (testbench/corpus_rig.h)
    float        corpusYaw = 0, corpusPitch = 0;
    u32          debugRt = 0;                  // --debug-rt N: readback/check cadence, 0 = off
    bool         debugRtDeform = false;       // diagnostic mesh-0 deformation; raster bounds are unchanged
    RtProxyTransition debugRtProxyTransition = RtProxyTransition::None;
    RtCorruption debugRtCorrupt = RtCorruption::None;
    RtProbe      rtProbe = RtProbe::None;
    // F10-F12: writing presets only; numerical adoption requires tester evidence.
    bool atmosphere=false,fog=false,clouds=false,cloudFullRate=false;
    float atmoDayLength=1200,atmoStartHour=12,planetCameraHeight=-1;
    // F14.1 extreme-parameter validation: scale the default Hillaire medium.
    // Unset (<0 for g/albedo) keeps the defaults; the oracle reads the actual GPU block.
    float atmoScatteringScale=1,atmoOzoneScale=1,atmoMieG=-2,atmoGroundAlbedo=-1;
    // F13.6 declared path regularisation of the reflection light connection,
    // alpha' = max(alpha_secondary, k * alpha_camera). Owner decision D5
    // (2026-11-11): k = 8, the smallest scale whose roughness fixture passes
    // against its independent clip on every seed (k = 4 did not).
    float reflectionRegularizationScale=8;
    u32 specularAtrousIterations=2; // capped by the denoiser's a-trous iterations; 2 measured: -1.5 ms, fixtures unchanged
    // Capped likewise; fewer than the denoiser's disables the batched diffuse
    // final stride. 2 measured: ao-cavity-rtao p95 0.0101 -> 0.0070 (less blur).
    u32 aoAtrousIterations=2;
    // History cap of the soft (specular) signal, reached only in stationary frames.
    u32 specularMaxHistory=128;
    // RT reflection samples per near-specular pixel (roughness below
    // reflectionBoostRoughness) during the first frames of a specular history
    // (single-sample custom path); 1 disables the boost. 8x8 below 0.2 measured:
    // every F13 fixture improves, Sponza GPU p95 unchanged, p99 +0.5 ms.
    u32 reflectionBoostSamples=8,reflectionBoostFrames=8;float reflectionBoostRoughness=0.2f;
    // ssrRoughSteps: budget default measured on Sponza 1080p and the F13
    // fixtures (0 = 64 SSR steps). aoRays 0 = the preset's RTAO rays (4, or 2
    // reduced): owner decision D2 keeps the ray budgets, so the budget closure
    // does not lower them.
    u32 ssrRoughSteps=16,aoRays=0;
    // DDGI irradiance is a deterministic probe interpolation per pixel (no
    // Monte Carlo noise), so the custom denoiser leaves it unfiltered unless
    // --ddgi-denoise on; stochastic GI (cache, ReSTIR) is always denoised.
    bool ddgiDenoise=false;
    u32 timeJumpEveryN=0,debugVolumeCorrupt=0;
    // F14.2/F14.3 validation controls; unset values keep the product defaults.
    // fogDensity/fogHeightFalloff < 0 keep FogSettings; fogFixtureFalloff >= 0
    // selects the analytic height fixture (--fog-height-fixture K).
    float fogDensity=-1,fogHeightFalloff=-1,fogFar=-1,fogFixtureFalloff=-1;
    bool fogHistory=true;u32 fogLocalSamples=0;u32 fogGrid[3]{0,0,0};
    // Camera controls for non-scripted fixtures: climb (m/s) from
    // --planet-camera-height, absolute pitch, yaw rate (deg/s) and aiming at
    // the sun with a pitch offset (deg; the sun lies that far below centre).
    float cameraClimb=0,cameraPitch=-1000,cameraYawRate=0,cameraAimSun=-1000;
    u32 cloudMarchSteps=0; // F14.3 validation control: view-ray steps (0 keeps CloudSettings)
    std::string volumeOracle;bool fogHomogeneous=false,atmoFreezeClock=false;
    // F13.3 spike: run the native SDK on the product inputs in the controlled
    // diagnostic domain (measurement only, never production qualification).
    bool metalfxNativeDiagnostic=false;
    bool debugProbeNoParallax=false; // F13.5 negative control: direction-only probe lookup
    bool legacyEnvironment=false;    // F15.3 (ticket 11): a material scenario shades with the legacy two-colour hemisphere environment instead of its declared constant one (requires --reflections off, --ao off, --lighting-denoise off)
    std::string denoisedFixture,denoisedFixtureOutput;bool denoisedFixturePreExposed=false,denoisedFixtureAutoExposure=false,denoisedFixtureManualExposureControl=false;u32 denoisedFixturePrewarmMs=120000;
    ReflectionMode reflections=ReflectionMode::Off;
    AoMode ao=AoMode::Off;
    LightingDenoiseMode lightingDenoise=LightingDenoiseMode::Off;
    bool lightingDenoiseEnergy=false; // F13.4 experiment: energy-preserving (sender-normalised, symmetric-weight) a-trous; default off = the row-normalised filter
    float aoRadius=1.0f;u32 reflectionSamples=1,debugReflectionCorrupt=0;u32 reflectionBounces=3; // --reflection-bounces 0..3: extra ideal-mirror bounces of a reflection ray through metal-like mirror hits (3 = ticket 22 C22-A1, the default; 0 = the F13 single bounce)
    bool reflectionCaptureProbe=false;
    std::string reflectionProbePath;
    ShadowMode shadows = ShadowMode::Off;
    DirectLightingMode directLighting = DirectLightingMode::Legacy;
    GiMode gi = GiMode::Off;
    bool contactShadows = false, shadowCache = false, reducedLighting = false;
    u32 localLightCount = 1024;
    bool areaLights = false, stationaryLights = false;
    u32 shadowMapResolution = 2048, lightingSeed = 1;
    // F15.1 (ticket 15): --shadow-transmittance-divisor 1|2|4: the CSM transmittance map has (--shadow-map-size / divisor)^2 texels.
    // Default 2 (measured, F15.1 ticket 15: the three @csm gates are identical at 1, 2 and 4; 64.25 / 16.06 / 4.2 MiB per cascade at 2048^2).
    u32 shadowTransmittanceDivisor = 2;
    u32 lightingCandidates = 8, lightingSpatialSamples = 4, giRays = 64;
    u32 debugLighting = 0, debugLightingCorrupt = 0, debugGiCorrupt=0;
    // F15.1 (ticket 06): --debug-lobe-guide N reads back the lobe guide and the DI surfaces every N frames and
    // compares the guide with its CPU reconstruction (LOBE-GUIDE line, exit 1 on FAIL); --debug-lobe-guide-corrupt
    // is its negative control (producers add 0.25 to the ior of extended pixels); --debug-lobe-guide-dump FILE writes
    // the raw guide bytes of the last checked frame.
    u32 debugLobeGuide = 0;
    bool debugLobeGuideCorrupt = false;
    // F15 closure (ticket 06): --debug-lobe-guide-no-rog runs the overflow receivers with the entry point whose guide buffer is NOT a
    // raster order group (negative control of the coplanar-overlap fixture, tools/f15_lobe_guide_coplanar_check.sh).
    bool debugLobeGuideNoRog = false;
    // --debug-lobe-guide-delay: the guide-writing receivers wait a data-dependent bounded time before the write (see DI_LOBE_GUIDE_DELAY).
    bool debugLobeGuideDelay = false;
    bool debugTransmissionBothBranches = false; // --debug-transmission-both-branches (verification only; needs --debug-lighting): both Fresnel branches at the visible glass interface
    std::string debugLobeGuideDump;
    bool debugGiNoVisibility=false; // Physical quality negative; invariant checks stay enabled.
    // F15.1 (ticket 14): --debug-transmittance-dedup on|off.  off removes the per-primitive duplicate filter of the transmittance accumulation
    // (negative control: if hardware invokes the intersection function twice for a triangle the surface factor is applied twice).
    bool debugTransmittanceDedup=true;
    // --debug-transmittance-inject: every transmissive triangle invokes the accumulation twice (a deliberate duplicate: with the filter on the
    // image is unchanged, with --debug-transmittance-dedup off every surface factor is applied twice).
    bool debugTransmittanceInject=false;
    // F15.1 (ticket 15): --debug-transmittance-map on|off (--shadows csm).  off: the receiver ignores the CSM transmittance map, so transmissive
    // casters cast no shadow at all (negative control of the map).
    bool debugTransmittanceMap=true;
    // F15 closure (ticket 15): --debug-receiver-own on|off (--shadows csm).  off: a transmissive RECEIVER keeps its own surface in the transmittance
    // map sum (the behaviour before the fix: a pane behind another pane is attenuated by its own Fresnel pass and tint again); the negative control.
    bool debugReceiverOwn=true;
    // F16.46 (closure attempt 7, WP CSM, D11): --debug-csm-plane on|off (--shadows csm).  off: the CSM taps compare the receiver's depth at its own uv with a
    // quarter-texel slope bias (the F15 rule: a tilted receiver that is also a caster self-shadows in bands along the texel grid); the negative control.
    bool debugCsmPlane=true;
    // F15 closure (ticket 13): --debug-glass-tint entry|camera.  camera: the refraction walk tints only the camera-visible surface (the behaviour before the
    // tint rule; the negative control of the tint fixtures); entry (default): once per closed solid at its entering interface and at every thin-walled surface.
    bool debugGlassTintCameraOnly=false;
    std::string exportReference, captureLinear, captureLinearSequence, lightingScene,reflectionScene,materialScene;
    // F15.3 (ticket 13): --capture-linear-accumulate N averages the last N frames (ending at --capture-linear-frame) of the
    // linear signal on the CPU (test infrastructure for the one-stochastic-sample-per-pixel transport; 0 = the single frame).
    u32 captureLinearAccumulate = 0;
    bool materialMotion = false;  // --material-motion: scripted camera strafe on a material scenario (walk clip)
    bool debugSubsurfaceHistoryNoReject = false; // --debug-subsurface-history reject-never: negative control of the walk accumulation
    bool transmissionMotion = false; // --transmission-motion: scripted camera orbit + moving emissive panel on a transmission fixture (F15.1 ticket 13 clip)
    u32 materialToggleEvery = 0; // --material-toggle-every N: specular grids edit/toggle their extension every N frames
    bool giProbeAnchor=false;
    float giAnchor[3]{},giSpacing=0;
    u32 giGrid[3]{};
    u32 exportReferenceFrame=0, captureLinearFrame=0, captureLinearSignal=0; // 0 HDR, 1 indirect diffuse, 2 direct; tester reserves 3 shadow, 4 world position, 5 world normal; 6 specular, 7 AO, 8 filtered indirect diffuse Lo, 9 filtered AO visibility, 10 filtered specular Lo, 11 composed cloud transmittance, 12 MetalFX reactive mask (R8Unorm, F15.1 ticket 13); F16 ticket 03 (core/capture_signals.h): 13 opaque, 14 opaque-pyramid, 15 opaque-depth (scalar), 16 guide-albedo, 17 guide-normal, 18 guide-material, 19 guide-emission, 20 resolve-normal
    // F7/F8 renderer, temporal reconstruction, capture and bounded diagnostics.
    std::string scenePath;
    bool visibility = false, materialBinning = false; // measured baseline; specialization stays opt-in
    // F15.2 (ticket 21): --resolve-features all serves the visibility resolve of a scene with material features by the
    // all-lobes pipeline (the exact-equivalence reference of the class pipelines; union = the default, the scene's union);
    // --debug-class-drop-lobes MASK compiles every class bin pipeline without those lobes (negative control, must differ);
    // --export-class-manifest FILE writes the feature-class manifest of the scene the app loaded (renderer/material_class_manifest.h).
    bool resolveFeaturesAll = false;
    u32 debugClassDropLobes = 0;
    u32 debugClassBudget = 16; // --debug-class-budget N: the class table keeps N classes (1..16), the rest takes the overflow bin
    std::string exportClassManifest;
    bool tileResolve = false;
    bool adaptiveShading = false;
    bool debugAdaptiveNoHistory = false;
    bool post = false, temporalUpscale = false, autoExposure = false, dynamicResolution = false;
    bool isolatedMetalFX = false;
    u32 metalfxResizeSettleFrames = 4; // stable output frames before a new in-process scaler is requested
    u32 debugMetalFXWorkerCrash = 0, debugMetalFXWorkerDelayMs = 0;
    u32 debugFrameDelayMs = 0;
    bool debugVisibility = false, debugMotionCorrupt = false, debugExposureCorrupt = false, debugUpscalerReset = false;
    bool debugGuideCorrupt = false;
    bool debugHistoryCorrupt = false;
    bool debugPostCurves = false, debugPostCurvesCorrupt = false;
    bool debugNeutralMipBias = false;
    bool offscreen = false, temporalScript = false, exposureScript = false;
    std::string captureSequence;
    u32 captureEvery = 1;
    u32 referenceScale = 1;
    u32 settledReference = 1;
    u32 framesInFlight = 3, feedbackDelayMs = 0, feedbackFailFrame = 0, jitterVariant = 0;
    u32 tonemap = 0, temporalViews = 1, resolutionScript = 0, displayOutput = 0;
    float renderScale = 1.0f, drsBudget = 14.0f, sharpening = 0.0f, toneWhite = 4.0f, debugMotionScale = 1.0f;
    u32          resolutionWidth  = 0;    // --resolution WxH (0 = window default)
    u32          resolutionHeight = 0;
    bool         cullingScript    = false;
    u32          historyResetEvery = 0;
    bool         meshletObjectStage = true; // --meshlet-object off: spike S2 mesh-only pipeline
    float        meshletMinPixels   = 0.0f; // --meshlet-min-pixels P (approximate size cull, 0 = off)
    bool         meshletTriangleCull = false; // --meshlet-triangle-cull on
    bool         specularMs = true; // --specular-ms on|off (F15 closure, ADR-0007: default on)
    bool         thinGiBack = true; // --thin-gi-back on|off (F15.1 ticket 19)

    // F16 options (ticket 03) begin
    // Parsing and refusals only (launch_options_f16.cpp); the behaviour behind each field belongs to its first user's ticket.
    bool                  transparency = true;                          // --transparency on|off
    TransmissionTransport transmission = TransmissionTransport::Auto;   // --transmission rt|probes|raster|auto
    bool                  particles = true;                             // --particles on|off
    u32                   particleCapacity = PARTICLE_CAPACITY_DEFAULT; // --particle-capacity N, 1 ... PARTICLE_CAPACITY_MAX
    bool                  particleCapacityGiven = false;                // set by the parser: refused with --particles off
    bool                  particleSort = true;                          // --particle-sort on|off
    bool                  particleSortGiven = false;                    // set by the parser: refused with --particles off
    bool                  decals = true;                                // --decals on|off
    OitDebug              oitDebug = OitDebug::Off;                     // --oit-debug rows|overflow
    OitOrder              debugOitOrder;                                // --debug-oit-order forward|reversed|shuffle:N
    u32                   debugOitSkew = 0;                             // --debug-oit-skew N, 1 ... 100000 (0 = off)
    bool                  debugOitBurst = false;                        // --debug-oit-burst
    u32                   debugImageblock = 0;                          // --debug-imageblock N bytes, 4 ... 128, multiple of 4 (0 = off)
    std::string           exportFog;                                    // --export-fog DIR
    u32                   debugTransparencyCorrupt = TRANSPARENCY_CORRUPT_NONE; // --debug-transparency-corrupt (02's TRANSPARENCY_CORRUPT_*)
    bool                  debugTransparencyIndexed = false;             // --debug-transparency-indexed
    u32                   debugParticles = 0;                           // --debug-particles N frames
    u32                   debugParticlesCorrupt = PARTICLE_CORRUPT_NONE; // --debug-particles-corrupt (02's PARTICLE_CORRUPT_*)
    std::string           debugParticlesDump;                           // --debug-particles-dump DIR
    u32                   debugDecals = 0;                              // --debug-decals N frames
    u32                   debugDecalsCorrupt = 0;                       // --debug-decals-corrupt (DECAL_CORRUPT_*, launch_options_f16.h)
    bool                  debugOpaquePyramid = false;                   // --debug-opaque-pyramid
    u32                   debugOpaquePyramidCorrupt = OPAQUE_PYRAMID_CORRUPT_NONE; // --debug-opaque-pyramid-corrupt box (02)
    u32                   debugOpaqueDepth = 0;                         // --debug-opaque-depth N frames
    u32                   debugOpaqueDepthCorrupt = 0;                  // --debug-opaque-depth-corrupt (OPAQUE_DEPTH_CORRUPT_*, launch_options_f16.h)
    u32                   captureLinearLevel = 0;                       // --capture-linear-level N (with --capture-linear-signal opaque-pyramid)
    bool                  debugTransmissionRoute = true;                // --debug-transmission-route on|off
    // F16 options (ticket 03) end
    // F17 options (ticket 03a) begin
    // Parsing and refusals only (core/launch_options_f17.h); the behaviour behind each field belongs to its first user's ticket.
    PostSettings  postSettings;                         // every effect setting, the two file paths included (ticket 04)
    PostFixture   postFixture = PostFixture::None;      // --post-fixture
    std::string   postScene;                            // --post-scene <name>, empty = none (bench of ticket 08c)
    PostReference postReference = PostReference::None;  // --post-reference none|lens:<n>|shutter:<n>
    u32           postReferenceSamples = 0;             // the <n> of --post-reference (0 with none)
    float         fovYDegrees = 60.0f;                  // --fov-y (applied to the camera by ticket 07b)
    bool          fovYGiven = false;
    bool          lensFocusGiven = false;               // --lens-focus-distance was given
    u32           lensFocusScriptFrames = 0;            // --lens-focus-script <start>:<end>:<frames>; 0 = no script
    float         lensFocusScriptStart = 0.0f;          // metres
    float         lensFocusScriptEnd = 0.0f;            // metres
    PostDebugView debugPostView = PostDebugView::None;  // --debug-post-view
    u32           debugPostViewLevel = 0;               // the <n> of bloom-level:<n>
    std::string   debugPostCorrupt;                     // --debug-post-corrupt <name>, empty = none; always a name of f17::corrupt
    float         debugDisplayHeadroom = 0.0f;          // --debug-display-headroom <h>; 0 = not forced (applied by ticket 07b)
    // F17 options (ticket 03a) end

    [[nodiscard]] bool benchmark() const { return frames > 0; }
};

/// Parse argv into `out`.  Returns false and sets `error` on malformed input.
/// `benchCount` bounds the accepted --bench values.
bool parseLaunchOptions(int argc, const char* const* argv, int benchCount,
                        LaunchOptions& out, std::string& error);

/// F16 (ticket 03, consumed by 24): `--transmission auto` is the RT transport with RT active and the probe transport otherwise;
/// an explicit request stands.  `rtActive` is whether the acceleration structures serve this frame, not the `--rt` option.
[[nodiscard]] inline TransmissionTransport effectiveTransmission(TransmissionTransport requested, bool rtActive) {
    if (requested != TransmissionTransport::Auto) return requested;
    return rtActive ? TransmissionTransport::Rt : TransmissionTransport::Probes;
}

/// F13.1: whether a reflection path can see emissive geometry (RT rays or
/// their SSR fallback, SSR, a captured probe). Then primary DI keeps only the
/// roughness band of an emitter's specular lobe and reflections own the rest.
inline bool reflectionPathsSeeEmitters(const LaunchOptions& o) {
    return o.reflections == ReflectionMode::RT || o.reflections == ReflectionMode::SSR ||
           (o.reflections == ReflectionMode::Probes && o.reflectionCaptureProbe);
}

/// F16.43 decision C (G43b): the lighting configuration whose opaque alpha tests sample with the explicit derivative footprint
/// (MeshRenderer::Options::lightingReceivers: visibility_alpha_lit_*): any lighting receiver (shadows, non-legacy direct lighting, GI,
/// reflections, AO, the lighting denoiser, atmosphere, fog or clouds).  Under legacy lighting the opaque alpha test keeps the implicit
/// LOD with bias(mipBias) (the F7/F8 forward-reference contract).  The transparency word's TRANSPARENCY_PARAM_EXPLICIT_FOOTPRINT is
/// the same predicate.
[[nodiscard]] inline bool opaqueLightingReceivers(const LaunchOptions& o) {
    return o.shadows != ShadowMode::Off || o.directLighting != DirectLightingMode::Legacy || o.gi != GiMode::Off ||
           o.reflections != ReflectionMode::Off || o.ao != AoMode::Off || o.lightingDenoise != LightingDenoiseMode::Off || o.atmosphere ||
           o.fog || o.clouds;
}

/// Whether the F13 custom denoiser filters the GI signal (see ddgiDenoise).
inline bool denoisesGi(const LaunchOptions& o) { return o.gi != GiMode::Off && (o.gi != GiMode::DDGI || o.ddgiDenoise); }

} // namespace phosphor
