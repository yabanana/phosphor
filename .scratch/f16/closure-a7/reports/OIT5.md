# OIT5 report (closure attempt 7, branch closure/a7-oit5, base phase/f16 48201b7a)
Commits: 9cc079cd (fix), 715f6f21, a18fd197, 2c94284c; review 1: 66de0176, 9e66e0c5, bdae24f5, 270ad331; review 2: 01b8b2d9 (rig 1(e)),
41b9ab6f (items 1, 2 (C), 4), e2451d0a (item 3), 808c59a4 + 2d7f2327 (f16_check), eafb6eab (rig judge), then report + fragments.
Fix (unchanged): the overflow draw ran the F5 ICB in (class, bucket, slot) order (phase p99 0.0766 FAIL); a per-frame-slot order ICB
is rewritten every frame (command i = ordered pair i if admitted, else reset) and executed by the indexed overflow draw.
Owner decision after review 2: **guard = detection, bound proven** (choice C).  The F5-ICB fallback draw, its admission words and
`executeIcbClassRanges` are removed: overflow frames draw the order ICB alone.  Proof sketch: the kernels run with list bits
transparencyListBits(wanted, rtInstances, routeAll()) -- RASTER_TRANSPORT only with routing on, ROUTE_TRANSMISSIVE only with routing
and routeAll, gate bits the same set (prewarm only) -- so candidateTransparent(flags, bits) implies candidateTransparentRouted(flags,
routing, routeAll) for every reachable bits (doctest, exhaustive); the ordered pairs are distinct valid slots passing it on APPLIED
flags, hence pairs <= B = SceneStore::transparentCandidateInstances and pairs <= slots: commands = min(B, slots) >= pairs on every
frame, route and gate state (a held edit has no applied BLEND; the capacity B + held instances covers its opening).  If it ever broke
(today only `--debug-meshlets-corrupt ocount`): every command reset (no partial list), report `transparency.order_shortfall_frames` +
`order_shortfall_first_frame`, one WARN with the frame, `--debug-meshlets` fails `order icb`, `--debug-gpu-scene` a counter error;
f16_check rejects a nonzero count anywhere (also via the shared overflow rule) and requires the key in forced-overflow captures.
Review 2: 1(a) the order ICBs grow only in requestTransparentKernels: the load, or the engine's request inside
noteF16ActivationAllocations -- a run-time growth IS a listed activation (TRANSPARENCY-ACTIVATION line), like ticket 22's; the
earlier claim "never in a measured frame" was wrong; prepareFrame throws instead of allocating.  Review 3 item 5: that growth (also
for spawns of an already active blended material: the same per-frame request) counts a measured structure change (sceneSamples_
.structureChanges, as F5's capacity growth; source test).  "The growth is listed" rests on the prepareFrame throw plus the source
tests: there is no device negative control of it.  1(b) B narrowed to the current
routing; verifyAgainstEcs recounts it from flags.  1(c) capacity clamped to the store's slot capacity.  1(d) this text.  1(e)
`activation-toggle/grow=1` + `tools/f16_activation_gate.py ... order-grow` (fragments OIT5.f, control OIT5.g).  3: an indexed draw
without the F5 lists (or lists without it) is refused; the Vertex read is declared with the pass (engine_f16_oit.cpp:233 sets
indexedDraw on every Transparency pass) -- on the order-ICB path only S7's ICB needs it; the extra sync is kept, barriers unchanged.
4: per-slot ICB and container allocated all-or-nothing.  OIT5.e is the detection control: no image comparison (a short frame draws nothing).
Evidence (fix binary sha256 2ce991ae; scratchpad oit5/runs/gpu6-, gpu7-verdicts.txt; captures deleted):
- Rig order-grow (gpu7): gate met -- gpu_allocations 43 == listed lines 36@149 + 1@151 + 6@300, ICB 64 (run-time creation) -> 145 on
  frame 300 (bound 97, slots 209), warm-up run 0 allocations in 120 measured frames, no short frame; control no-spawn FAILS (gpu6
  had it passing: the run-time creation counted as a growth; judge fixed in eafb6eab).
- ocount (plain and API + shader validation): EXIT 1, MESHLETS 8/8 `order icb: pairs CPU 64 commands 1 GPU shortfall 63`, WARN
  `short by 63 ... on frame 0`, report count 8 / first frame 0, 0 validation messages; with --debug-gpu-scene 8/8 FAIL `counters
  WRONG: transparent order ICB short by 63`.  Brute-force verify (--debug-gpu-scene 1): grow rig 60/60, oit-quads 8/8,
  route-glass / route-mixed / route-toggle under auto and raster 16/16 each (bounds 0, 1, 0 + 1 held / 3, 4, 3).
- Identity vs attempt-6 a1: 133 identical, 2 differ by design (`oit-quads@overflow` == a1 meshlet `oit-quads`, `@generated` == a1
  `@unsorted`), same rows as bdae24f5; only `particles-pool@counts` red (particle_resim_cli not built); 143/143 reports carry
  `order_shortfall_frames` 0, no `order icb` line; `oit-planes-4@lists` GREEN.  Validation: 6 captures, 0 messages.
- O7 (30 + 30): overflow, RT overflow, normal, ocount all 0.  CPU: phosphor_tests 1953/1953, ctest 171 (resim CLI not built), damages.
Table (normal frames, commands alloc/exec, Scene MiB; phase / before 66de0176 / bdae24f5 / fix): oit-quads 0, 2100/1400, 96/64,
  96/64 -- 1.37 / 5.58 / 1.62 / 1.60; n=3000 4500/3000 -- 4.48 / 19.67 / 13.58 / 13.48; tiny-quad 64/1 -- 0.87 / 2.93 / 1.02 / 1.01;
  Iridescence*Spheres 64/3 -- 77.39 / 143.58 / 77.95 / 77.53 (fix: the fallback words, 12 B per slot, are gone); allocations 0.
Cost command (rep-overflow: cost-four-panes, 64 forced-overflow frames, GPU p50/p95; rebuild bdae24f5, my build was e3a8d1bf):
  for n b in phase <phase-f16>/build/f16-final-a6/root/build/release/phosphor bdae <bdae24f5 build>/phosphor fix <this>/build/release/phosphor
  do python3 -I tools/f16_costs.py run --only rep-overflow --binary $b --binary-sha256 $(shasum -a 256 $b | cut -c1-64) --out build/oit5-ovf-$n; done
