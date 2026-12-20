```json plan-ticket
{
 "id": "P01",
 "title": "Code map of the frame from \"lighting done\" to \"drawable\", as anchors",
 "epic": "F17.P",
 "kind": "planning",
 "roadmap": [],
 "blocked_by": [],
 "needs": [],
 "decisions": [],
 "lane": "planning",
 "owns": [
  ".scratch/f17/map.md"
 ],
 "tests": [],
 "gates": [],
 "state": "draft"
}
```

## Objective
`.scratch/f17/map.md` names every place an F17 ticket attaches to (passes, targets, signals, tables, options), each as an anchor
that `tools/phase_plan.py lint --anchors` resolves exactly once in the tree.

## Steps
### Step 1 — Map the F16 tip
- **Do:** For the tree of `phase/f16`, record in `map.md`: (a) the ordered pass list from the end of opaque lighting to present,
  with the condition that adds each pass; (b) the existing post code (`shaders/post.metal`: exposure histogram, `post_native`,
  `postMap` with its tone curves, `post_fs`, capture, curve probe) and who calls it; (c) where the MetalFX scaler sits and what
  it reads; (d) the signals F17 consumes: scene HDR target, depth after transparency, velocity target, camera parameters, frame
  time, history-reset signal — format, units, writer; (e) the tables every post ticket would touch (graph key, pass names,
  options, report schema, capture signals, debug views, variants, pipeline script).
- **Green:** every item of (a)–(e) is present with file and symbol, or carries "not found" with the search that was run.

### Step 2 — Turn locations into anchors
- **Do:** For each location choose a literal string that occurs once in its file (a function signature, a pass-name literal, a
  marker comment) and list it in an `Anchors` table of `map.md` with the tickets expected to use it.
- **Green:** a throw-away ticket carrying all anchors passes `python3 -I tools/phase_plan.py lint --anchors`.

### Step 3 — Hot spots
- **Do:** List the files where two or more F17 tickets would add lines (shared tables, counters, option lists, CMake lists). Each
  becomes an input of ticket 02 (registries without shared lines).
- **Green:** every hot spot names the tickets that collide on it and the registry that removes the collision.

### Step 4 — Recheck after the F16 merge
- **Do:** After F16 is merged into `main`, rebase the planning branch and rerun `lint --anchors` over every ticket.
- **Green:** 0 broken anchors, or each broken anchor is fixed in the ticket that uses it and that ticket goes back to `draft`.

## Done when
`python3 -I tools/phase_plan.py lint --anchors` prints 0 problems on the merged tree and `map.md` has no "not found" left without
a recorded search.

## Out of scope
Design choices (ticket P05). Verification of F16 behaviour on the device (F16 closure).
