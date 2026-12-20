```json plan-ticket
{
 "id": "P02",
 "title": "Audit of inherited limits and residues that F17 touches",
 "epic": "F17.P",
 "kind": "planning",
 "roadmap": [],
 "blocked_by": [
  {
   "id": "P01",
   "why": "the audit is organised by the attach points of the map"
  }
 ],
 "needs": [],
 "decisions": [],
 "lane": "planning",
 "owns": [
  ".scratch/f17/audit.md"
 ],
 "tests": [],
 "gates": [],
 "state": "draft"
}
```

## Objective
`.scratch/f17/audit.md` lists every declared limit, open residue and TODO of earlier phases that a post effect would read, expose
or depend on, each with its evidence and with the F17 ticket that carries it or the reason it is out of F17.

## Steps
### Step 1 — Declared limits
- **Do:** Read the F8 and F13 records in `docs/plans/HARDWARE_VALIDATION.md`, `docs/RENDERING_F7_F8.md`, the F13/F14 closure
  documents and the F16 plan's declared approximations. Extract the ones on: exposure and tone curve, EDR output and headroom,
  the temporal scaler (inputs, lifetime, reactive mask), the velocity target, depth after transparency, what blended surfaces
  and particles write.
- **Green:** one row per limit: source file, sentence quoted, effect on bloom / depth of field / motion blur / grading.

### Step 2 — Residue ledgers
- **Do:** Read the F16 residue ledger and, when it exists, the F16 handoff. Keep every entry that names post, exposure, tone
  mapping, velocity, reactive mask, the depth copy, capture signals or the report schema.
- **Green:** each kept entry is marked `carried by <ticket>`, `out of F17 because …` or `owner decision Dnn`.

### Step 3 — Notes left in code
- **Do:** Search `src/`, `shaders/`, `tools/`, `docs/` for `F17`, `post-process`, `bloom`, `depth of field`, `motion blur`,
  `LUT`, `grain`, `vignette`, `chromatic`, `later`, `TODO` near post code.
- **Green:** each hit is listed with its file and classified as in step 2.

## Done when
Every row has a destination, and every destination that is a ticket exists in `tickets/`.

## Out of scope
Fixing inherited defects (each fix is its own ticket in epic F17.9 or stays with its phase).
