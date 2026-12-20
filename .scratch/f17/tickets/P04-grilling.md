```json plan-ticket
{
 "id": "P04",
 "title": "Grilling: the self-answered question list",
 "epic": "F17.P",
 "kind": "planning",
 "roadmap": [],
 "blocked_by": [
  {
   "id": "P01",
   "why": "answers cite the code map"
  },
  {
   "id": "P02",
   "why": "answers cite inherited limits"
  },
  {
   "id": "P03",
   "why": "answers cite the research notes"
  }
 ],
 "needs": [],
 "decisions": [],
 "lane": "planning",
 "owns": [
  ".scratch/f17/grilling.md"
 ],
 "tests": [],
 "gates": [],
 "state": "draft"
}
```

## Objective
`.scratch/f17/grilling.md` asks every question a writer or a reviewer could ask about F17 and answers each from the code, the
documents or the research, with a citation; what cannot be answered that way becomes a decision of ticket P05.

## Steps
### Step 1 — Question sets
- **Do:** Write the questions under these headings: A. order of the chain and resolution of each effect; B. bloom; C. depth of
  field; D. motion blur; E. colour and output; F. interaction with transparency, particles and decals; G. temporal behaviour
  (history, camera cut, pause, first frame); H. contracts, cost and method.
- **Green:** each heading has its questions numbered (`A1`, `A2`, …), at least: what is the unit, what is the range, what happens
  at the image border, what happens with the effect off, what happens under forced Apple9, what is the reference.

### Step 2 — Answers
- **Do:** Answer each question with a citation (`file` + symbol, document section, research note + claim number).
- **Green:** no answer is "to be defined"; an unanswerable question is marked `-> Dnn` and exists in `decisions.md`.

## Done when
Every question has an answer or a decision id, and every decision id it names exists.

## Out of scope
Owner-level choices: they are collected by ticket P08, not answered here.
