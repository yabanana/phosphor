import re,glob,collections,os
levels={}
for line in open('.scratch/f16/issues/00-index.md'):
    m=re.match(r"- Level (\d+)[^:]*: (.*)\.",line)
    if m:
        for t in m.group(2).split(','): levels[t.strip()]=int(m.group(1))
PATH=re.compile(r"`((?:src|shaders|tools|tests|bench|cmake)/[A-Za-z0-9_./{},*-]+)")
own={}
for f in glob.glob('.scratch/f16/issues/[0-9]*.md'):
    tid=os.path.basename(f).split('-')[0]
    if tid not in levels: continue
    t=open(f).read()
    m=re.search(r"Contracts touched(.*?)(\n(?:F16 path matrix|Fixtures|## Cost|Reference|Gates|Feasibility)\b)",t,re.S)
    sec=m.group(1) if m else ''
    paths=set()
    for p in PATH.findall(sec):
        p=re.sub(r":[0-9,-]+$","",p).rstrip('.,')
        b=re.match(r"(.*)\{(.*)\}(.*)",p)
        if b:
            for x in b.group(2).split(','): paths.add(b.group(1)+x+b.group(3))
        else: paths.add(p)
    own[tid]=paths
bylevel=collections.defaultdict(list)
for t,l in levels.items(): bylevel[l].append(t)
tot=0
for l in sorted(bylevel):
    ts=sorted(bylevel[l]); cnt=collections.defaultdict(list)
    for t in ts:
        for p in own.get(t,()): cnt[p].append(t)
    ov={p:v for p,v in cnt.items() if len(v)>1}
    if ov:
        print(f"Wave {l} ({', '.join(ts)}):")
        for p,v in sorted(ov.items(), key=lambda x:-len(x[1])): print(f"   {p}: {', '.join(v)}"); tot+=1
print("overlapping files:",tot)
hot=collections.Counter(p for s in own.values() for p in s)
print("hottest files overall:", hot.most_common(12))

# sub-waves: tickets sharing a non-registry file cannot be written in parallel
REG={'tests/CMakeLists.txt','tools/f16_check.py','tools/filter_pipeline_harvest.py','cmake/App.cmake'}
LANE={'src/app/engine.cpp','src/app/engine.h','src/core/launch_options.cpp'}
def subwaves(ts, excl):
    order=sorted(ts, key=lambda t:-len(own.get(t,())))
    groups=[]
    for t in order:
        f=own.get(t,set())-excl
        for g in groups:
            if all(not (f & (own.get(u,set())-excl)) for u in g): g.append(t); break
        else: groups.append([t])
    return groups
print()
for name,excl in [("as written",set()),("registries split per ticket",REG),("registries + lane files for engine/options",REG|LANE)]:
    total=sum(len(subwaves(bylevel[l],excl)) for l in bylevel)
    print(f"{name}: {total} sequential steps over 17 waves")
for l in sorted(bylevel):
    g=subwaves(bylevel[l],REG|LANE)
    if len(g)>1: print(f"  wave {l}: "+" | ".join(",".join(sorted(x)) for x in g))

# list scheduling: a ticket starts when all blockers are done and no running ticket shares a locked file
deps={}
for line in open('.scratch/f16/issues/00-index.md'):
    m=re.match(r"\| (\d\d[a-c0-9]*) \| .* \| ([^|]*) \|\s*$",line)
    if m and m.group(1) in levels:
        d=m.group(2).strip()
        deps[m.group(1)]=[x.strip() for x in d.split(',')] if d and not d.startswith('—') else []
def simulate(W, excl, use_locks=True):
    done=set(); running={}; t=0; steps=0
    while len(done)<len(levels):
        ready=[x for x in levels if x not in done and x not in running and all(d in done for d in deps.get(x,[]))]
        ready.sort(key=lambda x:(levels[x], x))
        for x in ready:
            if len(running)>=W: break
            fx=own.get(x,set())-excl
            if use_locks and any(fx & (own.get(r,set())-excl) for r in running): continue
            running[x]=1
        if not running: raise SystemExit("deadlock")
        t+=1
        for x in list(running): done.add(x); del running[x]
    return t
for W in (2,3,4):
    print(f"writers={W}: no locks {simulate(W,set(),False)} steps; locks(registries split, lane files) {simulate(W,REG|LANE)}; locks(as written) {simulate(W,set())}")
