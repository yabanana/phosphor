# Usage: python3 00-baseline.py <inspect.json from "phosphor quality inspect --json"> <source tree root>
# Categories, percentiles and concentration of the general refactoring baseline. Static data only.

import json,subprocess,collections,re,sys,statistics as st
J=json.load(open(sys.argv[1]))
F=J['functions']
def cat(p):
    if p.startswith('src/testbench/'): return 'testbench'
    if re.search(r'aniso_table|ms_table|dfg_table|sheen_table|subsurface_walk_table|lut',p) and p.startswith('src/renderer/') and 'cube_lut' not in p: return 'tabelle generate'
    if re.search(r'scenario|graph_debug|async_compute_probe|async_probe|imageblock_probe|known_cost|memory_stress|_check\b|_check\.|_checks?\.|_reference\.|_oracle|fixture|particles_corrupt|particle_resim|reference_snapshot|volume_diagnostics|rt_visibility|decal_probe|metalfx_fixture|debug_overlays|overlay|timestamp\.metal|gi_checks|lighting_checks|transparency_bindings_check|meshlet_check|visibility_check',p): return 'verifica nel prodotto'
    if p.startswith('src/diagnostics/') or re.search(r'fog_export|linear_capture|frame_capture|gpu_capture|guide_capture|tracy|profile|gpu_timestamps|offline_reference|rendergraph/(graph_dump|graph_lint)',p): return 'diagnostica'
    if p.startswith('src/rendergraph/optimizer'): return 'ottimizzatore grafo'
    return 'prodotto'
def q(v,p):
    v=sorted(v); 
    return v[min(len(v)-1,int(p*len(v)))] if v else 0
rows=collections.defaultdict(list)
for f in F: rows[cat(f['path'])].append(f)
out={}
for k,v in list(rows.items())+[('TOTALE',F)]:
    d=[f['cyclomatic']-1 for f in v]; c=[f['cognitive'] for f in v]; s=[f['statements'] for f in v]
    out[k]=dict(funz=len(v),decis=sum(d),cog=sum(c),stmt=sum(s),cc50=q([x+1 for x in d],.5),cc90=q([x+1 for x in d],.9),cc99=q([x+1 for x in d],.99),ccmax=max(d)+1,cog50=q(c,.5),cog90=q(c,.9),cog99=q(c,.99),cogmax=max(c),st99=q(s,.99),nest=max(f['nesting'] for f in v))
for k,v in out.items(): print(k,v)
# concentration
tot=sum(f['cognitive'] for f in F); s=sorted(F,key=lambda f:-f['cognitive'])
for n in (1,5,10,20,45,100,224,448): print('top',n,round(100*sum(f['cognitive'] for f in s[:n])/tot,1),'% cog', round(100*sum(f['cyclomatic']-1 for f in s[:n])/sum(f['cyclomatic']-1 for f in F),1),'% decis')
print('over 25 cog',sum(f['cognitive']>25 for f in F),'over 50',sum(f['cognitive']>50 for f in F),'over 100',sum(f['cognitive']>100 for f in F),'zero',sum(f['cognitive']==0 for f in F))
print('params>=6',sum(f['parameters']>=6 for f in F),'params>=10',sum(f['parameters']>=10 for f in F))
# per directory
dd=collections.defaultdict(list)
for f in F:
    p=f['path'].split('/'); d='/'.join(p[:3]) if p[0]=='src' and len(p)>3 else '/'.join(p[:2]) if len(p)>2 else p[0]; dd[d].append(f)
for d,v in sorted(dd.items(),key=lambda x:-sum(f['cognitive'] for f in x[1])): print(d,len(v),'dec',sum(f['cyclomatic']-1 for f in v),'cog',sum(f['cognitive'] for f in v),'stmt',sum(f['statements'] for f in v))
# LOC by category
import os
loc=collections.Counter(); nf=collections.Counter(); com=collections.Counter()
S=sys.argv[2].rstrip('/')+'/'
for root in ('src','shaders'):
    for dp,_,fs in os.walk(S+root):
        for fn in fs:
            p=os.path.relpath(os.path.join(dp,fn),S)
            if p.endswith('.json') or 'mtl4' in p: continue
            t=open(S+p,errors='replace').read().split('\n'); k=cat(p); nf[k]+=1
            blk=False
            for l in t:
                l=l.strip()
                if not l: continue
                if blk or l.startswith('//') or l.startswith('*') or l.startswith('/*'):
                    com[k]+=1
                    if l.startswith('/*') and '*/' not in l: blk=True
                    if '*/' in l: blk=False
                else: loc[k]+=1
print({k:(nf[k],loc[k],com[k]) for k in loc}, sum(loc.values()),sum(com.values()))
