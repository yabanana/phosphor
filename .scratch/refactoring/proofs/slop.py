import os,re,sys,collections as C
root=sys.argv[1]
def files(*ds):
    for d0 in ds:
        for d,_,fs in os.walk(os.path.join(root,d0)):
            for f in fs:
                if f.endswith(('.cpp','.h','.metal','.py')) and not f.endswith('_table.h'):
                    p=os.path.join(d,f);yield os.path.relpath(p,root),open(p,errors='replace').read()
tick=re.compile(r'\b(ticket|review|round \d|F1[0-9]\.\d|F[5-9]\.\d|OPT-\d|OIT-\d|D\d\d|R\d{1,2}|spike|owner)\b')
for area in ('src','shaders','tests','tools'):
    n=code=com=comt=long=vlong=0;top=C.Counter()
    for r,t in files(area):
        for l in t.split('\n'):
            s=l.strip()
            if not s:continue
            n+=1
            if len(l)>120:long+=1
            if len(l)>160:vlong+=1
            c=s if s.startswith(('//','#')) and not s.startswith(('#include','#if','#en','#de','#el','#un','#pr')) else (s.split('//',1)[1] if '//' in s and '://' not in s else '')
            if s.startswith(('//','# ')):com+=1
            if c and tick.search(c):comt+=1;top[r]+=1
    print(area,'righe',n,'solo commento',com,'commenti con cronologia',comt,'>120 col',long,'>160 col',vlong);print('   ',top.most_common(8))
tx=[r for r,t in files('tests') if re.search(r'readFile|readText|stripNonCode|ifstream',t) and re.search(r'src/|shaders/',t)]
print('test cpp che leggono sorgente',len([x for x in tx if x.endswith('.cpp')]),'di',len([1 for r,_ in files('tests') if r.endswith('.cpp')]))
helpers=C.Counter()
for r,t in files('tests'):
    if r.endswith('.cpp'):
        for m in set(re.findall(r'^(?:static |inline )?[\w:<>]+[ &*]+(\w+)\([^;]*\) ?\{',t,re.M)):helpers[m]+=1
print('helper ripetuti nei test',[(k,v) for k,v in helpers.most_common(25) if v>3])
ph=C.Counter()
for r,t in files('tools'):
    for m in set(re.findall(r'^def (\w+)\(',t,re.M)):ph[m]+=1
print('funzioni ripetute negli strumenti',[(k,v) for k,v in ph.most_common(40) if v>5])
inc=C.Counter()
for r,t in files('src'):
    if re.search(r'f1[0-9]|F1[0-9]',os.path.basename(r)) or re.search(r'f1[0-9]',r):inc['file con fase nel nome']+=1
ids=C.Counter()
for r,t in files('src','shaders'):
    for m in re.findall(r'\b\w*[fF]1[0-7][A-Z_a-z]\w*',re.sub(r'//.*','',t)):ids[m]+=1
print(inc,'identificatori con numero di fase',len(ids),sum(ids.values()),ids.most_common(15))
par=[]
for r,t in files('src'):
    if not r.endswith('.h'):continue
    u=re.sub(r'//.*','',t)
    for m in re.finditer(r'(\w+)\(([^(){};]*(?:\([^()]*\)[^(){};]*)*)\)\s*(?:const)?\s*(?:noexcept)?\s*(?:override)?\s*;',u):
        k=m.group(2).count(',')+1 if m.group(2).strip() else 0
        b=len(re.findall(r'\bbool\b',m.group(2)));par.append((k,b,r,m.group(1)))
print('dichiarazioni',len(par),'>=7 parametri',sum(k>=7 for k,*_ in par),'>=2 bool',sum(b>=2 for _,b,*_ in par));print(sorted(par,reverse=True)[:12])
