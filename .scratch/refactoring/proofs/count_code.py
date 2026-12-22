import os,sys,collections,re
root=sys.argv[1]
CODE={'.cpp','.h','.hpp','.mm','.m','.c','.metal','.py','.sh','.cmake','.def','.inl','.glsl','.comp','.vert','.frag','.txt','.zsh','.swift'}
def strip(t,ext):
    if ext in('.py','.sh','.cmake','.txt','.zsh'):
        return [l for l in t.split('\n') if l.strip() and not l.strip().startswith('#')]
    t=re.sub(r'/\*.*?\*/',lambda m:'\n'*m.group(0).count('\n'),t,flags=re.S)
    return [l for l in t.split('\n') if l.strip() and not l.strip().startswith('//')]
a=collections.defaultdict(lambda:[0,0,0,0]);files=[]
for d,ds,fs in os.walk(root):
    for f in fs:
        p=os.path.join(d,f);r=os.path.relpath(p,root);e=os.path.splitext(f)[1]
        if os.path.islink(p) or e not in CODE: continue
        if e=='.txt' and f!='CMakeLists.txt': continue
        t=open(p,errors='replace').read();n=t.count('\n');c=strip(t,e);k=len(c)
        parts=r.split('/')
        key=parts[0]+('/'+parts[1] if parts[0] in('src','bench','tools') and len(parts)>2 else '')
        x=a[key];x[0]+=1;x[1]+=n;x[2]+=k;x[3]+=sum(map(len,c));files.append((k,n,r))
for k,v in sorted(a.items(),key=lambda x:-x[1][2]):print('%-28s files %4d lines %7d code %7d chars %9d'%(k,*v))
files.sort(reverse=True)
print('total code',sum(k for k,_,_ in files))
