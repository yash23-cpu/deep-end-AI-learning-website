import re
LABDIR=['/tmp']
def L(f): return open(LABDIR[0]+'/'+f).read().strip('\n')
def starter(sol, hide=()):
    out=[];lines=sol.split('\n');i=0
    while i<len(lines):
        l=lines[i]
        if l.startswith('def '):
            name=l[4:].split('(')[0]
            i+=1
            while i<len(lines) and (lines[i].startswith(' ') or lines[i]==''): i+=1
            if name in hide: continue
            out.append(l); out.append('    pass'); out.append('')
            continue
        if l.startswith('import') or l.startswith('from') or re.match(r'^[A-Z_]+ = ',l) or re.match(r'^[A-Z_]+ = \[',l): out.append(l)
        elif l.strip()=='' and out and out[-1]!='': out.append('')
        i+=1
    return '\n'.join(out).rstrip()+'\n'
def lab(title,prompt,sol,test,pkgs=("numpy",),hide=(),st=None):
    s=L(sol); t=L(test)
    for x in (prompt,s,t)+((L(st),) if st else ()): assert '${' not in x and '`' not in x.replace('\\`',''), title
    pk='['+','.join('"%s"'%p for p in pkgs)+']'
    return 'lab:{title:"%s",pkgs:%s,\nprompt:md`%s`,\nstarter:md`%s`,\ntests:md`%s\n`,\nsolution:md`%s\n`}'%(title,pk,prompt,(L(st)+'\n') if st else starter(s,hide),t,s)
def rd(m,t,u,req,note=None):
    s='{min:%d,t:"%s",u:"%s",req:%s'%(m,t,u,'true' if req else 'false')
    if note: s+=',note:"%s"'%note
    return s+'}'
def reads(*xs): return 'read:[\n'+',\n'.join(xs)+'],\n'
def assemble(head,mods,exam,project,out):
    src=head+',\n'.join(m.rstrip().rstrip(',') for m in mods)+'\n],\n'+exam+'\n'+project+'\n'
    open(out,'w').write(src); print(out,len(src))
