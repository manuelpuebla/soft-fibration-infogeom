import sys, json, math
cand=json.load(open(sys.argv[1])); ref=json.load(open(sys.argv[2])); pt=json.load(open(sys.argv[3]))
P=dict(pt['parameters']); FUN={'pi':math.pi,'sqrt':math.sqrt,'sin':math.sin,'cos':math.cos,'exp':math.exp,'log':math.log,'abs':abs}
maps={m['name']:m for m in cand['maps']}
state=dict(pt['inputs'])
for name in cand['path']:
    m=maps[name]; env=dict(FUN); env.update(P); env.update(state)
    state={f:eval(str(e).replace('^','**'),{'__builtins__':{}},env) for f,e in m['assignments'].items()}
env=dict(FUN); env.update(P); env.update(pt['inputs'])
refv={k:eval(e.replace('^','**'),{'__builtins__':{}},env) for k,e in ref['outputs'].items()}
bad=[k for k in refv if not math.isclose(state[k],refv[k],rel_tol=1e-9,abs_tol=1e-12)]
print('outputs',len(refv),'mismatches',bad)
print('candidate B_g_A/B_g_D =', state['B_g_A']/state['B_g_D'])
# sensitivity to Theta_A through the candidate chain
for th in (0.2, 0.5, 1.0):
    s=dict(pt['inputs']); s['Theta_A']=th
    for name in cand['path']:
        m=maps[name]; e2=dict(FUN); e2.update(P); e2.update(s)
        s={f:eval(str(e).replace('^','**'),{'__builtins__':{}},e2) for f,e in m['assignments'].items()}
    print('Theta_A',th,'-> x',s['x'],'B_g_A',s['B_g_A'],'B_g_D',s['B_g_D'])
print('path:',cand['path'])
