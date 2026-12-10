import sys, json, math, re
ref=json.load(open(sys.argv[1])); pt=json.load(open(sys.argv[2]))
env=dict(pt['parameters']); env.update(pt['inputs']); env['pi']=math.pi; env['sqrt']=math.sqrt
out={}
for k,e in ref['outputs'].items():
    out[k]=eval(e.replace('^','**'), {'__builtins__':{}}, env)
for k in ['B_g_D','B_g_A','E_o_D','E_o_A','B_h_D','B_h_A','S_g_D','S_g_A','Delta_q','x','Delta_L_R']:
    print(k, out[k])
print('ratio B_g_A/B_g_D', out['B_g_A']/out['B_g_D'])
print('ratio S_g', out['S_g_A']/out['S_g_D'])
# which outputs depend on Theta_A?
dep=[k for k,e in ref['outputs'].items() if 'Theta_A' in e]
print('outputs mentioning Theta_A:', dep)
# perturb Theta_A
env2=dict(env); env2['Theta_A']=0.7
print('B_g_A with Theta_A=0.7:', eval(ref['outputs']['B_g_A'],{'__builtins__':{}},env2))
# simulated
F={'A':3.725846E+05,'D':1.522562E+05}
BA, BD = F['A']*0.04, F['D']*0.04
print('sim fine B_A, B_D, ratio', BA, BD, BA/BD, 'rel err A', BA/out['B_g_A']-1, 'D', BD/out['B_g_D']-1)
# matched Poisson check
p=pt['parameters']
print('Q12 - nu*Q22 =', p['Q12']-p['nu_m']*p['Q22'])
lhs=144*(p['Q11']+p['Q22']-4*p['Q66'])+337*p['Q12']; rhs=p['nu_m']*(256*p['Q11']+288*(p['Q12']+2*p['Q66'])+81*p['Q22'])
print('rotated Poisson match lhs-rhs (rel)', (lhs-rhs)/rhs)
print('angle deg of (3/5,4/5):', math.degrees(math.atan2(4,3)))
