import numpy as np, itertools
rng=np.random.default_rng(1)
# ---------- (A) extraspecial 2^{1+2n}_+ : min faithful dim 2^n, tracked by 2n+1 one-dim ±1 layers
n=4; D=2**n
X=np.array([[0,1],[1,0.]]); Z=np.diag([1.,-1.]); I=np.eye(2)
def kron_list(ms):
    M=np.array([[1.]])
    for m in ms: M=np.kron(M,m)
    return M
def XZ(a,b):  # X^a Z^b
    return kron_list([X if ai else I for ai in a]) @ kron_list([Z if bi else I for bi in b])
# conjugacy classes count of the group {±X^aZ^b}
els=[(s,a,b) for s in (1,-1) for a in itertools.product((0,1),repeat=n) for b in itertools.product((0,1),repeat=n)]
def mul(g,h):
    s,a,b=g; t,c,d=h
    sign=s*t*(-1)**(int(np.dot(b,c))%2)
    return (sign,tuple((np.array(a)+c)%2),tuple((np.array(b)+d)%2))
def inv(g):
    s,a,b=g
    return (s*(-1)**(int(np.dot(b,a))%2),a,b)
seen=set(); ncls=0
for g in els:
    if g in seen: continue
    ncls+=1
    for h in els: seen.add(mul(mul(h,g),inv(h)))
print(f"extraspecial n={n}: |G|={len(els)}, #classes={ncls} -> irreps: {2**(2*n)} lineales + 1 de dim {int(np.sqrt(len(els)-2**(2*n)))}")
# cascade: 2n bit-layers driven only by input + 1 sign layer driven by input and previous b-layer
T=300; ok=True
for trial in range(20):
    M=np.eye(D); a=np.ones(n); b=np.ones(n); s=1.0   # states in {±1}: bit=0 <-> +1
    for t in range(T):
        tt=rng.choice([1,-1]); c=rng.integers(0,2,n); d=rng.integers(0,2,n)
        M=M@(tt*XZ(c,d))
        bprev=(1-b)/2   # bits of previous b-state
        s=s*(tt*(-1.0)**(int(np.dot(bprev,c))%2))   # 1-dim recurrence, eigenvalue ±1
        a=a*np.where(c==1,-1.0,1.0); b=b*np.where(d==1,-1.0,1.0)
    abit=((1-a)/2).astype(int); bbit=((1-b)/2).astype(int)
    ok &= np.allclose(M, s*XZ(abit,bbit))
print(f"cascade with {2*n+1} one-dim ±1 layers tracks the group (min faithful dim {D}): {ok}")
# ---------- (B) S5 via A5 (3-dim real) wreath Z2 (1-dim): per-layer dims 3 and 1 < 4 = min faithful dim of S5
P5=list(itertools.permutations(range(5)))
def comp(g,h): return tuple(g[h[i]] for i in range(5))  # g∘h
def par(g):
    p=0
    for i in range(5):
        for j in range(i+1,5): p^= g[i]>g[j]
    return p
A5=[g for g in P5 if par(g)==0]
c5=(1,2,3,4,0); Zs=[tuple(range(5))]
x=c5
while x!=tuple(range(5)): Zs.append(x); x=comp(x,c5)
Zs=Zs[:5]
cos=[]; cosidx={}
for g in A5:
    cs=frozenset(comp(g,z) for z in Zs)
    if cs not in cosidx: cosidx[cs]=len(cos); cos.append(cs)
def R(g):
    M=np.zeros((12,12))
    for j,cs in enumerate(cos):
        h=next(iter(cs)); img=frozenset(comp(comp(g,h),z) for z in Zs)
        M[cosidx[img],j]=1
    return M
def inv5(g):
    r=[0]*5
    for i,gi in enumerate(g): r[gi]=i
    return tuple(r)
cls_c5={comp(comp(h,c5),inv5(h)) for h in A5}
phi=(1+5**.5)/2
def chi3(g):
    if g==tuple(range(5)): return 3.
    cyc=[];seen=set()
    for i in range(5):
        if i in seen: continue
        L=0;j=i
        while j not in seen: seen.add(j); j=g[j]; L+=1
        cyc.append(L)
    cyc=sorted(cyc)
    if cyc==[1,2,2]: return -1.
    if cyc==[1,1,3]: return 0.
    return phi if g in cls_c5 else 1-phi
Proj=sum(chi3(g)*R(g) for g in A5)*3/60
w,V=np.linalg.eigh((Proj+Proj.T)/2); Q=V[:,w>0.5]
print("rank of chi3-projector on 12 cosets:",Q.shape[1])
rho={g:Q.T@R(g)@Q for g in A5}
hom=all(np.allclose(rho[comp(g,h)],rho[g]@rho[h]) for g in A5[:20] for h in A5[:20])
faith=len({tuple(np.round(m,6).flatten()+0.) for m in rho.values()})
print("rho hom:",hom," faithful (#distinct images):",faith)
tau=(1,0,2,3,4)
def split(g):  # g = a∘tau^e
    e=par(g); a=comp(g,tau) if e else g
    return a,e
okS=True
for trial in range(50):
    g=tuple(range(5)); S=np.eye(3); eps=0
    for t in range(200):
        xtok=P5[rng.integers(120)]
        g=comp(g,xtok)
        b,dl=split(xtok)
        cc=comp(comp(tau,b),tau) if eps else b      # tau^eps b tau^eps in A5
        S=S@rho[cc]                                  # 3-dim layer, transition depends on input and 1-dim layer
        eps^=dl                                      # 1-dim layer (±1 eigenvalue)
    a_hat=min(A5,key=lambda h:np.abs(rho[h]-S).max())
    okS &= (comp(a_hat,tau) if eps else a_hat)==g
print("S5 tracked with layers of dim 3 (A5) and 1 (sign):",okS)
