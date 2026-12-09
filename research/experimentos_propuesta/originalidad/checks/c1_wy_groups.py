import numpy as np, itertools
rng=np.random.default_rng(0)
# 1) WY: rank(prod_{i<=C}(I - b_i k_i k_i^T) - I) grows with C
d=16
for C in [1,2,4,8,12,16,20]:
    P=np.eye(d)
    for _ in range(C):
        k=rng.standard_normal(d); k/=np.linalg.norm(k); b=rng.uniform(0,2)
        P=P@(np.eye(d)-b*np.outer(k,k))
    print("WY C=%2d rank(P-I)=%d"%(C,np.linalg.matrix_rank(P-np.eye(d),tol=1e-9)))
# closure: product of two Householder-type is not of form I - b k k^T (rank 2)
# 2) SL(2,F4) ~ A5 : faithful 2-dim over F4 (vs 3 over R/C)
# F4 = {0,1,w,w^2}, encode as ints 0..3 with w=2, w^2=3
add=lambda a,b:a^b
log={1:0,2:1,3:2}; exp=[1,2,3]
def mul(a,b):
    if a==0 or b==0: return 0
    return exp[(log[a]+log[b])%3]
def mm(A,B):
    return tuple(tuple(add(mul(A[i][0],B[0][j]),mul(A[i][1],B[1][j])) for j in range(2)) for i in range(2))
I2=((1,0),(0,1))
els=[((a,b),(c,e)) for a in range(4) for b in range(4) for c in range(4) for e in range(4) if add(mul(a,e),mul(b,c))==1]
def order(g,I,mm):
    x=g;n=1
    while x!=I: x=mm(x,g);n+=1
    return n
from collections import Counter
print("SL(2,F4): |G|=",len(els)," orders:",sorted(Counter(order(g,I2,mm) for g in els).items()))
# 3) binary icosahedral 2I in SU(2) (complex dim 2) -> quotient by {±I} is A5 (min faithful complex dim 3)
phi=(1+5**.5)/2
def q2m(a,b,c,d_): # quaternion a+bi+cj+dk -> 2x2 complex
    return np.array([[a+1j*b, c+1j*d_],[-c+1j*d_, a-1j*b]])
g1=q2m(0.5,0.5,0.5,0.5)
g2=q2m(phi/2,0.5,1/(2*phi),0)
def key(M): return tuple((np.round(M.flatten().view(float),6)+0.0).tolist())
G={key(np.eye(2)):np.eye(2,dtype=complex)}
frontier=[np.eye(2,dtype=complex)]
while frontier:
    nf=[]
    for M in frontier:
        for g in (g1,g2):
            N=M@g; k=key(N)
            if k not in G: G[k]=N; nf.append(N)
    frontier=nf
print("2I: |G|=",len(G))
def ordM(M,proj=False):
    X=M.copy();n=1
    while True:
        if np.allclose(X,np.eye(2)) or (proj and np.allclose(X,-np.eye(2))): return n
        X=X@M;n+=1
c=Counter(ordM(M,proj=True) for M in G.values())
print("2I/{±I} element orders (each counted twice):",sorted((o,v//2) for o,v in c.items()))
print("A5 expected: 1:1, 2:15, 3:20, 5:24")
L=list(G.values()); U=[]
for M in L:
    if not any(np.allclose(M,N,atol=1e-7) for N in U): U.append(M)
print("2I distinct (allclose):",len(U), " closed under mult:", all(any(np.allclose(A@B,N,atol=1e-7) for N in U) for A in U[:15] for B in U[:15]))
