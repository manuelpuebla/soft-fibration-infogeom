from fractions import Fraction as F
import random, numpy as np
random.seed(0)
# s_t = (s_{t-1} + x_t)/2, eigenvalue 1/2 in [0,1]; exact arithmetic: s_T encodes the whole string; readout decodes parity
def run(xs,exact=True):
    s=F(0) if exact else 0.0
    for x in xs: s=(s+x)/2
    return s
def decode(s,T):
    bits=[]
    for _ in range(T):
        s=s*2; b=int(s>=1); bits.append(b); s-=b
    return bits[::-1]
for T in (10,60,200):
    xs=[random.randint(0,1) for _ in range(T)]
    ex=decode(run(xs,True),T)==xs
    fl=decode(F(run(xs,False)),T)==xs
    print(f"T={T}: exact decodes string (hence parity/S5/anything): {ex}; float64: {fl}")
