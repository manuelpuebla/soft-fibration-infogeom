import math
peak=989e12  # H100 SXM BF16 dense
def gpuh(flops, mfu): return flops/(peak*mfu)/3600
print("FLOP per GPU-h at 40%:", peak*0.4*3600)
for N,D in [(125e6,2.5e9),(350e6,7e9),(1.3e9,26e9),(1.3e9,100e9),(7e9,1e12),(7e9,2e12),(7e9,150e9)]:
    F=6*N*D
    print(f"N={N:.3g} D={D:.3g} F={F:.3g} GPUh@40%={gpuh(F,.4):.1f} @25%={gpuh(F,.25):.1f} @15%={gpuh(F,.15):.1f}")
sizes=[60e6,125e6,250e6,500e6,750e6,1e9]
F=sum(6*n*20*n for n in sizes)
print("curve flops",F, "GPUh@40%",gpuh(F,.4),"@25%",gpuh(F,.25))
# expected max of n iid N(0,1)
import random,statistics
random.seed(0)
for n in [10,100,1000]:
    m=statistics.mean(max(random.gauss(0,1) for _ in range(n)) for _ in range(4000))
    print("E[max] n=",n,round(m,2))
# Fisher CI for spearman approx
for n,r in [(12,0.7),(15,0.7),(20,0.7),(30,0.7),(15,0.5)]:
    z=math.atanh(r); se=1/math.sqrt(n-3)
    print(n,r,round(math.tanh(z-1.96*se),2),round(math.tanh(z+1.96*se),2))
# loss diff from ppl
print("GDN vs Mamba2 nats", math.log(16.56)-math.log(16.42), (math.log(16.56)-math.log(16.42))/math.log(16.42))
print("ASI best vs Mamba2 wiki", math.log(27.08)-math.log(26.37), (math.log(27.08)-math.log(26.37))/math.log(27.08))
# binomial SE accuracy 500 examples
print("SE 500 ex p=.5", math.sqrt(.25/500)*100)
