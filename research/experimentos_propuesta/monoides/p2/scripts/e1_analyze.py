import json, sys, math
import numpy as np
rows = json.load(open(sys.argv[1]))
from collections import defaultdict
g = defaultdict(list)
for r in rows:
    g[(r['zero'], r['mu'], r['C'], r['mode'])].append(r)
modes = ["rec32", "frac-lin", "log-sub", "seg-lin", "seg-log"]
def fmt(x):
    if x is None: return "-"
    if x == float('inf'): return "inf"
    return "%.1e" % x
for zero in [0.0, 0.01]:
    print("\n=== zero-gate fraction", zero)
    print("%6s %4s %8s | %s" % ("mu", "C", "Lmax", " ".join("%-18s" % m for m in modes[1:])) + " | rec32")
    for mu in sorted(set(r['mu'] for r in rows)):
        for C in [16, 64, 256]:
            Lm = np.median([r['Lmax'] for r in g[(zero, mu, C, 'seg-log')]])
            cells = []
            for m in modes[1:]:
                rs = g[(zero, mu, C, m)]
                err = max(r['err'] for r in rs); nf = np.mean([r['nonfin'] for r in rs])
                cells.append("%-18s" % (fmt(err) + ("/nf%.2f" % nf if nf > 0 else "")))
            rec = g[(zero, mu, 0, 'rec32')]
            print("%6g %4d %8.3g | %s | %s" % (mu, C, Lm if Lm < 1e299 else float('inf'), " ".join(cells), fmt(max(r['err'] for r in rec))))
# threshold check for frac-lin without zeros
print("\n=== P2: frac-lin failure vs Lmax > 88.72 (zero=0)")
tp=fp=tn=fn=0; fails=[]; oks=[]
for r in rows:
    if r['zero']==0 and r['mode']=='frac-lin':
        fail = (r['nonfin']>0) or (r['err']>1e-2)
        pred = r['Lmax']>88.72
        (fails if fail else oks).append(r['Lmax'])
        if fail and pred: tp+=1
        elif fail and not pred: fn+=1
        elif (not fail) and pred: fp+=1
        else: tn+=1
print("pred-fail&fail", tp, " pred-fail&ok", fp, " pred-ok&fail", fn, " pred-ok&ok", tn)
print("max Lmax among OK runs: %.2f ; min Lmax among failed runs: %.2f" % (max(oks) if oks else float('nan'), min(fails) if fails else float('nan')))
# P3 log-sub error vs Lmax (no zeros)
print("\n=== P3: log-sub err vs Lmax (zero=0), and seg-log for comparison")
pairs = [(r['Lmax'], r['err']) for r in rows if r['zero']==0 and r['mode']=='log-sub']
pairs2 = [(r['Lmax'], r['err']) for r in rows if r['zero']==0 and r['mode']=='seg-log']
for lo, hi in [(0,1),(1,10),(10,100),(100,1000),(1000,1e4),(1e4,1e6)]:
    e1=[e for L,e in pairs if lo<=L<hi]; e2=[e for L,e in pairs2 if lo<=L<hi]
    if e1: print("Lmax in [%g,%g): n=%d log-sub median %.1e max %.1e | seg-log median %.1e max %.1e" % (lo,hi,len(e1),np.median(e1),max(e1),np.median(e2),max(e2)))
x=np.log([L for L,e in pairs if L>1]); y=np.log([e for L,e in pairs if L>1])
print("log-log slope log-sub err vs Lmax (Lmax>1): %.2f" % np.polyfit(x,y,1)[0])
x=np.log([L for L,e in pairs2 if L>1]); y=np.log([e for L,e in pairs2 if L>1])
print("log-log slope seg-log err vs Lmax (Lmax>1): %.2f" % np.polyfit(x,y,1)[0])
# chunk-size invariance
print("\n=== Homomorphism check: max deviation across C in {16,64,256}")
for zero in [0.0, 0.01]:
    for m in ["frac-lin","log-sub","seg-lin","seg-log"]:
        devs = [(r['mu'], r['err']) for r in rows if r['zero']==zero and r['mode']==m+'|invC']
        bymu = defaultdict(list)
        for mu,d in devs: bymu[mu].append(d)
        print(zero, "%-9s" % m, " ".join("%g:%s" % (mu, fmt(max(v))) for mu,v in sorted(bymu.items())))
