"""E1 follow-up: (i) sharp threshold of frac-lin in Lambda with constant gates;
(ii) how many fp32 gates underflow to exact 0 at mu=30 (explains log-sub NaN without explicit zeros);
(iii) log-sub error slope vs Lambda (finite runs only), constant gates."""
import importlib.util, json, sys
import numpy as np
spec = importlib.util.spec_from_file_location('e1', sys.argv[1]); e1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e1)
rng = np.random.default_rng(7)
T, dk, dv, C = 512, 16, 16, 64
Q = rng.standard_normal((T, dk)) / 4; K = rng.standard_normal((T, dk)) / 4; V = rng.standard_normal((T, dv))
print("max |k| entry: %.3f -> predicted onset Lambda* = 88.72 - ln(max|k|) = %.2f" % (np.abs(K).max(), 88.72 - np.log(np.abs(K).max())))
res = []
for Lam in np.arange(84.0, 96.01, 0.5):
    a = np.full(T, np.exp(-Lam / C))
    ref = e1.ref_rec(a, Q, K, V)
    row = {"Lambda": float(Lam)}
    for m in ["frac-lin", "log-sub", "seg-lin", "seg-log"]:
        o = e1.chunked(a, Q, K, V, C, m); err, nf = e1.metrics(o, ref)
        row[m] = (err, nf)
    res.append(row)
    print("Lambda %.1f  frac-lin err %s nf %.3f | log-sub %.1e | seg-lin %.1e | seg-log %.1e" % (Lam, "%.1e" % row['frac-lin'][0], row['frac-lin'][1], row['log-sub'][0], row['seg-lin'][0], row['seg-log'][0]))
# (ii) underflow count
for mu in [3, 10, 30]:
    lam = np.random.default_rng(1).exponential(mu, size=10**6)
    a32 = np.exp(-lam).astype(np.float32)
    print("mu=%g: fraction of gates that are exactly 0 in fp32 = %.4f (theory exp(-103.28/mu) = %.4f)" % (mu, np.mean(a32 == 0), np.exp(-103.28 / mu)))
# (iii) slope of log-sub error with constant gates (no zeros), Lambda per chunk from 1 to 5000, C=256
print("log-sub vs seg-log error, constant gates, C=256:")
xs, ys = [], []
T2 = 1024
Q2 = rng.standard_normal((T2, dk)) / 4; K2 = rng.standard_normal((T2, dk)) / 4; V2 = rng.standard_normal((T2, dv))
for Lam in [1, 3, 10, 30, 100, 300, 1000, 3000, 10000]:
    a = np.full(T2, np.exp(-Lam / 256))
    ref = e1.ref_rec(a, Q2, K2, V2)
    el, _ = e1.metrics(e1.chunked(a, Q2, K2, V2, 256, 'log-sub'), ref)
    es, _ = e1.metrics(e1.chunked(a, Q2, K2, V2, 256, 'seg-log'), ref)
    print("  Lambda %6g  log-sub %.1e  seg-log %.1e  (eps32*Lambda = %.1e)" % (Lam, el, es, 5.96e-8 * Lam))
    if np.isfinite(el): xs.append(np.log(Lam)); ys.append(np.log(el))
print("log-log slope (log-sub, Lambda>=30): %.2f" % np.polyfit(xs[3:], ys[3:], 1)[0])
json.dump(res, open(sys.argv[2], 'w'))
