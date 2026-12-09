"""S2 -- (soft) fibrations: can the dependency graph be compressed while preserving DD?

S2a  Lifting theorem check: on a random k-lift (covering) of a base instance, every lifted vertex is
     deduced at exactly the round of its base vertex. So an exact fibration quotient keeps the depth T:
     it compresses width (N -> N/k), never depth.
S2b  Coarsest equitable partition (1-WL to convergence, initial label = hint colour or 'hidden') on
     greedily designed instances: classes / N. Also WL-k classes / N against the fraction of vertices
     with t_v <= k (the WL-k quotient preserves DD exactly up to round k).
S2c  Soft version: how much of the deduction time t_v is explained by local (radius <= R) features?
     Cross-validated R^2 of a random forest and eta^2 of an r-class k-means partition of the features,
     against the oracle partition (quantiles of t itself) and a random partition.
Writes results/s2.json.
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import core
from sklearn.ensemble import RandomForestRegressor
from sklearn.cluster import KMeans
from sklearn.model_selection import cross_val_score

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
res = {}


def greedy_instance(N, d, q, seed, rho=None):
    I = core.Instance(N, d, q, seed=seed)
    seq = I.greedy(np.random.default_rng(seed))
    h = I.hint_after(seq, len(seq)) if rho is None else I.hint_at_density(seq, rho)
    return I, h


# ---------- S2a: k-lifts ----------
def lift(I, h, k, rng):
    """Random k-lift: vertex (v, i); edge {u,v} lifted by a random permutation pi_uv."""
    N, d = I.N, I.d
    A = I.A
    newA = np.empty((N * k, d), dtype=np.int32)
    slot = np.zeros(N, dtype=np.int64)
    for u in range(N):
        for j in range(d):
            v = A[u, j]
            if u < v:
                pi = rng.permutation(k)
                ju = slot[u]; jv = slot[v]
                for i in range(k):
                    newA[u * k + i, ju] = v * k + pi[i]
                    newA[v * k + pi[i], jv] = u * k + i
                slot[u] += 1; slot[v] += 1
    L = core.Instance.__new__(core.Instance)
    L.N, L.d, L.q = N * k, d, I.q
    L.adj = np.ascontiguousarray(newA.ravel())
    L.A = newA
    L.col = np.repeat(I.col, k).astype(np.int32)
    return L, np.repeat(h, k).astype(np.uint8)


res["S2a"] = []
for seed in range(3):
    I, h = greedy_instance(2000, 7, 4, seed)
    T, t = I.dd(h)
    for k in [2, 5, 10]:
        L, hl = lift(I, h, k, np.random.default_rng(seed + 100 * k))
        assert np.all(L.col[L.A] != L.col[:, None])
        Tl, tl = L.dd(hl)
        res["S2a"].append(dict(seed=seed, k=k, N_base=I.N, T_base=int(T), T_lift=int(Tl),
                               all_times_equal=bool(np.array_equal(tl, np.repeat(t, k)))))
print("S2a", res["S2a"], flush=True)


# ---------- S2b: 1-WL / WL-k ----------
def wl(I, h, rounds):
    """Colour refinement with initial labels (hint colour or -1). Returns #classes after each round."""
    lab = np.where(h == 1, I.col, -1).astype(np.int64)
    _, lab = np.unique(lab, return_inverse=True)
    counts = [int(lab.max() + 1)]
    for _ in range(rounds):
        nb = np.sort(lab[I.A], axis=1)
        sig = np.concatenate([lab[:, None], nb], axis=1)
        _, new = np.unique(sig, axis=0, return_inverse=True)
        new = new.ravel()
        counts.append(int(new.max() + 1))
        if counts[-1] == counts[-2]:
            lab = new
            break
        lab = new
    return counts


res["S2b"] = []
for N in [2000, 8000, 32000]:
    for rho_name, rho in [("min", None), ("0.22", 0.22), ("0.30", 0.30)]:
        I, h = greedy_instance(N, 7, 4, seed=5, rho=rho)
        T, t = I.dd(h)
        c = wl(I, h, 12)
        frac_by_k = [float(np.mean(t <= k)) for k in range(len(c))]
        res["S2b"].append(dict(N=N, rho=rho_name, T=int(T), wl_classes_over_N=[x / N for x in c],
                               frac_deduced_by_round=frac_by_k))
        print("S2b", N, rho_name, "T", T, "WL classes/N", [round(x / N, 3) for x in c],
              "frac t<=k", [round(x, 3) for x in frac_by_k], flush=True)


# ---------- S2c: local features vs deduction time ----------
def local_features(I, h, R=4):
    """Per vertex, radius-R summaries of hint structure (what an R-layer anonymous MPNN sees)."""
    N, A, col = I.N, I.A, I.col
    hint = h.astype(bool)
    onehot = np.zeros((N, I.q)); onehot[hint, col[hint]] = 1
    feats = [hint.astype(float)]
    seen1 = onehot[A].sum(1)                                  # hint colours among neighbours
    feats += [(seen1 > 0).sum(1), seen1.sum(1)]
    cur = onehot.copy()
    for r in range(1, R + 1):                                 # walks of length r ending at hints, by colour
        cur = cur[A].sum(1)
        cur = cur / (cur.sum(1, keepdims=True) + 1e-9)
        feats += [cur.max(1), (cur > 0.05).sum(1)]
        hcount = hint.astype(float)
        for _ in range(r):
            hcount = hcount[A].mean(1)
        feats.append(hcount)
    # neighbours' first-order features
    distinct = (seen1 > 0).sum(1).astype(float)
    feats += [distinct[A].mean(1), distinct[A].max(1), np.sort(distinct[A], 1)[:, -2]]
    return np.column_stack(feats)


res["S2c"] = []
for rho_name, rho in [("min", None), ("0.22", 0.22), ("0.30", 0.30)]:
    for seed in range(2):
        I, h = greedy_instance(8000, 7, 4, seed=50 + seed, rho=rho)
        T, t = I.dd(h)
        hidden = h == 0
        X = local_features(I, h)[hidden]
        y = t[hidden] / T
        rf = RandomForestRegressor(n_estimators=150, min_samples_leaf=5, n_jobs=2, random_state=0)
        r2 = float(np.mean(cross_val_score(rf, X, y, cv=4, scoring="r2")))
        # restrict to the deep part: vertices not deduced in the first 3 rounds
        deep = t[hidden] > 3
        r2_deep = float(np.mean(cross_val_score(rf, X[deep], y[deep], cv=4, scoring="r2"))) if deep.sum() > 200 else None
        eta = {}
        var = y.var()
        Xs = (X - X.mean(0)) / (X.std(0) + 1e-9)
        for r in [4, 16, 64]:
            km = KMeans(n_clusters=r, n_init=4, random_state=0).fit(Xs).labels_
            between = sum((km == c).sum() * (y[km == c].mean() - y.mean()) ** 2 for c in range(r)) / len(y)
            qs = np.searchsorted(np.quantile(y, np.linspace(0, 1, r + 1)[1:-1]), y)  # oracle partition
            between_o = sum((qs == c).sum() * (y[qs == c].mean() - y.mean()) ** 2 for c in np.unique(qs)) / len(y)
            rnd = np.random.default_rng(0).integers(r, size=len(y))
            between_r = sum((rnd == c).sum() * (y[rnd == c].mean() - y.mean()) ** 2 for c in range(r)) / len(y)
            eta[r] = dict(kmeans=float(between / var), oracle=float(between_o / var), random=float(between_r / var))
        res["S2c"].append(dict(rho=rho_name, seed=seed, T=int(T), frac_deep=float(deep.mean()),
                               rf_r2=r2, rf_r2_deep=r2_deep, eta2=eta))
        print("S2c", rho_name, seed, "T", T, "R2", round(r2, 3), "R2 deep", r2_deep and round(r2_deep, 3),
              {r: round(v["kmeans"], 3) for r, v in eta.items()}, flush=True)

json.dump(res, open(os.path.join(OUT, "s2.json"), "w"), indent=1)
print("done")
