"""S4 -- composition (category theory ask): can composing/reusing transformations reduce depth?

Each DD deduction is a gate: v = g_v(colours of its computed providers), with g_v fixed by the hints
around v. Two exact ways of trading work for depth exist:
  (i)  unary chains: if v depends on a single computed provider, v = f_v(col p) with f_v : [q] -> [q]
       fixed by hints; a chain of l such maps composes associatively, so parallel prefix computes all
       of it in ceil(log2 l) rounds, concurrently with the chain's head;
  (ii) formula rebalancing (Spira/Brent): unfold the deduction DAG into a formula (tree); a formula of
       size S over a finite basis can be rebalanced to depth O(log S). Sharing (reuse of a deduced
       vertex by several later deductions) is what makes S blow up.
Measured on greedily designed (4,7) instances:
  - computed fan-in k_v = number of colours v needs from deduced (non-hint) neighbours;
  - reuse: deduced vertices that are the earliest provider of >= 2 later deductions;
  - chain-compressed depth D (trick (i)) vs T;
  - log2 S(v): size of the smallest unfolded formula for v, choosing for each colour the provider
    (deduced strictly earlier) with the fewest leaves; the rebalancing bound is O(log S).
Writes results/s4.json.
"""
import sys, os, json, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import core

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
res = []


def analyse(I, h):
    T, t = I.dd(h)
    N, A, col, q = I.N, I.A, I.col, I.q
    order = np.argsort(t, kind="stable")
    kin = np.zeros(N, dtype=int)
    crit = np.zeros(N, dtype=int)
    provider = {}                       # v -> list of computed earliest providers
    outdeg = np.zeros(N, dtype=int)
    logS = np.zeros(N)                  # log2 of min formula size (leaves); hints = 1 leaf
    D = np.zeros(N, dtype=int)          # chain-compressed depth
    chain_len = np.zeros(N, dtype=int)  # position in a unary chain (0 = not unary)
    head_D = np.zeros(N, dtype=int)
    for v in order:
        if t[v] == 0:
            continue
        nb = A[v]
        e = {}
        best_logS = {}
        for c in range(q):
            if c == col[v]:
                continue
            us = nb[(col[nb] == c) & (t[nb] < t[v])]
            assert len(us) > 0
            e[c] = us[np.argmin(t[us])]
            best_logS[c] = float(np.min(logS[us]))
        assert t[v] == 1 + max(t[u] for u in e.values()), "DD time identity failed"
        comp = [c for c in e if t[e[c]] > 0]
        kin[v] = len(comp)
        crit[v] = sum(1 for c in e if t[e[c]] == t[v] - 1)
        provider[v] = [e[c] for c in comp]
        for c in comp:
            outdeg[e[c]] += 1
        # formula size: sum over colours of min-leaves provider
        vals = np.array(list(best_logS.values()))
        mx = vals.max()
        logS[v] = mx + math.log2(np.sum(2.0 ** (vals - mx)))
        # chain compression
        if kin[v] == 0:
            D[v] = 1
        elif kin[v] == 1:
            p = provider[v][0]
            if kin[p] == 1:
                chain_len[v] = chain_len[p] + 1
                head_D[v] = head_D[p]
            else:
                chain_len[v] = 1
                head_D[v] = D[p]
            D[v] = max(head_D[v], math.ceil(math.log2(chain_len[v])) if chain_len[v] > 1 else 0) + 1
        else:
            D[v] = 1 + max(D[p] for p in provider[v])
    ded = t > 0
    comp_nodes = ded & (outdeg > 0)
    last = int(np.argmax(t))
    deep = ded & (t >= max(2, T // 2))
    return dict(
        N=int(N), rho=float(h.mean()), T=int(T),
        fanin_hist={int(k): float(np.mean(kin[ded] == k)) for k in range(q)},
        critical_fanin_hist={int(k): float(np.mean(crit[ded] == k)) for k in range(1, q)},
        frac_deduced_reused_ge2=float(np.mean(outdeg[ded] >= 2)),
        mean_outdeg_of_providers=float(outdeg[comp_nodes].mean()),
        chain_compressed_depth=int(D.max()),
        frac_unary=float(np.mean(kin[ded] == 1)),
        longest_unary_chain=int(chain_len.max()),
        log2_formula_size_last=float(logS[last]),
        log2S_over_t_deep=float(np.median(logS[deep] / t[deep])),
    )


for rho_name, rho in [("min", None), ("0.22", 0.22), ("0.26", 0.26)]:
    for N in [2000, 8000, 32000]:
        for seed in range(2):
            I = core.Instance(N, 7, 4, seed=4000 + 10 * N + seed)
            seq = I.greedy(np.random.default_rng(seed))
            h = I.hint_after(seq, len(seq)) if rho is None else I.hint_at_density(seq, rho)
            r = analyse(I, h)
            r["rho_name"] = rho_name
            res.append(r)
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)

json.dump(res, open(os.path.join(OUT, "s4.json"), "w"), indent=1)
print("done")
