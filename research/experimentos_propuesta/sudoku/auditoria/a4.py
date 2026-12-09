import sys, numpy as np, math
sys.path.insert(0, "/Users/manuelpuebla/Documents/claudio/gdl_info/research/experimentos_propuesta/sudoku")
import core
src = open("/Users/manuelpuebla/Documents/claudio/gdl_info/research/experimentos_propuesta/sudoku/s4_composicion.py").read()
fn = src[src.index("def analyse"):src.index("for rho_name")]
exec(fn)
alt = fn.replace("def analyse", "def analyse2").replace("e[c] = us[np.argmin(t[us])]", "e[c] = us[np.lexsort((t[us], D[us]))[0]]").replace('assert t[v] == 1 + max(t[u] for u in e.values()), "DD time identity failed"', "pass").replace("t[e[c]] > 0", "e[c] not in hintset")
alt = alt.replace("order = np.argsort(t, kind=\"stable\")", "order = np.argsort(t, kind=\"stable\"); hintset=set(np.flatnonzero(t==0).tolist())")
exec(alt)
for N, s in [(2000, 0), (8000, 0)]:
    I = core.Instance(N, 7, 4, seed=4000 + 10 * N + s)
    seq = I.greedy(np.random.default_rng(s)); h = I.hint_after(seq, len(seq))
    a = analyse(I, h); b = analyse2(I, h)
    print(N, "T", a["T"], "D(earliest prov)", a["chain_compressed_depth"], "D(min-D prov)", b["chain_compressed_depth"], "logS", round(a["log2_formula_size_last"], 1))
