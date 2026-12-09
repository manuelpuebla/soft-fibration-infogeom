import sys, numpy as np
sys.path.insert(0, "/Users/manuelpuebla/Documents/claudio/gdl_info/research/experimentos_propuesta/sudoku")
import core
# instrument: count balancing iterations and multi-edge swap rounds, and compare spec distribution of resampled vs not
src = open(core.__file__).read()
f = src[src.index("def planted_fall"):src.index("class Instance")]
f = f.replace("    return np.ascontiguousarray(A[:, perm]).ravel(), col.astype(np.int32)", "    return it, D0")
f = f.replace("    D = imb(H)\n", "    D = imb(H); D0 = D\n")
ns = {"np": np}; exec(f, ns)
for d in [5, 7]:
    for s in range(3):
        it, D0 = ns["planted_fall"](10000, d, 4, 1000 + s)
        print("d", d, "seed", 1000 + s, "initial imbalance", D0, "balancing iterations", it, "(N=10000)")
