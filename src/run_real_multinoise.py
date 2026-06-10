"""H7.7 / Real-transfer — la tabla 'decisiva' hecha REPRODUCIBLE.

`run_real.py` hardcodea noise_model='additive', así que la tabla del consolidado
(additive->L2, logit/dirichlet->KL sobre el MISMO grafo real) no salía de ningún script
versionado. Acá la generamos para los tres modelos de ruido, con σ EXPLÍCITO por modelo
(cada familia vive en otro sistema de coordenadas, así que su σ representativo difiere) y
además barriendo σ para mostrar que el *flip cualitativo* es robusto a σ, no un artefacto
de un σ elegido.

Diseño: topología real + su fibración exacta (ground truth) + features por fibra + ruido;
clusterizar las features ruidosas (sin message-passing) con cada divergencia a K oráculo.

    python src/run_real_multinoise.py
"""
import os

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from realdata import fibration_stats, load_real_graph, real_instance
from structural import cluster

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
DIVS = ["l2", "kl", "fisher_rao"]
GRAPHS = ["les_miserables", "karate"]
# σ representativo por modelo (additive vive en masa, logit en log, dirichlet en concentración)
# + un σ extra por modelo para chequear robustez del flip.
SIGMAS = {"additive": [0.05, 0.12], "logit": [0.3, 0.5], "dirichlet": [0.2, 0.3]}
SEEDS = range(15)
D = 20


def main():
    os.makedirs(OUT, exist_ok=True)
    print("== Estructura de fibración (real, coloreo exacto) ==")
    for name in GRAPHS:
        print(f"  {name:16s}: {fibration_stats(load_real_graph(name))}")

    rows = []
    for name in GRAPHS:
        for noise, sigmas in SIGMAS.items():
            for sigma in sigmas:
                res = {}
                for div in DIVS:
                    aris = []
                    for s in SEEDS:
                        inst = real_instance(name, D, sigma, s, noise)
                        nodes = list(inst.G.nodes)
                        truth = [inst.phi[v] for v in nodes]
                        K = len(set(truth))
                        col = cluster(inst.noisy, nodes, cluster_div=div, n_clusters=K)
                        aris.append(adjusted_rand_score(truth, [col[v] for v in nodes]))
                    res[div] = float(np.mean(aris))
                winner = max(res, key=res.get)
                rows.append(dict(graph=name, noise=noise, sigma=sigma,
                                 ari_l2=res["l2"], ari_kl=res["kl"],
                                 ari_fisher_rao=res["fisher_rao"],
                                 gap_kl_minus_l2=res["kl"] - res["l2"], winner=winner))

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "real_multinoise.csv"), index=False)
    print("\n== H7.7: ARI (K oráculo, 15 seeds, d=20) por grafo × ruido × σ ==")
    print("   (winner = mejor divergencia; gap = ARI(KL) − ARI(L2))")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\n== Lectura: ¿el ganador depende del MODELO de ruido (no de σ)? ==")
    for name in GRAPHS:
        d_ = df[df.graph == name]
        for noise in SIGMAS:
            dn = d_[d_.noise == noise]
            winners = set(dn["winner"])
            print(f"  {name:16s} {noise:9s}: winners={sorted(winners)}  "
                  f"gaps={[f'{g:+.2f}' for g in dn['gap_kl_minus_l2']]}")
    print(f"\nCSV: {os.path.join(OUT, 'real_multinoise.csv')}")


if __name__ == "__main__":
    main()
