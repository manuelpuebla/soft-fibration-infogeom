"""H7.6a (¿fibración rica en GRN reales?) + H7.6c (¿el signo afina las fibras?).

    python src/run_bio.py
"""
from biodata import BIO, fibration_stats, load_bio


def main():
    print("== H7.6a: fibración exacta (dirigida) de GRN reales ==")
    print(f"{'red':12s} | {'n':>5s} {'m':>6s} | {'K':>5s} {'K/n':>5s} | {'#fib≥2':>6s} "
          f"{'mayor':>5s} {'nodos en fibras':>15s}")
    for name in BIO:
        G = load_bio(name)
        s = fibration_stats(G)
        print(f"{name:12s} | {s['n']:5d} {s['m']:6d} | {s['K']:5d} {s['KoverN']:5.2f} | "
              f"{s['n_nontrivial']:6d} {s['largest']:5d} {s['nodes_in_fibers']:15d}")

    print("\n== H7.6c: ¿el signo (activación/represión) afina la partición? (K sin vs con signo) ==")
    for name in (n for n in BIO if BIO[n][1]):
        G = load_bio(name)
        k_uns = fibration_stats(G)["K"]
        k_sig = fibration_stats(G, edge_type="sign")["K"]
        print(f"  {name:12s}: K(sin signo)={k_uns:4d}   K(con signo)={k_sig:4d}   "
              f"Δ={k_sig - k_uns:+d}  ({'afina' if k_sig > k_uns else 'igual'})")


if __name__ == "__main__":
    main()
