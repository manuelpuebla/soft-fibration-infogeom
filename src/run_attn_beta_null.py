"""H7.8b — calibración HONESTA de la pendiente β (corrige el null contaminado).

El calibrador additive de `run_attn.py` proyecta al símplex (clip + renormaliza), lo que
INFLA el null euclídeo: el ruido aditivo verdadero (homocedástico en espacio de probabilidad,
sin renormalizar) tiene β≈0, pero la versión proyectada da β≈0.21. Reportamos las tres anclas
para que la lectura de la β real de la atención (≈0.77) se haga contra el null correcto.

  - additive IDEAL (sin renorm)   : null euclídeo verdadero          -> β ≈ 0
  - additive PROYECTADO (clip+norm): el ancla de run_attn.py (sesgada) -> β ≈ 0.21
  - logit (e-flat)                 : ancla multiplicativa             -> β ≈ 0.90

    python src/run_attn_beta_null.py
"""
import numpy as np

from attention import noise_geometry_beta


def _softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def calibrate(reps=400, k=14, T=12, seed=0):
    rng = np.random.default_rng(seed)
    ideal, proj, logit = [], [], []
    for _ in range(reps):
        z = rng.standard_normal(k) * 2.0
        p = _softmax(z)
        # additive IDEAL: p + N(0,s), SIN renormalizar (null euclídeo verdadero)
        ri = [p + 0.02 * rng.standard_normal(k) for _ in range(T)]
        # additive PROYECTADO: clip a >0 y renormalizar (lo que hace run_attn.py)
        rp = [np.clip(p + 0.02 * rng.standard_normal(k), 1e-6, None) for _ in range(T)]
        rp = [q / q.sum() for q in rp]
        # logit / e-flat
        rl = [_softmax(z + 0.3 * rng.standard_normal(k)) for _ in range(T)]
        for acc, rows in ((ideal, ri), (proj, rp), (logit, rl)):
            b = noise_geometry_beta(rows)
            if not np.isnan(b):
                acc.append(b)
    return ideal, proj, logit


def main():
    print("== H7.8b: calibración honesta de β (null euclídeo correcto vs proyectado) ==")
    ideal, proj, logit = calibrate()
    for name, vals in (("additive IDEAL (sin renorm)", ideal),
                       ("additive PROYECTADO (run_attn)", proj),
                       ("logit / e-flat", logit)):
        v = np.array(vals)
        print(f"  {name:32s}: β = {v.mean():+.2f} ± {v.std():.2f}  (n={len(v)})")
    print()
    print("  Lectura: el null euclídeo VERDADERO es β≈0; la proyección al símplex sube el")
    print("  ancla additive a ≈0.21. La atención real (β≈0.77, ver run_attn3.py) queda muy")
    print("  por encima incluso del ancla proyectada conservadora -> ruido multiplicativo,")
    print("  no euclídeo. (NB: β≈0.77 es sub-lognormal; 'multiplicativo' ≠ 'lognormal puro'.)")


if __name__ == "__main__":
    main()
